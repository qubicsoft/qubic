### General packages
import os
import time

import h5py

import numpy as np
import yaml
from fgbuster.component_model import CMB, Dust, Synchrotron
from pyoperators import BlockDiagonalOperator, DiagonalOperator
from pysimulators import ProjectionOperator
from pysimulators.interfaces.healpy import HealpixConvolutionGaussianOperator
from scipy.optimize import minimize

from qubic.lib.Instrument.Qacquisition import JointAcquisitionFrequencyMapMaking
from qubic.lib.Instrument.Qinstrument import compute_freq
from qubic.lib.Instrument.Qnoise import QubicTotNoise
from qubic.lib.MapMaking.FrequencyMapMaking.FMM_errors_checking import ErrorChecking
from qubic.lib.MapMaking.Qcg import pcg
from qubic.lib.MapMaking.Qmap_plotter import PlotsFMM, plot_cross_spectrum
from qubic.lib.MapMaking.Qmaps import InputMaps, PlanckMaps
from qubic.lib.Qdictionary import qubicDict
from qubic.lib.Qfoldertools import create_folder_if_not_exists, do_gif
from qubic.lib.Qhdf5 import HDF5Dict
from qubic.lib.Qmpi_tools import MpiTools
from qubic.lib.Qsamplings import equ2gal
from qubic.lib.Qspectra import Spectra
from qubic.lib.Qsamplings import QubicSampling

__all__ = ["PipelineFrequencyMapMaking", "PipelineEnd2End"]


class PipelineFrequencyMapMaking:
    """
    Instance to reconstruct frequency maps using QUBIC abilities.

    Parameters
        ----------
        comm :
            MPI communicator
        file : str
            used to create the forlder for data saving
        params : dict
            dictionary containing all the simulation parameters

    """

    def __init__(self, comm, file, parameters_dict):
        """
        Initialise PipelineFrequencyMapMaking

        """

        ### MPI common arguments
        self.comm = comm
        self.size = self.comm.Get_size()
        self.rank = self.comm.Get_rank()
        self.job_id = os.environ.get("SLURM_JOB_ID")

        self.mpi = MpiTools(self.comm)
        self.mapmaking_time_0 = time.time()

        ### Parameters file
        self.params = parameters_dict.copy()
        self.path_tod = self.params.get("path_tod", None)

        # Adjust simulation parameters when loading external TOD
        if self.path_tod is not None:
            with h5py.File(self.path_tod, "r") as _f:
                _n_sims = int(_f.attrs.get("n_sims", 1))
                _npointings_per_sim = int(
                    _f.attrs.get("npointings_per_sim", self.params["QUBIC"]["npointings"])
                )
            _total_npointings = _n_sims * _npointings_per_sim
            if _total_npointings != self.params["QUBIC"]["npointings"]:
                self.params["QUBIC"]["npointings"] = _total_npointings
                if self.rank == 0:
                    print(
                        f"path_tod: {_n_sims} combined sim(s) × {_npointings_per_sim} pointings → npointings set to {_total_npointings}"
                    )

        ### Sky configuration
        self.skyconfig = self.get_sky_config()

        ### fsub
        self.fsub_in = int(self.params["QUBIC"]["nsub_in"] / self.params["QUBIC"]["nrec"])
        self.fsub_out = int(self.params["QUBIC"]["nsub_out"] / self.params["QUBIC"]["nrec"])

        self.file = file
        self.plot_folder = "FMM/" + self.params["foldername"] + "/Plots/"

        ### Create folders
        create_folder_if_not_exists(self.comm, "FMM/" + self.params["foldername"] + "/Dict/")
        create_folder_if_not_exists(self.comm, "FMM/" + self.params["foldername"] + "/TOD/")
        create_folder_if_not_exists(self.comm, "FMM/" + self.params["foldername"] + "/Plots/")

        ### Center of the QUBIC patch
        self.center = equ2gal(self.params["SKY"]["RA_center"], self.params["SKY"]["DEC_center"])

        ### Sky
        self.dict_in = self.get_dict(key="in")
        self.dict_out = self.get_dict(key="out")
        # change config and detector_nep

        ### Samplings
        if self.params["QUBIC"]["POINTINGS"]["pointings_file"] is not None:
            # Load pre-computed pointings from file
            pointings_path = self.params["QUBIC"]["POINTINGS"]["pointings_file"]
            if not os.path.exists(pointings_path):
                raise FileNotFoundError(f"Pointings file not found: {pointings_path}")
            sampling_data = HDF5Dict().load_dict(pointings_path)
            sampling = QubicSampling(
                azimuth=sampling_data["azimuth"],
                elevation=sampling_data["elevation"],
                angle_hwp=sampling_data["angle_hwp"],
                time=sampling_data["time"],
                date_obs=sampling_data["date_obs"],
                latitude=sampling_data["latitude"],
                longitude=sampling_data["longitude"],
                fix_az=sampling_data["fix_az"],
            )

        else:
            # Generate pointings using a realistic scanning strategy
            if self.params["QUBIC"]["POINTINGS"]["realistic_scanning_strategy"]:
                raise NotImplementedError("Realistic scanning strategy is not implemented yet.")
            else:
                # random_pointing, sweeping_pointing or repeat_pointing are handled
                # internally by get_pointing() based on the QUBIC dictionary
                sampling = None

        ### Joint acquisition for TOD making
        if self.path_tod is None:
            self.joint_tod = JointAcquisitionFrequencyMapMaking(
                self.dict_in,
                # self.params["QUBIC"]["instrument"],
                self.params["QUBIC"]["nsub_in"],
                self.params["QUBIC"]["nsub_in"],
                H=None,
                sampling=sampling,
                is_external_data=self.params["PLANCK"]["external_data"],
                k_max=1,
            )

        ### Joint acquisition
        if (
            self.path_tod is None
            and self.params["QUBIC"]["nsub_in"] == self.params["QUBIC"]["nsub_out"]
        ):
            H = self.joint_tod.qubic.H
        else:
            H = None

        self.joint = JointAcquisitionFrequencyMapMaking(
            self.dict_out,
            # self.params["QUBIC"]["instrument"],
            self.params["QUBIC"]["nrec"],
            self.params["QUBIC"]["nsub_out"],
            H=H,
            sampling=sampling,
            is_external_data=self.params["PLANCK"]["external_data"],
            k_max=self.params["QUBIC"]["SYNTHBEAM"]["synthbeam_kmax_out"],
        )

        ### Ensure that all processors have the same external dataset
        # When loading a pre-computed TOD, joint_tod is not built; compute allnus directly
        # from nsub_in (the nsub used to generate the TOD) instead of falling back to
        # joint.qubic.allnus, which is built from nsub_out and can differ.
        if self.path_tod is None:
            _allnus = self.joint_tod.qubic.allnus
        else:
            _f_bands = [150] if self.dict_in["instrument_type"] == "MB" else [150, 220]
            _allnus = []
            for _f_band in _f_bands:
                _, _, _nus_subbands_i, _, _, _ = compute_freq(
                    _f_band,
                    Nfreq=int(self.params["QUBIC"]["nsub_in"] / len(_f_bands)),
                    relative_bandwidth=self.dict_in["filter_relative_bandwidth"],
                )
                _allnus += list(_nus_subbands_i)
            _allnus = np.array(_allnus)
        self.externaldata = PlanckMaps(
            self.skyconfig,
            _allnus,
            self.params["QUBIC"]["nrec"],
            nside=self.params["SKY"]["nside"],
        )
        if self.rank == 0:
            self.externaldata.maps, self.externaldata.maps_noise = self.externaldata.run(
                use_fwhm=self.params["QUBIC"]["convolution_in"],
                nsub=self.params["PLANCK"]["nsub_planck"],
            )
        else:
            self.externaldata.maps = None
            self.externaldata.maps_noise = None

        self.externaldata.maps = self.comm.bcast(self.externaldata.maps, root=0)
        self.externaldata.maps_noise = self.comm.bcast(self.externaldata.maps_noise, root=0)

        self.nus_Q = self.get_averaged_nus()

        ### Coverage map
        self.coverage = self.joint.qubic.subacqs[0].get_coverage()
        self.seenpix = self.coverage / self.coverage.max() > self.params["SKY"]["coverage_cut"]
        self.seenpix_qubic = self.coverage / self.coverage.max() > 0
        self.fsky = np.sum(self.seenpix) / self.seenpix.shape[0]

        ### Angular resolutions
        self.fwhm_in, self.fwhm_out, self.fwhm_rec = self.get_convolution()

        ### Build the Input Maps
        self.input_maps = InputMaps(
            self.skyconfig,
            _allnus,
            self.params["QUBIC"]["nrec"],
            nside=self.params["SKY"]["nside"],
        )

        ### Initial maps (band-averaged using correct fsub_in stride)
        self.maps_input = self.get_input_map(m_nu=self.input_maps.m_nu)

        ### Convolve band-averaged maps at the reconstruction reference resolution (fwhm_rec)
        self.maps_input_convolved = self.maps_input.copy()
        for i in range(self.params["QUBIC"]["nrec"]):
            if self.fwhm_rec[i] > 0:
                C = HealpixConvolutionGaussianOperator(
                    self.fwhm_rec[i], lmax=3 * self.params["SKY"]["nside"] - 1
                )
                self.maps_input_convolved[i] = C(self.maps_input[i])

        ### Define reconstructed and TOD operator
        self.get_H()

        ### Inverse noise covariance matrix
        self.invN = self.joint.get_invntt_operator(
            qubic_ndet=self.params["QUBIC"]["NOISE"]["ndet"],
            qubic_npho150=self.params["QUBIC"]["NOISE"]["npho150"],
            qubic_npho220=self.params["QUBIC"]["NOISE"]["npho220"],
            planck_ntot=self.params["PLANCK"]["level_noise_planck"],
            weight_planck=self.params["PLANCK"]["weight_planck"],
            seenpix=self.seenpix,
        )

        ### Noises (not needed when loading a pre-computed TOD)
        if self.path_tod is None:
            if self.params["PLANCK"]["external_data"]:
                self.noise_planck = []
                for i in range(2):
                    self.noise_planck.append(
                        self.joint.planck_acquisition[i].get_noise(
                            planck_ntot=self.params["PLANCK"]["level_noise_planck"],
                            seed=self.params["PLANCK"]["seed_noise"],
                            weight_planck=self.params["PLANCK"]["weight_planck"],
                            seenpix=self.seenpix,
                        )
                    )

            qubic_noise = QubicTotNoise(
                self.dict_out, self.joint.qubic.sampling, self.joint.qubic.scene
            )
            self.noiseq = qubic_noise.total_noise(
                self.params["QUBIC"]["NOISE"]["ndet"],
                self.params["QUBIC"]["NOISE"]["npho150"],
                self.params["QUBIC"]["NOISE"]["npho220"],
                seed_noise=self.params["QUBIC"]["NOISE"]["seed_noise"],
            ).ravel()

        ### Initialize plot instance
        self.plots = PlotsFMM(self.seenpix)

    def get_components_fgb(self):
        """Components FGbuster

        Method to build a dictionary containing all the wanted components to generate sky maps.
        Based on FGBuster.

        Returns
        -------
        dict_comps: dict
            Dictionary containing the component instances.

        """

        dict_comps = []

        if self.params["CMB"]["cmb"]:
            dict_comps += [CMB()]

        if self.params["Foregrounds"]["Dust"]:
            dict_comps += [Dust(nu0=150, beta_d=1.54, temp=20)]

        if self.params["Foregrounds"]["Synchrotron"]:
            dict_comps += [Synchrotron(nu0=150, beta_pl=-3)]

        return dict_comps

    def get_H(self):
        """Acquisition operator

        Method to compute QUBIC acquisition operators.

        """

        ### QUBIC Pointing matrix for TOD generation (not needed when loading a pre-computed TOD)
        if self.path_tod is None:
            self.H_in_qubic = self.joint_tod.qubic.get_operator(fwhm=self.fwhm_in)
        ### Pointing matrix for reconstruction
        if self.params["PLANCK"]["external_data"]:
            self.H_out_all_pix = self.joint.get_operator(fwhm=self.fwhm_out)
            self.H_out = self.joint.get_operator(fwhm=self.fwhm_out, seenpix=self.seenpix)
        else:
            self.H_out = self.joint.qubic.get_operator(fwhm=self.fwhm_out)

    def get_averaged_nus(self):
        """Average frequency

        Method to average QUBIC frequencies according to the number of reconstructed frequency maps.

        Returns
        -------
        nus_ave: array_like
            array containing the averaged QUBIC frequencies.

        """

        nus_ave = []
        for i in range(self.params["QUBIC"]["nrec"]):
            nus_ave += [
                np.mean(self.joint.qubic.allnus[i * self.fsub_out : (i + 1) * self.fsub_out])
            ]

        return np.array(nus_ave)

    def get_sky_config(self):
        """Sky configuration.

        Method that read 'params.yml' file and create dictionary containing sky emission model.

        Returns
        -------
        dict_sky: dict
            Sky config dictionary.

        Notes
        -----
        Note that the key denote the emission and the value denote the sky model using PySM convention.
        For CMB, seed denote the realization.

        Example
        -------
        d = {'cmb':seed, 'dust':'d0', 'synchrotron':'s0'}

        """

        dict_sky = {}

        if self.params["CMB"]["cmb"]:
            if self.params["CMB"]["seed"] == 0:
                if self.rank == 0:
                    seed = np.random.randint(10000000)
                else:
                    seed = None
                seed = self.comm.bcast(seed, root=0)
            else:
                seed = self.params["CMB"]["seed"]

            dict_sky["cmb"] = seed

        for j in self.params["Foregrounds"]:
            if j == "Dust":
                if self.params["Foregrounds"][j]:
                    dict_sky["dust"] = "d0"
            elif j == "Synchrotron":
                if self.params["Foregrounds"][j]:
                    dict_sky["synchrotron"] = "s0"

        return dict_sky

    def get_dict(self, key="in"):
        """QUBIC dictionary.

        Method to modify the qubic dictionary.

        Parameters
        ----------
        key : str, optional
            Can be "in" or "out".
            It is used to build respectively the instances to generate the TODs or to reconstruct the sky maps,
            by default "in".

        Returns
        -------
        dict_qubic: dict
            Modified QUBIC dictionary.

        """

        args = {
            "npointings": self.params["QUBIC"]["npointings"],
            "nf_recon": self.params["QUBIC"]["nrec"],
            "nf_sub": self.params["QUBIC"][
                f"nsub_{key}"
            ],  # here is the difference between in and out dictionaries
            "nside": self.params["SKY"]["nside"],
            "MultiBand": True,
            "period": 1,
            "RA_center": self.params["SKY"]["RA_center"],
            "DEC_center": self.params["SKY"]["DEC_center"],
            "filter_nu": 220 * 1e9,
            "noiseless": False,
            "beam_shape": "gaussian",
            "comm": self.comm,
            "dtheta": self.params["QUBIC"]["dtheta"],
            "nprocs_sampling": 1,
            "nprocs_instrument": self.size,
            "photon_noise": True,
            "nhwp_angles": 3,
            #'effective_duration':3,
            "effective_duration150": self.params["QUBIC"]["NOISE"]["duration_150"],
            "effective_duration220": self.params["QUBIC"]["NOISE"]["duration_220"],
            "filter_relative_bandwidth": 0.25,
            "type_instrument": "wide",
            "TemperatureAtmosphere150": None,
            "TemperatureAtmosphere220": None,
            "EmissivityAtmosphere150": None,
            "EmissivityAtmosphere220": None,
            "detector_nep": float(self.params["QUBIC"]["NOISE"]["detector_nep"]),
            "synthbeam_kmax": self.params["QUBIC"]["SYNTHBEAM"]["synthbeam_kmax"],
            "synthbeam_fraction": self.params["QUBIC"]["SYNTHBEAM"]["synthbeam_fraction"],
            "interp_projection": self.params["QUBIC"]["interp"],
            "instrument_type": self.params["QUBIC"]["instrument"],
            "config": self.params["QUBIC"]["configuration"],
            "random_pointing": self.params["QUBIC"]["POINTINGS"]["random_pointing"],
            "sweeping_pointing": self.params["QUBIC"]["POINTINGS"]["sweeping_pointing"],
            "repeat_pointing": self.params["QUBIC"]["POINTINGS"]["repeat_pointing"],
        }

        ### Get the default dictionary
        dictfilename = "dicts/pipeline_demo.dict"
        dict_qubic = qubicDict()
        dict_qubic.read_from_file(dictfilename)

        for i in args.keys():
            dict_qubic[str(i)] = args[i]

        return dict_qubic

    def _get_scalar_acquisition_operator(self):
        """
        Function that will compute "scalar acquisition operatord" by applying the acquisition operators to a vector full of ones.
        These scalar operators will be used to compute the resolutions in the case where we do not add convolutions during reconstruction.
        """
        ### Import the acquisition operators
        acquisition_operators = self.joint.qubic.H

        ### Create the vector full of ones which will be used to compute the scalar operators
        vector_ones = np.ones(acquisition_operators[0].shapein)

        ### Apply each sub_operator on the vector
        scalar_acquisition_operators = np.empty(len(self.joint.qubic.allnus))
        for freq in range(len(self.joint.qubic.allnus)):
            scalar_acquisition_operators[freq] = np.mean(acquisition_operators[freq](vector_ones))
        return scalar_acquisition_operators

    def get_convolution(self):
        """QUBIC resolutions.

        Method to define expected QUBIC angular resolutions (radians) as function of frequencies.

        Returns
        -------
        fwhm_in: array_like
            Intrinsic resolutions, used to build the simulated TOD.
        fwhm_out: array_like
            Output resolutions. If we don't apply convolutions during reconstruction, array of zeros.
        fwhm_rec: array_like
            Reconstructed resolutions. Egal the output resolutions if we apply convolutions during reconstructions, evaluate through analytic formula otherwise.

        """

        ### Define FWHMs
        # When loading a pre-computed TOD, joint_tod is not built; fwhm_in is zeros of length nsub_out
        nsub_in = (
            self.params["QUBIC"]["nsub_in"]
            if self.path_tod is None
            else self.params["QUBIC"]["nsub_out"]
        )
        fwhm_in = np.zeros(nsub_in)
        fwhm_out = np.zeros(self.params["QUBIC"]["nsub_out"])
        fwhm_rec = np.zeros(self.params["QUBIC"]["nrec"])

        ### FWHMs during map-making
        if self.params["QUBIC"]["convolution_in"] and self.path_tod is None:
            fwhm_in = self.joint_tod.qubic.allfwhm.copy()
        if self.params["QUBIC"]["convolution_out"]:
            fwhm_out = np.array([])
            for irec in range(self.params["QUBIC"]["nrec"]):
                fwhm_out = np.append(
                    fwhm_out,
                    np.sqrt(
                        self.joint.qubic.allfwhm[irec * self.fsub_out : (irec + 1) * self.fsub_out]
                        ** 2
                        - np.min(
                            self.joint.qubic.allfwhm[
                                irec * self.fsub_out : (irec + 1) * self.fsub_out
                            ]
                        )
                        ** 2
                    ),
                )

        ### Define reconstructed FWHM depending on the user's choice
        if self.params["QUBIC"]["convolution_in"] and self.params["QUBIC"]["convolution_out"]:
            fwhm_rec = np.array([])
            for irec in range(self.params["QUBIC"]["nrec"]):
                fwhm_rec = np.append(
                    fwhm_rec,
                    np.min(
                        self.joint.qubic.allfwhm[irec * self.fsub_out : (irec + 1) * self.fsub_out]
                    ),
                )

        elif (
            self.params["QUBIC"]["convolution_in"]
            and self.params["QUBIC"]["convolution_out"] is False
        ):
            fwhm_rec = np.array([])
            scalar_acquisition_operators = self._get_scalar_acquisition_operator()

            if self.params["Foregrounds"]["Dust"]:
                f_dust = Dust(nu0=353, beta_d=1.54, temp=20)
                weight_factor = f_dust.eval(self.joint.qubic.allnus)

                def fun(nu):
                    return np.abs(fraction - f_dust.eval(nu))
            else:
                f_cmb = CMB()
                weight_factor = f_cmb.eval(self.joint.qubic.allnus)

                def fun(nu):
                    return np.abs(fraction - f_cmb.eval(nu))

            ### Compute expected resolutions and frequencies when not adding convolutions during reconstruction
            ### See FMM annexe B to understand the computations

            for irec in range(self.params["QUBIC"]["nrec"]):
                numerator_fwhm, denominator_fwhm = 0, 0
                numerator_nus, denominator_nus = 0, 0
                for jsub in range(irec * self.fsub_out, (irec + 1) * self.fsub_out):
                    # Compute the expected reconstructed resolution for sub-acquisition
                    numerator_fwhm += (
                        scalar_acquisition_operators[jsub] * weight_factor[jsub] * fwhm_in[jsub]
                    )
                    denominator_fwhm += scalar_acquisition_operators[jsub] * weight_factor[jsub]

                    # Compute the expected reconstructed frequencies for sub_acquisition
                    numerator_nus += scalar_acquisition_operators[jsub] * weight_factor[jsub]
                    denominator_nus += scalar_acquisition_operators[jsub]

                # Compute the expected resolution
                fwhm_rec = np.append(fwhm_rec, np.sum(numerator_fwhm) / np.sum(denominator_fwhm))

                # Compute the expected frequency
                fraction = np.sum(numerator_nus) / np.sum(denominator_nus)
                x0 = self.nus_Q[irec]
                corrected_nu = minimize(fun, x0)
                self.nus_Q[irec] = corrected_nu["x"]

        if self.rank == 0:
            print(f"FWHM for TOD generation : {fwhm_in}")
            print(f"FWHM for reconstruction : {fwhm_out}")
            print(f"Final FWHM : {fwhm_rec}")

        return fwhm_in, fwhm_out, fwhm_rec

    def get_input_map(self, m_nu):
        r"""Input maps.

        Function to get the input maps from PySM3.

        Returns
        -------
        maps_in: array_like
            Input maps :math:`(N_{rec}, 12 \times N^{2}_{side}, N_{stk})`.

        """

        nrec = self.params["QUBIC"]["nrec"]
        # Derive stride from the input array so this works for both nsub_in and nsub_out arrays.
        fsub = len(m_nu) // nrec
        m_nu_in = np.zeros((nrec, 12 * self.params["SKY"]["nside"] ** 2, 3))

        for i in range(nrec):
            m_nu_in[i] = np.mean(m_nu[i * fsub : (i + 1) * fsub], axis=0)

        return m_nu_in

    def get_tod(self):
        r"""Simulated TOD.

        Method that compute observed TODs with :math:`\vec{TOD} = H \cdot \vec{s} + \vec{n}`, with H the QUBIC operator, :math:`\vec{s}` the sky signal and :math:`\vec{n}` the instrumental noise`.

        Returns
        -------
        TOD: array_like
            Simulated TOD :math:`(N_{rec}, 12 \times N^{2}_{side}, N_{stk})`.

        """
        if self.path_tod is not None:
            data = HDF5Dict().load_dict(self.path_tod)
            if self.rank == 0:
                print(f"Loading pre-computed TOD from {self.path_tod}, shape: {data['tod'].shape}")
            return data["tod"]

        self._tod_signal_qubic = self.H_in_qubic(self.input_maps.m_nu).ravel()
        TOD_QUBIC = self._tod_signal_qubic + self.noiseq

        if not self.params["PLANCK"]["external_data"]:
            return TOD_QUBIC

        # To handle the case nrec == 1, even if it is broken because of the way compute_freq is used in QubicMultiAcquisitions
        TOD_PLANCK = np.zeros(
            (
                max(self.params["QUBIC"]["nrec"], 2),
                12 * self.params["SKY"]["nside"] ** 2,
                3,
            )
        )
        for irec in range(self.params["QUBIC"]["nrec"]):
            if irec < self.params["QUBIC"]["nrec"] / 2:  # choose between the two levels of noise
                noise = self.noise_planck[0]
            else:
                noise = self.noise_planck[1]
            TOD_PLANCK[irec] = self.maps_input_convolved[irec] + noise

        TOD_PLANCK = TOD_PLANCK.ravel()

        TOD = np.r_[TOD_QUBIC, TOD_PLANCK]
        return TOD

    def regenerate_noise(self, seed):
        """Replace self.noiseq and self.noise_planck with new realizations using the given seed."""
        qubic_noise = QubicTotNoise(
            self.dict_out, self.joint.qubic.sampling, self.joint.qubic.scene
        )
        self.noiseq = qubic_noise.total_noise(
            self.params["QUBIC"]["NOISE"]["ndet"],
            self.params["QUBIC"]["NOISE"]["npho150"],
            self.params["QUBIC"]["NOISE"]["npho220"],
            seed_noise=seed,
        ).ravel()
        if self.params["PLANCK"]["external_data"]:
            self.noise_planck = [
                self.joint.planck_acquisition[i].get_noise(
                    planck_ntot=self.params["PLANCK"]["level_noise_planck"],
                    seed=seed,
                    weight_planck=self.params["PLANCK"]["weight_planck"],
                    seenpix=self.seenpix,
                )
                for i in range(2)
            ]

    def get_preconditioner(self):
        """PCG Preconditioner."""
        if not self.params["PCG"]["preconditioner"]:
            return None

        nrec = self.params["QUBIC"]["nrec"]
        nside = self.params["SKY"]["nside"]
        nsub_out = self.params["QUBIC"]["nsub_out"]
        fsub = nsub_out // nrec
        npix = 12 * nside**2
        H_qubic = self.joint.qubic.operator

        stacked_dptdp_inv = np.empty((nrec, npix), dtype=float)

        # convenience vars used below
        planck_external = self.params["PLANCK"]["external_data"]
        seenpix = getattr(self, "seenpix", None)

        for irec in range(nrec):
            # will accumulate over fsub entries
            stacked_dptdp_inv_fsub = np.zeros((fsub, npix), dtype=float)

            for j_fsub in range(fsub):
                H_single = H_qubic[irec * fsub + j_fsub]

                # find D and P in one pass through operands
                D = None
                P = None
                for op in H_single.operands:
                    if D is None and isinstance(op, DiagonalOperator):
                        D = op
                    if P is None and isinstance(op, ProjectionOperator):
                        P = op
                    if D is not None and P is not None:
                        break
                if D is None or P is None:
                    raise RuntimeError(
                        "Expected both DiagonalOperator and ProjectionOperator in H_single.operands"
                    )

                # scale per-det sums by diagonal D squared
                D_sq = (D.data**2).astype(float)
                # Use the local detector count from D itself rather than the function-level
                # `no_det`: under MPI detector-axis splitting, the actual per-rank detector
                # count for this sub-band's operands can differ from
                # multiinstrument[0].detector, which would otherwise build out-of-bounds
                # det_ids when indexing D_sq below.
                no_det_local = D_sq.shape[0]

                indices = P.matrix.data.index  # shape (no_det_local * point_per_det, ncol)
                weights = P.matrix.data.r11  # same shape as indices
                total_rows, ncols = indices.shape
                point_per_det = total_rows // no_det_local

                flat_idx = indices.ravel()
                flat_w = weights.ravel()
                per_det_count = point_per_det * ncols
                det_ids = np.repeat(np.arange(no_det_local), per_det_count)

                # Fold the per-detector D_sq weight directly into the bincount weights and
                # accumulate straight into pixel space. This is mathematically identical to
                # building a dense (no_det, npix) per-detector grid and summing over detectors,
                # but avoids ever materializing that grid (no_det * npix can be many GB at
                # realistic nside/detector counts).
                weighted = flat_w * flat_w * D_sq[det_ids]
                dptdp = np.bincount(flat_idx, weights=weighted, minlength=npix)

                # safe inversion
                dptdp_inv = np.zeros_like(dptdp, dtype=float)
                np.divide(1.0, dptdp, out=dptdp_inv, where=(dptdp != 0))

                stacked_dptdp_inv_fsub[j_fsub, :] = dptdp_inv

            stacked_dptdp_inv[irec, :] = stacked_dptdp_inv_fsub.sum(axis=0)

        if planck_external and seenpix is not None:
            blocks = [
                DiagonalOperator(ci[seenpix], broadcast="rightward") for ci in stacked_dptdp_inv
            ]
        else:
            blocks = [DiagonalOperator(ci, broadcast="rightward") for ci in stacked_dptdp_inv]

        preconditioner = BlockDiagonalOperator(blocks, new_axisin=0)
        return preconditioner

    def call_pcg(self, d, x0, seenpix):
        r"""Preconditioned Conjugate Gradiant algorithm.

        Solve the map-making equation iteratively : :math:`(H^T . N^{-1} . H) . x = H^T . N^{-1} . d`.

        The PCG used for the minimization is intrinsequely parallelized (e.g see PyOperators).

        Parameters
        ----------
        d : array_like
            Array containing the TODs generated previously :math:`(N_{rec}, 12 \times N^{2}_{side}, N_{stk})`.
        x0 : array_like
            Starting point of the PCG algorithm :math:`(N_{rec}, 12 \times N^{2}_{side}, N_{stk})`.
        seenpix : array_like
            Boolean array to define the pixels seen by QUBIC :math:`(N_{rec}, 12 \times N^{2}_{side}, N_{stk})`.

        Returns
        -------
        solution: array_like
            Reconstructed maps :math:`(N_{rec}, 12 \times N^{2}_{side}, N_{stk})`.

        """

        ### Update components when pixels outside the patch are fixed (assumed to be 0)
        A = self.H_out.T * self.invN * self.H_out

        if self.params["PLANCK"]["external_data"]:
            x_planck = self.maps_input_convolved
            # Apply H to the full continuous x_planck (no masking).
            # Masking first (setting inside-patch to 0) then convolving creates an artificial
            # discontinuity at the patch boundary. For conv_out=True, the partial-deconvolution
            # beam in H spreads outside-patch signal into the patch (boundary bleed), biasing
            # the RHS and causing sigma_I / (sigma_Q/sqrt(2)) > 1. Using the full unmasked
            # x_planck is equivalent in exact arithmetic (invN_P = 0 inside when weight_planck=0)
            # but avoids the numerical discontinuity. The x_planck shift is added back below.
            b = self.H_out.T * self.invN * (d - self.H_out_all_pix(x_planck))
        else:
            b = self.H_out.T * self.invN * d

        print("d : ", d.mean())

        ### Preconditionning
        M = self.get_preconditioner()

        if self.params["PCG"]["gif"]:
            gif_folder = self.plot_folder + f"{self.job_id}/PCG/"
        else:
            gif_folder = None

        ### PCG
        solution_qubic_planck = pcg(
            A=A,
            b=b,
            comm=self.comm,
            x0=x0,
            M=M,
            tol=self.params["PCG"]["tol_pcg"],
            disp=True,
            maxiter=self.params["PCG"]["n_iter_pcg"],
            gif_folder=gif_folder,
            job_id=self.job_id,
            seenpix=seenpix,
            seenpix_plot=seenpix,
            center=self.center,
            reso=self.params["PCG"]["resolution_plot"],
            fwhm_plot=self.params["PCG"]["fwhm_plot"],
            input=self.maps_input_convolved,
            is_planck=self.params["PLANCK"]["external_data"],
        )

        self.convergence_pcg = solution_qubic_planck["x"]["convergence"]

        if self.params["PCG"]["gif"]:
            do_gif(gif_folder, "iter_", output="animation.gif")

        self.mpi._barrier()

        # if self.params["QUBIC"]["nrec"] == 1: # was causing an error with the shape of solution_qubic_planck["x"]["x"]
        #     solution_qubic_planck["x"]["x"] = np.array(
        #         [solution_qubic_planck["x"]["x"]]
        #     )

        solution = np.ones(self.maps_input.shape)  # * hp.UNSEEN
        if self.params["PLANCK"]["external_data"]:
            solution[:, seenpix, :] = solution_qubic_planck["x"]["x"].copy()
            # The RHS was shifted by H(x_planck), so the PCG output is delta_m = m - x_planck.
            # Add x_planck back to recover the full map.
            solution[:, self.seenpix, :] += self.maps_input_convolved[:, self.seenpix, :]
        else:
            solution[:, seenpix, :] = solution_qubic_planck["x"]["x"][:, seenpix, :].copy()

        return solution

    def run(self):
        """Run the FMM Pipeline.

        Method to run the whole pipeline from TOD generation from sky reconstruction by reading `params.yml` file.

        """

        self.mpi._print_message("\n=========== Map-Making ===========\n")

        ### Get simulated data
        self.TOD = self.get_tod()

        ### Wait for all processes
        self.mpi._barrier()

        ### If simulate_tod is True, save the TOD and stop
        if self.params.get("simulate_tod", False):
            tod_file = "FMM/" + self.params["foldername"] + "/TOD/tod.h5"
            if self.rank == 0:
                save_dict = {
                    "tod": self.TOD,
                    "qubic_tod_size": len(self.noiseq),
                    "tod_noiseless_qubic": self._tod_signal_qubic,
                }
                if self.params["PLANCK"]["external_data"]:
                    nrec = self.params["QUBIC"]["nrec"]
                    nside = self.params["SKY"]["nside"]
                    tod_noiseless_planck = np.zeros((max(nrec, 2), 12 * nside**2, 3))
                    for irec in range(nrec):
                        tod_noiseless_planck[irec] = self.maps_input_convolved[irec]
                    save_dict["tod_noiseless_planck"] = tod_noiseless_planck.ravel()
                # Save the split index so the combining script can separate QUBIC and PLANCK parts
                HDF5Dict().save_dict(tod_file, save_dict)
                print(f"TOD saved to {tod_file}, shape: {self.TOD.shape}. Stopping.")
            self.mpi._barrier()
            return

        self._run_reconstruction(self.file)

    def _run_reconstruction(self, output_file):
        """Run PCG on self.TOD and save results to output_file.

        self.TOD must be set before calling. Factored out of run() so that
        multiple noise realizations can reuse the same pipeline object.
        """
        self.mapmaking_time_0 = time.time()

        ### Define starting point for PCG depending on the presence of Planck
        if self.params["PLANCK"]["external_data"]:
            # PCG now solves for delta_m = m - maps_input_convolved (shifted formulation).
            # x0 = 0 starts at maps_input_convolved, which is always a good initial point.
            starting_point = np.zeros(self.maps_input[:, self.seenpix, :].shape)
        else:
            # no external data at all: previous behavior
            starting_point = np.zeros(self.maps_input.shape)
            if self.params["PCG"]["initial_guess_intensity_to_zero"] is False:
                starting_point[..., 0] = self.maps_input[..., 0].copy()

        ### Solve the map-making equation with PCG
        s_hat_temp = self.call_pcg(self.TOD, x0=starting_point, seenpix=self.seenpix)
        self.s_hat = s_hat_temp.copy()

        ### Wait for all processes
        self.mpi._barrier()

        ### n = m_signalnoisy - m_signal
        self.s_hat_noise = self.s_hat - self.maps_input_convolved

        ### Ensure that non seen pixels is 0 for spectrum computation
        self.s_hat[:, ~self.seenpix, :] = 0
        self.s_hat_noise[:, ~self.seenpix, :] = 0

        ### Plots and saving
        if self.rank == 0:
            self.external_maps = self.externaldata.maps.copy()
            self.external_maps[:, ~self.seenpix, :] = 0

            self.external_maps_noise = self.externaldata.maps_noise.copy()
            self.external_maps_noise[:, ~self.seenpix, :] = 0

            self.nus_rec = self.nus_Q.copy()
            if len(self.externaldata.experiments["Planck"]["frequency"]) != 0:
                fwhm_ext = self.externaldata.fwhm_ext.copy()
                self.s_hat = np.concatenate((self.s_hat, self.external_maps), axis=0)
                self.s_hat_noise = np.concatenate(
                    (self.s_hat_noise, self.external_maps_noise), axis=0
                )
                self.nus_rec = np.array(
                    list(self.nus_Q) + list(self.externaldata.experiments["Planck"]["frequency"])
                )
                self.fwhm_rec = np.array(list(self.fwhm_rec) + list(fwhm_ext))
            self.plots.plot_frequency_maps(
                self.maps_input_convolved[: len(self.nus_Q)],
                self.s_hat[: len(self.nus_Q)],
                self.center,
                self.nus_Q,
                reso=15,
                nsig=3,
                filename=self.plot_folder + "/Reconstructed_maps.svg",
            )

            mapmaking_time = time.time() - self.mapmaking_time_0
            if self.comm is None:
                print(f"Map-making done in {mapmaking_time:.3f} s")
            else:
                if self.rank == 0:
                    print(f"Map-making done in {mapmaking_time:.3f} s")

            dict_solution = {
                "maps_in": self.maps_input,
                "maps_in_convolved": self.maps_input_convolved,
                "maps": self.s_hat,
                "maps_noise": self.s_hat_noise,
                "tod": self.TOD,
                "nus": self.nus_rec,
                "coverage": self.coverage,
                "convergence": self.convergence_pcg,
                "center": self.center,
                "parameters": self.params,
                "fwhm_in": self.fwhm_in,
                "fwhm_out": self.fwhm_out,
                "fwhm_rec": self.fwhm_rec,
                "seenpix": self.seenpix,
                "fsky": self.fsky,
                "duration": mapmaking_time,
                "qubic_dict": {
                    k: v for k, v in self.dict_out.items() if k != "comm"
                },  # I have to remove the MPI communicator, which is not supported by pickle
            }

            HDF5Dict().save_dict(output_file, dict_solution)

        ### Wait for all processors
        self.mpi._barrier()


class PipelineEnd2End:
    """FMM Pipeline.

    Wrapper for End-2-End pipeline. It added class one after the others by running method.run().

    """

    def __init__(self, comm, parameters_path):
        with open(parameters_path, "r") as tf:
            self.params = yaml.safe_load(tf)

        self.comm = comm
        self.job_id = os.environ.get("SLURM_JOB_ID")

        self.folder = "FMM/" + self.params["foldername"] + "/Dict/"
        self.file = self.folder + self.params["filename"] + f"_{self.job_id}.h5"
        self.file_spectrum = (
            "FMM/"
            + self.params["foldername"]
            + "/Spectrum/"
            + "spectrum_"
            + self.params["filename"]
            + f"_{self.job_id}.h5"
        )
        self.mapmaking = None

    def main(self, specific_file=None):
        ### Execute Frequency Map-Making
        if self.params["Pipeline"]["mapmaking"]:
            ### Checking errors
            ErrorChecking(self.params).check_errors()
            ### Initialization
            self.mapmaking = PipelineFrequencyMapMaking(self.comm, self.file, self.params)

            ### Run
            self.mapmaking.run()

        ### Execute spectrum
        if self.params["Pipeline"]["spectrum"]:
            # if self.params["Spectrum"]["lmax"] > 2 * self.params["SKY"]["nside"] - 1:
            #     raise ValueError("lmax should be lower than 2*nside - 1")

            if self.comm.Get_rank() == 0:
                create_folder_if_not_exists(
                    self.comm, "FMM/" + self.params["foldername"] + "/Spectrum/"
                )

                if self.mapmaking is not None:
                    self.spectrum = Spectra(self.file)
                else:
                    self.spectrum = Spectra(specific_file)

                ### Signal
                print("\n==============================================")
                print("=========== Cross-spectra with Sky ===========")
                print("==============================================\n")
                DlBB_maps = self.spectrum.run(maps=self.spectrum.maps)

                ### Noise
                print("\n==============================================")
                print("======== Cross-spectra with Residual =========")
                print("==============================================\n")
                DlBB_noise = self.spectrum.run(maps=self.spectrum.dictionary["maps_noise"])

                ### Analytic (Knox formula) 1-sigma error bars -- used for plotting instead of
                ### DlBB_noise, which is a single noisy realization, not a statistical error.
                DlBB_err = self.spectrum.knox_errors(DlBB_maps)

                dict_solution = {
                    "nus": self.spectrum.dictionary["nus"].round(0),
                    "ell": self.spectrum.ell,
                    "Dls": DlBB_maps,
                    "Nls": DlBB_noise,
                    "Dl_err": DlBB_err,
                    "parameters": self.params,
                    "delta_ell": self.params["Spectrum"]["dl"],
                    "fsky": self.spectrum.namaster.fsky,
                }

                if self.params["Spectrum"]["plot_spectrum"]:
                    create_folder_if_not_exists(
                        self.comm,
                        "FMM/" + self.params["foldername"] + "/Spectrum/Plots/",
                    )
                    ### QUBIC only plots
                    N = (
                        len(self.spectrum.dictionary["nus"].round(0)) - 7
                    )  # Remove the 7 Planck maps at the end to have the number of QUBIC maps
                    plot_cross_spectrum(
                        nus=self.spectrum.dictionary["nus"].round(0)[:N],
                        ell=self.spectrum.ell,
                        Dl=DlBB_maps[:N, :N],
                        Dl_err=DlBB_err[:N, :N],
                        ymodel=None,
                        nrec=N,
                        figsize=(25, 25),
                        title=" (QUBIC only)",
                        name="FMM/"
                        + self.params["foldername"]
                        + "/Spectrum/Plots/"
                        + f"QUBIC_{self.job_id}.svg",
                    )
                    ### Planck only plots
                    plot_cross_spectrum(
                        nus=self.spectrum.dictionary["nus"].round(0)[N:],
                        ell=self.spectrum.ell,
                        Dl=DlBB_maps[N:, N:],
                        Dl_err=DlBB_err[N:, N:],
                        ymodel=None,
                        nrec=0,
                        title=" (Planck only)",
                        name="FMM/"
                        + self.params["foldername"]
                        + "/Spectrum/Plots/"
                        + f"Planck_{self.job_id}.svg",
                    )
                    ### QUBIC + Planck plots
                    plot_cross_spectrum(
                        nus=self.spectrum.dictionary["nus"].round(0),
                        ell=self.spectrum.ell,
                        Dl=DlBB_maps,
                        Dl_err=DlBB_err,
                        ymodel=None,
                        nrec=N,
                        title=" (QUBIC + Planck)",
                        name="FMM/"
                        + self.params["foldername"]
                        + "/Spectrum/Plots/"
                        + f"QUBIC_Planck_{self.job_id}.svg",
                    )
                HDF5Dict().save_dict(self.file_spectrum, dict_solution)
