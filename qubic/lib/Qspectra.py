import numpy as np
from pysimulators.interfaces.healpy import HealpixConvolutionGaussianOperator

from qubic.lib.Fitting import Qnamaster as nam
from qubic.lib.Qhdf5 import HDF5Dict


class Spectra:
    def __init__(self, filename):
        self.filename = filename

        ### Get the job ID
        self.jobid = filename.split("/")[-1].split("_")[-1][:-4]

        self.dictionary = self.open_file()
        self.maps = self.dictionary["maps"].copy()

        self.seenpix = self.dictionary["seenpix"]
        self.fwhm = self.dictionary["fwhm_rec"]

        ### Initiate namaster from qubic soft
        self._init_namaster()

    def open_file(self):
        dictionary = HDF5Dict().load_dict(self.filename)
        self.spectrum = dictionary["parameters"]["Spectrum"]
        self.sky = dictionary["parameters"]["SKY"]

        return dictionary

    def _init_namaster(self):
        self.namaster = nam.Namaster(
            weight_mask=self.seenpix,
            lmin=self.spectrum["lmin"],
            lmax=self.spectrum["lmax"],
            delta_ell=self.spectrum["dl"],
        )
        self.namaster.get_binning(self.sky["nside"])
        self.ell = self.namaster.ell_binned
        self.nbins = len(self.ell)

    def _get_BB_spectra(self, map, map2=None, fwhm=0):
        BB = self.namaster.get_spectra(map=map, map2=map2, verbose=False, beam_correction=np.rad2deg(fwhm))[1][:, 2]
        return BB

    def knox_errors(self, Dl):
        """Analytic Knox-formula 1-sigma error bars for every pair in a (nmaps, nmaps, nbins)
        Dl tensor, using the measured spectrum itself as the fiducial Cl (standard practical
        approximation). Cheap: reuses the already-computed fsky/binning, no extra NaMaster calls.
        """
        nmaps = Dl.shape[0]
        err = np.zeros_like(Dl)
        for irec in range(nmaps):
            for jrec in range(irec, nmaps):
                ### The fiducial power going into the Knox formula must be non-negative (it
                ### stands for a total signal+noise power); a measured Dl can dip negative from
                ### pure noise scatter around a small/zero true value, which would otherwise
                ### silently produce a negative "error bar".
                err[irec, jrec] = self.namaster.knox_errors(np.abs(Dl[irec, jrec]))
                if irec != jrec:
                    err[jrec, irec] = err[irec, jrec]
        return err

    def run(self, maps):
        nmaps = self.maps.shape[0]

        BBspectra = np.zeros((nmaps, nmaps, self.nbins))

        ### Ensure that non seen pixels is 0
        maps[:, ~self.seenpix, :] = 0

        for irec in range(nmaps):
            for jrec in range(irec, nmaps):
                print(f"======== Cross-spectra with maps {irec} x {jrec} ========")

                ### After matching, both maps carry the beam of whichever map was coarser
                ### to begin with -- that common beam, not the matching kernel, is what
                ### must be deconvolved by NaMaster's beam_correction.
                fwhm_common = max(self.fwhm[irec], self.fwhm[jrec])

                if self.fwhm[irec] > self.fwhm[jrec]:
                    fwhm_match = np.sqrt(self.fwhm[irec] ** 2 - self.fwhm[jrec] ** 2)
                    C = HealpixConvolutionGaussianOperator(fwhm=fwhm_match)
                    map1 = maps[irec]
                    map2 = C(maps[jrec])
                else:
                    fwhm_match = np.sqrt(self.fwhm[jrec] ** 2 - self.fwhm[irec] ** 2)
                    C = HealpixConvolutionGaussianOperator(fwhm=fwhm_match)
                    map1 = C(maps[irec])
                    map2 = maps[jrec]

                BBspectra[irec, jrec, :] = self._get_BB_spectra(map=map1.T, map2=map2.T, fwhm=fwhm_common)

                if irec != jrec:
                    BBspectra[jrec, irec] = BBspectra[irec, jrec]

        return BBspectra
