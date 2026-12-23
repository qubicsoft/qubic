### Here we create the functions necessary to simulate TOD
### to test our Moon spectrum reconstruction pipeline

from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import time
from astropy.visualization import quantity_support
quantity_support()
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import SkyCoord, AltAz, get_body
import astroplan

import gc

import healpy as hp
from qubic.lib import Qsamplings
from qubic.lib.Instrument import Qacquisition, Qinstrument

import pipeline_moon_functions as pmf


def get_TOD(d, qsmoon, sky_nu, only_nu=None):
    print("in get_TOD", flush=True)
    ### We use our fake moon-frame pointing qsmoon
    qsmoon.fix_az = False
    # a = Qacquisition.QubicMultiAcquisitions(q, qsmoon, s, d, nus_edge_in)
    a = Qacquisition.QubicMultiAcquisitions(d, nsub=d['nf_sub'], nrec=2, comps=[], H=None, nu_co=None, sampling=qsmoon)
    # return a
    print("len a", len(a.multiinstrument))
    # TOD_nsub = []
    TOD = np.float_(0) # so it doesn't crash if I don't use freq 0
    for ind_a, a_i in enumerate(a.subacqs): # MonoBand
        print("nu i", int(a_i.instrument.filter.nu/1e9))
        if only_nu is not None:
            if ind_a != only_nu:
                print("skipped!")
                continue
        t0 = time.time()
        TOD_i, map_convolved = a_i.get_observation(sky_nu[ind_a, :], noiseless=d['noiseless'], convolution=True)
        # TOD_i = a_i.get_observation(sky_nu[ind_a, :], noiseless=d['noiseless'], convolution=False)
        if ind_a == 0:
            TOD = TOD_i.copy()
        else:
            TOD += TOD_i
        
        t1 = time.time()
        print("One loop get_observation took {} s".format(t1 - t0))
        
        rot_ = [48, -48]
        # hp.gnomview(sky_nu[ind_a, :], rot=rot_)
        # plt.show()
        # hp.gnomview(map_convolved, rot=rot_)
        # plt.show()
        ### TEST
        # moon_az_, moon_el_ = Qsamplings.gal2hor(lmoon_av, bmoon_av, np.mean(tt))
        # rot_ = [moon_az_, moon_el_, 0]
        # size_map_fit_order0 = 5 # deg
        # # xs = 61 #61
        # reso = 0.5 #5
        # xs = int(size_map_fit_order0*60/reso)
        # xs += 1 - xs%2
        # print("xs", xs)
        # mymap = sky_nu[ind_a, :]
        # azelguess = None #np.array([48, -48])
        # resfit_, mapxy_, mapfit_, extent_, fig_, ijres_, ijerr_ = pmf.fit_one_tes(mymap, xs, reso, shape="tophat", rot=rot_, return_images=True, renorm=True, doplot=True, azelguess=azelguess, verbose=True, distok=25)
        # print("ijres_", ijres_)

        # mymap = map_convolved
        # hp.mollview(mymap)
        # plt.show()
        # resfit_, mapxy_, mapfit_, extent_, fig_, ijres_, ijerr_ = pmf.fit_one_tes(mymap, xs, reso, rot=rot_, return_images=True, renorm=True, doplot=True, azelguess=azelguess, verbose=True, distok=25)
        # print("ijres_", ijres_)
        # moon_fit_vec = hp.ang2vec(ijres_[1], ijres_[0], lonlat=True)
        # allpix_vec = hp.pix2vec(nside=hp.npix2nside(len(mymap)), ipix=np.arange(len(mymap)))
        # allpix_vec = np.moveaxis(allpix_vec, 0, -1)
        # angle = np.abs(pmf.dist_angle(moon_fit_vec, allpix_vec))
        # hp.mollview(angle)
        # plt.show()
        # print("np.max(mymap)/2", np.max(mymap)/2)
        # map_close = np.isclose(mymap, np.max(mymap)/2, atol=1e-1, rtol = 1e-1)
        # hp.gnomview(map_close, rot=rot_, reso=1, xsize=1000)
        # plt.show()
        # fwhm_meas = 2 * np.mean(np.abs(angle[np.isclose(mymap, np.max(mymap)/2, atol=1e-1, rtol = 1e-1)]))
        # print("fwhm", fwhm_meas)
        # areagt
        ### FIN TEST
        # azrt
        # TOD_nsub.append(TOD_i)
    # H = a.H.copy()

    # plt.figure()
    # plt.scatter(a_i.instrument.detector.center.T[0], a_i.instrument.detector.center.T[1], c=np.max(TOD, axis=1), marker='s')
    # plt.colorbar()
    # plt.title('TOD')
    # plt.show()
    # azet

    del a
    
    gc.collect()   ### Important ! Frees the memory
    return TOD#, H, TOD_nsub


def create_moon_tod(d, azt, elt, tt, Obs_Site, only_nu=None):
    '''

    Obs_Site: astropy.coordinates.EarthLocation object
        the observation site.
    '''
    longitude = float(Obs_Site.lon/u.deg)
    latitude = float(Obs_Site.lat/u.deg)
    ### We remove tt[0] but we save tinit in date_obs
    tinit = tt[0]
    tt -= tinit

    # date_obs_ = str(datetime.utcfromtimestamp(tinit))
    # print(date_obs_)

    alltimes = Time(tinit, scale="utc", format="unix") + tt*u.second
    date_obs = alltimes[0].to_value(format="iso")
    
    # print(date_obs)
    # aezt
    print('Observations started at: {} UTC (old)'.format(date_obs))

    ############################### Using Astropy #########################
    # alltimes = Time(date_obs) + tt*u.second

    ### Local coordinates
    frame_obs = AltAz(obstime=alltimes , location=Obs_Site)

    ### Objects of interest
    moon_observed = get_body('Moon', alltimes, Obs_Site)
    sun = get_body('Sun', alltimes, Obs_Site)

    ### RA/DEC
    moonra = moon_observed.ra
    moondec = moon_observed.dec

    # Computing the mean angular size of the Moon
    moon_dist = moon_observed.distance.value * pmf.AU_meters # m
    moon_size = 2 * 1737.4 * 1e3 # m # Moon diameter
    moon_angsize = np.mean(np.arctan(moon_size/moon_dist)) # Moon angular diameter in radians
    print("Moon angular size = {} degree".format(moon_angsize * 180/np.pi))

    # Getting the lunar phase angle: the angle at the Moon between the Earth and the Sun (0° is full Moon)
    moon_phase_angle = np.degrees(np.mean(astroplan.moon_phase_angle(alltimes).value))

    # Computing the distance Moon-Sun (dist_MS)
    dist_MS = np.mean(moon_observed.separation_3d(sun)).value * pmf.AU_meters # m

    ########################################################################

    ### To get the Moon moving, the idea is to subtract the movement of the Moon
    ### to fake a new referential where it doesn't move

    ### Shift in RA,DEC
    # movement = position - average(position)
    shiftra = (moonra - np.mean(moonra))/u.deg
    shiftdec = (moondec - np.mean(moondec))/u.deg

    # new observed coordinates corrected for the Moon movement
    ra, dec = Qsamplings.hor2equ(azt, elt, tt + tinit)
    newra = ra - shiftra
    newdec = dec - shiftdec

    # new position of the Moon corrected for the Moon movement
    # should be constant
    newmoonra = moonra/u.deg - shiftra
    newmoondec = moondec/u.deg - shiftdec

    ### Convert the Moon new position to Gal coordinates
    newmoonl, newmoonb = Qsamplings.equ2gal(newmoonra, newmoondec)

    ### This is just to add a shift by hand, will be removed later
    # deltazt, deltelt = 4.5658359258853585, 1.4750926931640054
    deltazt, deltelt = 0, 0

    ### Now we need to go to local coordinates az,el...
    altaz = SkyCoord(newra*u.deg, newdec*u.deg, frame='icrs').transform_to(frame_obs) 
    newaz = altaz.az.value + deltazt # trying to shift by hand the pointings
    newel = altaz.alt.value + deltelt

    print("Getting to new Qsamplings", flush=True)
    ### This new Qsamplings object is the one used for the simulated observation
    qsmoon = Qsamplings.QubicSampling(azimuth=newaz, elevation=newel, time=tt, # time since date_obs
                    date_obs=date_obs, longitude=longitude, latitude=latitude,
                    pitch=0) # put pitch (should be called boresight) to zero to test (might be close to 5 deg in real data?)
    
    ### Now we know the equatorial/Galactic location of the moon in this referential attached to the Moon. We can create an image of the moon there
    nside = d["nside"]

    lmoon_av = np.mean(newmoonl)  ### Mean but in fact it is constant
    bmoon_av = np.mean(newmoonb)  ### Mean but in fact it is constant

    print(lmoon_av, bmoon_av)
    uvmoon = hp.ang2vec(np.radians(90. - bmoon_av), np.radians(lmoon_av))

    # pixmoon = hp.query_disc(nside, uvmoon, moon_angsize/2, inclusive=True) # shouldn't I put moon_angsize/2 here?
    # map_in = np.zeros(12*nside**2)
    # map_in[pixmoon] = 1 # approximation for now
    # here I should use the emission model of the Moon
    # in order to have realistic maps at the end of the pipeline
    # instead of putting 1
    _, nus_edge, nus, _, _, _ = Qinstrument.compute_freq( # this is adapted to old code, will have to be updated later
            150,
            Nfreq=d["nf_sub"],
            relative_bandwidth=d["filter_relative_bandwidth"],
        )
    
    # print(np.shape(nus_edge))
    # print(np.shape(nus))

    ### We create the map of the Moon in Kelvin (absolute temperature)
    sky_nu_K = np.zeros((len(nus), 12*nside**2))
    pixel_power_nu = np.zeros(len(nus))
    Tb_nu = np.zeros(len(nus))
    for i_interval in range(len(nus)):
        if only_nu is not None:
            if i_interval != only_nu:
                print("interval skipped!")
                continue
        nu_interval = np.array([nus_edge[i_interval], nus_edge[i_interval + 1]]) * 1e9 # We want the sky map for this band in Hz
        moon_model = pmf.moon_model_burgdorf(nu_interval, nside, moon_pos=uvmoon, moon_angrad=moon_angsize/2, moon_phase_angle=moon_phase_angle, dist_MS=dist_MS, nu_resol=None)
        sky_nu_K[i_interval], pixel_power_nu[i_interval], Tb_nu[i_interval] = moon_model.get_moon_map_K()
        print("Moon temperature is {} K at {} GHz".format(np.max(sky_nu_K[i_interval]), nus[i_interval]))

    # leaving zeros in the map is not a good idea! it creates weird shapes in the maps, maybe due to a bad management of the zero value in the code later
    sky_nu_K[sky_nu_K == 0] = 2.725 # K, CMB as background (no atmosphere)

    # ### TEST
    # # moon_az_, moon_el_ = Qsamplings.gal2hor(lmoon_av, bmoon_av, np.mean(tt))
    # # rot_ = [moon_az_, moon_el_, 0]
    # rot_ = [90. - bmoon_av, lmoon_av]
    # print(rot_)
    # rot_ = [48, -48]
    # print(rot_)
    # # rot_ = hp.vec2ang(np.radians(90. - bmoon_av), np.radians(lmoon_av))
    # size_map_fit_order0 = 5 # deg
    # # xs = 61 #61
    # reso = 0.5 #5
    # xs = int(size_map_fit_order0*60/reso)
    # xs += 1 - xs%2
    # print("xs", xs)
    # mymap = sky_nu_K[0]
    # hp.mollview(mymap)
    # plt.show()
    # azelguess = None #np.array([48, -48])
    # resfit_, mapxy_, mapfit_, extent_, fig_, ijres_, ijerr_ = pmf.fit_one_tes(mymap, xs, reso, rot=rot_, return_images=True, renorm=True, doplot=True, azelguess=azelguess, verbose=True, distok=25)
    # print("ijres_", ijres_)
    # areagt
    # ### FIN TEST

    # plt.figure()
    # hp.mollview(map_in, sub=(2, 2, 1))
    # hp.gnomview(map_in, rot=[lmoon_av, bmoon_av], reso=10, sub=(2, 2, 2))

    # ### We can calculate the coverage from the l,b of the pointing and display it
    # ipcov = hp.ang2pix(nside, np.radians(90. - qsmoon.galactic[:, 1]), np.radians(qsmoon.galactic[:, 0]))
    # mapcov = map_in.copy()
    # mapcov[ipcov] += 1
    # hp.mollview(mapcov, sub=(2, 2, 3))
    # hp.gnomview(mapcov, rot=[lmoon_av, bmoon_av], reso=10, sub=(2, 2, 4))
    # plt.show()
    # arey

    ### Let's simulate TOD from this

    # Create an input map with the moon in each sub-frequency
    # sky_nu = np.empty((d['n_nu_fit'], 12 * d['nside'] ** 2))
    # for i in range(d['n_nu_fit']):
    #     sky_nu[i, :] = map_in * moon_spectrum[i]

    # for i_nu in range(len(sky_nu_K)):
    #     print("pixel_power_nu", pixel_power_nu[i_nu])
    #     print(np.max(sky_nu_K[i_nu]))
    #     hp.mollview(sky_nu_K[i_nu])
    #     plt.show()
    # eratz
    
    # sky_nu_K = np.ones((len(nus), 12*nside**2)) * 2.7
    # sky_nu_K = np.ones((len(nus), 12*nside**2)) * 1e-5

    print("Tb_nu", Tb_nu)
    print("pixel_power_nu", pixel_power_nu)

    # print("len sky_nu", len(sky_nu_K))
    TOD = get_TOD(d, qsmoon, sky_nu_K, only_nu=only_nu)
    # return TOD # actually a QubicMultiAcquisition object here
    # print("len(TOD)", len(TOD[0]))
    # plt.figure()
    # plt.plot(TOD)
    # plt.show()

    print("max TOD", np.max(np.abs(TOD)))
    # aztrqe

    return TOD, pixel_power_nu, Tb_nu