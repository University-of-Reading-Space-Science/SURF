"""Core classes and functions for setting up, running, saving, and loading SURF simulations."""

import copy
import errno
import functools
import os
import warnings
from pathlib import Path

import astropy.coordinates as acoords
import astropy.units as u
import h5py
import numpy as np
import sunpy.coordinates as coords
from appdirs import user_data_dir
from astropy.constants import m_p
from astropy.time import Time, TimeDelta
from joblib import Parallel, delayed
from numba import jit

empty_array = np.array([])
rho_unit = u.kg / u.m**3
v_unit = u.km / u.s


class Observer:
    """
    A class returning the HEEQ and Carrington coordinates of a specified Planet or spacecraft, for
    a given set of times. Planets include the inner planets out to Saturn. The ephemeris data for
    Jupiter and Saturn correspond to the Jupiter system barycenter and Saturn system barycenter.
    Spacecraft include ACE, STEREO-A, STEREO-B, Parker Solar Probe and Solar Orbiter. The ephemeris
    data are downloaded from JPL Horizons. Planetary positions are linearly interpolated from a
    12-hour resolution ephemeris that spans 1974-01-01 until 2029-01-01. Spacecraft positions are
    linearly interpolated from a 3-hour resolution ephemeris that spans the available duration on
    JPL Horizons for each mission. JPL Horizons only provides ACE and STEREO-A data for short
    windows into the future (~70 and ~100 days, respectively). And so the ephemeris file may need
    to be periodically updated. The ephemeris data can be updated using the
    SURF/scripts/make_ephemeris.py script. For a synthetic observer, the HEEQ positions of the
    synthetic observer as a function of time must be provided.

    Attributes:
        body: String name of the planet or spacecraft.
        lat: HEEQ latitude of body at all values of time.
        lat_c: Carrington latitude of body at all values of time.
        lat_hae: HAE latitude of body at all values of time
        lon: HEEQ longitude of body at all values of time.
        lon_c: Carrington longitude of body at all values of time.
        lon_hae: HAE longitude of body at all values of time
        r: HEEQ radius of body at all values of time.
        r_c: Carrington radius of body at all values of time.
        r_hae: HAE radius of body at all values of time.
        time: Array of Astropy Times
    """

    def __init__(self, body, times, synth_heeq_pos=None):
        """
        body: String indicating which body to look up the positions of.
        times: A list/array of Astropy Times to interpolate the coordinate of the selected body.
        """
        craft = ["ACE", "STA", "STB", "PSP", "SOLO", "ULYSSES", "SYNTHETIC"]
        planets = ["MERCURY", "VENUS", "EARTH", "MARS", "JUPITER", "SATURN"]
        bodies = planets + craft
        if body.upper() in bodies:
            self.body = body.upper()
        else:
            raise ValueError(
                f"Warning, body {body} not recognised. Only {bodies} are valid."
            )

        # synth_heeq_pos is only valid for a SYNTHETIC observer.
        if synth_heeq_pos is not None and self.body != "SYNTHETIC":
            raise ValueError(
                f"synth_heeq_pos must be None for body '{self.body}'."
                " It is only valid when body='SYNTHETIC'."
            )

        # Handle real observers first.
        if self.body != "SYNTHETIC":
            # Get path to ephemeris file and open
            dirs = _setup_dirs_()
            ephem = h5py.File(dirs["ephemeris"], "r")

            # Now get observers coordinates
            all_time = Time(ephem[self.body]["HEEQ"]["time"], format="jd")

            # STEREO-A and ACE have shorter lengths of ephemeris data. Check requested times
            # Check that all requested times fall within the span of the ephemeris.
            if np.any(times < all_time[0]) or np.any(times > all_time[-1]):
                ephem.close()
                raise ValueError(
                    f"{body} ephemeris spans {all_time[0].isot} to {all_time[-1].isot}."
                    f" One or more requested times fall outside this range."
                    f" Updating the SURF ephemeris file may resolve this issue."
                )

            # Pad out the window to account for single values being passed.
            # Need at least 2 extra vals either side for interplation to be robust.
            if self.body in craft:
                dt = TimeDelta(8 * 60 * 60, format="sec")  # craft ephem is 4 hourly
            elif self.body in planets:
                dt = TimeDelta(24 * 60 * 60, format="sec")  # planet ephem is 12 hourly

            id_epoch = (all_time >= (times.min() - dt)) & (
                all_time <= (times.max() + dt)
            )
            epoch_time = all_time[id_epoch]

            self.time = times
            if len(epoch_time.jd) == 0:
                self.r = np.ones(len(self.time)) * np.nan
                self.lon = np.ones(len(self.time)) * np.nan
                self.lat = np.ones(len(self.time)) * np.nan

                self.r_hae = np.ones(len(self.time)) * np.nan
                self.lon_hae = np.ones(len(self.time)) * np.nan
                self.lat_hae = np.ones(len(self.time)) * np.nan

                self.r_c = np.ones(len(self.time)) * np.nan
                self.lon_c = np.ones(len(self.time)) * np.nan
                self.lat_c = np.ones(len(self.time)) * np.nan

            else:
                r = ephem[self.body]["HEEQ"]["radius"][id_epoch]
                self.r = np.interp(
                    times.jd, epoch_time.jd, r, left=np.nan, right=np.nan
                )
                self.r = (self.r * u.km).to(u.solRad)

                lon = np.deg2rad(ephem[self.body]["HEEQ"]["longitude"][id_epoch])
                lon = np.unwrap(lon)
                self.lon = np.interp(
                    times.jd, epoch_time.jd, lon, left=np.nan, right=np.nan
                )
                self.lon = zerototwopi(self.lon)
                self.lon = self.lon * u.rad

                lat = np.deg2rad(ephem[self.body]["HEEQ"]["latitude"][id_epoch])
                self.lat = np.interp(
                    times.jd, epoch_time.jd, lat, left=np.nan, right=np.nan
                )
                self.lat = self.lat * u.rad

                r = ephem[self.body]["HAE"]["radius"][id_epoch]
                self.r_hae = np.interp(
                    times.jd, epoch_time.jd, r, left=np.nan, right=np.nan
                )
                self.r_hae = (self.r_hae * u.km).to(u.solRad)

                lon = np.deg2rad(ephem[self.body]["HAE"]["longitude"][id_epoch])
                lon = np.unwrap(lon)
                self.lon_hae = np.interp(
                    times.jd, epoch_time.jd, lon, left=np.nan, right=np.nan
                )
                self.lon_hae = zerototwopi(self.lon_hae)
                self.lon_hae = self.lon_hae * u.rad

                lat = np.deg2rad(ephem[self.body]["HAE"]["latitude"][id_epoch])
                self.lat_hae = np.interp(
                    times.jd, epoch_time.jd, lat, left=np.nan, right=np.nan
                )
                self.lat_hae = self.lat_hae * u.rad

                r = ephem[self.body]["CARR"]["radius"][id_epoch]
                self.r_c = np.interp(
                    times.jd, epoch_time.jd, r, left=np.nan, right=np.nan
                )
                self.r_c = (self.r_c * u.km).to(u.solRad)

                lon = np.deg2rad(ephem[self.body]["CARR"]["longitude"][id_epoch])
                lon = np.unwrap(lon)
                self.lon_c = np.interp(
                    times.jd, epoch_time.jd, lon, left=np.nan, right=np.nan
                )
                self.lon_c = zerototwopi(self.lon_c)
                self.lon_c = self.lon_c * u.rad

                lat = np.deg2rad(ephem[self.body]["CARR"]["latitude"][id_epoch])
                self.lat_c = np.interp(
                    times.jd, epoch_time.jd, lat, left=np.nan, right=np.nan
                )
                self.lat_c = self.lat_c * u.rad

            ephem.close()
        else:
            # Validate synth_heeq_pos structure and types for a SYNTHETIC observer
            if not isinstance(synth_heeq_pos, dict):
                raise TypeError(
                    "synth_heeq_pos must be a dictionary with keys 'time', 'r', 'lon', and 'lat'."
                )

            required_keys = {"time", "r", "lon", "lat"}
            missing_keys = required_keys - set(synth_heeq_pos.keys())
            if missing_keys:
                raise KeyError(
                    f"synth_heeq_pos is missing required keys: {sorted(missing_keys)}."
                    f" Expected keys are 'time', 'r', 'lon', and 'lat'."
                )

            # 'time' must be an astropy Time object
            if not isinstance(synth_heeq_pos["time"], Time):
                raise TypeError(
                    "synth_heeq_pos['time'] must be an astropy Time object,"
                    f" not {type(synth_heeq_pos['time']).__name__}."
                )

            # 'r' must be an astropy Quantity with length units (distance)
            if not isinstance(synth_heeq_pos["r"], u.Quantity):
                raise TypeError(
                    "synth_heeq_pos['r'] must be an astropy Quantity with length units,"
                    f" not {type(synth_heeq_pos['r']).__name__}."
                )
            if not synth_heeq_pos["r"].unit.is_equivalent(u.km):
                raise u.UnitsError(
                    "synth_heeq_pos['r'] must have length units (e.g. km, solRad, au),"
                    f" got units of '{synth_heeq_pos['r'].unit}'."
                )

            # 'lon' and 'lat' must be astropy Quantities with angular units
            for angle_key in ("lon", "lat"):
                if not isinstance(synth_heeq_pos[angle_key], u.Quantity):
                    raise TypeError(
                        f"synth_heeq_pos['{angle_key}'] must be an astropy Quantity with"
                        f" angular units, not {type(synth_heeq_pos[angle_key]).__name__}."
                    )
                if not synth_heeq_pos[angle_key].unit.is_equivalent(u.rad):
                    raise u.UnitsError(
                        f"synth_heeq_pos['{angle_key}'] must have angular units"
                        f" (e.g. rad, deg), got units of '{synth_heeq_pos[angle_key].unit}'."
                    )

            # All four arrays must be the same length, otherwise the coordinate
            # construction and interpolation will fail or silently misalign.
            n_time = np.size(synth_heeq_pos["time"])
            for key in ("r", "lon", "lat"):
                if np.size(synth_heeq_pos[key]) != n_time:
                    raise ValueError(
                        f"synth_heeq_pos['{key}'] has length {np.size(synth_heeq_pos[key])},"
                        f" but synth_heeq_pos['time'] has length {n_time}."
                        " All entries must be the same length."
                    )
            if n_time < 2:
                raise ValueError(
                    "synth_heeq_pos must contain at least two samples so that the"
                    " coordinates can be interpolated onto the requested times."
                )

            self.time = times

            # Ensure model times are within the span of the synth_heeq_pos times, as otherwise
            # interpolation will give incorrect results.
            time_check = (self.time.jd[0] >= synth_heeq_pos["time"].jd[0]) & (
                self.time.jd[-1] <= synth_heeq_pos["time"].jd[-1]
            )

            if not time_check:
                raise ValueError(
                    "The model times are not within the span of the synth_heeq_pos times."
                    "A reliable Observer instance cannot be created for the specified synthetic "
                    "observer."
                )

            # Helper: interpolate an angle (radians) onto self.time, unwrapping first
            # so that wrap-arounds at 0/2pi don't create spurious jumps, then folding
            # the result back into [0, 2pi). This mirrors the real-observer branch.
            def _interp_angle(src_jd, angle_rad):
                unwrapped = np.unwrap(angle_rad)
                out = np.interp(
                    self.time.jd, src_jd, unwrapped, left=np.nan, right=np.nan
                )
                return zerototwopi(out) * u.rad

            # Do coordinate transforms on uninterpolated data as more robust/accurate.
            heeq = coords.HeliographicStonyhurst(
                synth_heeq_pos["lon"],
                synth_heeq_pos["lat"],
                synth_heeq_pos["r"],
                obstime=synth_heeq_pos["time"],
            )

            self.r = np.interp(
                self.time.jd,
                heeq.obstime.jd,
                heeq.radius.to(u.solRad).value,
                left=np.nan,
                right=np.nan,
            )
            self.r = self.r * u.solRad

            self.lon = _interp_angle(heeq.obstime.jd, heeq.lon.to(u.rad).value)

            # Latitude is bounded to [-pi/2, pi/2] and never wraps, so interpolate directly.
            self.lat = np.interp(
                self.time.jd,
                heeq.obstime.jd,
                heeq.lat.to(u.rad).value,
                left=np.nan,
                right=np.nan,
            )
            self.lat = self.lat * u.rad

            carr = heeq.transform_to(coords.HeliographicCarrington(observer="self"))
            self.r_c = np.interp(
                self.time.jd,
                carr.obstime.jd,
                carr.radius.to(u.solRad).value,
                left=np.nan,
                right=np.nan,
            )
            self.r_c = self.r_c * u.solRad

            self.lon_c = _interp_angle(carr.obstime.jd, carr.lon.to(u.rad).value)

            self.lat_c = np.interp(
                self.time.jd, carr.obstime.jd, carr.lat.to(u.rad).value
            )
            self.lat_c = self.lat_c * u.rad

            hae = heeq.transform_to(
                acoords.HeliocentricMeanEcliptic(equinox="J2000", obstime=heeq.obstime)
            )
            self.r_hae = np.interp(
                self.time.jd,
                heeq.obstime.jd,
                hae.distance.to(u.solRad).value,
                left=np.nan,
                right=np.nan,
            )
            self.r_hae = self.r_hae * u.solRad

            self.lon_hae = _interp_angle(heeq.obstime.jd, hae.lon.to(u.rad).value)

            self.lat_hae = np.interp(
                self.time.jd, heeq.obstime.jd, hae.lat.to(u.rad).value
            )
            self.lat_hae = self.lat_hae * u.rad


class ConeCME:
    """
    A class containing the parameters of a cone model cme.
    Attributes:
        t_launch: Time of Cone CME launch, in seconds after the start of the simulation.
        longitude: HEEQ Longitude of the CME launch direction, in radians.
        v: CME nose speed in km/s.
        width: Angular width of the CME, in radians.
        initial_height: Initiation height of the CME, in km. Defaults to SURF inner boundary at
                        21.5 solar radii.
        radius: Initial radius of the CME, in km.
        thickness: Thickness of the CME cone, in km.
        cme_density: Mass density of the CME in kg/m³. Defaults to 600 protons/cm³.
        cme_temperature: Temperature of the CME in Kelvin. Defaults to 1,000,000 K.
        profile_type: Temporal profile shape ('square' or 'sinusoidal').
                     'square': step function from ambient to CME values
                     'sinusoidal': smooth sinusoidal pulse from ambient to CME values and back
                     The sinusoidal pulse carries 2/pi of the excess mass and momentum of the
                     square one, so it makes a weaker CME. In the compressible solvers, a square
                     CME faster than about 2000 km/s leaves a near-vacuum behind it, in which
                     the flow speeds are not meaningful; use 'sinusoidal' for such CMEs.
        coords: Dictionary containing the radial and longitudinal (for SURF2D) coordinates of the of
                Cone CME for each model time step.
    """

    def __init__(
        self,
        t_launch=0.0 * u.s,
        longitude=0.0 * u.deg,
        latitude=0.0 * u.deg,
        v=1000.0 * v_unit,
        width=30.0 * u.deg,
        thickness=0.0 * u.solRad,
        initial_height=21.5 * u.solRad,
        cme_expansion=False,
        cme_fixed_duration=True,
        fixed_duration=12 * 60 * 60 * u.s,
        cme_density=600 / u.cm**3 * m_p,
        cme_temperature=1e6 * u.K,
        profile_type="square",
        label=None,
        flux_rope_field=0.0 * u.nT,
        flux_rope_tilt=0.0 * u.deg,
        flux_rope_handedness=1,
        flux_rope_twist=1.5,
        flux_rope_balance=True,
    ):
        """
        Set up a Cone CME with specified parameters.
        Args:
            t_launch: Time of Cone CME launch, in seconds after the start of the simulation.
            longitude: HEEQ Longitude of the CME launch direction, in radians.
            latitude: HEEQ latitude of the CME launch direction, in radians.
            v: CME nose speed in km/s.
            width: Angular width of the CME, in degrees.
            thickness: Thickness of the CME cone, in solar radii.
            initial_height: Height (in solRad) that corresponds to the launch time.
            cme_expansion : Whether to insert a declining speed profile at the inner boundary
            cme_fixed_duration : Whether to fix the CME duration, or do a standard cone CME
            fixed_duration : If fixed duration, the value to use
            cme_density: CME mass density or particle number density as an Astropy quantity.
                         Number density assumes protons and is converted to kg/m³.
                         Defaults to 600 protons/cm³.
            cme_temperature: CME temperature in Kelvin. Defaults to 1,000,000 K.
            profile_type: Type of temporal profile for CME perturbation. Options:
                         'square' (default): Step function from ambient to CME values
                         'sinusoidal': Smooth sinusoidal pulse from ambient to CME values and back
                         In the compressible solvers, use 'sinusoidal' for CMEs faster than
                         about 2000 km/s; see the class docstring.
            label: Optional string label for the CME.
            flux_rope_field: Axial field at the axis of a Gold-Hoyle flux rope that fills the
                             CME, at the inner boundary. Zero (default) for no flux rope. Only
                             the 'mhd-2d' and 'mhd-3d' solvers use the flux rope.
            flux_rope_tilt: Angle of the axis of the flux rope from the direction of
                            increasing longitude, towards the north. 90 degrees puts the
                            axis along north, 0 along the solar equator.
            flux_rope_handedness: +1 for a right-handed flux rope, -1 for a left-handed one.
            flux_rope_twist: Twist of the flux rope, as the ratio of its poloidal to its
                             axial field at its edge.
            flux_rope_balance: If True (default), the temperature of the CME plasma inside
                               the flux rope is lowered so that the rope is in force
                               balance, with the total pressure at its edge that of the
                               CME without the rope. The rope then does not change how the
                               CME is driven. A rope that needs the gas pressure to drop by
                               more than 90% cannot be fully balanced, and the solver
                               warns.
        Returns:
            None
        """

        self.t_launch = t_launch
        lon = zerototwopi(longitude.to(u.rad).value) * u.rad
        self.longitude = lon
        self.latitude = latitude.to(u.rad)
        self.v = v.to(v_unit)
        self.width = width
        self.initial_height = initial_height
        self.radius = self.initial_height * np.tan(self.width / 2.0)
        self.thickness = thickness
        self.coords = {}
        self.frame = "NA"
        self.longitude_surf = -1 * u.rad
        self.cme_expansion = cme_expansion
        self.cme_fixed_duration = cme_fixed_duration
        self.fixed_duration = fixed_duration.to(u.s)
        self.cme_density = cme_density.to(u.kg / u.m**3)
        self.cme_temperature = cme_temperature.to(u.K)

        # Validate and store profile type
        if profile_type not in ["square", "sinusoidal"]:
            raise ValueError(
                f"profile_type must be 'square' or 'sinusoidal', not '{profile_type}'"
            )
        self.profile_type = profile_type

        self.flux_rope_field = flux_rope_field.to(u.nT)
        self.flux_rope_tilt = flux_rope_tilt.to(u.deg)
        if flux_rope_handedness not in (1, -1):
            raise ValueError("flux_rope_handedness must be 1 or -1")
        self.flux_rope_handedness = int(flux_rope_handedness)
        if not (np.isfinite(flux_rope_twist) and flux_rope_twist > 0):
            raise ValueError("flux_rope_twist must be positive")
        self.flux_rope_twist = float(flux_rope_twist)
        self.flux_rope_balance = bool(flux_rope_balance)
        if not np.isfinite(self.flux_rope_field.value):
            raise ValueError("flux_rope_field must be finite")

        if isinstance(label, str) | (label is None):
            self.label = label
        else:
            raise ValueError(
                f"Label must be an instance of str or None, not {type(label)}"
            )

        self.__version__ = get_version()

    @property
    def cme_density(self):
        """CME mass density in kg/m³, assuming protons for number-density inputs."""
        return self.__dict__["cme_density"]

    @cme_density.setter
    def cme_density(self, density):
        if density.unit.is_equivalent(u.m**-3):
            density = density * m_p
        self.__dict__["cme_density"] = density.to(rho_unit)

    def parameter_array(self, model):
        """
        Returns a numpy array of CME parameters. This is used in the numba optimised solvers that
        don't play nicely with classes.
        Returns:
            None
        """
        cme_density = self.cme_density
        cme_temperature = self.cme_temperature
        # Numeric profile flags for the compiled boundary injector.
        profile_flag = 1.0 if self.profile_type == "sinusoidal" else 0.0

        cme_parameters = [
            self.t_launch.to("s").value,
            self.longitude_surf.to("rad").value,
            self.latitude.to("rad").value,
            self.width.to("rad").value,
            self.v.to(v_unit).value,
            self.initial_height.to("km").value,
            self.radius.to("km").value,
            self.thickness.to("km").value,
            self.longitude.to("rad").value,
            self.cme_expansion,
            self.cme_fixed_duration,
            self.fixed_duration.to("s").value,
            cme_density.to(rho_unit).value,
            cme_temperature.to(u.K).value,
            profile_flag,
            self.flux_rope_field.to_value(u.T),
            self.flux_rope_tilt.to_value(u.rad),
            self.flux_rope_handedness,
            self.flux_rope_twist,
            self.flux_rope_balance,
        ]
        return cme_parameters

    def _track_(self, model, cme_id):
        """
        Tracks the perimeter of each ConeCME through the SURF solution in model.
        Updates the ConeCME.coords dictionary of CME coordinates.
        Args:
            model: An SURF instance with solution containing ConeCMEs
            cme_id: ID number of the CME to link the ConeCME object with the CME tracer particles.
        Returns:
             None
        """
        # Keep track of synodic or sidereal
        self.frame = copy.copy(model.frame)

        # Work on whole time series as plain arrays, then build each time step's entry from
        # slices. Creating astropy Time and Quantity objects step by step is slow.
        # Tracer radii are in km and speeds in km/s; axes are (time, front/back, longitude).
        cme_r_field = model.cme_particles_r[cme_id, :, :, :].value
        cme_v_field = model.cme_particles_v[cme_id, :, :, :].value
        times = model.time_init + model.time_out

        if model.lon.size == 1:
            # A single longitude has exactly two trajectories per CME: the front and the back.
            model_lon = np.atleast_1d(model.lon)[0]
            relative_lon = (model_lon - self.longitude).to_value(u.rad)
            if relative_lon > np.pi:
                relative_lon -= 2 * np.pi
            elif relative_lon < -np.pi:
                relative_lon += 2 * np.pi
            tracked_lons = (
                np.array([relative_lon, relative_lon]) * u.rad + self.longitude
            ).to(model.lon.unit)
            r_unit = model.r.unit
            tracked_r = (cme_r_field[:, :, 0] * u.km).to_value(r_unit)
            tracked_v = cme_v_field[:, :, 0]
            has_cme = np.any(np.isfinite(tracked_r), axis=1)

            def boundary(j):
                return (
                    np.array([1.0, 0.0]),
                    tracked_lons.value.copy(),
                    tracked_r[j].copy(),
                    tracked_v[j].copy(),
                )

            lon_unit = tracked_lons.unit
        else:
            # Center longitudes on the CME, between -pi and pi
            lon = model.lon - self.longitude
            lon[lon > np.pi * u.rad] -= 2 * np.pi * u.rad
            lon[lon < -np.pi * u.rad] += 2 * np.pi * u.rad

            # Order the front by increasing longitude and the back by decreasing longitude, so
            # the boundary wraps around the CME
            id_sort_inc = np.argsort(lon)
            id_sort_dec = np.flipud(id_sort_inc)
            lon_unit = lon.unit
            lon_front = (lon[id_sort_inc] + self.longitude).to_value(lon_unit)
            lon_back = (lon[id_sort_dec] + self.longitude).to_value(lon_unit)
            r_unit = u.solRad
            r_front = cme_r_field[:, 0, id_sort_inc]
            r_back = cme_r_field[:, 1, id_sort_dec]
            r_front_out = (r_front * u.km).to_value(r_unit)
            r_back_out = (r_back * u.km).to_value(r_unit)
            v_front = cme_v_field[:, 0, id_sort_inc]
            v_back = cme_v_field[:, 1, id_sort_dec]
            good_front = np.isfinite(r_front)
            good_back = np.isfinite(r_back)
            has_cme = np.any(good_front, axis=1) | np.any(good_back, axis=1)

            # Tracers that moved in longitude have their own longitudes at each time
            tracer_lon = getattr(model, "cme_particles_lon", None)
            if tracer_lon is not None:
                cme_lon = self.longitude.to_value(u.rad)
                relative = tracer_lon[cme_id].to_value(u.rad) - cme_lon
                relative = (relative + np.pi) % (2 * np.pi) - np.pi
                tracer_lon = ((relative + cme_lon) * u.rad).to_value(lon_unit)

            def boundary(j):
                # Only keep good values
                gf, gb = good_front[j], good_back[j]
                front_id = np.hstack(
                    [np.ones(np.count_nonzero(gf)), np.zeros(np.count_nonzero(gb))]
                )
                lons = [lon_front[gf], lon_back[gb]]
                cme_r = [r_front_out[j, gf], r_back_out[j, gb]]
                cme_v = [v_front[j, gf], v_back[j, gb]]
                if tracer_lon is not None:
                    # Keep the front in order of increasing longitude and the back
                    # decreasing, as the tracers need not stay in order
                    lons = [
                        tracer_lon[j, 0, id_sort_inc][gf],
                        tracer_lon[j, 1, id_sort_dec][gb],
                    ]
                    for side, sign in enumerate((1, -1)):
                        order = np.argsort(sign * lons[side], kind="stable")
                        lons[side] = lons[side][order]
                        cme_r[side] = cme_r[side][order]
                        cme_v[side] = cme_v[side][order]
                return front_id, np.hstack(lons), np.hstack(cme_r), np.hstack(cme_v)

        # Save out coords to the coords dict at each time step. Units are made once here, as
        # composing a unit such as km/s is slow.
        self.coords = {}
        for j, model_time in enumerate(model.time_out):
            if has_cme[j]:
                front_id, lons, cme_r, cme_v = boundary(j)
                entry = {
                    "front_id": front_id << u.dimensionless_unscaled,
                    "lon": lons << lon_unit,
                    "r": cme_r << r_unit,
                    "lat": model.latitude.copy(),
                    "v": cme_v << v_unit,
                }
            else:
                entry = {
                    "front_id": empty_array << u.dimensionless_unscaled,
                    "lon": empty_array << model.lon.unit,
                    "r": empty_array << model.r.unit,
                    "lat": empty_array << model.latitude.unit,
                    "v": empty_array << model.v_grid.unit,
                }
            self.coords[j] = {"time": times[j], "model_time": model_time, **entry}

    def compute_arrival_at_body(self, body_name):
        """
        Compute the arrival of the CME at a solar system body. Available bodies are those accepted
        by the observer class, Mercury, Venus, Earth, STA, and STB. Takes account of differences
        between synodic and sidereal frames
        Args:
            body_name: String body name as accepted by the Observer class, including Mercury,
                       Venus, Earth, STA and STB.
        Returns:
             arrival_stats: A dictionary of the arrival stats of the CME, with keys hit, hit_id,
                            t_arrive, t_transit, lon, r and v.
        """

        # Get body ephemeris
        times = Time([coord["time"] for i, coord in self.coords.items()])
        body = Observer(body_name, times)
        arrival_stats = self.compute_arrival_at_location(body.lon, body.r)

        return arrival_stats

    def compute_arrival_at_location(self, longitude, radius):
        """
        Compute the arrival of the CME at a location specified with a longitude and radius. Takes
        account of differences between synodic and sidereal frames.
        Args:
            longitude: location longitude at t=0 of the model run. Should be in rads and be single
                       value or have same size as time.
            radius: location radius at t=0 of the model run. Should be in units of solRad and be
                    single value or have same size as time.
        Returns:
             arrival_stats: A dictionary of the arrival stats of the CME, with keys hit, hit_id,
                            t_arrive, t_transit, lon, r and v.
        """
        if not isinstance(longitude, u.Quantity):
            raise TypeError("longitude must be Quantity")

        if not isinstance(radius, u.Quantity):
            raise TypeError("radius must be Quantity")

        # Get body ephemeris
        times = Time([coord["time"] for i, coord in self.coords.items()])

        # Each of longitude and radius is a single value or has one value per time step
        for name, value in (("longitude", longitude), ("radius", radius)):
            if value.size not in (1, times.size):
                raise ValueError(
                    f"{name} must be a single value or an array with one value per "
                    f"time step ({times.size}), not {value.size} values"
                )
        arrive_lon = np.ones(times.size) * np.ravel(longitude)
        arrive_rad = np.ones(times.size) * np.ravel(radius)

        # Correct longitudes if in sidereal frame
        if self.frame == "sidereal":
            earth = Observer("EARTH", times)
            delta_lon = earth.lon_hae - earth.lon_hae[0]
            arrive_lon = zerototwopi(arrive_lon + delta_lon)

        # Center longitudes on CME nose, between -180:180
        arrive_lon = (
            zerototwopi(arrive_lon - self.longitude + np.pi * u.rad) - np.pi * u.rad
        )

        hit = False
        t_front = []
        r_front = []
        v_front = []
        # Loop through coords at each timestep
        for i, coord in self.coords.items():
            if len(coord["r"]) == 0:
                continue

            # Get lon and radial coords of the CME front only.
            r_cme = coord["r"]
            v_cme = coord["v"]
            lon_cme = coord["lon"]
            front_id = coord["front_id"] == 1.0
            r_cme = r_cme[front_id]
            v_cme = v_cme[front_id]
            lon_cme = lon_cme[front_id] - self.longitude

            # If there are any CME front coords, then work out pos.
            if np.any(front_id):
                # Handle case for SURF run on multiple longitudes first
                if len(lon_cme) > 1:
                    # Lookup cme front radial coord along body longitude
                    r_interp = np.interp(
                        arrive_lon[i], lon_cme, r_cme, left=np.nan, right=np.nan
                    )
                    v_interp = np.interp(
                        arrive_lon[i], lon_cme, v_cme, left=np.nan, right=np.nan
                    )
                    if np.isfinite(r_interp):
                        t_front.append(coord["time"].jd)
                        r_front.append(r_interp)
                        v_front.append(v_interp.value)
                    else:
                        continue

                elif len(lon_cme) == 1:
                    # SURF run on a single longitude, so don't interpolate front to body longitude
                    # Instead, check when cme lon within tolerance lon of body

                    # If body and cme within 1.5 deg of each other, assume close enough for hit.
                    if np.isclose(arrive_lon[i], lon_cme, atol=1.5 * u.deg):
                        t_front.append(coord["time"].jd)
                        r_front.append(r_cme[0])
                        v_front.append(v_cme[0].value)
                    else:
                        continue

                # Has CME front crossed body radius
                if r_front[-1] > arrive_rad[i]:
                    hit = True
                    hit_id = i
                    hit_lon = zerototwopi(arrive_lon[i] + self.longitude)
                    hit_rad = arrive_rad[i]

                    # Interpolate the arrival time and transit time
                    # from radial coords before and after body radius
                    t_arrive = np.interp(arrive_rad[i], r_front, t_front)
                    t_transit = (t_arrive - t_front[0]) * u.day
                    t_arrive = Time(t_arrive, format="jd")

                    v_arrive = np.interp(arrive_rad[i], r_front, v_front)
                    hit_v = v_arrive * v_unit
                    break

        if not hit:
            hit_id = False
            # Use a masked Time for a non-arrival.  The previous year-zero
            # sentinel triggered ERFA "dubious year" warnings whenever a CME
            # missed the requested body/location.
            t_arrive = Time(np.ma.array(0.0, mask=True), format="jd")
            t_transit = np.nan * u.day
            hit_lon = np.nan * u.deg
            hit_rad = np.nan * u.solRad
            hit_v = np.nan * v_unit

        arrival_stats = {
            "hit": hit,
            "hit_id": hit_id,
            "t_arrive": t_arrive,
            "t_transit": t_transit,
            "lon": hit_lon,
            "r": hit_rad,
            "v": hit_v,
        }

        return arrival_stats


def _sample_longitude(group, times):
    """
    Interpolate the longitude of a tracer that moves in longitude to the given times.

    Args:
        group: Dictionary of the tracer's recorded times 't' and longitudes 'lon', in rad.
        times: Times to interpolate to, in the units of the recorded times.

    Returns:
        lon_out: Longitude at each time, between 0 and 2 pi, and NaN outside the record.
                 None if there is no record.
    """
    valid = ~np.isnan(group["lon"])
    if not np.any(valid):
        return None
    # Interpolate across the jump at 2 pi
    lon = np.unwrap(group["lon"][valid])
    lon_out = np.interp(times, group["t"][valid], lon, left=np.nan, right=np.nan)
    return np.mod(lon_out, 2 * np.pi)


def _sample_trajectory(group, times, with_v=False):
    """
    Interpolate a particle trajectory from the compressible solvers onto the output times.
    Args:
        group: Dict of the particle's 'r', 't' and (if with_v) 'v' arrays.
        times: The output times, in the same units as group['t'].
        with_v: If True, also interpolate the particle speed.
    Returns:
        r_out: Particle position at each output time, NaN outside the trajectory. None if the
               trajectory has no valid points.
        v_out: Particle speed at each output time, or None.
    """
    valid = ~np.isnan(group["r"])
    if not np.any(valid):
        return None, None
    t_valid = group["t"][valid]
    r_out = np.interp(times, t_valid, group["r"][valid], left=np.nan, right=np.nan)
    v_out = None
    if with_v:
        v_out = np.interp(times, t_valid, group["v"][valid], left=np.nan, right=np.nan)
    return r_out, v_out


class SURF:
    """
    A class containing the SURF model.

    Users must specify the solar wind speed boundary condition through the v_boundary keyword
    argument. Failure to do so defaults to a 400 km/s boundary.

    Model coordinate system is HEEQ radius and longitude.

    Attributes:
        cmes: A list of ConeCME instances used in the model solution.
        cr_num: If provided, this gives the Carrington rotation number of the selected period,
                else 9999.
        cr_lon_init: The initial Carrington longitude of Earth at the models initial timestep
                     (2 pi at the start of the CR, 0 at the end).
        daysec: seconds in a day.
        dlon: Longitudinal grid spacing (in radians)
        dr: Radial grid spacing (in km).
        dt: Model time step (in seconds), set by the CFL condition with v_max and dr.
        dt_out: Output model time step (in seconds).
        dt_scale: Integer scaling number to set the model output time step relative to the models
                  CFL time step.
        dtdr: Ratio of the model time step and radial grid step (in seconds/km).
        frame : either synodic or sidereal
        kms: An astropy unit instance of km/s.
        lon: Array of model longtidues (in radians).
        model_time: time in seconds from the model start time. Includes spin up
        nlon: Number of longitudinal grid points.
        nr: Number of radial grid points.
        Nt: Total number of model time steps, including spin up.
        nt_out: Number of output model time steps.
        r_accel: Scale parameter determining the residual solar wind acceleration.
        r: Radial grid (in km).
        r_grid: Array of radial coordinates meshed with the longitudinal coordinates (in km).
        rrel: Radial grid relative to 30rS (in km).
        rotation_period:  rotation period (in seconds), either synodic or sidereal
        simtime: Simulation time (in seconds).
        time: Array of model time steps, including spin up (in seconds).
        time_init: The UTC time corresponding to the initial Carrington rotation number and
                longitude. Else, NaN.
        time_out: Array of output model time steps (in seconds).
        twopi: two pi radians
        v_boundary: Inner boundary solar wind speed profile (in km/s).
        v_max: Maximum model speed (in km/s), used with the CFL condition to set the model time
               step.
        v_grid: Array of model speed including ConeCMEs for each time, radius, and longitude
                (in km/s).
    """

    def __init__(
        self,
        v_boundary=np.nan * v_unit,
        b_boundary=np.nan,
        rho_boundary=np.nan,
        temp_boundary=np.nan,
        cr_num=np.nan,
        cr_lon_init=360.0 * u.deg,
        latitude=0 * u.deg,
        r_min=21.5 * u.solRad,
        r_max=240 * u.solRad,
        lon_out=np.nan * u.rad,
        lon_start=np.nan * u.rad,
        lon_stop=np.nan * u.rad,
        simtime=5.0 * u.day,
        dt_scale=1.0,
        frame="synodic",
        input_v_ts=np.nan * v_unit,
        input_b_ts=np.nan,
        input_rho_ts=np.nan * (rho_unit),
        input_temp_ts=np.nan * u.K,
        input_iscme_ts=np.nan,
        input_t_ts=np.nan * u.s,
        track_cmes=True,
        solver="huxt",
        parallel=False,
        nlon=128,
        dr=1.5 * u.solRad,
        v_max=3000 * v_unit,
        gamma=1.5,
        mhd_boundary=None,
        mhd_gravity=False,
        spinup=True,
        tracers_2d=False,
    ):
        """
        Initialise the SURF model instance.
        Args:
            v_boundary: Inner solar wind speed boundary condition. An array of size nlon
                        (default 128). Units of km/s.
            b_boundary: Inner B polarity boundary condition. An array of size nlon (default 128).
                        No units; only the sign (the polarity) is used.
            cr_num: Integer Carrington rotation number. Used to determine the planetary and
                    spacecraft positions
            cr_lon_init: Carrington longitude of Earth at model initialisation, in degrees.
            latitude: Helio latitude (from the equator) of SURF plane, in degrees
            lon_out: A specific single longitude (relative to Earth) to compute SURF solution along,
                     in degrees
            lon_start: The first longitude (in a clockwise sense) of the longitude range to solve
                       SURF over.
            lon_stop: The last longitude (in a clockwise sense) of the longitude range to solve
                      SURF over.
            r_min: The radial inner boundary distance of SURF.
            r_max: The radial outer boundary distance of SURF.
            simtime: Duration of the simulation window, in days.
            dt_scale: Integer scaling number to set the model output time step relative to the
                      models CFL time.
            nlon: Number of equally spaced longitudes in the full longitude grid.
            dr: Radial grid spacing.
            v_max: Maximum model speed, used with dr to set the CFL time step.
            frame: string determining the rotation frame for the model
            input_v_ts: Time series of inner boundary V conditions. For initialising SURF with,
                        for example, in-situ observations from L1. If used as keyword input
                        argument, overrides v_boundary input.
            input_b_ts: Time series of inner boundary B conditions. For initialising SURF with,
                         for example, in-situ observations from L1. If used as keyword input
                         argument, overrides b_boundary input.
            input_rho_ts: Time series of inner boundary density conditions in kg/m³. For
                          initialising SURF with, for example, in-situ observations from L1. If
                          used as keyword input argument, overrides rho_boundary input. Only used
                          by the hydro and MHD solvers.
            input_temp_ts: Time series of inner boundary temperature conditions in Kelvin. For
                           initialising SURF with, for example, in-situ observations from L1. If
                           used as keyword input argument, overrides temp_boundary input. Only
                           used by the hydro and MHD solvers.
            input_t_ts: Times of input_v_ts in seconds, including spin up.
            input_iscme_ts: Boolean mask time series indicating what time steps correspond to CMEs
                            in input_v_ts. If used as keyword input argument, overrides ConeCMEs
                            past to surf.sovle().
            track_cmes: Boolean flag to determine if CMEs are tracked at run time (small speed
                        reduction).
            solver: String specifying the numerical solver to use. Options:
                     'huxt' (default): First-order HUXt advection scheme (incompressible)
                     'huxt-pui': HUXt with gradual pick-up ion deceleration from 1 AU
                     'hydro': Second-order compressible HLLC+PLM solver
                     'hydro-pui': Compressible HLLC+PLM with pick-up ion deceleration
                     'hydro-pcm': Compressible HLLC+PCM solver
                     'hydro-pcm-pui': Compressible HLLC+PCM with pick-up ion deceleration
                     'hydro-2d': Compressible HLLC+PLM solver in radius and longitude. The
                                 longitudes are solved together, with a tangential velocity
                                 stored in vt_grid. Needs frame='sidereal' and latitude=0.
                                 With lon_start and lon_stop, the two sides of the range of
                                 longitudes are open boundaries. In SURF3d, with lon_out, it
                                 solves the meridional plane of radius and latitude instead.
                     'hydro-3d': Compressible HLLC+PLM solver in radius, longitude and
                                 latitude, run through SURF3d. Adds a northward velocity,
                                 stored in vn_grid. Needs frame='sidereal'.
                     'mhd': Ideal MHD with HLL+PLM+RK2 and physical vector fields
                     'mhd-pcm': Ideal MHD with HLL+PCM+Euler
                     'mhd-2d': Ideal MHD with HLL+PLM+RK2 in radius and longitude, with all
                               three components of the velocity and magnetic field. The
                               divergence of the field is kept at zero. The field rotates
                               with the Sun at the inner boundary, which winds it into the
                               Parker spiral. CMEs can carry a Gold-Hoyle flux rope (see
                               ConeCME).
                               Adds vn_grid to the outputs of 'hydro-2d' and 'mhd', and has
                               the same requirements as 'hydro-2d'. In SURF3d, with lon_out,
                               it solves the meridional plane of radius and latitude instead.
                     'mhd-3d': Ideal MHD as 'mhd-2d', in radius, longitude and latitude, run
                               through SURF3d with the needs of 'hydro-3d'.
            spinup: If True (default), run a spin-up period before t = 0 so the solar wind fills
                    the domain. Set False to start at t = 0 with no spin-up, which is only
                    meaningful with an initial state from set_initial_state(); otherwise the
                    domain starts from a uniform 400 km/s.
            parallel: Boolean flag to enable parallel computation across longitude slices
                      (default False). Uses joblib threading backend for parallelization. Set to
                      False for debugging or if running on a single-core system. The 'hydro-2d'
                      solver has no independent slices, so it runs on one core either way.
            rho_boundary: Inner density boundary condition in kg/m³. An array of size nlon. Only
                          used by the hydro and MHD solvers. If not provided, defaults to realistic solar
                          wind density scaled from 1 AU (5 protons/cm³) using r⁻² scaling to r_min.
            temp_boundary: Inner temperature boundary condition in Kelvin. An array of size nlon.
                           Only used by the hydro and MHD solvers. If not provided, defaults to realistic
                           solar wind temperature scaled from 1 AU (10⁵ K) using r⁻⁰·⁶⁷ scaling to
                           r_min.
            gamma: Effective adiabatic index used by the compressible solver. Defaults to 1.5.
            mhd_boundary: Physical MHD boundary dict: br, bt, bn (tesla).
                          Quantities are accepted. br must be a constant scalar. Other
                          components accept scalars or Carrington maps of length nlon.
                          With a 'time' key (seconds), arrays are time series of shape
                          (nt,) or (nt, number of solved longitudes). See docs/mhd.md.
                          For 'mhd-2d', br and bn are scalars or Carrington maps of length
                          nlon, and there is no bt or time: bt follows from the rotation of
                          the Sun. For 'mhd-3d', br alone, as a scalar or a Carrington map of
                          length nlon.
            mhd_gravity: Include solar gravity in MHD momentum and energy (default False).
            tracers_2d: If True, the CME, HCS and streakline tracers of the 'hydro-2d' solver
                        move through the plane with the plasma, and their longitudes are
                        stored in cme_particles_lon, hcs_particles_lon and
                        streak_particles_lon, in radians. CME boundaries and arrivals use
                        these longitudes. b_grid is still drawn as if each HCS tracer were
                        on the longitude it left the Sun on, and chunked runs are not
                        supported. By default (False) each tracer stays on that longitude
                        and moves with its radial speed.
        """

        # some constants and units
        constants = surf_constants()
        self.twopi = constants["twopi"]
        self.daysec = constants["daysec"]
        self.kms = constants["kms"]
        self.alpha = constants["alpha"]
        self.r_accel = constants["r_accel"]
        self.gamma = gamma
        self.__version__ = get_version()

        # Validate and store solver choice
        validate_solver_name(solver)
        if solver == "huxt-pui":
            print("[OK] Gradual pick-up ion deceleration enabled from 1 AU")
        self.solver = solver
        self.pui = solver.endswith("-pui")
        self.solver_2d = solver.endswith("-2d")
        self.solver_3d = solver.endswith("-3d")

        # Auto-determine compressible mode based on solver choice
        self.mhd = solver in ("mhd", "mhd-pcm", "mhd-2d", "mhd-3d")
        compressible = self.mhd or solver in (
            "hydro",
            "hydro-pui",
            "hydro-pcm",
            "hydro-pcm-pui",
            "hydro-2d",
            "hydro-3d",
        )
        if not self.mhd and (mhd_boundary is not None or mhd_gravity):
            raise ValueError("mhd_boundary and mhd_gravity require an MHD solver")
        self.mhd_gravity = bool(mhd_gravity)
        self.tracers_2d = bool(tracers_2d)
        if self.tracers_2d and not self.solver_2d:
            raise ValueError("tracers_2d requires the 'hydro-2d' or 'mhd-2d' solver")

        # Store parallel computation flag
        self.parallel = parallel

        # set the frame of reference. Synodic keeps ES line at 0 longitude.
        # sidereal means Earth moves to increasing longitude with time
        if frame not in ["synodic", "sidereal"]:
            raise ValueError("frame must be either 'synodic' or 'sidereal'")
        self.frame = frame
        if frame == "synodic":
            self.rotation_period = constants[
                "synodic_period"
            ]  # Solar Synodic period from Earth.
        elif frame == "sidereal":
            self.rotation_period = constants["sidereal_period"]

        if not isinstance(nlon, (int, np.integer)) or nlon <= 0:
            raise ValueError("nlon must be a positive integer")
        if dr <= 0 * u.solRad:
            raise ValueError("dr must be positive")
        if v_max <= 0 * self.kms:
            raise ValueError("v_max must be positive")
        self.v_max = v_max.to(self.kms)
        self.nlon_full = int(nlon)
        del constants

        # Extract paths of figure and data directories
        dirs = _setup_dirs_()
        self._boundary_dir_ = dirs["boundary_conditions"]
        self._data_dir_ = dirs["SURF_data"]
        self._figure_dir_ = dirs["SURF_figures"]
        self._ephemeris_file = dirs["ephemeris"]

        # Setup radial coordinates - in solar radius
        self.r, self.dr, self.rrel, self.nr = radial_grid(
            r_min=r_min, r_max=r_max, dr=dr
        )

        # Setup longitude coordinates - in radians.
        self.lon, self.dlon, self.nlon = longitude_grid(
            lon_out=lon_out, lon_start=lon_start, lon_stop=lon_stop, nlon=self.nlon_full
        )

        if (self.frame == "sidereal") & (self.nlon == 1):
            # A warning, rather than a print, is shown once for the many latitudes of SURF3d
            warnings.warn(
                "SURF configured for a 1-D run in the sidereal frame. "
                "This simulation will not work correctly with functions like "
                "surf_analysis.get_observer_time_series()",
                stacklevel=2,
            )

        # Set up the latitude
        self.latitude = latitude.to(u.rad)

        # The 2D and 3D solvers' equations are for an inertial frame
        if (self.solver_2d or self.solver_3d) and self.frame != "sidereal":
            raise ValueError(f"The '{solver}' solver requires frame='sidereal'")
        # The 2D solver's equations are for the equatorial plane
        if self.solver_2d:
            if self.latitude != 0 * u.rad:
                raise ValueError(f"The '{solver}' solver requires latitude=0")
            if self.nlon == 1:
                raise ValueError(
                    f"The '{solver}' solver requires more than one longitude. "
                    "Use 'hydro' with lon_out"
                )

        # Set up the time grid. The spin-up (buffer) period is long enough for the slowest
        # expected solar wind to cross the radial grid.
        self.dt_scale = dt_scale * u.dimensionless_unscaled
        if spinup:
            buffertime = 1.05 * (self.rrel[-1] / surf_constants()["v_min"]).to(u.day)
        else:
            buffertime = 0 * u.day
        self._set_time_grid(simtime=simtime, buffertime=buffertime)

        # Establish the Carrington (time stationary) speed boundary condition
        if np.all(np.isnan(v_boundary)):
            print("Warning: No V boundary conditions supplied. Using default")
            self.v_boundary = 400 * np.ones(self.nlon_full) * self.kms
            lon_boundary, dlon, nlon = longitude_grid(nlon=self.nlon_full)
            self.v_boundary_lons = lon_boundary
        elif not np.all(np.isnan(v_boundary)):
            # check that the implicit time step from vlong is not comparable to the SURF timestep
            if v_boundary.size >= 4600:
                raise ValueError(
                    "v_boundary size suggests implicit time step will be "
                    "incompatable to SURF timestep"
                )

            self.v_boundary = v_boundary.to(self.kms)
            if np.any(self.v_boundary > self.v_max):
                raise ValueError("Input v_boundary exceeds model v_max")

            # generate the long grid for this v profile
            nv = len(v_boundary)
            dlon = 2 * np.pi / nv
            self.v_boundary_lons = (
                np.arange(dlon / 2, 2 * np.pi - dlon / 2 + dlon / 10, dlon) * u.rad
            )

        # Keep a protected version that isn't processed for use in saving/loading model runs
        self._v_boundary_init_ = self.v_boundary.copy()

        self.track_b = False
        if np.all(np.isnan(b_boundary)):
            self.b_boundary = np.ones(len(self.v_boundary_lons))
            self.b_boundary_lons = self.v_boundary_lons
        elif not np.all(np.isnan(b_boundary)):
            # check that the implicit time step from vlong is not comparable to the SURF timestep
            if b_boundary.size >= 4600:
                raise ValueError(
                    "b_boundary size suggests implicit time step will be "
                    "incompatable to SURF timestep"
                )

            self.b_boundary = b_boundary
            self.track_b = True
            # Keep a protected version that isn't processed for use in saving/loading model runs
            self._b_boundary_init_ = self.b_boundary.copy()
            # generate the long grid for this b profile
            nb = len(b_boundary)
            dlon = 2 * np.pi / nb
            self.b_boundary_lons = (
                np.arange(dlon / 2, 2 * np.pi - dlon / 2 + dlon / 10, dlon) * u.rad
            )

        # Handle rho and temp boundaries for compressible solver (rotatation done after cr_lon_init
        # is set)
        if compressible:
            if np.all(np.isnan(rho_boundary)):
                # Calculate density using empirical velocity-density relation derived from
                # OMNI data mapped via Parker nozzle solution
                v_kms = self.v_boundary.to(self.kms).value
                r_inner = r_min.to(u.solRad).value
                n_sw, _ = get_density_temperature_from_velocity(
                    v_kms, r_inner, gamma=self.gamma
                )

                # Convert density from cm^-3 to kg/m^3
                # n [cm^-3] * m_p [kg] * 1e6 [cm^3/m^3] = rho [kg/m^3]
                m_p = 1.67262192e-27  # proton mass in kg
                self.rho_boundary = n_sw * m_p * 1e6 * (rho_unit)
                self.rho_boundary_lons = self.v_boundary_lons
            elif not np.all(np.isnan(rho_boundary)):
                if rho_boundary.size >= 4600:
                    raise ValueError(
                        "rho_boundary size suggests implicit time step will be "
                        "incompatable to SURF timestep"
                    )

                self.rho_boundary = rho_boundary
                self._rho_boundary_init_ = self.rho_boundary.copy()
                nrho = len(rho_boundary)
                dlon = 2 * np.pi / nrho
                self.rho_boundary_lons = (
                    np.arange(dlon / 2, 2 * np.pi - dlon / 2 + dlon / 10, dlon) * u.rad
                )

            if np.all(np.isnan(temp_boundary)):
                # Calculate temperature using empirical velocity-temperature relation
                # derived from OMNI data mapped via Parker nozzle solution
                v_kms = self.v_boundary.to(self.kms).value
                r_inner = self.r[0].to(u.solRad).value
                _, temp_from_velocity = get_density_temperature_from_velocity(
                    v_kms, r_inner, gamma=self.gamma
                )
                self.temp_boundary = temp_from_velocity * u.K
                self.temp_boundary_lons = self.v_boundary_lons
            elif not np.all(np.isnan(temp_boundary)):
                if temp_boundary.size >= 4600:
                    raise ValueError(
                        "temp_boundary size suggests implicit time step will be "
                        "incompatable to SURF timestep"
                    )

                self.temp_boundary = temp_boundary
                self._temp_boundary_init_ = self.temp_boundary.copy()
                ntemp = len(temp_boundary)
                dlon = 2 * np.pi / ntemp
                self.temp_boundary_lons = (
                    np.arange(dlon / 2, 2 * np.pi - dlon / 2 + dlon / 10, dlon) * u.rad
                )

        # add a flag for tracking streaklines
        self.track_streak = False

        # Determine CR number, used for spacecraft/planetary positions
        if np.isnan(cr_num):
            print(
                "No initiation time specified. Defaulting to start of CR2000, 20/2/2003"
            )
            self.cr_num = 2000 * u.dimensionless_unscaled
            cr_lon_init = 0 * u.rad
        else:
            self.cr_num = cr_num * u.dimensionless_unscaled

        # Check cr_lon_init, make sure in 0-2pi range.
        self.cr_lon_init = cr_lon_init.to("rad")
        if (self.cr_lon_init < 0.0 * u.rad) | (self.cr_lon_init > self.twopi * u.rad):
            print(
                f"Warning: cr_lon_init={self.cr_lon_init}, outside expected range. Rectifying to"
                f"0-2pi."
            )
            self.cr_lon_init = zerototwopi(self.cr_lon_init.value) * u.rad

        # Compute model UTC initalisation time
        cr_frac = self.cr_num.value + (
            (self.twopi - self.cr_lon_init.value) / self.twopi
        )
        self.time_init = coords.sun.carrington_rotation_time(cr_frac)

        # Rotate the boundary conditions as required by cr_lon_init.
        self.v_boundary = self._rotate_boundary(self.v_boundary, self.v_boundary_lons)
        self.b_boundary = self._rotate_boundary(self.b_boundary, self.b_boundary_lons)
        if compressible:
            self.rho_boundary = self._rotate_boundary(
                self.rho_boundary, self.rho_boundary_lons
            )
            self.temp_boundary = self._rotate_boundary(
                self.temp_boundary, self.temp_boundary_lons
            )

        # Preallocate space for the solar wind fields for the cme and ambient solution.
        # Use Fortran order (column-major) for better cache efficiency during solve:
        # - We iterate over longitude (last dimension)
        # - For each longitude, we fill the entire (time, radius) slice
        # - Fortran order makes these slices contiguous in memory
        # The grids are left in Fortran order after solve(), as converting them would copy each
        # one. Indexing is unaffected; only the memory layout differs.
        self.v_grid = self._zeros_grid(self.kms)
        if self.track_b:
            self.b_grid = np.zeros((self.nt_out, self.nr, self.nlon), order="F")

        # Mesh the spatial coordinates.
        self.lon_grid, self.r_grid = np.meshgrid(self.lon, self.r)

        # Empty list for storing ConeCME objects
        self.cmes = []

        self.track_cmes = track_cmes
        self.compressible = compressible

        if self.mhd:
            from surf.surf_mhd import normalize_boundary

            self.mhd_boundary = normalize_boundary(
                mhd_boundary,
                self.nlon_full,
                self.nlon,
                planar=self.solver_2d or self.solver_3d,
            )
            if self.solver_3d and np.any(self.mhd_boundary["bn"]):
                raise ValueError(
                    f"The '{solver}' solver takes br alone in mhd_boundary: bn is zero at "
                    "the inner boundary"
                )
            self._allocate_mhd_grids()

        # Initialize density and temperature grids for compressible solver
        if self.compressible:
            # Use Fortran order for cache-efficient memory access during solve
            self.rho_grid = self._zeros_grid(rho_unit)
            self.temp_grid = self._zeros_grid(u.K)
            if self.solver_2d or self.solver_3d:
                # Speed towards increasing longitude
                self.vt_grid = self._zeros_grid(self.kms)
            if self.solver_3d or (self.mhd and self.solver_2d):
                # Speed towards the north
                self.vn_grid = self._zeros_grid(self.kms)
            # Note: Grids are initialized to zero here and will be populated during solve()
            # Compute typical solar wind values at the inner boundary for use in
            # setting default CME values. Map typical 1 AU values to the model inner boundary
            # using Parker nozzle relations.
            const_1au = surf_constants()
            r_1au = 215 * u.solRad
            self.v_sw_inner, self.n_sw_inner, self.T_sw_inner = map_properties_parker(
                const_1au["v_sw_1au"],
                r_1au,
                self.r[0],
                const_1au["n_sw_1au"],
                const_1au["T_sw_1au"],
                gamma=self.gamma,
            )
            self.T_sw_inner = self.T_sw_inner * u.K
            # Convert number density to mass density
            m_p = 1.67262192e-27  # proton mass in kg
            self.rho_sw_inner = (
                self.n_sw_inner.to(u.cm**-3).value * m_p * 1e6 * rho_unit
            )

        # Numpy array of model parameters for parsing to external functions that use numba
        self.model_params = self._model_params()

        # Process inputs for time dependent boundary conditions, e.g., from in-situ data
        self.input_b_ts = np.nan
        self.input_b_ts_flag = False
        self.input_iscme_ts = np.nan
        self.input_iscme_ts_flag = False
        self.input_v_ts = np.nan * v_unit
        self.input_v_ts_flag = False
        self.input_rho_ts = np.nan * rho_unit
        self.input_rho_ts_flag = False
        self.input_temp_ts = np.nan * u.K
        self.input_temp_ts_flag = False
        if not np.all(np.isnan(input_v_ts)):
            # find the required longitudes
            full_lon_grid, dlon, nlon = longitude_grid(nlon=self.nlon_full)
            _, _, y_ind = np.intersect1d(
                self.lon.value, full_lon_grid.value, return_indices=True
            )

            self.input_v_ts = input_v_ts[:, y_ind]
            if np.any(self.input_v_ts > self.v_max):
                raise ValueError("Input v_ts exceeds model v_max")
            self.model_time = input_t_ts
            self.buffertime = np.maximum(-input_t_ts[0], 0 * u.s)
            self.input_v_ts_flag = True

            # B polarity
            if not np.all(np.isnan(input_b_ts)):
                self.input_b_ts = input_b_ts[:, y_ind]
                self.input_b_ts_flag = True
                self.track_b = True

            # CME flag boundary
            if not np.all(np.isnan(input_iscme_ts)):
                self.input_iscme_ts = input_iscme_ts[:, y_ind]
                self.input_iscme_ts_flag = True

            # Density time series
            if not np.all(np.isnan(input_rho_ts)):
                self.input_rho_ts = input_rho_ts[:, y_ind]
                self.input_rho_ts_flag = True
            elif compressible:
                # Create default density values based on V to maintain constant mass flux
                # Mass flux ρv should be constant, so ρ ∝ 1/v
                # Use the typical rho_sw_inner computed for this model's inner boundary
                # Scale inversely with velocity to maintain constant mass flux
                v_ref = self.v_sw_inner
                rho_ref = self.rho_sw_inner
                # Scale density inversely with velocity to maintain constant mass flux
                self.input_rho_ts = rho_ref * (v_ref / self.input_v_ts)
                self.input_rho_ts_flag = True

            # Temperature time series
            if not np.all(np.isnan(input_temp_ts)):
                self.input_temp_ts = input_temp_ts[:, y_ind]
                self.input_temp_ts_flag = True
            elif compressible:
                # Create default temperature values based on V, same as for 1D case
                # Calculate temperature using empirical velocity-temperature relation
                v_kms = self.input_v_ts.to(v_unit).value
                r_inner = self.r[0].to(u.solRad).value
                _, temp_from_velocity = get_density_temperature_from_velocity(
                    v_kms, r_inner, gamma=self.gamma
                )
                self.input_temp_ts = temp_from_velocity * u.K
                self.input_temp_ts_flag = True

        self._check_spinup()

    def _rotate_boundary(self, values, lons):
        """
        Rotate a longitudinal boundary condition by cr_lon_init.
        Args:
            values: Boundary values at each of lons.
            lons: The Carrington longitudes of values.
        Returns:
            The boundary values at lons, after rotation.
        """
        lon_shifted = zerototwopi((lons - self.cr_lon_init).value)
        id_sort = np.argsort(lon_shifted)
        return np.interp(
            lons.value, lon_shifted[id_sort], values[id_sort], period=self.twopi
        )

    def _model_params(self):
        """
        Return the model parameters as a plain array, for the numba-compiled solvers.
        Returns:
            Array of dtdr, alpha, r_accel, dt_scale, nt_out, nr, nlon, inner boundary radius (km),
            rotation period (s), gamma and the pick-up ion flag.
        """
        return np.array(
            [
                self.dtdr.value,
                self.alpha,
                self.r_accel.value,
                self.dt_scale.value,
                self.nt_out,
                self.nr,
                self.nlon,
                self.r[0].to("km").value,
                self.rotation_period.to(u.s).value,
                self.gamma,
                int(self.pui),
            ]
        )

    def _prepare_cmes(self, cme_list):
        """
        Check a list of ConeCMEs for a run, set their model longitudes and sort them by launch time.
        The ConeCMEs are copied, so the caller's objects are not modified.
        Args:
            cme_list: A list of ConeCME instances.
        Returns:
            cmes: The checked ConeCMEs, in launch order.
            cme_params: Array of the ConeCME parameters, one row per CME in the same order, or None
                        if there are no CMEs.
        """
        # Quality control the CME list. Check:
        # Only ConeCMEs in list
        # Make sidereal correction if necessary
        # Check launch time is not in spin up period before simulation time.
        earthpos = None
        cmes = []
        for cme in copy.deepcopy(cme_list):
            if not isinstance(cme, ConeCME):
                print(
                    "Warning: cme_list contained objects other than ConeCME instances."
                    " These were excluded"
                )
                continue
            if cme.t_launch < 0 * u.s:
                print(
                    f"Warning: ConeCME had negative t_launch ({cme.t_launch}), "
                    f"which is not allowed."
                )
                print(
                    "Warning: This ConeCME object was not passed into the SURF solver"
                )
                continue

            if self.frame == "sidereal":
                # if the solution is in the sideral frame, adjust CME longitudes
                if earthpos is None:
                    earthpos = self.get_observer("EARTH")
                # time and longitude from start of run
                dt_t0 = (earthpos.time - self.time_init).to(u.s)
                dlon_t0 = earthpos.lon_hae - earthpos.lon_hae[0]
                # find the CME hae longitude relative to the run start
                cme_hae = np.interp(cme.t_launch.to(u.s).value, dt_t0.value, dlon_t0)
                # adjust the CME HEEQ longitude accordingly
                cme.longitude_surf = zerototwopi(cme.longitude + cme_hae)
            else:
                cme.longitude_surf = cme.longitude
            cmes.append(cme)

        if len(cmes) == 0:
            return cmes, None

        if self.solver not in ("mhd-2d", "mhd-3d") and any(
            cme.flux_rope_field.value != 0 for cme in cmes
        ):
            warnings.warn(
                f"The '{self.solver}' solver ignores the flux ropes of CMEs. Only the "
                "'mhd-2d' and 'mhd-3d' solvers use them.",
                stacklevel=3,
            )

        # A square pulse this fast is followed by a near-vacuum when the boundary drops back to
        # the ambient wind, and the compressible solvers give meaningless speeds there
        if self.compressible and any(
            cme.profile_type == "square" and cme.v > 2000 * u.km / u.s for cme in cmes
        ):
            warnings.warn(
                "A square-profile CME faster than 2000 km/s leaves a near-vacuum behind it in "
                f"the '{self.solver}' solver, in which the flow speeds are not meaningful. Use "
                "profile_type='sinusoidal' for such CMEs.",
                stacklevel=3,
            )

        for cme in cmes:
            # sanity check the CME initial height is the same as the model inner boundary
            if cme.initial_height != self.r[0]:
                raise ValueError(
                    "CME initial height does not match model inner boundary"
                )

            # check CME speeds aren't so fast they will butt up against the CFL condition.
            if cme.v >= self.v_max:
                raise ValueError(
                    f"CME speed {cme.v} is larger than allowed for CFL limit"
                    f" of {self.v_max}"
                )
            elif cme.v >= 0.8 * self.v_max:
                print(
                    f"Warning: CME speed of {cme.v} is close to CFL limit of {self.v_max}. "
                    f"Simulation may be unstable"
                )

        # Sort the CMEs in launch order.
        cme_params = np.array([cme.parameter_array(self) for cme in cmes])
        id_sort = np.argsort(cme_params[:, 0])
        return [cmes[i] for i in id_sort], cme_params[id_sort]

    def _add_cmes_to_inputs(self, cme_params):
        """
        Insert CMEs into the inner boundary time series at each model longitude, and record
        which time steps are in each CME in input_iscme_ts.
        Args:
            cme_params: Array of ConeCME parameters, as returned by _prepare_cmes(), or None.
        Returns:
            None
        """
        self.input_iscme_ts = np.zeros((self.model_time.size, self.nlon), dtype="int")
        if cme_params is None:
            return
        for i in range(self.lon.size):
            lon_out = self.lon.value if self.lon.size == 1 else self.lon[i].value
            if self.compressible:
                v, isincme, rho, temp = add_cmes_to_input_series(
                    self.input_v_ts[:, i].value,
                    self.model_time,
                    lon_out,
                    self.r[0].to("km").value,
                    cme_params,
                    self.latitude.value,
                    rhoinput=self.input_rho_ts[:, i].value,
                    tempinput=self.input_temp_ts[:, i].value,
                    compressible=True,
                )
                self.input_rho_ts[:, i] = rho * rho_unit
                self.input_temp_ts[:, i] = temp * u.K
            else:
                v, isincme, _, _ = add_cmes_to_input_series(
                    self.input_v_ts[:, i].value,
                    self.model_time,
                    lon_out,
                    self.r[0].to("km").value,
                    cme_params,
                    self.latitude.value,
                    rhoinput=None,
                    tempinput=None,
                    compressible=False,
                )
            self.input_v_ts[:, i] = v * self.kms
            self.input_iscme_ts[:, i] = isincme

    def _check_spinup(self):
        """
        Warn if the spin-up is too short for the slowest inner-boundary wind to cross the radial
        grid, in which case the start of the run still contains the initial conditions.
        Returns:
            None
        """
        if self.buffertime <= 0 * u.s:
            return
        v_slowest = self.v_boundary.min()
        if self.input_v_ts_flag:
            v_slowest = min(v_slowest, np.nanmin(self.input_v_ts))
        spinup_needed = 1.05 * (self.rrel[-1] / v_slowest).to(u.s)
        if self.buffertime + self.dt < spinup_needed:
            warnings.warn(
                f"The slowest inner-boundary speed ({v_slowest.to_value(self.kms):.0f} km/s) needs "
                f"a spin-up of {spinup_needed.to_value(u.day):.1f} days to cross the model "
                f"domain, but the spin-up is {self.buffertime.to_value(u.day):.1f} days. The "
                "start of the run may still reflect the initial conditions.",
                stacklevel=3,
            )

    def _zeros_grid(self, unit):
        """
        Return a zeroed (time, radius, longitude) output grid with the given unit.
        The grid is in Fortran order, so that the slice for each longitude is contiguous while
        the solution is filled in. The unit is attached with << so that the array isn't copied.
        Args:
            unit: The astropy unit of the grid.
        Returns:
            The grid, as a Quantity.
        """
        return np.zeros((self.nt_out, self.nr, self.nlon), order="F") << unit

    def _allocate_mhd_grids(self):
        """Physical vector components, separate from the passive b_grid polarity."""
        for key in ("br", "bt", "bn"):
            setattr(self, key + "_grid", self._zeros_grid(u.T))

    def _set_time_grid(self, simtime=None, buffertime=None):
        """
        Set the simulation length and spin-up period, and rebuild the model and output time steps.

        Change simtime or buffertime through this method rather than by assigning the attributes,
        so that the time steps stay consistent with them.
        Args:
            simtime: Duration of the simulation. Unchanged if None.
            buffertime: Duration of the spin-up period before t = 0. Unchanged if None. Rounded
                        down to a whole number of model time steps.
        Returns:
            None
        """
        if simtime is not None:
            self.simtime = simtime.to(u.s)
        if buffertime is None:
            buffertime = self.buffertime
        grid = time_grid(
            self.simtime,
            self.dt_scale,
            dr=self.dr,
            v_max=self.v_max,
            buffertime=buffertime,
        )
        self.dt = grid["dt"]
        self.dtdr = grid["dtdr"]
        self.buffertime = grid["buffertime"]
        self.model_time = grid["model_time"]
        self.dt_out = grid["dt_out"]
        self.nt_out = grid["nt_out"]
        self.time_out = grid["time_out"]

    def ts_from_vlong(self):
        """
        Generate the input ambient time series from the v_boundary (lon) values
        Returns:
            None
        """

        model_time = self.model_time
        buffertime = self.buffertime
        dlondt = self.twopi * self.dt / self.rotation_period
        nlon = self.nlon  # Use the actual model longitude count

        # How many radians of Carrington rotation in this simulation length
        simlon = self.twopi * self.simtime / self.rotation_period
        # How many radians of Carrington rotation in the spin up period
        bufferlon = self.twopi * buffertime / self.rotation_period

        # Variables to store the input conditions.
        self.input_v_ts = np.nan * np.ones((model_time.size, nlon)) * v_unit
        if self.track_b:
            self.input_b_ts = np.nan * np.ones((model_time.size, nlon))
        if self.compressible:
            self.input_rho_ts = np.nan * np.ones((model_time.size, nlon)) * rho_unit
            self.input_temp_ts = np.nan * np.ones((model_time.size, nlon)) * u.K

        # Loop through model longitudes and compute boundary conditions at each radial profile.
        for i in range(self.lon.size):
            if self.lon.size == 1:
                lon_out = self.lon.value
            else:
                lon_out = self.lon[i].value

            # Find the Carrigton longitude range spanned by the spin up and simulation period,
            # centered on simulation longitude
            lon_start = lon_out - simlon - dlondt
            lon_stop = lon_out + bufferlon
            # Use linspace instead of arange to guarantee exact size match
            num_points = model_time.size
            lonint = np.linspace(lon_start, lon_stop, num_points, endpoint=False)

            # Size verification check (can be removed after testing)
            assert lonint.size == model_time.size, (
                f"Size mismatch: lonint ({lonint.size}) != model_time ({model_time.size})"
            )

            # Rectify so that it is between 0 - 2pi
            loninit = zerototwopi(lonint)

            # Interpolate the inner boundary speed to this higher resolution
            vinit = np.interp(
                loninit,
                self.v_boundary_lons.value,
                self.v_boundary.value,
                period=2 * np.pi,
            )

            # convert from cr longitude to timesolve
            vinput = np.flipud(vinit) * self.kms

            # Additional safety check
            if vinput.size != self.input_v_ts.shape[0]:
                raise ValueError(
                    f"vinput size ({vinput.size}) does not match "
                    f"input_v_ts rows ({self.input_v_ts.shape[0]})"
                )

            # Store the input series
            self.input_v_ts[:, i] = vinput

            if self.track_b:
                binit = np.interp(
                    loninit,
                    self.b_boundary_lons.value,
                    self.b_boundary,
                    period=2 * np.pi,
                )
                # convert from cr longitude to timesolve
                binput = np.flipud(binit)

                if binput.size != self.input_b_ts.shape[0]:
                    raise ValueError(
                        f"binput size ({binput.size}) does not match "
                        f"input_b_ts rows ({self.input_b_ts.shape[0]})"
                    )

                # Store the input series
                self.input_b_ts[:, i] = binput

            if self.compressible:
                # Interpolate density boundary condition
                rhoinit = np.interp(
                    loninit,
                    self.rho_boundary_lons.value,
                    self.rho_boundary.value,
                    period=2 * np.pi,
                )
                # convert from cr longitude to timesolve
                rhoinput = np.flipud(rhoinit) * self.rho_boundary.unit

                if rhoinput.size != self.input_rho_ts.shape[0]:
                    raise ValueError(
                        f"rhoinput size ({rhoinput.size}) does not match "
                        f"input_rho_ts rows ({self.input_rho_ts.shape[0]})"
                    )
                # Store the input series
                self.input_rho_ts[:, i] = rhoinput

                # Interpolate temperature boundary condition
                tempinit = np.interp(
                    loninit,
                    self.temp_boundary_lons.value,
                    self.temp_boundary.value,
                    period=2 * np.pi,
                )
                # convert from cr longitude to timesolve
                tempinput = np.flipud(tempinit) * self.temp_boundary.unit

                if tempinput.size != self.input_temp_ts.shape[0]:
                    raise ValueError(
                        f"tempinput size ({tempinput.size}) does not match "
                        f"input_temp_ts rows ({self.input_temp_ts.shape[0]})"
                    )

                # Store the input series
                self.input_temp_ts[:, i] = tempinput

    def process_longitude(self, i, n_cme, n_hcs_max, streak_times):
        """
        Process a single longitude slice in the SURF simulation.
        This helper function is used for parallel execution across longitudes.
        Routes to the appropriate solver based on self.solver setting.

        Args:
            i: Longitude index to process
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data

        Returns:
            Tuple of (i, v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r, rho_out, temp_out)
        """
        # Route based on configured solver family.

        if self.compressible:
            # Use solve_radial_compressible with selected Riemann solver
            return self._process_longitude_compressible(
                i, n_cme, n_hcs_max, streak_times
            )
        else:
            # HUXt solver uses solve_radial
            return self._process_longitude_builtin(i, n_cme, n_hcs_max, streak_times)

    def _process_longitude_builtin(self, i, n_cme, n_hcs_max, streak_times):
        """
        Process a longitude using the built-in solve_radial (huxt solver).

        Args:
            i: Longitude index to process
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data

        Returns:
            Tuple of (i, v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r, rho_out, temp_out,
            final_v, final_cme_r, final_cme_v, final_hcs_r, final_hcs_count, final_streak_r).
            rho_out and temp_out are None, as the HUXt solver is incompressible.
        """
        # check if there is b polarity data
        if self.track_b:
            bslice = self.input_b_ts[:, i]
        else:
            bslice = self.input_v_ts[:, i] * np.nan

        # Get v_init for this longitude (if restarting from a previous state)
        v_init_lon = None
        if hasattr(self, "_v_init") and self._v_init is not None:
            v_init_lon = self._v_init[i]
        cme_r_init_lon = None
        cme_v_init_lon = None
        hcs_r_init_lon = None
        hcs_count_init_lon = 0
        streak_r_init_lon = None
        if hasattr(self, "_cme_r_init") and self._cme_r_init is not None:
            cme_r_init_lon = self._cme_r_init.get(i)
            cme_v_init_lon = self._cme_v_init.get(i)
        if hasattr(self, "_hcs_r_init") and self._hcs_r_init is not None:
            hcs_r_init_lon = self._hcs_r_init.get(i)
            hcs_count_init_lon = self._hcs_count_init.get(i, 0)
        if hasattr(self, "_streak_r_init") and self._streak_r_init is not None:
            streak_r_init_lon = self._streak_r_init.get(i)
        elif self.track_streak:
            # Keep the full streak/rotation shape even when this longitude
            # has no new injection during the current chunk.
            streak_r_init_lon = np.full(streak_times.shape[1:3], np.nan)

        # actually run the solver
        (
            v,
            cme_r_bounds,
            cme_v_bounds,
            hcs_r,
            streak_r,
            final_v,
            final_cme_r,
            final_cme_v,
            final_hcs_r,
            final_hcs_count,
            final_streak_r,
        ) = solve_radial(
            self.input_v_ts[:, i].value,
            bslice,
            self.input_iscme_ts[:, i],
            self.model_time,
            self.rrel.value,
            self.model_params,
            n_cme,
            n_hcs_max,
            streak_times[i, :, :, :],
            v_init=v_init_lon,
            cme_r_init=cme_r_init_lon,
            cme_v_init=cme_v_init_lon,
            hcs_r_init=hcs_r_init_lon,
            hcs_count_init=hcs_count_init_lon,
            streak_r_init=streak_r_init_lon,
        )

        return (
            i,
            v,
            cme_r_bounds,
            cme_v_bounds,
            hcs_r,
            streak_r,
            None,
            None,
            final_v,
            final_cme_r,
            final_cme_v,
            final_hcs_r,
            final_hcs_count,
            final_streak_r,
        )

    def _compressible_tracers(self, i, n_cme, n_hcs_max, streak_times):
        """
        Describe the radial tracers of one longitude for the compressible solvers.

        Args:
            i: Longitude index
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data

        Returns:
            Tuple of (num_particles, particle_injection_rate, particle_release_rate,
            particle_initial_positions, hcs_polarities, hcs_count_initial). The first four
            describe the named tracer groups, with positions in km, and are None or empty
            when there is nothing to track.
        """
        # OPTIMIZATION: Skip particle tracking setup if nothing to track
        num_particles = None
        particle_injection_rate = None
        particle_release_rate = None
        particle_initial_positions = {}
        hcs_polarities = []  # Initialize HCS polarities list
        hcs_count_initial = 0

        # Only set up tracking if actually needed
        if (
            (self.track_cmes and n_cme > 0)
            or (self.track_b and n_hcs_max > 0)
            or self.track_streak
        ):
            num_particles = {}
            particle_injection_rate = {}
            particle_release_rate = {}

            # CME particles: track leading and trailing edges
            if self.track_cmes and n_cme > 0:
                cme_r_init_lon = None
                if hasattr(self, "_cme_r_init") and self._cme_r_init is not None:
                    cme_r_init_lon = self._cme_r_init.get(i)
                for cme_id in range(n_cme):
                    # Find times when this CME crosses this longitude
                    cme_mask = self.input_iscme_ts[:, i] == cme_id + 1
                    mask_indices = np.where(cme_mask)[0]
                    t_leading = (
                        self.model_time[mask_indices[0]].value
                        if mask_indices.size
                        else self.model_time[0].value
                    )
                    t_trailing = (
                        self.model_time[mask_indices[-1]].value
                        if mask_indices.size
                        else self.model_time[0].value
                    )

                    for bound, label in enumerate(("leading", "trailing")):
                        key = f"cme_{cme_id}_{label}"
                        if cme_r_init_lon is not None and np.isfinite(
                            cme_r_init_lon[cme_id, bound]
                        ):
                            num_particles[key] = 1
                            particle_injection_rate[key] = [self.model_time[0].value]
                            particle_release_rate[key] = [
                                (
                                    t_trailing
                                    if label == "trailing"
                                    and mask_indices.size
                                    and cme_mask[0]
                                    else self.model_time[0].value
                                )
                            ]
                            particle_initial_positions[key] = [
                                cme_r_init_lon[cme_id, bound]
                            ]

                    if np.any(cme_mask):
                        leading_key = f"cme_{cme_id}_leading"
                        trailing_key = f"cme_{cme_id}_trailing"
                        if leading_key not in num_particles:
                            num_particles[leading_key] = 1
                            particle_injection_rate[leading_key] = [t_leading]
                            particle_release_rate[leading_key] = [t_leading]
                        if trailing_key not in num_particles:
                            num_particles[trailing_key] = 1
                            particle_injection_rate[trailing_key] = [t_leading]
                            particle_release_rate[trailing_key] = [t_trailing]

            # HCS particles: inject at each polarity change
            # Also track the polarity direction for each crossing
            if self.track_b and n_hcs_max > 0:
                hcs_count = 0
                if hasattr(self, "_hcs_r_init") and self._hcs_r_init is not None:
                    hcs_r_init_lon = self._hcs_r_init.get(i)
                    hcs_count = self._hcs_count_init.get(i, 0)
                    hcs_count_initial = hcs_count
                    for ihcs in range(hcs_count):
                        if np.isfinite(hcs_r_init_lon[ihcs, 0]):
                            key = f"hcs_{ihcs}"
                            num_particles[key] = 1
                            particle_injection_rate[key] = [self.model_time[0].value]
                            particle_initial_positions[key] = [hcs_r_init_lon[ihcs, 0]]
                        hcs_polarities.append(hcs_r_init_lon[ihcs, 1])
                b_input = self.input_b_ts[:, i]
                for t in range(1, len(b_input)):
                    diff = b_input[t] - b_input[t - 1]
                    if diff != 0 and hcs_count < n_hcs_max:
                        t_hcs = self.model_time[t].value
                        key = f"hcs_{hcs_count}"
                        num_particles[key] = 1
                        particle_injection_rate[key] = [t_hcs]
                        hcs_polarities.append(1.0 if diff > 0 else -1.0)
                        hcs_count += 1

            # Streakline particles: inject according to streak_times
            if self.track_streak:
                # streak_times has shape (nlon, n_streaks, n_rots, 2)
                # where last dim is [time_index, rotation_number]
                streak_data = streak_times[i, :, :, 0]  # Get time indices for this longitude
                n_streaks = streak_data.shape[0]
                n_rots = streak_data.shape[1]
                streak_r_init_lon = None
                if hasattr(self, "_streak_r_init") and self._streak_r_init is not None:
                    streak_r_init_lon = self._streak_r_init.get(i)

                for istreak in range(n_streaks):
                    for irot in range(n_rots):
                        streak_name = f"streak_{istreak}_rot_{irot}"
                        if streak_r_init_lon is not None and np.isfinite(
                            streak_r_init_lon[istreak, irot]
                        ):
                            num_particles[streak_name] = 1
                            particle_injection_rate[streak_name] = [
                                self.model_time[0].value
                            ]
                            particle_initial_positions[streak_name] = [
                                streak_r_init_lon[istreak, irot]
                            ]
                            continue
                        time_idx = streak_data[istreak, irot]
                        if not np.isnan(time_idx):
                            t_inject = self.model_time[int(time_idx)]
                            t_inject = t_inject.value
                            num_particles[streak_name] = 1
                            particle_injection_rate[streak_name] = [t_inject]

            # If no particles were actually added, revert to no tracking
            if len(num_particles) == 0:
                num_particles = None
                particle_injection_rate = None
        return (
            num_particles,
            particle_injection_rate,
            particle_release_rate,
            particle_initial_positions,
            hcs_polarities,
            hcs_count_initial,
        )

    def _process_longitude_compressible(self, i, n_cme, n_hcs_max, streak_times):
        """
        Process a longitude using the compressible solver.

        Uses self.solver to select the internal method string.

        Args:
            i: Longitude index to process
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data

        Returns:
            Tuple of (i, v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r, rho_out, temp_out)
        """
        # Compute radial grid in km for compressible solver
        rgrid_km = (self.rrel.value - self.rrel.value[0]) * 695700.0 + self.r[0].to(
            "km"
        ).value
        # Get boundary conditions for this longitude (avoid .value for speed)
        v_bc_kms = self.input_v_ts[:, i].value  # km/s
        rho_bc_kgm3 = self.input_rho_ts[:, i].value  # kg/m³
        T_bc_K = self.input_temp_ts[:, i].value  # K

        (
            num_particles,
            particle_injection_rate,
            particle_release_rate,
            particle_initial_positions,
            hcs_polarities,
            hcs_count_initial,
        ) = self._compressible_tracers(i, n_cme, n_hcs_max, streak_times)

        # Call compressible solver function with selected Riemann solver and particle tracking
        # Strip units from time arrays for solver
        model_time_sec = self.model_time.value
        time_out_sec = self.time_out.value

        # Check for restart state (v, rho, temp initial profiles)
        v_init_lon = None
        rho_init_lon = None
        T_init_lon = None
        if hasattr(self, "_v_init") and self._v_init is not None:
            v_init_lon = self._v_init.get(i)
        if hasattr(self, "_rho_init") and self._rho_init is not None:
            rho_init_lon = self._rho_init.get(i)
        if hasattr(self, "_temp_init") and self._temp_init is not None:
            T_init_lon = self._temp_init.get(i)

        mhd_options = None
        extra_output = {}
        if self.mhd:
            from surf.surf_mhd import boundary_for_longitude

            mhd_options = boundary_for_longitude(self, i)
            if getattr(self, "_mhd_init", None) is not None:
                mhd_options["mhd_init"] = {
                    key: value[:, i] for key, value in self._mhd_init.items()
                }

        v_out_kms, rho_out_kgm3, temp_out_K, particle_data = solve_radial_compressible(
            v_bc_kms=v_bc_kms,
            rho_bc_kgm3=rho_bc_kgm3,
            T_bc_K=T_bc_K,
            model_time=model_time_sec,
            time_out=time_out_sec,
            r_grid=rgrid_km,
            gamma=self.gamma,
            nt_out=self.nt_out,
            nr=self.nr,
            riemann=_compressible_method_from_solver(self.solver),
            pui=self.pui,
            verbose=False,
            num_particles=num_particles,
            particle_injection_rate=particle_injection_rate,
            particle_release_rate=particle_release_rate,
            particle_initial_positions=particle_initial_positions,
            v_init_kms=v_init_lon,
            rho_init_kgm3=rho_init_lon,
            T_init_K=T_init_lon,
            mhd_options=mhd_options,
            extra_output=extra_output,
        )

        if self.mhd:
            for key, values in extra_output.items():
                unit = u.T if key.startswith("b") else u.m / u.s
                getattr(self, key + "_grid")[:, :, i] = values * unit

        return self._compressible_longitude_result(
            i,
            v_out_kms,
            rho_out_kgm3,
            temp_out_K,
            particle_data,
            n_cme,
            n_hcs_max,
            streak_times,
            hcs_polarities,
            hcs_count_initial,
        )

    def _compressible_longitude_result(
        self,
        i,
        v_out_kms,
        rho_out_kgm3,
        temp_out_K,
        particle_data,
        n_cme,
        n_hcs_max,
        streak_times,
        hcs_polarities,
        hcs_count_initial,
    ):
        """
        Collect the output of one longitude from a compressible solver.

        Args:
            i: Longitude index
            v_out_kms: Speed at each output time and radius, in km/s
            rho_out_kgm3: Density at each output time and radius, in kg/m³
            temp_out_K: Temperature at each output time and radius, in K
            particle_data: Tracer trajectories of this longitude, or None
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data
            hcs_polarities: Polarity of each HCS crossing on this longitude
            hcs_count_initial: Number of HCS crossings carried over from a restart

        Returns:
            Tuple of (i, v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r, rho_out, temp_out,
            final_v, final_cme_r, final_cme_v, final_hcs_r, final_hcs_count, final_streak_r)
        """
        # Extract particle positions at output times
        # Particle positions and velocities are populated from trajectories.
        cme_particles_r_out = np.full((n_cme, self.nt_out, 2), np.nan)
        cme_particles_v_out = np.full((n_cme, self.nt_out, 2), np.nan)
        hcs_particles_r_out = np.full((n_hcs_max, self.nt_out, 2), np.nan)
        final_hcs_count = hcs_count_initial
        for ihcs, polarity in enumerate(hcs_polarities[:n_hcs_max]):
            hcs_particles_r_out[ihcs, :, 1] = polarity

        # Initialize streakline array
        if self.track_streak:
            streak_data = streak_times[i, :, :, 0]
            n_streaks = streak_data.shape[0]
            n_rots = streak_data.shape[1]
            streak_particles_r_out = np.full((self.nt_out, n_streaks, n_rots), np.nan)
        else:
            streak_particles_r_out = np.full((self.nt_out, 1, 1), np.nan)

        if particle_data is not None and "groups" in particle_data:
            groups = particle_data["groups"]

            # Get time_out as plain array
            time_out_sec = self.time_out.value

            # Process CME particles: the leading and trailing edges of each CME
            if self.track_cmes:
                for cme_id in range(n_cme):
                    for edge, side in enumerate(("leading", "trailing")):
                        group = groups.get(f"cme_{cme_id}_{side}")
                        if group is None:
                            continue
                        r_out, v_out = _sample_trajectory(
                            group, time_out_sec, with_v=True
                        )
                        if r_out is not None:
                            cme_particles_r_out[cme_id, :, edge] = r_out
                            cme_particles_v_out[cme_id, :, edge] = v_out

            # Process HCS particles. Their polarities are already set above.
            if self.track_b:
                # One group per HCS crossing, named 'hcs_<n>'
                for ihcs in range(n_hcs_max):
                    group = groups.get(f"hcs_{ihcs}")
                    if group is None:
                        continue
                    # Preserve the monotonically increasing crossing
                    # index even if this particle left the grid before
                    # the next saved output. Otherwise a later chunk
                    # can reuse the slot with the wrong polarity.
                    final_hcs_count = max(final_hcs_count, ihcs + 1)
                    r_out, _ = _sample_trajectory(group, time_out_sec)
                    if r_out is not None:
                        hcs_particles_r_out[ihcs, :, 0] = r_out

            # Process streakline particles
            if self.track_streak:
                for istreak in range(n_streaks):
                    for irot in range(n_rots):
                        group = groups.get(f"streak_{istreak}_rot_{irot}")
                        if group is None:
                            continue
                        r_out, _ = _sample_trajectory(group, time_out_sec)
                        if r_out is not None:
                            streak_particles_r_out[:, istreak, irot] = r_out

        # Return tuple consistent with builtin solver format
        final_v = v_out_kms[-1].copy()
        final_cme_r = cme_particles_r_out[:, -1, :].copy()
        final_cme_v = cme_particles_v_out[:, -1, :].copy()
        final_hcs_r = hcs_particles_r_out[:, -1, :].copy() if self.track_b else None
        final_streak_r = (
            streak_particles_r_out[-1].copy() if self.track_streak else None
        )
        return (
            i,
            v_out_kms,
            cme_particles_r_out,
            cme_particles_v_out,
            hcs_particles_r_out,
            streak_particles_r_out,
            rho_out_kgm3,
            temp_out_K,
            final_v,
            final_cme_r,
            final_cme_v,
            final_hcs_r,
            final_hcs_count,
            final_streak_r,
        )

    def _setup_tracer_tracking(self, streak_carr):
        """
        Set up the HCS and streakline tracers, once the inputs are prepared.

        Args:
            streak_carr: An array of Carrington longitudes from which to trace
                         streaklines, in radians. Empty for none.
        Returns:
            Tuple of (n_hcs_max, streak_times): the most HCS crossings at any longitude,
            and the streakline timing data.
        """
        # ======================================================================
        # Set up the HCS test particle position field
        # ======================================================================
        n_hcs_max = 0
        if self.track_b:
            # convert Br to polarity
            self.input_b_ts = np.sign(self.input_b_ts)

            # find the number of HCS crossings at each longitude
            n_hcs = (abs(np.diff(self.input_b_ts, axis=0)) > 0.01).sum(axis=0)

            # create variables to store the HCS positions
            n_hcs_max = int(max(n_hcs)) + 1
            if hasattr(self, "_chunk_n_hcs_max"):
                n_hcs_max = self._chunk_n_hcs_max
            self.hcs_particles_r = (
                np.full((n_hcs_max, self.nt_out, 2, self.nlon), np.nan)
                * u.dimensionless_unscaled
            )

        # ======================================================================
        # Set up the streak lines
        # ======================================================================
        if isinstance(streak_carr, u.Quantity) & (streak_carr.size > 0):
            self.track_streak = True
            self.streak_lon_r0 = np.ones((len(self.time_out), len(streak_carr)))

            # Chunked runs use the full-run clock here.  This keeps rotation
            # slots stable between chunks and prevents every chunk from
            # reinjecting the first-rotation particles.
            chunk_offset = getattr(self, "_streak_chunk_offset", 0.0 * u.s)
            full_streak_duration = getattr(
                self, "_streak_full_duration", self.model_time[-1] - self.model_time[0]
            )
            streak_buffertime = getattr(
                self, "_streak_full_buffertime", self.buffertime
            )
            absolute_model_time = self.model_time + chunk_offset
            nrot = getattr(
                self,
                "_streak_nrot",
                int(
                    np.ceil(
                        (full_streak_duration + self.buffertime) / self.rotation_period
                    )
                    + 1
                ),
            )
            streak_times = np.ones((self.nlon, len(streak_carr), nrot, 2)) * np.nan
            # Injection times (in s) set by solve_chunked for the full run
            full_injection_times = getattr(self, "_streak_injection_times", None)
            # Work in plain seconds and radians; unit arithmetic inside these loops is slow.
            model_time_s = absolute_model_time.to_value(u.s)
            period = self.rotation_period.to_value(u.s)
            dt = self.dt.to_value(u.s)
            dlon = self.dlon.to_value(u.rad)
            buffer_s = streak_buffertime.to_value(u.s)
            lon_values = np.atleast_1d(self.lon.to_value(u.rad))

            # work out the source longitude at start of spin up
            for istreak, carr in enumerate(streak_carr):
                # convert from Carrington longitude to model lon at t=0
                lon_src = zerototwopi(carr - self.cr_lon_init).to_value(u.rad)

                # Use the full-run spin-up origin and absolute run clock.
                # This preserves the ordinary solve() rotation numbering.
                dl_spinup = 2 * np.pi * buffer_s / period
                lon_0 = zerototwopi(lon_src - dl_spinup)
                time_from_start = model_time_s + buffer_s
                streak_lon_t = lon_0 + time_from_start * 2 * np.pi / period

                # save the streakline footpoint longitude on the model time step
                # Interpolate on the (non-periodic) time axis, then wrap the
                # angular result. Passing ``period=2*pi`` to np.interp wraps
                # the x coordinates, which are seconds, and corrupts chunked
                # streakline footpoints.
                streak_lon_unwrapped = np.unwrap(streak_lon_t)
                self.streak_lon_r0[:, istreak] = zerototwopi(
                    np.interp(
                        self.time_out.to_value(self.model_time.unit),
                        self.model_time.to_value(self.model_time.unit),
                        streak_lon_unwrapped,
                    )
                )

                for ilon, lon in enumerate(lon_values):
                    for irot in range(nrot):
                        if full_injection_times is not None:
                            injection_time = full_injection_times[ilon, istreak, irot]
                            if np.isnan(injection_time):
                                continue
                            id_in = np.argmin(abs(model_time_s - injection_time))
                            if (
                                id_in > 0
                                and id_in < len(model_time_s) - 1
                                and abs(model_time_s[id_in] - injection_time) <= dt / 2
                            ):
                                streak_times[ilon, istreak, irot, 0] = id_in
                            continue

                        target_in = lon - dlon / 2 + 2 * np.pi * irot
                        # Quantise the crossing on the full run's model-time
                        # grid, then locate that absolute instant in this
                        # chunk.  A truncated chunk endpoint must not change
                        # which model step owns the injection.
                        crossing_time = (target_in - lon_0) * period / (
                            2 * np.pi
                        ) - buffer_s
                        full_step = np.rint((crossing_time + buffer_s) / dt)
                        injection_time = -buffer_s + full_step * dt
                        id_in = np.argmin(abs(model_time_s - injection_time))
                        id_out = np.argmin(
                            abs(streak_lon_t - (lon + dlon / 2 + 2 * np.pi * irot))
                        )

                        # argmin selects an endpoint when this full-run step
                        # lies outside the current chunk; reject that alias.
                        is_local_crossing = (
                            abs(model_time_s[id_in] - injection_time) <= dt / 2
                        )
                        if (
                            id_in > 0
                            and id_in < len(model_time_s) - 1
                            and is_local_crossing
                        ):
                            streak_times[ilon, istreak, irot, 0] = id_in
                            streak_times[ilon, istreak, irot, 1] = id_out

            # self.streak_times = streak_times
            self.streak_particles_r = (
                np.zeros((self.nt_out, len(streak_carr), nrot, self.nlon))
                * np.nan
                * u.dimensionless_unscaled
            )

        else:
            streak_times = np.ones((self.nlon, 1, 1, 1)) * np.nan

        return n_hcs_max, streak_times

    def _reset_final_states(self):
        """Clear the final states of each longitude, which restarts are taken from."""
        self._final_v_state = {}
        self._final_cme_r_state = {}
        self._final_cme_v_state = {}
        self._final_hcs_r_state = {}
        self._final_hcs_count_state = {}
        self._final_streak_r_state = {}

    def _store_longitude_results(self, results):
        """
        Store the output of each longitude, as from process_longitude.

        The solvers that advance every longitude together have already stored their
        plasma grids.

        Args:
            results: Iterable of the output tuple of each longitude
        """
        together = self.solver_2d or self.solver_3d
        for (
            i,
            v,
            cme_r_bounds,
            cme_v_bounds,
            hcs_r,
            streak_r,
            rho_out,
            temp_out,
            final_v,
            final_cme_r,
            final_cme_v,
            final_hcs_r,
            final_hcs_count,
            final_streak_r,
        ) in results:
            if not together:
                self.v_grid[:, :, i] = v * self.kms
            self.cme_particles_r[:, :, :, i] = cme_r_bounds * u.dimensionless_unscaled
            self.cme_particles_v[:, :, :, i] = cme_v_bounds * u.dimensionless_unscaled
            if self.track_b:
                self.hcs_particles_r[:, :, :, i] = hcs_r * u.dimensionless_unscaled
            if self.track_streak:
                self.streak_particles_r[:, :, :, i] = (
                    streak_r * u.dimensionless_unscaled
                )

            # Save density and temperature output for compressible solver
            if self.compressible and not together:
                self.rho_grid[:, :, i] = rho_out * rho_unit
                self.temp_grid[:, :, i] = temp_out * u.K
            self._final_v_state[i] = final_v
            self._final_cme_r_state[i] = final_cme_r
            self._final_cme_v_state[i] = final_cme_v
            if self.track_b and final_hcs_r is not None:
                self._final_hcs_r_state[i] = final_hcs_r
                self._final_hcs_count_state[i] = final_hcs_count
            if self.track_streak and final_streak_r is not None:
                self._final_streak_r_state[i] = final_streak_r

    def _finish_tracking(self):
        """Track the CMEs through the solution, and build the field polarity grid."""
        # Update CMEs positions by tracking through the solution.
        if self.track_cmes and not getattr(
            self, "_defer_cme_coordinate_tracking", False
        ):
            updated_cmes = []
            for cme_num, cme in enumerate(self.cmes):
                cme._track_(self, cme_num)
                updated_cmes.append(cme)

            self.cmes = updated_cmes

        # Create the bgrid
        if self.track_b:
            if self.nlon == 1:
                lons = np.array([self.lon.value])
            else:
                lons = self.lon.value

            self.b_grid = bgrid_from_hcs(
                self.hcs_particles_r,
                self.input_b_ts,
                self.model_time.value,
                self.time_out.value,
                self.r.to(u.km).value,
                lons,
            )

    def _store_tracer_longitudes(self, particle_data, n_cme, n_hcs_max, streak_times):
        """
        Store the longitudes of tracers that moved through the plane with the plasma.

        Each array matches the array of tracer radii of the same name. Its last axis is
        the model longitude each tracer was injected on, and its values are the longitude
        the tracer has reached, in radians.

        Args:
            particle_data: Tracer trajectories of each longitude, or None where there are none
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data

        Returns:
            None
        """
        time_out = self.time_out.value
        cme_lon = np.full((n_cme, self.nt_out, 2, self.nlon), np.nan)
        hcs_lon = np.full((n_hcs_max, self.nt_out, self.nlon), np.nan)
        streak_lon = np.full((self.nt_out, *streak_times.shape[1:3], self.nlon), np.nan)
        for i, lon_particles in enumerate(particle_data):
            if lon_particles is None:
                continue
            for name, group in lon_particles["groups"].items():
                lon_out = _sample_longitude(group, time_out)
                if lon_out is None:
                    continue
                # Groups are named cme_<n>_<edge>, hcs_<n> and streak_<n>_rot_<m>
                parts = name.split("_")
                if parts[0] == "cme" and int(parts[1]) < n_cme:
                    edge = 0 if parts[2] == "leading" else 1
                    cme_lon[int(parts[1]), :, edge, i] = lon_out
                elif parts[0] == "hcs" and int(parts[1]) < n_hcs_max:
                    hcs_lon[int(parts[1]), :, i] = lon_out
                elif parts[0] == "streak":
                    streak_lon[:, int(parts[1]), int(parts[3]), i] = lon_out

        self.cme_particles_lon = cme_lon * u.rad
        if self.track_b:
            self.hcs_particles_lon = hcs_lon * u.rad
        if self.track_streak:
            self.streak_particles_lon = streak_lon * u.rad

    def _rotating_series(self, values):
        """
        Return the time series, at each model longitude, of a boundary condition that rotates
        with the Sun. The series are those that ts_from_vlong gives for the solar wind speed.
        Args:
            values: A single value, or the values at equally spaced Carrington longitudes.
        Returns:
            Array of the boundary values at each model time and longitude.
        """
        values = np.asarray(values, dtype=float)
        nt = self.model_time.size
        if values.ndim == 0:
            return np.full((nt, self.nlon), float(values))

        lons = (np.arange(values.size) + 0.5) * (2 * np.pi / values.size) * u.rad
        values = self._rotate_boundary(values, lons)
        # Radians of rotation in a time step, in the simulation and in the spin up period
        rotation = 2 * np.pi / self.rotation_period.to_value(u.s)
        dlondt = rotation * self.dt.to_value(u.s)
        simlon = rotation * self.simtime.to_value(u.s)
        bufferlon = rotation * self.buffertime.to_value(u.s)
        series = np.empty((nt, self.nlon))
        for i, lon_out in enumerate(np.atleast_1d(self.lon.to_value(u.rad))):
            lonint = np.linspace(
                lon_out - simlon - dlondt, lon_out + bufferlon, nt, endpoint=False
            )
            # convert from cr longitude to timesolve
            series[:, i] = np.flipud(
                np.interp(zerototwopi(lonint), lons.value, values, period=2 * np.pi)
            )
        return series

    def _plane_mhd_options(self, volume_ropes=None):
        """
        Build the magnetic inner boundary and the settings of the 2D or 3D MHD solver.
        Args:
            volume_ropes: For the 3D solver, the strength of the field of the flux ropes and
                          the drop in gas pressure that balances them, at each model time
                          and longitude of this latitude, from gold_hoyle_volume. None for
                          the 2D solver, whose ropes are built here.
        Returns:
            Dictionary of the Br and Bn time series at each model longitude (in tesla), the
            rotation rate of the Sun (in rad/s) and the gravity switch, with the flux ropes
            of the 2D solver and any temperature that balances the ropes.
        """
        from surf.surf_mhd import MU0

        options = {
            key: self._rotating_series(self.mhd_boundary[key]) for key in ("br", "bn")
        }
        options["omega"] = 2 * np.pi / self.rotation_period.to_value(u.s)
        options["gravity"] = self.mhd_gravity

        # The flux ropes of the CMEs
        options["rope_flux"] = None
        rope_field = None
        if volume_ropes is not None:
            rope_field, pressure = volume_ropes
            params = np.array([cme.parameter_array(self) for cme in self.cmes])
            options["temperature"] = self._balance_flux_ropes(pressure, params)
        elif self.cmes and any(cme.flux_rope_field.value != 0 for cme in self.cmes):
            from surf.surf_mhd import gold_hoyle_boundary

            lon = np.atleast_1d(self.lon.to_value(u.rad))
            half = 0.5 * self.dlon.to_value(u.rad)
            params = np.array([cme.parameter_array(self) for cme in self.cmes])
            psi, bn, pressure = gold_hoyle_boundary(
                params,
                self.model_time.to_value(u.s),
                np.concatenate([lon - half, lon + half]),
                lon,
                lat=self.latitude.to_value(u.rad),
            )
            options["rope_flux"] = psi
            options["bn"] = options["bn"] + bn
            options["temperature"] = self._balance_flux_ropes(pressure, params)

        # The inner boundary sets every variable, which needs the wind to outrun the fast
        # wave there
        constants = surf_constants()
        rho = self.input_rho_ts.to_value(rho_unit)
        v = self.input_v_ts.to_value(u.m / u.s)
        temperature = options.get("temperature")
        if temperature is None:
            temperature = self.input_temp_ts.to_value(u.K)
        sound2 = (
            self.gamma
            * constants["boltzmann_constant"]
            * temperature
            / constants["proton_mass"]
        )
        radial = options["br"]
        if options["rope_flux"] is not None:
            # The radial field of the flux ropes, between the corners of each cell. A
            # cell at the edge of a CME can hold some of its field but none of its
            # plasma, so only the cells inside the CMEs are checked for it.
            psi = options["rope_flux"]
            rope = (psi[:, self.nlon :] - psi[:, : self.nlon]) / (
                self.r[0].to_value(u.m) * self.dlon.to_value(u.rad)
            )
            radial = radial + np.where(self.input_iscme_ts > 0, rope, 0.0)
        elif rope_field is not None:
            # The whole field of the ropes, as an upper bound on its radial part
            radial = np.abs(radial) + np.where(self.input_iscme_ts > 0, rope_field, 0.0)
        radial2 = radial**2 / (MU0 * rho)
        spiral = (
            options["omega"]
            * self.r[0].to_value(u.m)
            * np.cos(self.latitude.to_value(u.rad))
            / v
        )
        normal = np.where(
            (self.input_iscme_ts > 0) | (options["rope_flux"] is None),
            options["bn"],
            self._rotating_series(self.mhd_boundary["bn"]),
        )
        total2 = sound2 + radial2 * (1 + spiral**2) + normal**2 / (MU0 * rho)
        fast2 = 0.5 * (total2 + np.sqrt(total2**2 - 4 * sound2 * radial2))
        if np.any(v**2 < fast2):
            warnings.warn(
                "The solar wind at the inner boundary is slower than the fast magnetosonic "
                f"speed there (up to {np.sqrt(fast2.max()) / 1e3:.0f} km/s). The "
                f"'{self.solver}' solver assumes that it is faster. Reduce the magnetic "
                "field or move the inner boundary outwards.",
                stacklevel=3,
            )
        return options

    def _balance_flux_ropes(self, pressure, params):
        """
        Lower the temperature of the CME plasma inside flux ropes, so that they are in force
        balance, with the total pressure at their edges that of the CMEs without them. The
        gas pressure is kept to at least a tenth of its value, and a warning is given where
        that leaves a rope out of balance.
        Args:
            pressure: Drop in gas pressure that balances the ropes, at each model time and
                      longitude, in Pa.
            params: Parameters of the CMEs, from ConeCME.parameter_array.
        Returns:
            The inner-boundary temperature at each model time and longitude, in K, or None if
            no rope is to be balanced.
        """
        if not np.any(pressure):
            return None
        constants = surf_constants()
        temperature = self.input_temp_ts.to_value(u.K)
        gas = (
            self.input_rho_ts.to_value(rho_unit)
            * constants["boltzmann_constant"]
            * temperature
            / constants["proton_mass"]
        )
        floor = 0.1
        ratio = pressure / gas
        balanced = temperature * np.maximum(1 - ratio, floor)
        worst = ratio.max()
        if worst > 1 - floor:
            # The magnetic pressure grows as the square of the field
            strongest = max(abs(cme[15]) for cme in params if cme[19]) * 1e9
            limit = strongest * np.sqrt((1 - floor) / worst)
            warnings.warn(
                f"Balancing a flux rope needs up to {worst:.1f} times the plasma pressure of its "
                "CME, so the rope cannot be held in pressure balance and will drive the CME. "
                "For balance, keep flux_rope_field below about "
                f"{limit:.0f} nT, or raise cme_density or cme_temperature.",
                stacklevel=4,
            )
        return balanced

    def _process_plane_compressible(self, n_cme, n_hcs_max, streak_times):
        """
        Process every longitude together using the 2D compressible solver.

        The plasma grids, including the tangential speed, are stored here. The tracers of
        each longitude are returned in the format of process_longitude.

        Args:
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data

        Returns:
            List of the output tuple of each longitude, as from process_longitude, holding
            views of the plasma grids.
        """
        rgrid_km = (self.rrel.value - self.rrel.value[0]) * 695700.0 + self.r[0].to(
            "km"
        ).value
        tracers = [
            self._compressible_tracers(i, n_cme, n_hcs_max, streak_times)
            for i in range(self.nlon)
        ]

        # Check for restart state (v, rho, temp and vt initial fields)
        initial = {}
        for key, attr in (
            ("v_init_kms", "_v_init"),
            ("rho_init_kgm3", "_rho_init"),
            ("T_init_K", "_temp_init"),
        ):
            profiles = getattr(self, attr, None)
            if profiles is not None:
                initial[key] = np.stack([profiles[i] for i in range(self.nlon)], axis=1)
        if getattr(self, "_vt_init", None) is not None:
            initial["vt_init_kms"] = self._vt_init
        extra_output = {}
        # The flux ropes of the MHD solver can lower the boundary temperature
        mhd_options = self._plane_mhd_options() if self.mhd else None
        temperature = self.input_temp_ts.value
        if mhd_options is not None and mhd_options.get("temperature") is not None:
            temperature = mhd_options["temperature"]

        v, rho, temp, vt, particle_data = solve_plane_compressible(
            v_bc_kms=self.input_v_ts.value,
            rho_bc_kgm3=self.input_rho_ts.value,
            T_bc_K=temperature,
            model_time=self.model_time.value,
            time_out=self.time_out.value,
            r_grid=rgrid_km,
            gamma=self.gamma,
            riemann=_compressible_method_from_solver(self.solver),
            lon=self.lon.to_value(u.rad),
            dlon=self.dlon.to_value(u.rad),
            tracers=[lon_tracers[:4] for lon_tracers in tracers],
            tracers_2d=self.tracers_2d,
            mhd_options=mhd_options,
            extra_output=extra_output,
            **initial,
        )
        if self.tracers_2d:
            self._store_tracer_longitudes(particle_data, n_cme, n_hcs_max, streak_times)
        for key, values in extra_output.items():
            unit = u.T if key.startswith("b") else self.kms
            setattr(self, key + "_grid", values << unit)
        self.v_grid = v << self.kms
        self.rho_grid = rho << rho_unit
        self.temp_grid = temp << u.K
        self.vt_grid = vt << self.kms

        return [
            self._compressible_longitude_result(
                i,
                v[:, :, i],
                rho[:, :, i],
                temp[:, :, i],
                particle_data[i],
                n_cme,
                n_hcs_max,
                streak_times,
                *tracers[i][4:],
            )
            for i in range(self.nlon)
        ]

    def set_gamma(self, new_gamma):
        """
        Update the adiabatic index gamma and recalculate temperature boundary conditions.

        This method properly updates gamma throughout the model:
        1. Updates self.gamma
        2. Updates model_params array used by solvers
        3. Recalculates temperature boundary using Lopez & Freeman (1986) relation

        Args:
            new_gamma: New adiabatic index value (typically 5/3 for monoatomic gas)
        """
        self.gamma = new_gamma

        # Update gamma in model_params (index 9)
        if hasattr(self, "model_params"):
            self.model_params[9] = new_gamma

        # Recalculate temperature boundary with new gamma if compressible
        if (
            getattr(self, "compressible", False)
            and hasattr(self, "v_boundary")
            and hasattr(self, "temp_boundary")
        ):
            # Recalculate temperature using new gamma value
            v_kms = self.v_boundary.to(self.kms).value
            r_inner = self.r[0].to(u.solRad).value
            _, temp_from_velocity = get_density_temperature_from_velocity(
                v_kms, r_inner, gamma=self.gamma
            )
            self.temp_boundary = temp_from_velocity * u.K

    def get_final_state(self):
        """
        Extract the final radial state from a completed SURF run so that a
        subsequent run can be restarted without spin-up.

        Returns:
            state: A dictionary containing:
                'v' : np.ndarray, shape (nr, nlon) — velocity in km/s (no units).
                'rho' : np.ndarray or None — density in kg/m³ (no units), only for
                        compressible runs.
                'temp' : np.ndarray or None — temperature in K (no units), only for
                         compressible runs.
        """
        # Use the last output time step
        v = self.v_grid[-1, :, :].value.copy()

        rho = None
        temp = None
        if self.compressible:
            rho = self.rho_grid[-1, :, :].value.copy()
            temp = self.temp_grid[-1, :, :].value.copy()

        state = {"v": v, "rho": rho, "temp": temp}
        if self.solver_2d:
            state["vt"] = self.vt_grid[-1, :, :].value.copy()
        if self.mhd:
            state["mhd"] = {
                key: getattr(self, key + "_grid")[-1].to_value(u.T).copy()
                for key in ("br", "bt", "bn")
            }
        if hasattr(self, "cme_particles_r") and self.cme_particles_r.shape[1]:
            state["cme_r"] = self.cme_particles_r[:, -1, :, :].value.copy()
            state["cme_v"] = self.cme_particles_v[:, -1, :, :].value.copy()
        if self.track_b and getattr(self, "_final_hcs_r_state", None):
            state["hcs_r"] = np.stack(
                [self._final_hcs_r_state[i] for i in range(self.nlon)], axis=-1
            )
            state["hcs_count"] = np.array(
                [self._final_hcs_count_state[i] for i in range(self.nlon)],
                dtype=np.int64,
            )
        if hasattr(self, "_final_streak_r_state") and self._final_streak_r_state:
            state["streak_r"] = np.stack(
                [self._final_streak_r_state[i] for i in range(self.nlon)], axis=-1
            )
        return state

    def set_initial_state(self, state):
        """
        Set the initial radial state for a restart run, eliminating the need
        for spin-up.

        The *state* dictionary is the object returned by ``get_final_state()``
        from a previous SURF run with the same radial and longitude grids.

        After calling this method, the next ``solve()`` call will use the
        supplied profiles as the initial condition and will have no spin-up
        buffer period.

        Args:
            state: Dictionary with keys 'v' (required), 'rho' and 'temp'
                   (optional, needed for compressible runs).  Each value is a
                   plain numpy array of shape (nr, nlon).
        """
        v = state["v"]
        expected_shape = (self.nr, self.nlon)
        if self.mhd and self.solver_2d:
            raise ValueError(
                f"The '{self.solver}' solver cannot yet start from a saved state"
            )
        if self.mhd:
            fields = state.get("mhd", {})
            if set(fields) != {"br", "bt", "bn"}:
                raise ValueError("MHD restart requires br, bt, and bn")
            for key, value in fields.items():
                if np.shape(value) != expected_shape or not np.all(np.isfinite(value)):
                    raise ValueError(
                        f"MHD restart {key} must be finite with shape {expected_shape}"
                    )
            expected_br = (
                float(self.mhd_boundary["br"]) * (self.r[0] / self.r).value ** 2
            )
            if not np.allclose(
                fields["br"], expected_br[:, None], rtol=1e-10, atol=1e-30
            ):
                raise ValueError(
                    "MHD restart Br does not match the prescribed radial flux"
                )
            if state.get("rho") is None or state.get("temp") is None:
                raise ValueError("MHD restart requires density and temperature")
            self._mhd_init = {
                key: np.array(value, copy=True)
                for key, value in fields.items()
                if key != "br"
            }
        if v.shape != expected_shape:
            raise ValueError(
                f"state['v'] shape {v.shape} does not match model grid {expected_shape}"
            )

        # Store one v_init array per longitude for passing into solve_radial
        self._v_init = {}
        for i in range(self.nlon):
            self._v_init[i] = v[:, i].copy()

        # Store the tangential speed for a 2D solver restart
        self._vt_init = None
        if self.solver_2d and state.get("vt") is not None:
            if state["vt"].shape != expected_shape:
                raise ValueError(
                    f"state['vt'] shape {state['vt'].shape} does not match model grid "
                    f"{expected_shape}"
                )
            self._vt_init = state["vt"].copy()

        # Store rho/temp init for compressible solver restart
        self._rho_init = None
        self._temp_init = None
        self._cme_r_init = None
        self._cme_v_init = None
        self._hcs_r_init = None
        self._hcs_count_init = None
        self._streak_r_init = None
        if state.get("cme_r") is not None:
            self._cme_r_init = {
                i: state["cme_r"][:, :, i].copy() for i in range(self.nlon)
            }
            self._cme_v_init = {
                i: state["cme_v"][:, :, i].copy() for i in range(self.nlon)
            }
        if state.get("hcs_r") is not None:
            self._hcs_r_init = {
                i: state["hcs_r"][:, :, i].copy() for i in range(self.nlon)
            }
            self._hcs_count_init = {
                i: int(state["hcs_count"][i]) for i in range(self.nlon)
            }
        if state.get("streak_r") is not None:
            self._streak_r_init = {
                i: state["streak_r"][:, :, i].copy() for i in range(self.nlon)
            }
        if (
            self.compressible
            and state.get("rho") is not None
            and state.get("temp") is not None
        ):
            rho = state["rho"]
            temp = state["temp"]
            if rho.shape != expected_shape:
                raise ValueError(
                    f"state['rho'] shape {rho.shape} does not match model grid {expected_shape}"
                )
            if temp.shape != expected_shape:
                raise ValueError(
                    f"state['temp'] shape {temp.shape} does not match model grid {expected_shape}"
                )
            self._rho_init = {}
            self._temp_init = {}
            for i in range(self.nlon):
                self._rho_init[i] = rho[:, i].copy()
                self._temp_init[i] = temp[:, i].copy()

        # A restart needs no spin-up
        self._set_time_grid(buffertime=0 * u.s)

    def _prepare_inputs(self, cme_list):
        """
        Build the inner boundary time series, with the CMEs added to them, and the storage for
        the CME tracers.
        Args:
            cme_list: A list of ConeCME instances to use in solving SURF
        Returns:
            n_cme_tracers: The number of CMEs to track
        """
        # Update model_params with current alpha and gamma values
        # (in case user changed them after initialization)
        self.model_params = self._model_params()

        # ======================================================================
        # Generate ambient solar wind time series
        # ======================================================================
        # If the input time series has not been prescribed,
        # Generate it from v(long)
        if not self.input_v_ts_flag:
            self.ts_from_vlong()

        # ======================================================================
        # Process CME list
        # ======================================================================
        self.cmes, cme_params = self._prepare_cmes(cme_list)

        # ======================================================================
        # Add CMEs
        # ======================================================================
        # See if the cmes-flag input time series has been prescribed
        if self.input_iscme_ts_flag:
            # CME input has been parsed as input - set up some dummy coneCME's
            # to hold the CME tracking data
            n_cme = int(np.nanmax(self.input_iscme_ts))
            if hasattr(self, "_chunk_n_cme"):
                n_cme = max(n_cme, self._chunk_n_cme)
            if hasattr(self, "_cme_r_init") and self._cme_r_init:
                n_cme = max(n_cme, next(iter(self._cme_r_init.values())).shape[0])
            # Create dummy CME list to sort the boundaries
            self.cmes = []
            for _ in range(n_cme):
                cme = ConeCME(
                    t_launch=0 * u.s,
                    longitude=0 * u.deg,
                    width=0 * u.deg,
                    v=0 * self.kms,
                    thickness=0 * u.solRad,
                )
                self.cmes.append(cme)
        else:
            # CME input has not been specified, but ConeCME's may have been input
            # So configure input_iscme_ts from the ConeCMES.
            n_cme = len(self.cmes)
            self._add_cmes_to_inputs(cme_params)

        # Boundary CMEs still affect the solution when tracking is disabled,
        # but no tracer storage or tracer integration is then required.
        n_cme_tracers = n_cme if self.track_cmes else 0
        self.cme_particles_r = (
            np.full((n_cme_tracers, self.nt_out, 2, self.nlon), np.nan)
            * u.dimensionless_unscaled
        )
        self.cme_particles_v = (
            np.full((n_cme_tracers, self.nt_out, 2, self.nlon), np.nan)
            * u.dimensionless_unscaled
        )
        return n_cme_tracers

    def solve(self, cme_list, streak_carr=empty_array * u.rad, save=False, tag=""):
        """
        Solve SURF for the provided longitudinal boundary conditions and cme list. Updates the
        SURF.v_grid
        Args:
            cme_list: A list of ConeCME instances to use in solving SURF
            streak_carr: An numpy array of Carrington longitudes from which to trace streaklines,
                         units of radians.
            save: Boolean, if True saves model output to HDF5 file
            tag: String, appended to the filename of saved solution.
        Returns:
            None
        """
        if self.solver_3d:
            raise ValueError(
                f"The '{self.solver}' solver joins the latitudes together. "
                "Solve it with SURF3d"
            )
        n_cme_tracers = self._prepare_inputs(cme_list)

        n_hcs_max, streak_times = self._setup_tracer_tracking(streak_carr)

        # ======================================================================
        # Solve the time series at each longitude (ALL SOLVERS)
        # ======================================================================
        # Note: Grids are already in Fortran order from initialization, which makes
        # the [:, :, i] slices contiguous in memory for cache-efficient access
        # This section handles all solvers using unified process_longitude

        if self.mhd:
            self._allocate_mhd_grids()
        self._reset_final_states()
        if self.solver_2d:
            # The 2D solver advances every longitude together
            results = self._process_plane_compressible(
                n_cme_tracers, n_hcs_max, streak_times
            )
        elif self.parallel:
            # Parallel execution using joblib
            results = Parallel(n_jobs=-1, backend="threading")(
                delayed(self.process_longitude)(
                    i, n_cme_tracers, n_hcs_max, streak_times
                )
                for i in range(self.lon.size)
            )
        else:
            results = (
                self.process_longitude(i, n_cme_tracers, n_hcs_max, streak_times)
                for i in range(self.lon.size)
            )

        self._store_longitude_results(results)
        self._finish_tracking()

        if save:
            if tag == "":
                print("Warning, blank tag means file likely to be overwritten")
            self.save(tag=tag)

        # Clear restart state so it is not accidentally reused on a second solve()
        self._v_init = None
        self._rho_init = None
        self._temp_init = None
        self._cme_r_init = None
        self._cme_v_init = None
        self._hcs_r_init = None
        self._hcs_count_init = None
        self._streak_r_init = None
        self._mhd_init = None
        self._vt_init = None

    def save(self, tag=""):
        """
        Save all model fields output to a HDF5 file.
        Args:
            tag: identifying string to append to the filename
        Returns:
             out_filepath: Full path to the saved file.
        """
        # Open up hdf5 data file for the HI flow stats
        filename = f"SURF_CR{np.int32(self.cr_num.value):03d}_{tag}.hdf5"
        out_filepath = os.path.join(self._data_dir_, filename)

        if os.path.isfile(out_filepath):
            # File exists, so delete and start new.
            print(f"Warning: {out_filepath} already exists. Overwriting")
            os.remove(out_filepath)

        out_file = h5py.File(out_filepath, "w")

        # Save the Cone CME parameters to a new group.
        allcmes = out_file.create_group("ConeCMEs")
        for i, cme in enumerate(self.cmes):
            cme_name = f"ConeCME_{i:02d}"
            cmegrp = allcmes.create_group(cme_name)
            for k, v in cme.__dict__.items():
                if k == "frame":
                    cmegrp.create_dataset(k, data=v)

                if k == "label":
                    if isinstance(v, str):
                        cmegrp.create_dataset(k, data=v)
                    else:
                        cmegrp.create_dataset(k, data="None")

                if k not in ["coords", "frame", "label"]:
                    # check if the CME property has a value (new BOOLs do not)
                    if hasattr(v, "value"):
                        dset = cmegrp.create_dataset(k, data=v.value)
                        dset.attrs["unit"] = v.unit.to_string()
                    else:
                        dset = cmegrp.create_dataset(k, data=v)
                        dset.attrs["unit"] = "None"

                # Now handle the dictionary of CME boundary coordinates coords > time_out > position
                if k == "coords":
                    coordgrp = cmegrp.create_group(k)
                    for time, position in v.items():
                        time_label = f"t_out_{time:03d}"
                        timegrp = coordgrp.create_group(time_label)
                        for pos_label, pos_data in position.items():
                            if pos_label == "time":
                                timegrp.create_dataset(pos_label, data=pos_data.isot)
                            else:
                                dset = timegrp.create_dataset(
                                    pos_label, data=pos_data.value
                                )
                                dset.attrs["unit"] = pos_data.unit.to_string()

        # Loop over the attributes of model instance and save select keys/attributes.
        keys = [
            "cr_num",
            "cr_lon_init",
            "simtime",
            "dt",
            "v_max",
            "nlon_full",
            "r_accel",
            "alpha",
            "gamma",
            "dt_scale",
            "time_out",
            "dt_out",
            "r",
            "dr",
            "lon",
            "dlon",
            "r_grid",
            "lon_grid",
            "v_grid",
            "latitude",
            "v_boundary",
            "_v_boundary_init_",
            "cme_particles_r",
            "cme_particles_v",
            "streak_particles_r",
            "streak_lon_r0",
            "hcs_particles_r",
            "frame",
            "track_cmes",
            "track_b",
            "track_streak",
            "compressible",
            "solver",
            "tracers_2d",
            "cme_particles_lon",
            "hcs_particles_lon",
            "streak_particles_lon",
            "mhd_gravity",
            "br_grid",
            "bt_grid",
            "bn_grid",
        ]

        if self.mhd:
            group = out_file.create_group("mhd_boundary")
            for key, value in self.mhd_boundary.items():
                dataset = group.create_dataset(key, data=value)
                dataset.attrs["unit"] = (
                    "s" if key == "time" else ("T" if key.startswith("b") else "m / s")
                )

        # Handle keys to magnetic field arrays seperately
        mag_keys = ["_b_boundary_init_", "b_boundary_lons", "b_boundary", "b_grid"]

        # Handle keys to compressible solver arrays separately
        compressible_keys = [
            "_rho_boundary_init_",
            "rho_boundary_lons",
            "rho_boundary",
            "_temp_boundary_init_",
            "temp_boundary_lons",
            "temp_boundary",
            "rho_grid",
            "temp_grid",
            "vt_grid",
            "vn_grid",
        ]

        for k, v in self.__dict__.items():
            if k in keys:
                if isinstance(v, str):
                    dset = out_file.create_dataset(k, data=v)
                elif isinstance(v, u.Quantity):
                    dset = out_file.create_dataset(k, data=v.value)
                    dset.attrs["unit"] = v.unit.to_string()
                elif isinstance(v, np.ndarray):
                    dset = out_file.create_dataset(k, data=v)
                    dset.attrs["unit"] = u.dimensionless_unscaled.to_string()
                elif isinstance(v, bool):
                    dset = out_file.create_dataset(k, data=int(v))
                    dset.attrs["unit"] = "bool"
                elif np.isscalar(v):
                    dset = out_file.create_dataset(k, data=v)
                    dset.attrs["unit"] = u.dimensionless_unscaled.to_string()

                # Add on the dimensions of the spatial grids
                if k in ["r_grid", "lon_grid"]:
                    dset.dims[0].label = "radius"
                    dset.dims[1].label = "longitude"

                # Add on the dimensions of the output speed fields.
                if k in ("v_grid", "br_grid", "bt_grid", "bn_grid"):
                    dset.dims[0].label = "time"
                    dset.dims[1].label = "radius"
                    dset.dims[2].label = "longitude"

            # Only save the magnetic field arrays if they exist.
            if self.track_b and k in mag_keys:
                if isinstance(v, np.ndarray):
                    dset = out_file.create_dataset(k, data=v)
                    dset.attrs["unit"] = u.dimensionless_unscaled.to_string()
                elif isinstance(v, u.Quantity):
                    dset = out_file.create_dataset(k, data=v.value)
                    dset.attrs["unit"] = v.unit.to_string()

                if k == "b_grid":
                    dset.dims[0].label = "time"
                    dset.dims[1].label = "radius"
                    dset.dims[2].label = "longitude"

            # Only save the compressible solver arrays if compressible is True
            if self.compressible and k in compressible_keys:
                if isinstance(v, np.ndarray):
                    dset = out_file.create_dataset(k, data=v)
                    dset.attrs["unit"] = u.dimensionless_unscaled.to_string()
                elif isinstance(v, u.Quantity):
                    dset = out_file.create_dataset(k, data=v.value)
                    dset.attrs["unit"] = v.unit.to_string()

                # Add dimension labels for grid arrays
                if k in ["rho_grid", "temp_grid", "vt_grid", "vn_grid"]:
                    dset.dims[0].label = "time"
                    dset.dims[1].label = "radius"
                    dset.dims[2].label = "longitude"

        out_file.close()
        return out_filepath

    def get_observer(self, body):
        """
        Returns an instance of the Observer class, giving the HEEQ and Carrington coordinates at
        each model timestep. This is only well-defined if the model was initialised with a
        Carrington rotation number.
        Args:
            body: String specifying which body to look up. Valid bodies are Earth, Venus, Mercury,
                  STA, and STB.
        Returns:
            obs: An Observer instance for body at times from SURF.time_init + SURF.time_out
        """
        # Ephemeris lookups are slow, and plots and animations ask for the same bodies
        # repeatedly, so keep each one for as long as the model times are unchanged.
        key = (
            str(body).upper(),
            float(self.time_init.jd1),
            float(self.time_init.jd2),
            self.time_out.to_value(u.s).tobytes(),
        )
        cache = self.__dict__.setdefault("_observer_cache", {})
        if key not in cache:
            cache[key] = Observer(body, self.time_init + self.time_out)
        # A shallow copy, so that reassigning an attribute does not change the cached copy
        return copy.copy(cache[key])


class SURF3d:
    """
    A class containing a list of SURF classes, to enable mutliple latitudes to
    be simulated, plotted, animated, etc. together. Note that at present SURF3D does not allow a
    user to specify the magnetic field, density or temperature at each latiitude. For hydro runs,
    the density and temperature are computed from the empirical OMNI relations.

    The latitudes are solved one at a time, except by the 'hydro-3d' solver, which solves them
    together.

    Attributes inherited from SURF. Additional:
        lat: The list of latitudes of individual SURF runs, in radians from the equator
        lat_edges: The latitudes of the edges of the latitude bins, in radians
        nlat: The number of latitudes simulated
        SURFlat: List of individual SURF model classes at each latitude
        v_in: a list of Carrington longitude solar wind profiles at each simulated latitude

    """

    def __init__(
        self,
        v_map=np.nan * v_unit,
        v_map_lat=np.nan * u.rad,
        v_map_long=np.nan * u.rad,
        cr_num=np.nan,
        cr_lon_init=360.0 * u.deg,
        latitude_max=30 * u.deg,
        latitude_min=-30 * u.deg,
        r_min=30 * u.solRad,
        r_max=240 * u.solRad,
        lon_out=np.nan * u.rad,
        lon_start=np.nan * u.rad,
        lon_stop=np.nan * u.rad,
        simtime=5.0 * u.day,
        dt_scale=1.0,
        nlon=128,
        nlat=45,
        dr=1.5 * u.solRad,
        v_max=3000 * v_unit,
        gamma=1.5,
        solver="huxt",
        track_cmes=True,
        mhd_boundary=None,
        mhd_gravity=False,
        frame="synodic",
        b_map=None,
    ):
        """
        Initialise the SURF3D instance.

            v_map: Inner solar wind speed boundary Carrington map. Must have units of km/s.
            v_map_lat: List of latitude positions for v_map, in radians
            v_map_long: List of Carrington longitudes for v_map, in radians
            latitude_max: Maximum helio latitude (from the equator) of SURF plane, in degrees
            latitude_min: Maximum helio latitude (from the equator) of SURF plane, in degrees
            cr_num: Integer Carrington rotation number. Used to determine the planetary and
                    spacecraft positions
            cr_lon_init: Carrington longitude of Earth at model initialisation, in degrees.
            lon_out: A specific single longitude (relative to Earth) to compute SURF solution along,
                     in degrees
            lon_start: The first longitude (in a clockwise sense) of the longitude range to solve
                       SURF over.
            lon_stop: The last longitude (in a clockwise sense) of the longitude range to solve
                      SURF over.
            r_min: The radial inner boundary distance of SURF.
            r_max: The radial outer boundary distance of SURF.
            simtime: Duration of the simulation window, in days.
            dt_scale: Integer scaling number to set the model output time step relative to the
                      models CFL time.
            nlon: Number of equally spaced longitudes in the full longitude grid.
            nlat: Number of latitude bins in the full sine-latitude grid.
            dr: Radial grid spacing.
            v_max: Maximum model speed, used with dr to set the CFL time step.
            gamma: Effective adiabatic index passed to each SURF model. Defaults to 1.5.
            solver: SURF solver to use. Defaults to 'huxt'. The 'hydro-3d' and 'mhd-3d'
                    solvers solve the latitudes together, so that plasma can flow between
                    them. Their range of latitudes must stop short of the poles, and has open
                    boundaries at its two sides. They need frame='sidereal', and run on all
                    the cores that Numba may use (see numba.set_num_threads). The 'hydro-2d'
                    and 'mhd-2d' solvers, which need lon_out, solve the meridional plane of
                    radius and latitude at that longitude in the same way. There, as for
                    the radial solvers, nothing varies with longitude except at the inner
                    boundary, where the solar wind and the field rotate past the plane.
            track_cmes: Boolean, whether to track CMEs in the simulation. The solvers that
                        join the latitudes track them with tracers that move out along each
                        column of the volume, as in the radial solvers.
            mhd_boundary: MHD boundary configuration shared by all radial latitude slices.
                          For 'mhd-3d' and 'mhd-2d', br may also be a map with the shape of
                          v_map, which is interpolated to each latitude as v_map is.
            mhd_gravity: Include solar gravity in each MHD slice.
            frame: String, either 'synodic' or 'sidereal', specifying the rotating frame of
                   reference. Defaults to 'synodic'.
            b_map: Map of the magnetic polarity at the inner boundary, with the shape of
                   v_map. No units; only the sign is used. It is interpolated to each
                   latitude as v_map is, and its HCS crossings are tracked with tracers,
                   as in SURF.
        """

        # Define latitude grid
        self.latitude_min = latitude_min.to(u.rad)
        self.latitude_max = latitude_max.to(u.rad)
        self.lat, self.nlat = latitude_grid(
            self.latitude_min, self.latitude_max, nlat=nlat
        )
        # The latitude bins have equal widths in the sine of latitude
        dsinlat = 2 / (surf_constants()["nlat"] if nlat is None else nlat)
        sinlat_edges = np.append(
            np.sin(self.lat) - dsinlat / 2, np.sin(self.lat[-1]) + dsinlat / 2
        )
        self.lat_edges = np.arcsin(np.clip(sinlat_edges.value, -1, 1)) * u.rad
        self.solver = solver
        self.track_cmes = track_cmes
        # The meridional plane of the 2D solvers is solved as a volume one longitude wide
        volume_solver = {"hydro-2d": "hydro-3d", "mhd-2d": "mhd-3d"}.get(solver, solver)
        if volume_solver != solver and not np.isfinite(lon_out):
            raise ValueError(
                f"In SURF3d, the '{solver}' solver solves the meridional plane at lon_out, "
                "which must be given"
            )
        if volume_solver in ("hydro-3d", "mhd-3d"):
            if np.abs(self.lat_edges).max() >= (np.pi / 2) * u.rad:
                raise ValueError(
                    f"The '{solver}' solver cannot reach the poles. Reduce the range from "
                    "latitude_min to latitude_max"
                )

        if len(v_map_lat) != len(v_map[:, 1]):
            raise ValueError("v_map_lat and v_map[:, 1] must have the same length")

        if len(v_map_long) != len(v_map[1, :]):
            raise ValueError("v_map_long and v_map[1, :] must have the same length")

        # Get the SURF longitudinal grid
        longs, _, nlon = longitude_grid(
            lon_start=0.0 * u.rad, lon_stop=2 * np.pi * u.rad, nlon=nlon
        )

        # Extract the vr value at the given latitudes
        self.v_in = []
        vlong = np.ones(len(v_map_long))
        for thislat in self.lat:
            for ilong in range(len(v_map_long)):
                vlong[ilong] = np.interp(
                    thislat.value, v_map_lat.value, v_map[:, ilong].value
                )

            # Interpolate this longitudinal profile to the SURF resolution
            self.v_in.append(np.interp(longs.value, v_map_long.value, vlong) * v_unit)

        # A map of the polarity, to track the HCS, is interpolated in the same way
        self.b_in = [np.nan] * self.nlat
        if b_map is not None:
            b_map = np.asarray(u.Quantity(b_map).value, dtype=float)
            if b_map.shape != v_map.shape:
                raise ValueError("b_map must have the shape of v_map")
            self.b_in = [
                np.interp(
                    longs.value,
                    v_map_long.value,
                    [
                        np.interp(thislat.value, v_map_lat.value, b_map[:, ilong])
                        for ilong in range(len(v_map_long))
                    ],
                )
                for thislat in self.lat
            ]

        # A map of Br at the inner boundary is interpolated to each latitude, as is v_map
        boundaries = [mhd_boundary] * self.nlat
        br_map = None if mhd_boundary is None else mhd_boundary.get("br")
        if br_map is not None and np.ndim(br_map) == 2:
            if volume_solver != "mhd-3d":
                raise ValueError(
                    "A map of br in mhd_boundary needs the 'mhd-3d' or 'mhd-2d' solver"
                )
            br_map = u.Quantity(br_map, u.T).to_value(u.T)
            if br_map.shape != v_map.shape:
                raise ValueError(
                    "A map of br in mhd_boundary must have the shape of v_map"
                )
            boundaries = []
            for thislat in self.lat:
                row = [
                    np.interp(thislat.value, v_map_lat.value, br_map[:, ilong])
                    for ilong in range(len(v_map_long))
                ]
                boundaries.append(
                    dict(
                        mhd_boundary,
                        br=np.interp(longs.value, v_map_long.value, row) * u.T,
                    )
                )

        # Set up the model at each latitude
        self.SURFlat = []
        for i in range(self.nlat):
            self.SURFlat.append(
                SURF(
                    v_boundary=self.v_in[i],
                    b_boundary=self.b_in[i],
                    latitude=self.lat[i],
                    cr_num=cr_num,
                    cr_lon_init=cr_lon_init,
                    r_min=r_min,
                    r_max=r_max,
                    lon_out=lon_out,
                    lon_start=lon_start,
                    lon_stop=lon_stop,
                    simtime=simtime,
                    dt_scale=dt_scale,
                    nlon=nlon,
                    dr=dr,
                    v_max=v_max,
                    gamma=gamma,
                    solver=volume_solver,
                    track_cmes=self.track_cmes,
                    mhd_boundary=boundaries[i],
                    mhd_gravity=mhd_gravity,
                    frame=frame,
                )
            )

    def solve(self, cme_list, streak_carr=empty_array * u.rad):
        """
        Compute the solution of the SURF3d instance.
        Args:
            cme_list: A list of ConeCME objects to solve
            streak_carr: An array of Carrington longitudes from which to trace
                         streaklines at every latitude, in radians.
        Returns:
            None
        """
        if self.SURFlat[0].solver_3d:
            self._solve_volume(cme_list, streak_carr)
            return
        for model in self.SURFlat:
            model.solve(cme_list, streak_carr=streak_carr)

    def _solve_volume(self, cme_list, streak_carr):
        """
        Compute the solution at every latitude together, with the 3D solvers. The CME,
        HCS and streakline tracers of each column move out along it, as in the radial
        solvers.
        Args:
            cme_list: A list of ConeCME objects to solve
            streak_carr: Carrington longitudes from which to trace streaklines, in rad
        Returns:
            None
        """
        n_cme = [model._prepare_inputs(cme_list) for model in self.SURFlat][0]
        tracking = [model._setup_tracer_tracking(streak_carr) for model in self.SURFlat]

        first = self.SURFlat[0]
        rgrid_km = (first.rrel.value - first.rrel.value[0]) * 695700.0 + first.r[0].to(
            "km"
        ).value
        boundary = {
            key: np.stack(
                [getattr(model, name).value for model in self.SURFlat], axis=1
            )
            for key, name in (
                ("v_bc_kms", "input_v_ts"),
                ("rho_bc_kgm3", "input_rho_ts"),
                ("T_bc_K", "input_temp_ts"),
            )
        }
        mhd_options = None
        extra_output = {}
        if first.mhd:
            mhd_options = self._volume_mhd_options()
            boundary["T_bc_K"] = np.stack(
                [
                    model.input_temp_ts.value if temperature is None else temperature
                    for model, temperature in zip(
                        self.SURFlat, mhd_options.pop("temperature"), strict=True
                    )
                ],
                axis=1,
            )
        # The CME, HCS and streakline tracers of each column, as in the radial solvers
        tracers = [
            [
                model._compressible_tracers(j, n_cme, *tracking[i])
                for j in range(model.nlon)
            ]
            for i, model in enumerate(self.SURFlat)
        ]
        *grids, particles = solve_volume_compressible(
            **boundary,
            model_time=first.model_time.value,
            time_out=first.time_out.value,
            r_grid=rgrid_km,
            lat_edges=self.lat_edges.to_value(u.rad),
            gamma=first.gamma,
            riemann=_compressible_method_from_solver(self.solver),
            lon=np.atleast_1d(first.lon.to_value(u.rad)),
            dlon=first.dlon.to_value(u.rad),
            tracers=[[spec[:4] for spec in row] for row in tracers],
            mhd_options=mhd_options,
            extra_output=extra_output,
        )
        units = (first.kms, rho_unit, u.K, first.kms, first.kms)
        names = ("v_grid", "rho_grid", "temp_grid", "vt_grid", "vn_grid")
        for i, model in enumerate(self.SURFlat):
            for name, grid, unit in zip(names, grids, units, strict=True):
                setattr(model, name, grid[i] << unit)
            for key, values in extra_output.items():
                setattr(model, key + "_grid", values[i] << u.T)
            model._reset_final_states()
            model._store_longitude_results(
                model._compressible_longitude_result(
                    j,
                    model.v_grid[:, :, j].value,
                    model.rho_grid[:, :, j].value,
                    model.temp_grid[:, :, j].value,
                    particles[i][j],
                    n_cme,
                    *tracking[i],
                    *tracers[i][j][4:],
                )
                for j in range(model.nlon)
            )
            model._finish_tracking()

    def _volume_mhd_options(self):
        """
        Build the magnetic inner boundary and the settings of the 3D MHD solver.
        Returns:
            Dictionary of the Br time series at each model time, latitude and longitude (in
            tesla), the rotation rate of the Sun (in rad/s), the gravity switch, the flux
            ropes of the CMEs, and for each latitude the temperature that balances the
            ropes, or None.
        """
        from surf.surf_mhd import gold_hoyle_volume

        first = self.SURFlat[0]
        params = np.array([cme.parameter_array(first) for cme in first.cmes])
        ropes, field, pressure = gold_hoyle_volume(
            params.reshape(-1, 20) if params.size else np.zeros((0, 20)),
            first.model_time.to_value(u.s),
            np.atleast_1d(first.lon.to_value(u.rad)),
            self.lat.to_value(u.rad),
        )
        latitudes = [
            model._plane_mhd_options(
                volume_ropes=(field[:, i], pressure[:, i]) if len(ropes) else None
            )
            for i, model in enumerate(self.SURFlat)
        ]
        return {
            "br": np.stack([options["br"] for options in latitudes], axis=1),
            "omega": latitudes[0]["omega"],
            "gravity": latitudes[0]["gravity"],
            "ropes": ropes,
            "temperature": [options.get("temperature") for options in latitudes],
        }


def surf_constants():
    """Return the physical constants and design parameters that configure SURF.

    Returns:
        constants: A dictionary of constants that configure SURF
    """
    numba_cache = True  # Whether to cache numba-compiled functions to disk

    nlon = 128  # Number of longitude bins
    dr = 1.5 * u.solRad  # Radial grid step
    nlat = 45  # Number of latitude bins
    v_max = 3000 * v_unit  # Maximum solar wind speed
    v_min = 270 * v_unit  # Minimum solar wind speed. Sets spin-up length

    # Physical and astronomical constants.
    twopi = 2.0 * np.pi
    daysec = 24 * 60 * 60 * u.s
    kms = v_unit
    alpha = (
        0.15 * u.dimensionless_unscaled
    )  # Scale parameter for residual SW acceleration
    r_accel = 50 * u.solRad  # Spatial scale parameter for residual SW acceleration
    synodic_period = 27.2753 * daysec  # Solar Synodic rotation period from Earth.
    sidereal_period = 25.38 * daysec  # Solar sidereal rotation period

    # Typical 1 AU solar wind conditions. Used for CME perturbations and reference values
    v_sw_1au = 400 * v_unit  # Typical solar wind speed at 1 AU
    n_sw_1au = 5 * (u.cm**-3)  # Typical solar wind density at 1 AU (~5 protons/cm³)
    T_sw_1au = 1e5 * u.K  # Typical solar wind temperature at 1 AU (~100,000 K)
    n_sw_21p5 = 600 * (u.cm**-3)  # Reference ambient proton density at 21.5 Rs
    T_sw_21p5 = 1e6 * u.K  # Reference ambient temperature at 21.5 Rs
    valid_solvers = (
        "huxt",
        "huxt-pui",
        "hydro",
        "hydro-pui",
        "hydro-pcm",
        "hydro-pcm-pui",
        "hydro-2d",
        "hydro-3d",
        "mhd",
        "mhd-pcm",
        "mhd-2d",
        "mhd-3d",
    )

    boltzmann_constant = 1.380649e-23  # J/K
    proton_mass = 1.67262192e-27  # kg
    min_density = 1e-30
    min_pressure = 1e-30

    constants = {
        "twopi": twopi,
        "daysec": daysec,
        "kms": kms,
        "alpha": alpha,
        "r_accel": r_accel,
        "v_min": v_min,
        "synodic_period": synodic_period,
        "sidereal_period": sidereal_period,
        "v_max": v_max,
        "dr": dr,
        "nlon": nlon,
        "nlong": nlon,
        "nlat": nlat,
        "v_sw_1au": v_sw_1au,
        "n_sw_1au": n_sw_1au,
        "T_sw_1au": T_sw_1au,
        "n_sw_21p5": n_sw_21p5,
        "T_sw_21p5": T_sw_21p5,
        "valid_solvers": valid_solvers,
        "numba_cache": numba_cache,
        "boltzmann_constant": boltzmann_constant,
        "proton_mass": proton_mass,
        "min_density": min_density,
        "min_pressure": min_pressure,
    }

    return constants


def validate_solver_name(solver):
    """
    Validate that solver is one of the recognised SURF solver names.
    Raises ValueError with a clear message if not.
    This is the single source of truth used by surf.py, surf_inputs.py and surf_insitu.py.
    """
    valid_solvers = surf_constants()["valid_solvers"]
    if solver not in valid_solvers:
        valid = ", ".join(f"'{name}'" for name in valid_solvers)
        raise ValueError(f"Invalid solver '{solver}'. Valid options are: {valid}.")


def solve_chunked(
    model,
    cme_list,
    chunk_simtime,
    streak_carr=empty_array * u.rad,
    save=False,
    tag="",
    verbose=True,
):
    """
    Run a SURF simulation in time chunks to limit peak memory usage.

    The first chunk includes the normal spin-up period.  Subsequent chunks
    restart from the final radial state of the previous chunk, with no
    additional spin-up.  Output grids from all chunks are concatenated so
    that the returned model contains the full time series, identical to what
    a single long ``model.solve()`` call would produce (up to floating-point
    ordering effects).

    Parameters
    ----------
    model : SURF
        A fully initialised SURF instance (boundary conditions, time-dependent
        inputs, etc. already set).  The instance is modified in-place: after
        this function returns ``model.v_grid``, ``model.time_out``, etc.
        contain the concatenated results from all chunks.
    cme_list : list
        List of ConeCME instances (passed through to each ``solve()`` call).
    chunk_simtime : astropy.units.Quantity
        Maximum simulated time per chunk (e.g. ``5*u.day``).  The last chunk
        may be shorter.
    streak_carr : astropy.units.Quantity, optional
        Carrington longitudes for streaklines.
    save : bool, optional
        If True, save the final concatenated model to HDF5.
    tag : str, optional
        Tag appended to saved filename.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    model : SURF
        The same model instance, with concatenated output grids.
    """
    if model.tracers_2d:
        raise ValueError("Chunked runs do not yet support tracers_2d")
    if model.mhd and model.solver_2d:
        raise ValueError(f"Chunked runs do not yet support the '{model.solver}' solver")

    chunk_simtime = chunk_simtime.to(u.s)
    total_simtime = model.simtime.to(u.s)

    # Work out how many chunks are needed.
    # If the last chunk would be too short to produce any output time steps
    # (due to dt_scale truncation), merge it into the previous chunk.
    n_chunks = int(np.ceil((total_simtime / chunk_simtime).decompose().value))
    if n_chunks > 1:
        last_chunk_len = total_simtime - (n_chunks - 1) * chunk_simtime
        tg_last = time_grid(
            last_chunk_len, model.dt_scale, dr=model.dr, v_max=model.v_max
        )
        if tg_last["nt_out"] == 0:
            n_chunks -= 1
    if verbose:
        print(
            f"solve_chunked: {n_chunks} data chunk(s); first includes spin-up "
            f"of up to {chunk_simtime.to(u.day):.1f} "
            f"(total {total_simtime.to(u.day):.1f})"
        )

    # ------------------------------------------------------------------
    # Ensure we have the full input time series (including spin-up)
    # before we start chunking.  For stationary-boundary runs this means
    # calling ts_from_vlong once for the full duration.
    # ------------------------------------------------------------------
    full_buffertime = model.buffertime
    full_input_iscme_ts_flag = model.input_iscme_ts_flag
    if not model.input_v_ts_flag:
        model.ts_from_vlong()
        model.input_v_ts_flag = True
        # Generate iscme_ts if not already set
        if np.all(np.isnan(model.input_iscme_ts)):
            model.input_iscme_ts = np.zeros(
                (model.model_time.size, model.nlon), dtype="int"
            )

    full_cmes = None
    if cme_list and not model.input_iscme_ts_flag:
        full_cmes, cme_params = model._prepare_cmes(cme_list)
        model._chunk_n_cme = len(full_cmes)
        model._add_cmes_to_inputs(cme_params)
        model.input_iscme_ts_flag = True

    full_input_iscme_ts_flag = model.input_iscme_ts_flag
    # Snapshot the full-run input time series (these will be sliced per chunk)
    full_simtime = model.simtime
    full_time_out = model.time_out.copy()
    full_dt_out = model.dt_out

    full_input_v_ts = model.input_v_ts.copy()
    full_model_time = model.model_time.copy()
    full_input_b_ts = model.input_b_ts.copy() if model.track_b else None
    full_input_iscme_ts = (
        model.input_iscme_ts.copy()
        if full_input_iscme_ts_flag and not np.all(np.isnan(model.input_iscme_ts))
        else None
    )
    if model.compressible:
        full_input_rho_ts = model.input_rho_ts.copy()
        full_input_temp_ts = model.input_temp_ts.copy()

    # Accumulators for concatenating chunk outputs
    v_chunks = []
    mhd_chunks = {key: [] for key in ("br", "bt", "bn")} if model.mhd else {}
    rho_chunks = []
    temp_chunks = []
    vt_chunks = []
    b_chunks = []
    cme_r_chunks = []
    cme_v_chunks = []
    hcs_chunks = []
    streak_chunks = []
    streak_lon_chunks = []
    time_out_chunks = []

    if isinstance(streak_carr, u.Quantity) and streak_carr.size > 0:
        model._streak_full_duration = full_simtime
        model._streak_full_buffertime = full_buffertime
        model._streak_nrot = int(
            np.ceil((full_simtime + full_buffertime) / model.rotation_period) + 1
        )
        # Build the injection schedule once on the original, uninterrupted
        # model-time grid.  Chunks consume this schedule; they must never
        # independently round a crossing to a local endpoint.
        n_streak = len(streak_carr)
        n_rot = model._streak_nrot
        # Injection times, in s, as plain floats; unit arithmetic in these loops is slow.
        injection_times = np.full((model.nlon, n_streak, n_rot), np.nan)
        full_model_time_s = full_model_time.to_value(u.s)
        time_from_start = full_model_time_s - full_model_time_s[0]
        period = model.rotation_period.to_value(u.s)
        dlon = model.dlon.to_value(u.rad)
        dl_spinup = 2 * np.pi * full_buffertime.to_value(u.s) / period
        for istreak, carr in enumerate(streak_carr):
            lon_src = zerototwopi(carr - model.cr_lon_init).to_value(u.rad)
            lon_0 = zerototwopi(lon_src - dl_spinup)
            streak_lon_full = lon_0 + time_from_start * 2 * np.pi / period
            for ilon, lon in enumerate(np.atleast_1d(model.lon.to_value(u.rad))):
                for irot in range(n_rot):
                    target = lon - dlon / 2 + 2 * np.pi * irot
                    id_in = np.argmin(abs(streak_lon_full - target))
                    if 0 < id_in < len(full_model_time) - 1:
                        injection_times[ilon, istreak, irot] = full_model_time_s[id_in]
        model._streak_injection_times = injection_times
    if model.track_b and full_input_b_ts is not None:
        full_b_polarity = np.sign(full_input_b_ts)
        full_hcs_counts = np.sum(
            np.abs(np.diff(full_b_polarity, axis=0)) > 0.01, axis=0
        )
        model._chunk_n_hcs_max = int(np.max(full_hcs_counts)) + 1

    state = None  # will hold the restart state after each chunk
    t_elapsed = 0.0 * u.s
    ideal_elapsed = 0.0 * u.s  # tracks ideal chunk boundaries for splitting

    for ic in range(n_chunks):
        # The first data chunk performs the normal spin-up.  A separate
        # zero-duration spin-up has no output frame from which to restart.
        ideal_remaining = total_simtime - ideal_elapsed
        this_chunk = min(chunk_simtime, ideal_remaining)
        ideal_end = ideal_elapsed + this_chunk

        chunk_start = t_elapsed
        if model.mhd:
            model._mhd_time_offset = chunk_start.to_value(u.s)

        if verbose:
            print(
                f"  chunk {ic + 1}/{n_chunks}: "
                f"t = {chunk_start.to(u.day):.2f} .. "
                f"{ideal_end.to(u.day):.2f}"
            )

        # --- Configure the model for this chunk ---

        if state is not None:
            # Restart from previous chunk — skip spin-up
            model.set_initial_state(state)
        model._set_time_grid(
            simtime=ideal_end - chunk_start,
            buffertime=full_buffertime if state is None else 0 * u.s,
        )

        # Output times on the full run's timeline (the first HUXt chunk already has them)
        dt_half = 0.5 * model.dt
        if ic > 0 or model.compressible:
            if ic == 0:
                mask = full_time_out < ideal_end + dt_half
            else:
                mask = (full_time_out > chunk_start + dt_half) & (
                    full_time_out < ideal_end + dt_half
                )
            chunk_time_out_abs = full_time_out[mask]
            model.nt_out = len(chunk_time_out_abs)
            model.dt_out = full_dt_out
            model.time_out = chunk_time_out_abs - chunk_start

        # Reallocate output grids for this chunk
        model.v_grid = model._zeros_grid(model.kms)
        if model.compressible:
            model.rho_grid = model._zeros_grid(rho_unit)
            model.temp_grid = model._zeros_grid(u.K)
        if model.solver_2d:
            model.vt_grid = model._zeros_grid(model.kms)

        chunk_model_time = model.model_time
        if state is not None and not model.compressible:
            chunk_model_time = chunk_model_time + full_dt_out
        model.model_time = chunk_model_time

        # Slice the full input time series for this chunk
        nt_chunk = len(chunk_model_time)
        nlon = model.nlon

        # Absolute times in the full model_time frame (seconds from run start)
        abs_times = (chunk_model_time + chunk_start).value
        full_mt = full_model_time.value

        # Interpolate full input series onto chunk times
        chunk_input_v = np.zeros((nt_chunk, nlon)) * model.kms
        for j in range(nlon):
            chunk_input_v[:, j] = (
                np.interp(abs_times, full_mt, full_input_v_ts[:, j].value) * model.kms
            )
        model.input_v_ts = chunk_input_v
        model.input_v_ts_flag = True

        if model.track_b and full_input_b_ts is not None:
            chunk_input_b = np.zeros((nt_chunk, nlon))
            for j in range(nlon):
                chunk_input_b[:, j] = np.interp(
                    abs_times, full_mt, full_input_b_ts[:, j]
                )
            model.input_b_ts = chunk_input_b

        if full_input_iscme_ts is not None:
            chunk_input_iscme = np.zeros((nt_chunk, nlon), dtype="int")
            for j in range(nlon):
                chunk_input_iscme[:, j] = np.round(
                    np.interp(
                        abs_times, full_mt, full_input_iscme_ts[:, j].astype(np.float64)
                    )
                ).astype("int")
            model.input_iscme_ts = chunk_input_iscme
            model.input_iscme_ts_flag = True
        else:
            # Cone CMEs still need to be inserted by model.solve().  Marking
            # an empty mask as prescribed causes solve() to skip insertion.
            model.input_iscme_ts_flag = False

        if model.compressible:
            chunk_input_rho = np.zeros((nt_chunk, nlon)) * rho_unit
            chunk_input_temp = np.zeros((nt_chunk, nlon)) * u.K
            for j in range(nlon):
                chunk_input_rho[:, j] = (
                    np.interp(abs_times, full_mt, full_input_rho_ts[:, j].value)
                    * rho_unit
                )
                chunk_input_temp[:, j] = (
                    np.interp(abs_times, full_mt, full_input_temp_ts[:, j].value) * u.K
                )
            model.input_rho_ts = chunk_input_rho
            model.input_temp_ts = chunk_input_temp

        # --- Solve this chunk ---
        # Each chunk has a local time axis, so express cone launch times
        # relative to this chunk while leaving the caller's objects unchanged.
        model._streak_chunk_offset = chunk_start
        # Keep integrating and retaining the raw tracer trajectories in every
        # chunk, but defer the expensive ConeCME.coords materialisation until
        # the complete output timeline has been concatenated below.
        had_defer_tracking = hasattr(model, "_defer_cme_coordinate_tracking")
        previous_defer_tracking = getattr(
            model, "_defer_cme_coordinate_tracking", False
        )
        model._defer_cme_coordinate_tracking = True
        try:
            model.solve([], streak_carr=streak_carr)
        finally:
            if had_defer_tracking:
                model._defer_cme_coordinate_tracking = previous_defer_tracking
            else:
                del model._defer_cme_coordinate_tracking

        # Collect output — offset time_out by elapsed time. The grids are reallocated for each
        # chunk, so they don't need copying.
        if model.nt_out > 0:
            v_chunks.append(model.v_grid.value)
            for key, chunks in mhd_chunks.items():
                chunks.append(getattr(model, key + "_grid").value)
            time_out_chunks.append((model.time_out + chunk_start).copy())
            if model.compressible:
                rho_chunks.append(model.rho_grid.value)
                temp_chunks.append(model.temp_grid.value)
            if model.solver_2d:
                vt_chunks.append(model.vt_grid.value)
            if model.track_b and hasattr(model, "b_grid"):
                b_chunks.append(model.b_grid.copy())
            cme_r_chunks.append(model.cme_particles_r.value.copy())
            cme_v_chunks.append(model.cme_particles_v.value.copy())
            if model.track_b and hasattr(model, "hcs_particles_r"):
                hcs_chunks.append(model.hcs_particles_r.value.copy())
            if model.track_streak and hasattr(model, "streak_particles_r"):
                streak_chunks.append(model.streak_particles_r.value.copy())
                streak_lon_chunks.append(model.streak_lon_r0.copy())

        # Get the final state for restarting the next chunk
        state = model.get_final_state()

        # Track actual elapsed time for chunk boundary placement.
        if model.nt_out > 0:
            t_elapsed = chunk_start + model.time_out[-1].to(u.s)
        ideal_elapsed = ideal_end

    # --- Concatenate all chunks ---
    model.simtime = full_simtime
    model.v_grid = np.concatenate(v_chunks, axis=0) << model.kms
    model.time_out = np.concatenate([t.value for t in time_out_chunks]) * model.dt.unit
    model.nt_out = model.v_grid.shape[0]
    for key, chunks in mhd_chunks.items():
        unit = u.T if key.startswith("b") else model.kms
        setattr(model, key + "_grid", np.concatenate(chunks, axis=0) << unit)
    if model.mhd:
        model._mhd_time_offset = 0.0
    if model.compressible:
        model.rho_grid = np.concatenate(rho_chunks, axis=0) << rho_unit
        model.temp_grid = np.concatenate(temp_chunks, axis=0) << u.K
    if model.solver_2d:
        model.vt_grid = np.concatenate(vt_chunks, axis=0) << model.kms
    if b_chunks:
        model.b_grid = np.concatenate(b_chunks, axis=0)
    if hcs_chunks:
        model.hcs_particles_r = (
            np.concatenate(hcs_chunks, axis=1) * u.dimensionless_unscaled
        )
    if streak_chunks:
        model.streak_particles_r = (
            np.concatenate(streak_chunks, axis=0) * u.dimensionless_unscaled
        )
        model.streak_lon_r0 = np.concatenate(streak_lon_chunks, axis=0)
    if cme_r_chunks:
        model.cme_particles_r = (
            np.concatenate(cme_r_chunks, axis=1) * u.dimensionless_unscaled
        )
        model.cme_particles_v = (
            np.concatenate(cme_v_chunks, axis=1) * u.dimensionless_unscaled
        )
        if full_cmes is not None:
            model.cmes = full_cmes
            if model.track_cmes:
                for cme_num, cme in enumerate(model.cmes):
                    cme._track_(model, cme_num)

    # All time-dependent products must describe the same output timeline.
    # Check this here, before a chunked model can be saved and later fail in
    # analysis or animation with an unrelated-looking indexing exception.
    timeline_lengths = {
        "time_out": len(model.time_out),
        "v_grid": model.v_grid.shape[0],
        "cme_particles_r": model.cme_particles_r.shape[1],
        "cme_particles_v": model.cme_particles_v.shape[1],
    }
    if model.compressible:
        timeline_lengths["rho_grid"] = model.rho_grid.shape[0]
        timeline_lengths["temp_grid"] = model.temp_grid.shape[0]
    if model.solver_2d:
        timeline_lengths["vt_grid"] = model.vt_grid.shape[0]
    if model.track_b:
        timeline_lengths["b_grid"] = model.b_grid.shape[0]
        timeline_lengths["hcs_particles_r"] = model.hcs_particles_r.shape[1]
    if model.track_streak:
        timeline_lengths["streak_particles_r"] = model.streak_particles_r.shape[0]

    inconsistent = {
        name: length
        for name, length in timeline_lengths.items()
        if length != model.nt_out
    }
    if inconsistent:
        lengths = ", ".join(
            f"{name}={length}" for name, length in timeline_lengths.items()
        )
        raise RuntimeError(
            "Chunked solve produced inconsistent output timelines: "
            f"{lengths}. The model has not been saved."
        )

    # Restore the full input time series
    model.input_v_ts = full_input_v_ts
    model.model_time = full_model_time
    model.buffertime = full_buffertime
    if model.track_b and full_input_b_ts is not None:
        model.input_b_ts = full_input_b_ts
    if full_input_iscme_ts is not None:
        model.input_iscme_ts = full_input_iscme_ts
    model.input_iscme_ts_flag = full_input_iscme_ts_flag
    if hasattr(model, "_chunk_n_cme"):
        del model._chunk_n_cme
    if hasattr(model, "_chunk_n_hcs_max"):
        del model._chunk_n_hcs_max
    for attr in (
        "_streak_chunk_offset",
        "_streak_full_duration",
        "_streak_full_buffertime",
        "_streak_nrot",
        "_streak_injection_times",
        "_streak_r_init",
        "_final_streak_r_state",
        "_hcs_r_init",
        "_hcs_count_init",
        "_final_hcs_r_state",
        "_final_hcs_count_state",
    ):
        if hasattr(model, attr):
            delattr(model, attr)
    if model.compressible:
        model.input_rho_ts = full_input_rho_ts
        model.input_temp_ts = full_input_temp_ts

    if verbose:
        print(f"solve_chunked: complete — {model.nt_out} output time steps")

    if save:
        model.save(tag=tag)

    return model


def _compressible_method_from_solver(solver_name):
    """Map public solver names to internal compressible method strings."""
    method_map = {
        "mhd": "mhd-plm-rk2",
        "mhd-pcm": "mhd-pcm-euler",
        "mhd-2d": "mhd-plm-rk2",
        "mhd-3d": "mhd-plm-rk2",
        "hydro": "hllc-plm-rk2",
        "hydro-pui": "hllc-plm-rk2",
        "hydro-pcm": "hllc-pcm",
        "hydro-pcm-pui": "hllc-pcm",
        "hydro-2d": "hllc-plm-rk2",
        "hydro-3d": "hllc-plm-rk2",
    }
    if solver_name not in method_map:
        raise ValueError(f"Solver '{solver_name}' is not a compressible solver.")
    return method_map[solver_name]


def clear_density_temperature_cache(cache_id=None):
    """
    Clear cached lookup data used by get_density_temperature_from_velocity.

    Args:
        cache_id: Optional cache namespace to clear. If None, clears all namespaces.
    """
    if not hasattr(get_density_temperature_from_velocity, "_cache"):
        return

    if cache_id is None:
        get_density_temperature_from_velocity._cache = {}
    else:
        get_density_temperature_from_velocity._cache.pop(cache_id, None)


# ==============================================================================
# Parker Solution Radial Scaling Functions
# ==============================================================================


# JIT-compiled core computation function (defined at module level for caching)
@jit(nopython=True, cache=surf_constants()["numba_cache"])
def _compute_parker_mapping(
    v_from_kms, T_from, n_from, r_from_km, r_to_km, gamma, max_iter=50, tol=1e-12
):
    """
    Core Parker mapping computation (fully vectorized and JIT-compiled).

    All inputs/outputs in SURF standard units:
        v in km/s, T in K, n in cm^-3, r in km

    Physical constants in SI used internally.
    """
    # Physical constants (SI)
    k_B = 1.380649e-23  # J/K
    m_p = 1.67262192e-27  # kg

    # Convert to SI for consistent computation
    v_from_ms = v_from_kms * 1e3  # m/s
    r_from_m = r_from_km * 1e3  # m
    r_to_m = r_to_km * 1e3  # m
    n_from_m3 = n_from * 1e6  # cm^-3 -> m^-3
    rho_from = n_from_m3 * m_p  # kg/m^3

    # Compute Mach number and stagnation conditions at r_from
    p_from = n_from_m3 * k_B * T_from  # Pa
    c_from = np.sqrt(gamma * p_from / rho_from)  # m/s
    M_from = v_from_ms / c_from

    # Stagnation temperature - CONSERVED
    T_t = T_from * (1.0 + (gamma - 1.0) / 2.0 * M_from**2)

    # Get reference area A* from conditions at r_from
    # Using area-Mach relation: A/A* = (1/M) * [(2/(γ+1)) * (1 + (γ-1)/2 * M²)]^((γ+1)/(2(γ-1)))
    a = 2.0 / (gamma + 1.0)
    b = (gamma - 1.0) / 2.0
    c = (gamma + 1.0) / (2.0 * (gamma - 1.0))

    A_from = r_from_m**2
    A_norm_from = (1.0 / M_from) * (a * (1.0 + b * M_from**2)) ** c
    A_star = A_from / A_norm_from

    # Compute area and normalized area at r_to
    A_to = r_to_m**2
    A_norm_to = A_to / A_star

    # Solve for Mach number at r_to using vectorized Newton's method
    n = len(A_norm_to)
    M_to = np.ones(n) * 2.0  # Initial guess

    for _ in range(max_iter):
        # Compute area_mach and its derivative
        term = a * (1.0 + b * M_to**2)
        area = (1.0 / M_to) * term**c
        f = area - A_norm_to

        # Derivative: d/dM[(1/M) * term^c]
        df = -area / M_to + (1.0 / M_to) * c * term ** (c - 1.0) * a * b * 2.0 * M_to

        # Newton update
        M_new = M_to - f / df

        # Check convergence
        if np.max(np.abs(M_new - M_to)) < tol:
            break
        M_to = M_new

    # Compute temperature and velocity at r_to
    T_to = T_t / (1.0 + (gamma - 1.0) / 2.0 * M_to**2)
    c_to = np.sqrt(gamma * k_B * T_to / m_p)  # m/s
    v_to_ms = M_to * c_to
    v_to_kms = v_to_ms / 1e3  # back to km/s

    # Compute density using mass conservation (n * v * r^2 = const)
    n_to = n_from * (r_from_km / r_to_km) ** 2 * (v_from_kms / v_to_kms)  # cm^-3

    return v_to_kms, n_to, T_to


def map_properties_parker(
    velocity, r_from, r_to, density_from, temperature_from, gamma=1.5
):
    """
    Map solar wind parameters between two heliocentric distances using Parker nozzle equations.

    Uses the full Parker nozzle (area-Mach) relation for adiabatic isentropic flow.

    Args:
        velocity: Velocity at r_from. Astropy Quantity in km/s.
        r_from: Initial heliocentric distance. Astropy Quantity with length units.
        r_to: Final heliocentric distance. Astropy Quantity with length units.
        density_from: Number density at r_from. Astropy Quantity in cm^-3.
        temperature_from: Temperature at r_from. Astropy Quantity in K.
        gamma: Adiabatic index (default 1.5 for solar wind)

    Returns:
        tuple: (velocity at r_to [km/s], density at r_to [cm^-3], temperature at r_to [K])
               All returned as astropy Quantities.

    Example:
        >>> v_out = 400 * u.km / u.s
        >>> n_out = 5 * u.cm**-3
        >>> T_out = 1e5 * u.K
        >>> v_in, n_in, T_in = map_properties_parker(v_out, 1*u.au, 0.1*u.au, n_1AU, T_1AU)
    """

    # Extract values in standard units
    v_from_kms = velocity.to(v_unit).value
    T_from = temperature_from.to(u.K).value
    n_from = density_from.to(u.cm**-3).value

    # Convert radii to km for the JIT function
    r_from_km = r_from.to(u.km).value
    r_to_km = r_to.to(u.km).value

    # Check if we have scalar or array input
    is_scalar = np.isscalar(v_from_kms) or (
        hasattr(v_from_kms, "shape") and v_from_kms.shape == ()
    )

    # Convert scalar to array for unified processing
    if is_scalar:
        v_from_kms = np.array([v_from_kms])
    else:
        v_from_kms = np.asarray(v_from_kms)

    # Call the JIT-compiled core function (takes km, km/s, cm^-3, K)
    v_to_kms, n_to, T_to = _compute_parker_mapping(
        v_from_kms, T_from, n_from, r_from_km, r_to_km, gamma
    )

    # Convert back to scalar if input was scalar
    if is_scalar:
        v_to_kms = v_to_kms[0]
        n_to = n_to[0]
        T_to = T_to[0]

    # Return with units
    return v_to_kms * v_unit, n_to * (u.cm**-3), T_to * u.K


def get_omni_lookup_table_at_distance(r_target, lookup_table_path=None, gamma=1.5):
    """
    Map the OMNI 1 AU lookup table to a specified heliocentric distance using Parker nozzle
    equations.

    This function loads a lookup table of velocity, number density, and temperature at 1 AU
    (typically derived from OMNI data) and maps each entry to the requested distance using
    the Parker nozzle solution (map_properties_parker).

    Args:
        r_target: Target heliocentric distance (astropy Quantity with length units, e.g., 0.1*u.au)
        lookup_table_path: Path to the 1 AU lookup table file. If None, looks for
                          'omni_lookup_table_1AU.txt' in the tests directory.
        gamma: Adiabatic index used to map the 1 AU lookup table to the target
               distance. Default is 1.5.

    Returns:
        tuple: (v_array, n_array, T_array) at r_target
               - v_array: Velocities in km/s
               - n_array: Number densities in cm^-3
               - T_array: Temperatures in K

    Example:
        >>> v_01au, n_01au, T_01au = get_omni_lookup_table_at_distance(0.1*u.au)
        >>> v_30Rs, n_30Rs, T_30Rs = get_omni_lookup_table_at_distance(30*solRad)
    """
    # Default path to lookup table
    if lookup_table_path is None:
        module_dir = os.path.dirname(os.path.abspath(__file__))
        lookup_table_path = os.path.join(
            module_dir, "data", "insitu", "omni_lookup_table_1AU.txt"
        )

    if not os.path.exists(lookup_table_path):
        raise FileNotFoundError(
            f"Lookup table not found at {lookup_table_path}. "
            "Please run tests/analyze_omni_relations.py to generate it."
        )

    # Load the 1 AU lookup table
    data = np.loadtxt(lookup_table_path)
    v_1au = data[:, 0]  # km/s
    n_1au = data[:, 1]  # cm^-3
    T_1au = data[:, 2]  # K

    # Reference distance (1 AU)
    r_1au = 1.0 * u.au

    # Map each entry to the target distance
    v_target = np.zeros_like(v_1au)
    n_target = np.zeros_like(n_1au)
    T_target = np.zeros_like(T_1au)

    for i in range(len(v_1au)):
        v_out, n_out, T_out = map_properties_parker(
            v_1au[i] * v_unit,
            r_1au,
            r_target,
            n_1au[i] * (u.cm**-3),
            T_1au[i] * u.K,
            gamma=gamma,
        )

        v_target[i] = v_out.to(v_unit).value
        n_target[i] = n_out.to(u.cm**-3).value
        T_target[i] = T_out.to(u.K).value

    return v_target, n_target, T_target


def get_density_temperature_from_velocity(
    v_value, r_target, gamma=1.5, cache_id="global"
):
    """
    Get density and temperature for a given velocity at a specified radial distance.

    This function generates a lookup table at the target radial distance by mapping
    OMNI empirical relations from 1 AU via the Parker nozzle solution, then interpolates
    the given velocity to compute number density and temperature.

    Uses caching to avoid recomputing the lookup table for the same r_target and gamma, so
    models that share an inner boundary (such as the latitudes of SURF3d) map it once. The
    table depends only on the lookup file, r_target and gamma.

    Args:
        v_value: Solar wind velocity in km/s (scalar or array)
        r_target: Target heliocentric distance in solar radii (scalar)
        gamma: Adiabatic index (default 1.5 for solar wind)
        cache_id: Cache namespace key. Clear a namespace with
                  clear_density_temperature_cache() to force the table to be recomputed.

    Returns:
        n: Number density in cm^-3 (scalar or array matching v_value)
        T: Temperature in K (scalar or array matching v_value)

    Examples:
        >>> n, T = get_density_temperature_from_velocity(400, 30.0)
        >>> n, T = get_density_temperature_from_velocity([350, 400, 450], 30.0)
    """
    # Cache structure:
    #   _cache: {cache_id: {lookup_key: (v_lookup, n_lookup, T_lookup)}}
    if not hasattr(get_density_temperature_from_velocity, "_cache"):
        get_density_temperature_from_velocity._cache = {}

    all_cache = get_density_temperature_from_velocity._cache
    cache = all_cache.setdefault(cache_id, {})

    # Accept either astropy Quantity (distance) or scalar in solar radii.
    if isinstance(r_target, u.Quantity):
        r_target_q = r_target.to(u.solRad)
    else:
        r_target_q = r_target * u.solRad

    lookup_key = (round(float(r_target_q.value), 12), round(float(gamma), 12))

    # Check if we have cached data for this r_target in this cache namespace
    if lookup_key not in cache:
        # Generate lookup table at target distance and cache it
        v_lookup, n_lookup, T_lookup = get_omni_lookup_table_at_distance(
            r_target_q, gamma=gamma
        )
        cache[lookup_key] = (v_lookup, n_lookup, T_lookup)
    else:
        v_lookup, n_lookup, T_lookup = cache[lookup_key]

    # Interpolate to get density and temperature at given velocity
    # Use extrapolation for values outside the lookup table range
    n_interp = np.interp(
        v_value, v_lookup, n_lookup, left=n_lookup[0], right=n_lookup[-1]
    )
    T_interp = np.interp(
        v_value, v_lookup, T_lookup, left=T_lookup[0], right=T_lookup[-1]
    )

    return n_interp, T_interp


def radial_grid(r_min=30.0 * u.solRad, r_max=240.0 * u.solRad, dr=None):
    """
    Define the radial grid of the SURF model. Step size is fixed, but inner and outer boundary may
    be specified.
    Args:
        r_min: The heliocentric distance of the inner radial boundary.
        r_max: The heliocentric distance of the outer radial boundary.
        dr: Radial grid spacing. Uses the legacy SURF default if omitted.
    Returns:
        r: An array of radial coordinates, relative to Sun center, in solar radii.
        dr: The radial grid step value, in solar radii.
        rrel: An array of radial coordinates, relative to the model inner boundary.
        nr: The number of radial grid steps.
    """
    if r_min >= r_max:
        raise ValueError("r_min cannot be less than r_max")

    if r_min < 5.0 * u.solRad:
        raise ValueError("r_min must be greater than 5.0 Rs")

    if dr is None:
        dr = surf_constants()["dr"]
    if dr <= 0 * u.solRad:
        raise ValueError("dr must be positive")
    dr = dr.to(u.solRad)
    r = np.arange(r_min.value, r_max.value + dr.value, dr.value)
    r = r * dr.unit
    nr = r.size
    # acceleration is scaled relative to 30rS
    rrel = r - 30 * u.solRad
    return r, dr, rrel, nr


def longitude_grid(
    lon_out=np.nan * u.rad, lon_start=np.nan * u.rad, lon_stop=np.nan * u.rad, nlon=None
):
    """
    Define the longitude grid of the SURF model.
    Args:
        lon_out: A single output longitude.
        lon_start: The first longitude (in a clockwise sense) of a longitude range, in radians.
        lon_stop: The last longitude (in a clockwise sense) of a longitude range, in radians.
        nlon: Number of equally spaced longitudes. Uses the legacy default if omitted.
    Returns:
        lon: An array of longitude values, or single longitude value, in radians.
        dlon: Spacing of the (regular) longitude grid.
        nlon: Number of longitude values returned.
    """
    # Check the inputs.
    twopi = 2.0 * np.pi
    single_longitude = False
    longitude_range = False
    if np.isfinite(lon_out):
        # Select single longitude only. Check in range
        if (lon_out < 0 * u.rad) | (lon_out > twopi * u.rad):
            lon_out = zerototwopi(lon_out.to("rad").value)
            lon_out = lon_out * u.rad

        single_longitude = True
    elif np.isfinite(lon_start) & np.isfinite(lon_stop):
        # Select a range of longitudes. Check limits in range.
        if (lon_start < 0 * u.rad) | (lon_start > twopi * u.rad):
            lon_start = zerototwopi(lon_start.to("rad").value)
            lon_start = lon_start * u.rad

        if (lon_stop < 0 * u.rad) | (lon_stop > twopi * u.rad):
            lon_stop = zerototwopi(lon_stop.to("rad").value)
            lon_stop = lon_stop * u.rad

        longitude_range = True

    # Form the full longitude grid.
    if nlon is None:
        nlon = surf_constants()["nlon"]
    if not isinstance(nlon, (int, np.integer)) or nlon <= 0:
        raise ValueError("nlon must be a positive integer")
    nlon = int(nlon)
    dlon = twopi / nlon
    lon_min_full = dlon / 2.0
    lon_max_full = twopi - (dlon / 2.0)
    lon, dlon = np.linspace(lon_min_full, lon_max_full, nlon, retstep=True)
    lon = lon * u.rad
    dlon = dlon * u.rad

    # Now get only the selected longitude or range of longitudes
    if single_longitude:
        # Lon out takes precedence over lon_min and lon_max
        id_match = np.argmin(np.abs(lon - lon_out))
        lon = lon[id_match]
        nlon = lon.size

    elif longitude_range:
        # How to do the logic of this?
        # Want clockwise between lon start and lon stop
        if lon_start < lon_stop:
            id_match = (lon >= lon_start) & (lon <= lon_stop)
        elif lon_start > lon_stop:
            id_match = (lon >= lon_start) | (lon <= lon_stop)

        lon = lon[id_match]
        nlon = lon.size

    return lon, dlon, nlon


def latitude_grid(latitude_min=np.nan, latitude_max=np.nan, nlat=None):
    """
    Define the latitude grid of the SURF model. This is constant in sine latitude
    Args:
        latitude_min: The maximum latitude above the equator, in radians
        latitude_max: The minimum latitude below the equator, in radians
        nlat: Number of bins in the full sine-latitude grid. Uses the legacy default if omitted.
    Returns:
        lat: Array of latitude positions between given limits, in radians
        nlat: Number of latitude positions between given limits
    """
    # Check the inputs.
    if latitude_max <= latitude_min:
        raise ValueError("latitude_max must be greater than latitude_min")

    if np.absolute(latitude_max) > (np.pi / 2) * u.rad:
        raise ValueError("latitude_max must be less than or equal to pi/2 radians")

    if np.absolute(latitude_min) > (np.pi / 2) * u.rad:
        raise ValueError("latitude_min must be less than or equal to pi/2 radians")

    # Form the full longitude grid.
    if nlat is None:
        nlat = surf_constants()["nlat"]
    if not isinstance(nlat, (int, np.integer)) or nlat <= 1:
        raise ValueError("nlat must be an integer greater than one")
    nlat = int(nlat)

    dsinlat = 2 / nlat
    sinlat_min_full = -1 + dsinlat / 2.0
    sinlat_max_full = 1 - dsinlat / 2.0
    sinlat, dsinlat = np.linspace(sinlat_min_full, sinlat_max_full, nlat, retstep=True)
    lat = np.arcsin(sinlat) * u.rad

    # Now get only the selected range of latitudes
    id_match = (lat >= latitude_min) & (lat <= latitude_max)
    lat = lat[id_match]
    nlat = lat.size

    return lat, nlat


def time_grid(simtime, dt_scale, dr=None, v_max=None, buffertime=0 * u.s):
    """
    Define the model time step, the model time steps including spin-up, and the output time steps.

    Model time steps are whole multiples of dt, so t = 0 falls exactly on a step. Building them
    with np.arange(-buffertime, ...) accumulates rounding error, which left the t = 0 step slightly
    negative or positive depending on the run configuration and so shifted the output by one step.
    Args:
        simtime: The length of the simulation.
        dt_scale: An integer specifying how frequently model time steps are saved to output.
        dr: Radial grid spacing. Uses the SURF default if omitted.
        v_max: Maximum speed for the CFL condition. Uses the SURF default if omitted.
        buffertime: Length of the spin-up period before t = 0. Rounded down to a whole number of
                    model time steps.
    Returns:
        time_grid_dict: A dictionary of the model time step (dt, dtdr), the spin-up period rounded
                        to whole steps (buffertime), the model time steps from the start of spin-up
                        to the end of the simulation (model_time), and the output time step, count
                        and times (dt_out, nt_out, time_out).
    """
    constants = surf_constants()
    if v_max is None:
        v_max = constants["v_max"]
    if dr is None:
        dr = constants["dr"]
    if v_max <= 0 * v_unit:
        raise ValueError("v_max must be positive")
    if dr <= 0 * u.solRad:
        raise ValueError("dr must be positive")
    dr = dr.to("km")
    dt = (dr / v_max).to("s")
    dtdr = dt / dr

    # Model time steps, from the start of spin-up to the end of the simulation
    n_buffer = int(np.trunc((buffertime / dt).decompose().value))
    n_sim = int(np.ceil((simtime / dt).decompose().value))
    model_time = np.arange(-n_buffer, n_sim + 1) * dt

    nt = np.int32(
        np.floor(simtime.to(dt.unit) / dt)
    )  # number of time steps in the simulation
    dt_out = dt_scale * dt  # time step of the output
    nt_out = np.int32(nt / dt_scale)  # number of time steps in the output
    time_out = np.arange(0, nt_out) * dt_out  # Output time steps

    time_grid_dict = {
        "dt": dt,
        "dtdr": dtdr,
        "buffertime": n_buffer * dt,
        "model_time": model_time,
        "dt_out": dt_out,
        "nt_out": nt_out,
        "time_out": time_out,
    }
    return time_grid_dict


def _setup_dirs_():
    """
    Function to pull out the directories of boundary conditions, ephemeris, and to save figures and
    output data.
    Returns:
        dirs: A dictionary of full paths to SURF directories of code, data, figures, and relevant
              files.
    """

    # Get path of surf.py
    cwd = os.path.abspath(os.path.dirname(__file__))

    dirs = {
        "ephemeris": os.path.join(cwd, "data", "ephemeris", "ephemeris.hdf5"),
        "example_inputs": os.path.join(cwd, "data", "example_inputs"),
        "insitu": os.path.join(cwd, "data", "insitu"),
    }

    # Use appdirs to get platform-specific user data directory
    base_dir = Path(user_data_dir("surf", ""))

    bc_dir = base_dir / "data" / "boundary_conditions"
    bc_dir.mkdir(parents=True, exist_ok=True)
    dirs["boundary_conditions"] = str(bc_dir)

    sim_dir = base_dir / "data" / "surf"
    sim_dir.mkdir(parents=True, exist_ok=True)
    dirs["SURF_data"] = str(sim_dir)

    fig_dir = base_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    dirs["SURF_figures"] = str(fig_dir)

    # The ephemeris is needed by every run. The example_inputs and insitu folders are only needed
    # by the functions that read them, which report a missing file themselves.
    if not os.path.isfile(dirs["ephemeris"]):
        raise FileNotFoundError(
            errno.ENOENT, os.strerror(errno.ENOENT), dirs["ephemeris"]
        )

    return dirs


def zerototwopi(angles):
    """
    Wrap angles into the range 0 to 2pi.
    Args:
        angles: Angles as an astropy Quantity in any angular unit, or as plain numbers (or a
                dimensionless Quantity) in radians.
    Returns:
        angles_out: The wrapped angles, as a Quantity in radians if the input had angular units,
                    otherwise as plain numbers in radians.
    """
    has_angle_unit = (
        isinstance(angles, u.Quantity) and angles.unit.physical_type == "angle"
    )
    if has_angle_unit:
        angles_out = angles.to_value(u.rad)
    elif isinstance(angles, u.Quantity):
        angles_out = angles.to_value(u.dimensionless_unscaled)
    else:
        angles_out = angles

    twopi = 2.0 * np.pi
    a = -np.floor_divide(angles_out, twopi)
    angles_out = angles_out + (a * twopi)

    if has_angle_unit:
        angles_out = angles_out * u.rad
    return angles_out


# ============================================================================
# Compressible Solver Integration
# ============================================================================
def solve_radial_compressible(
    v_bc_kms,
    rho_bc_kgm3,
    T_bc_K,
    model_time,
    time_out,
    r_grid,
    nt_out,
    nr,
    gamma=1.5,
    riemann="hllc-plm-rk2",
    verbose=False,
    num_particles=None,
    particle_injection_rate=None,
    particle_release_rate=None,
    solver_instance=None,
    particle_initial_positions=None,
    v_init_kms=None,
    rho_init_kgm3=None,
    T_init_K=None,
    pui=False,
    mhd_options=None,
    extra_output=None,
):
    """
    Solve 1D radial solar wind expansion using a compressible solver with selectable Riemann solver.

    This function wraps the CompressibleSolver class with proper unit conversions and
    time handling for integration with SURF.

    Parameters
    ----------
    v_bc_kms : array_like
        Time series of inner boundary velocity (km/s), shape (nt_model,)
    rho_bc_kgm3 : array_like
        Time series of inner boundary density (kg/m³), shape (nt_model,)
    T_bc_K : array_like
        Time series of inner boundary temperature (K), shape (nt_model,)
    model_time : array_like
        Full model time grid including spin-up (seconds), shape (nt_model,)
    time_out : array_like
        Output time grid (seconds), shape (nt_out,)
    r_grid : array_like
        Radial grid positions (km), shape (nr,)
    nt_out : int
        Number of output time steps
    nr : int
        Number of radial grid points
    gamma : float, optional
        Adiabatic index (default 1.5)
    riemann : str, optional
        Compressible method string, e.g. 'hllc-plm-rk2' or 'hllc-pcm'.
        Default is 'hllc-plm-rk2'.
    verbose : bool, optional
        Retained for compatibility; the hydro solver runs without terminal output.
    num_particles : dict or None, optional
        Number of test particles in each named group (CME, HCS and streakline groups).
        If None (default), no tracking.
    particle_injection_rate : dict, optional
        Injection times (seconds) for each group's particles, in model_time coordinates.
    particle_release_rate : dict, optional
        Release times (seconds) for each group's particles.
        If None, default to injection times.
    solver_instance : CompressibleSolver, optional
        Pre-initialized solver instance to reuse. If None, a new one is created.
    v_init_kms : ndarray or None, optional
        Initial velocity profile (km/s), shape (nr,).  When provided together
        with *rho_init_kgm3* and *T_init_K*, the solver skips the default
        power-law initialisation and uses these profiles instead.  Used for
        restart/chunked runs.
    rho_init_kgm3 : ndarray or None, optional
        Initial density profile (kg/m³), shape (nr,).
    T_init_K : ndarray or None, optional
        Initial temperature profile (K), shape (nr,).

    Returns
    -------
    v_out : ndarray
        Velocity at output times (km/s), shape (nt_out, nr)
    rho_out : ndarray
        Density at output times (kg/m³), shape (nt_out, nr)
    temp_out : ndarray
        Temperature at output times (K), shape (nt_out, nr)
    particle_data : dict or None
        Particle trajectory data if particles are tracked, otherwise None.
        Contains 'groups' dict with particle positions in km at all times

    Notes
    -----
    - Uses SURF compressible methods based on HLLC with PLM or PCM reconstruction
    - Initializes with Parker nozzle solution for smooth startup
    """
    from surf.surf_solvers import create_solver

    KM_TO_M = 1e3  # m/km

    # Times are already plain arrays (units stripped by caller)
    model_time_seconds = model_time
    time_out_seconds = time_out

    # Convert to SI (m, m/s, kg/m³)
    v_bc_si = v_bc_kms * KM_TO_M  # m/s
    rho_bc_si = rho_bc_kgm3  # already kg/m³

    # Convert initial state to SI if provided
    v_init_si = v_init_kms * KM_TO_M if v_init_kms is not None else None
    rho_init_si = rho_init_kgm3  # already kg/m³ if provided
    T_init_si = T_init_K  # already K if provided
    particle_initial_positions_si = None
    if particle_initial_positions:
        particle_initial_positions_si = {
            name: (np.asarray(positions) * KM_TO_M).tolist()
            for name, positions in particle_initial_positions.items()
        }

    # Convert SURF radial grid to m
    r_grid_m = r_grid * KM_TO_M

    # Create output time grid for solver - include spin-up snapshots
    t_grid_combined, n_spinup = _compressible_output_times(
        model_time_seconds, time_out_seconds, restart=v_init_si is not None
    )

    # Initialize solver with selected method string.
    options = dict(mhd_options or {})
    mhd_init = options.pop("mhd_init", None)
    if solver_instance is None:
        method = riemann

        solver = create_solver(
            r_grid=r_grid_m,
            gamma=gamma,
            method=method,
            cfl=0.5 if method.startswith("mhd") else (0.7 if "plm" in method else 0.8),
            pui=pui,
            verbose=verbose,
            **options,
        )
    else:
        solver = solver_instance

    # Run simulation
    results = solver.solve(
        t_grid=t_grid_combined,
        v_bc=v_bc_si,
        rho_bc=rho_bc_si,
        T_bc=T_bc_K,
        bc_times=model_time_seconds,
        num_particles=num_particles,
        particle_injection_rate=particle_injection_rate,
        particle_release_rate=particle_release_rate,
        particle_initial_positions=particle_initial_positions_si,
        particle_step_times=model_time_seconds,
        v_init=v_init_si,
        rho_init=rho_init_si,
        T_init=T_init_si,
        **({"mhd_init": mhd_init} if riemann.startswith("mhd") else {}),
    )

    # Extract output times (skip spin-up)
    if extra_output is not None and riemann.startswith("mhd"):
        for key in ("br", "bt", "bn"):
            extra_output[key] = results[key][n_spinup:]

    # Skip spin-up snapshots, extract only output times
    v_out_si = results["v"][n_spinup:]
    rho_out_si = results["rho"][n_spinup:]
    temp_out_K = results["T"][n_spinup:]

    # If solver returned fewer points than expected, interpolate
    if v_out_si.shape[0] != nt_out:
        v_interp = np.zeros((nt_out, nr))
        rho_interp = np.zeros((nt_out, nr))
        temp_interp = np.zeros((nt_out, nr))

        # Skip spin-up times to get only output times
        solver_out_times = results["t"][n_spinup:]

        for ir in range(nr):
            v_interp[:, ir] = np.interp(
                time_out_seconds, solver_out_times, v_out_si[:, ir]
            )
            rho_interp[:, ir] = np.interp(
                time_out_seconds, solver_out_times, rho_out_si[:, ir]
            )
            temp_interp[:, ir] = np.interp(
                time_out_seconds, solver_out_times, temp_out_K[:, ir]
            )

        v_out_si = v_interp
        rho_out_si = rho_interp
        temp_out_K = temp_interp

    # Convert to SURF units
    v_out_kms = v_out_si / KM_TO_M  # m/s -> km/s
    rho_out_kgm3 = rho_out_si  # already kg/m³
    temp_out = temp_out_K  # K (no conversion)

    # Extract and convert particle data if present
    particle_data = None
    if "particles" in results:
        particle_data = _tracers_to_km(results["particles"])

    return v_out_kms, rho_out_kgm3, temp_out, particle_data


def _compressible_output_times(model_time, time_out, restart):
    """
    Form the output times of a compressible solver, including snapshots of the spin-up.

    Args:
        model_time: Model times, in s, which start at the beginning of the spin-up.
        time_out: Output times of the model, in s.
        restart: Whether the solver starts from the final state of an earlier run.

    Returns:
        t_grid: The spin-up snapshot times followed by the output times, in s.
        n_spinup: The number of spin-up snapshots.
    """
    spinup_time_seconds = time_out[0] - model_time[0]
    n_spinup_snaps = max(5, int(spinup_time_seconds / 86400))
    spinup_sampled = np.linspace(
        model_time[0], time_out[0], n_spinup_snaps, endpoint=False
    )
    t_grid = np.concatenate([spinup_sampled, time_out])
    if spinup_time_seconds <= 0:
        spinup_sampled = np.array([], dtype=float)
        t_grid = np.asarray(time_out)
    elif restart:
        # A restart already contains a relaxed state. Extra spin-up samples
        # would subdivide its first physical step and change the trajectory,
        # so a chunked run would no longer reproduce a single solve().
        spinup_sampled = np.asarray([model_time[0]])
        t_grid = np.concatenate([spinup_sampled, time_out])
    return t_grid, len(spinup_sampled)


def _tracers_to_km(particle_data_si):
    """
    Convert tracer trajectories from a compressible solver to SURF units.

    Args:
        particle_data_si: Dictionary holding the tracer 'groups' of a solver, in m and m/s.

    Returns:
        particle_data: The same groups, with positions in km and velocities in km/s.
    """
    KM_TO_M = 1e3  # m/km
    particle_data = {"groups": {}}
    for group_name, group_data in particle_data_si["groups"].items():
        # Convert positions from m to km
        r_si = np.asarray(group_data["r"])
        v_si = np.asarray(group_data["v"])
        t_sec = np.asarray(group_data["t"])

        if r_si.size == 0:
            r_km = empty_array
            v_km = empty_array
            t_sec = empty_array
        else:
            r_km = r_si / KM_TO_M
            v_km = v_si / KM_TO_M

        particle_data["groups"][group_name] = {
            "r": r_km,  # km
            "v": v_km,  # km/s
            "t": t_sec,  # seconds
            "t_inject": group_data["t_inject"],  # seconds
            "active": group_data["active"],
            "n_particles": group_data["n_particles"],
        }
        if "lon" in group_data:
            particle_data["groups"][group_name]["lon"] = np.asarray(group_data["lon"])
    return particle_data


def solve_plane_compressible(
    v_bc_kms,
    rho_bc_kgm3,
    T_bc_K,
    model_time,
    time_out,
    r_grid,
    gamma=1.5,
    riemann="hllc-plm-rk2",
    lon=None,
    dlon=None,
    tracers=None,
    v_init_kms=None,
    rho_init_kgm3=None,
    T_init_K=None,
    vt_init_kms=None,
    tracers_2d=False,
    mhd_options=None,
    extra_output=None,
):
    """
    Solve the solar wind in the equatorial plane with the 2D compressible solver.

    This is the counterpart of solve_radial_compressible for the CompressibleSolver2D
    class, and for the MHDSolver2D class, which advance every longitude together and
    allow flow between them. It handles the unit conversions and the spin-up.

    Parameters
    ----------
    v_bc_kms : array
        Inner boundary speed time series in km/s, shape (nt, nlon)
    rho_bc_kgm3 : array
        Inner boundary mass density time series in kg/m³, shape (nt, nlon)
    T_bc_K : array
        Inner boundary temperature time series in Kelvin, shape (nt, nlon)
    model_time : array
        Model time grid in seconds, shape (nt,). Includes the spin-up period.
    time_out : array
        Output time grid in seconds, shape (nt_out,)
    r_grid : array
        Radial grid in km, shape (nr,)
    gamma : float, optional
        Adiabatic index (default: 1.5)
    riemann : str, optional
        Method string of the form 'hllc-{pcm|plm}[-{euler|rk2}]' (default: 'hllc-plm-rk2'),
        or with 'mhd' in place of 'hllc' for the MHD solver
    lon : array, optional
        Longitudes of the solved cells in radians, shape (nlon,). Needed for a limited
        range of longitudes, whose two sides are open boundaries. By default the
        longitudes are equally spaced around 360 degrees.
    dlon : float, optional
        Width of a cell in longitude, in radians. Required with lon.
    tracers : list, optional
        For each longitude, None or the (num_particles, particle_injection_rate,
        particle_release_rate, particle_initial_positions) dictionaries of its tracer
        groups, as for solve_radial_compressible. Positions are in km.
    v_init_kms, rho_init_kgm3, T_init_K, vt_init_kms : array, optional
        Initial speed (km/s), mass density (kg/m³), temperature (K) and tangential speed
        (km/s) for a restart, shape (nr, nlon)
    tracers_2d : bool, optional
        If True, the tracers move through the plane with the plasma and their groups
        include their longitudes, 'lon', in radians. By default each tracer stays on its
        longitude and moves with the radial speed there.
    mhd_options : dict, optional
        For the MHD solver: the inner boundary time series 'br' and 'bn' in tesla, shape
        (nt, nlon), the rotation rate of the Sun 'omega' in rad/s, the 'gravity'
        switch, and optionally the flux function of flux ropes at the corners of the
        cells, 'rope_flux', in T m, shape (nt, 2 * nlon). The MHD solver cannot restart
        from initial fields.
    extra_output : dict, optional
        For the MHD solver, filled with the magnetic field components 'br', 'bt' and 'bn'
        in tesla and the northward speed 'vn' in km/s, each of shape (nt_out, nr, nlon)

    Returns
    -------
    v_out_kms : array
        Speed in km/s, shape (nt_out, nr, nlon)
    rho_out_kgm3 : array
        Mass density in kg/m³, shape (nt_out, nr, nlon)
    temp_out : array
        Temperature in Kelvin, shape (nt_out, nr, nlon)
    vt_out_kms : array
        Tangential speed, positive towards increasing longitude, in km/s, shape
        (nt_out, nr, nlon)
    particle_data : list
        For each longitude, a dictionary holding its tracer 'groups', with positions in km,
        or None if it has no tracers
    """
    from surf.surf_solvers import CompressibleSolver2D

    KM_TO_M = 1e3  # m/km

    # Convert tracer positions to m
    nlon = v_bc_kms.shape[1]
    tracers_si = None
    if tracers is not None:
        tracers_si = []
        for lon_tracers in tracers:
            if lon_tracers is None or lon_tracers[0] is None:
                tracers_si.append(None)
                continue
            num_particles, injection_rate, release_rate, initial_positions = lon_tracers
            initial_positions_si = {
                name: (np.asarray(positions) * KM_TO_M).tolist()
                for name, positions in (initial_positions or {}).items()
            }
            tracers_si.append(
                (num_particles, injection_rate, release_rate, initial_positions_si)
            )

    # Output times for the solver, including spin-up snapshots
    t_grid, n_spinup = _compressible_output_times(
        model_time, time_out, restart=v_init_kms is not None
    )

    parts = riemann.lower().split("-")
    settings = {
        "gamma": gamma,
        "cfl": 0.7 if "plm" in riemann else 0.8,
        "reconstruction": parts[1] if len(parts) > 1 else "plm",
        "time_integration": parts[2] if len(parts) > 2 else "euler",
        "lon": lon,
        "dphi": dlon,
    }
    if mhd_options is None:
        solver = CompressibleSolver2D(r_grid * KM_TO_M, nlon, **settings)
        extra_inputs = {
            "v_init": v_init_kms * KM_TO_M if v_init_kms is not None else None,
            "rho_init": rho_init_kgm3,
            "T_init": T_init_K,
            "vt_init": vt_init_kms * KM_TO_M if vt_init_kms is not None else None,
        }
    else:
        from surf.surf_mhd import MHDSolver2D

        if v_init_kms is not None:
            raise ValueError("The 2D MHD solver cannot yet start from initial fields")
        solver = MHDSolver2D(
            r_grid * KM_TO_M,
            nlon,
            omega=mhd_options["omega"],
            gravity=mhd_options["gravity"],
            **settings,
        )
        extra_inputs = {
            "br_bc": mhd_options["br"],
            "bn_bc": mhd_options["bn"],
            "rope_flux": mhd_options.get("rope_flux"),
        }
    results = solver.solve(
        t_grid=t_grid,
        v_bc=v_bc_kms * KM_TO_M,
        rho_bc=rho_bc_kgm3,
        T_bc=T_bc_K,
        bc_times=model_time,
        tracers=tracers_si,
        particle_step_times=model_time,
        n_skip=n_spinup,
        tracers_2d=tracers_2d,
        **extra_inputs,
    )
    if mhd_options is not None and extra_output is not None:
        for key in ("br", "bt", "bn"):
            extra_output[key] = results[key]
        extra_output["vn"] = results["vn"]
        extra_output["vn"] /= KM_TO_M

    # Convert to SURF units in place, as these arrays are large
    v_out_kms = results["v"]
    v_out_kms /= KM_TO_M
    vt_out_kms = results["vt"]
    vt_out_kms /= KM_TO_M
    particle_data = [
        _tracers_to_km(lon_particles) if lon_particles is not None else None
        for lon_particles in results["particles"]
    ]

    return v_out_kms, results["rho"], results["T"], vt_out_kms, particle_data


def solve_volume_compressible(
    v_bc_kms,
    rho_bc_kgm3,
    T_bc_K,
    model_time,
    time_out,
    r_grid,
    lat_edges,
    gamma=1.5,
    riemann="hllc-plm-rk2",
    lon=None,
    dlon=None,
    tracers=None,
    mhd_options=None,
    extra_output=None,
):
    """Solve the 3D (radius, longitude, latitude) compressible equations.

    The longitudes and latitudes are advanced together, so plasma can flow between them.
    The frame is inertial. The inner boundary is the same as that of the 1D solvers.

    Parameters
    ----------
    v_bc_kms : ndarray
        Inner-boundary radial speed, in km/s, with shape (len(model_time), nlat, nlon).
    rho_bc_kgm3 : ndarray
        Inner-boundary density, in kg/m^3, with the same shape.
    T_bc_K : ndarray
        Inner-boundary temperature, in K, with the same shape.
    model_time : ndarray
        Model times of the inner boundary samples, in s.
    time_out : ndarray
        Output times, in s.
    r_grid : ndarray
        Radial cell centres, in km.
    lat_edges : ndarray
        Latitudes of the edges of the latitude bins, in rad, from south to north. The
        two outermost edges are open boundaries.
    gamma : float, optional
        Adiabatic index.
    riemann : str, optional
        Solver configuration: ``'hllc-pcm'``, ``'hllc-plm'`` or ``'hllc-plm-rk2'``, or
        ``'mhd-plm-rk2'`` with ``mhd_options``.
    lon : ndarray, optional
        Longitude of each column, in rad, for a limited range of longitudes. The
        default is for the columns to be equally spaced around 360 degrees.
    dlon : float, optional
        Cell width in longitude, in rad. Required with ``lon``.
    tracers : list, optional
        Tracers of each column: one list per latitude, of one entry per longitude, each
        None or the tuple (num_particles, injection_times, release_times,
        initial_positions), with positions in km. Each tracer moves out along its own
        column, as in the radial solvers, and is moved at the model times.
    mhd_options : dict, optional
        For the MHD solver: the inner-boundary Br in T, with the shape of ``v_bc_kms``,
        the rotation rate of the Sun in rad/s (``omega``), the ``gravity`` switch and
        the Gold-Hoyle flux ropes (``ropes``) as :class:`MHDSolver3D` takes them.
    extra_output : dict, optional
        Filled with the magnetic field ``br``, ``bt`` and ``bn`` in T, with the shape of
        the outputs, when the solver is MHD.

    Returns
    -------
    tuple
        The radial speed in km/s, density in kg/m^3, temperature in K, and the speeds
        towards increasing longitude and towards the north in km/s, each with shape
        (nlat, len(time_out), len(r_grid), nlon); and the tracers of each column, one
        list per latitude of one entry per longitude, each None or a dictionary holding
        its tracer 'groups', with positions in km.
    """
    from surf.surf_mhd import MHDSolver3D
    from surf.surf_solvers import CompressibleSolver3D

    KM_TO_M = 1e3  # m/km

    # Output times for the solver, including spin-up snapshots
    t_grid, n_spinup = _compressible_output_times(model_time, time_out, restart=False)

    parts = riemann.lower().split("-")
    settings = {
        "gamma": gamma,
        "cfl": 0.7 if "plm" in riemann else 0.8,
        "reconstruction": parts[1] if len(parts) > 1 else "plm",
        "time_integration": parts[2] if len(parts) > 2 else "euler",
        "lon": lon,
        "dphi": dlon,
    }
    grid = (r_grid * KM_TO_M, lat_edges, v_bc_kms.shape[2])
    tracers_si = None
    if tracers is not None:
        tracers_si = [
            [
                None
                if spec is None or spec[0] is None
                else (
                    *spec[:3],
                    {
                        name: (np.asarray(positions) * KM_TO_M).tolist()
                        for name, positions in (spec[3] or {}).items()
                    },
                )
                for spec in row
            ]
            for row in tracers
        ]
    boundary = {
        "t_grid": t_grid,
        "v_bc": v_bc_kms * KM_TO_M,
        "rho_bc": rho_bc_kgm3,
        "T_bc": T_bc_K,
        "bc_times": model_time,
        "tracers": tracers_si,
        "particle_step_times": model_time,
        "n_skip": n_spinup,
    }
    if mhd_options is None:
        results = CompressibleSolver3D(*grid, **settings).solve(**boundary)
    else:
        solver = MHDSolver3D(
            *grid,
            omega=mhd_options["omega"],
            gravity=mhd_options["gravity"],
            **settings,
        )
        results = solver.solve(
            **boundary, br_bc=mhd_options["br"], ropes=mhd_options.get("ropes")
        )
        if extra_output is not None:
            for key in ("br", "bt", "bn"):
                extra_output[key] = results[key]

    # Convert to SURF units in place, as these arrays are large
    for key in ("v", "vt", "vn"):
        results[key] /= KM_TO_M
    particles = [
        [_tracers_to_km(column) if column is not None else None for column in row]
        for row in results["particles"]
    ]

    return (
        results["v"],
        results["rho"],
        results["T"],
        results["vt"],
        results["vn"],
        particles,
    )


@jit(nopython=True, nogil=True, cache=surf_constants()["numba_cache"])
def solve_radial(
    vinput,
    binput,
    iscmeinput,
    model_time,
    rrel,
    params,
    n_cme,
    n_hcs_max,
    streak_times,
    v_init=None,
    cme_r_init=None,
    cme_v_init=None,
    hcs_r_init=None,
    hcs_count_init=0,
    streak_r_init=None,
):
    """
    Solve the radial profile as a function of time (including spinup), and
    return radial profile at specified output timesteps.
    Tracks CME fronts as test particles.
    Args:
        vinput: Timeseries of inner boundary solar wind speeds.
        binput: Timeseries of inner boundary radial magnetic field.
        iscmeinput: Timeseries of in/out of a CME at the inner boundary.
        model_time: Array of model timesteps.
        rrel: Array of model radial coordinates relative to 30rS.
        params: Array of SURF parameters.
        n_cme: Number of CMEs in the whole model run (not nec this longitude).
        n_hcs_max: Maximum number of HCS crossings at any longitude
        streak_times: time indices of streak foot points to track
        v_init: Optional initial radial velocity profile (km/s), shape (nr,).
                When provided, the solver uses this instead of the default 400 km/s
                initialisation, allowing restart from a previous run's final state
                without requiring spin-up.
        cme_r_init, cme_v_init, hcs_r_init, hcs_count_init, streak_r_init: Optional tracer
                state from a previous run's final state, for restarts.
    Returns:
        v_grid: Array of radial solar wind speed profile as function of time.
        cme_particles_r: Array of CME tracer particle positions as function of time.
        cme_particles_v: Array of CME tracer particle speeds as a function of time.
        hcs_particles: Array of HCS tracer particle positions as a function of time.
        streak_particles: Array of streakline particle positions as a function of time.
        v, r_cmeparticles, v_cmeparticles, hcs_r, hcs_count, streak_r: The final speed
                profile and tracer state, for restarting a following run.
    """

    # unpack the SURF params
    dtdr = params[0]
    alpha = params[1]
    r_accel = params[2]
    dt_scale = np.int32(params[3])
    nt_out = np.int32(params[4])
    nr = np.int32(params[5])
    r_boundary = params[7]
    pui = bool(params[10]) if len(params) > 10 else False

    # Compute the radial grid for the test particles
    rgrid = (
        rrel - rrel[0]
    ) * 695700.0 + r_boundary  # Can't use astropy.units because numba
    dr = rgrid[1] - rgrid[0]
    dt = dtdr * dr

    # Preallocate space for solutions
    v_grid = np.zeros((nt_out, nr))
    cme_particles_r = np.zeros((n_cme, nt_out, 2)) * np.nan
    cme_particles_v = np.zeros((n_cme, nt_out, 2)) * np.nan

    # Check if CMEs need to be tracked.
    do_cme = 0
    if n_cme > 0 and (np.any(iscmeinput > 0) or cme_r_init is not None):
        do_cme = 1

    # Check if HCS needs to be tracked.
    hcs_particles = np.zeros((n_hcs_max, nt_out, 2)) * np.nan

    # see if there are any streaklines to be traced
    do_streak = False
    if not (np.isnan(streak_times)).all() or streak_r_init is not None:
        do_streak = True
        n_streaks = len(streak_times[:, 0, 0])
        n_rots = len(streak_times[0, :, 0])

        streak_particles = np.ones((nt_out, n_streaks, n_rots)) * np.nan
        r_streakparticles = (
            streak_r_init.copy()
            if streak_r_init is not None
            else np.ones((n_streaks, n_rots)) * np.nan
        )
    else:
        streak_particles = np.ones((1, 1, 1)) * np.nan

    iter_count = 0
    t_out = 0
    hcs_count = hcs_count_init
    hcs_count_out = hcs_count_init

    for t, time in enumerate(model_time):
        # Get the initial condition, which will update in the loop,
        # and snapshots saved to output at right steps.
        if t == 0:
            if v_init is not None:
                v = v_init.copy()
            else:
                v = np.ones(nr) * 400
            r_cmeparticles = (
                cme_r_init.copy()
                if cme_r_init is not None
                else np.ones((n_cme, 2)) * np.nan
            )
            v_cmeparticles = (
                cme_v_init.copy()
                if cme_v_init is not None
                else np.ones((n_cme, 2)) * np.nan
            )
            r_hcsparticles = (
                hcs_r_init.copy()
                if hcs_r_init is not None
                else np.ones((n_hcs_max, 2)) * np.nan
            )

        # Update the inner boundary conditions
        v[0] = vinput[t]

        # see if there's an HCS crossing to be inserted at the boundary
        if t > 0:
            if binput[t] - binput[t - 1] > 0 and hcs_count < n_hcs_max:
                r_hcsparticles[hcs_count, 0] = r_boundary
                r_hcsparticles[hcs_count, 1] = 1
                hcs_count = hcs_count + 1

            elif binput[t] - binput[t - 1] < 0 and hcs_count < n_hcs_max:
                r_hcsparticles[hcs_count, 0] = r_boundary
                r_hcsparticles[hcs_count, 1] = -1
                hcs_count = hcs_count + 1

        # see if there's a new streakline to track and if so, insert at boundary
        if do_streak:
            for istreak in range(n_streaks):
                for irot in range(n_rots):
                    if t == streak_times[istreak, irot, 0]:
                        # add a particle in
                        r_streakparticles[istreak, irot] = r_boundary

        # Compute boundary speed of each CME at this time.
        if time > 0 and do_cme == 1:
            for n in range(n_cme):
                # Check if this point is within the cone CME
                if iscmeinput[t] > 0:
                    thiscme = iscmeinput[t] - 1

                    # If the leading edge test particle doesn't exist, add it
                    if np.isnan(r_cmeparticles[thiscme, 0]):
                        r_cmeparticles[thiscme, 0] = r_boundary
                        v_cmeparticles[thiscme, 0] = v[0]

                    # Hold the CME trailing edge test particle at the inner boundary
                    # Until if condition breaks
                    r_cmeparticles[thiscme, 1] = r_boundary
                    v_cmeparticles[thiscme, 1] = v[0]

        # Update all fields for the given longitude
        u_up = v[1:].copy()
        u_dn = v[:-1].copy()

        # Do a single model time step
        # Solver dispatch: select numerical method based on solver parameter

        if pui:
            u_up_next = _upwind_step_pui_(u_up, u_dn, dtdr, alpha, r_accel, rrel, rgrid)
        else:
            u_up_next = _upwind_step_(u_up, u_dn, dtdr, alpha, r_accel, rrel)

        # Save the updated time step (direct assignment, no copy needed)
        v[1:] = u_up_next

        # Move the CME test particles forward
        if (t > 0 or cme_r_init is not None) and do_cme:
            for n in range(n_cme):  # loop over each CME
                for bound in range(2):  # loop over front and rear boundaries
                    if not np.isnan(r_cmeparticles[n, bound]):
                        # Linearly interpolate the speed
                        v_test = np.interp(r_cmeparticles[n, bound] - dr / 2, rgrid, v)

                        # Advance the test particle
                        r_cmeparticles[n, bound] = (
                            r_cmeparticles[n, bound] + v_test * dt
                        )
                        v_cmeparticles[n, bound] = v_test

                # If the leading edge is past the outer boundary, clamp it at the outer boundary
                r_cmeparticles[n, 0] = min(r_cmeparticles[n, 0], rgrid[-1])

                # If the trailing edge is past the outer boundary, clamp it at the outer
                # boundary. This prevents CME contours from being corrupted in plots
                r_cmeparticles[n, 1] = min(r_cmeparticles[n, 1], rgrid[-1])

        # Move the HCS test particles forward
        if t > 0 or hcs_r_init is not None:
            for n in range(n_hcs_max):  # loop over each HCS
                if not np.isnan(r_hcsparticles[n, 0]):
                    # Linearly interpolate the speed
                    v_test = np.interp(r_hcsparticles[n, 0] - dr / 2, rgrid, v)

                    # Advance the test particle
                    r_hcsparticles[n, 0] = r_hcsparticles[n, 0] + v_test * dt

                if r_hcsparticles[n, 0] > rgrid[-1]:
                    # If the leading edge is past the outer boundary, delete
                    r_hcsparticles[n, 0] = np.nan

        # move the streak line particles forward
        if (
            t > 0 or (streak_r_init is not None and np.any(~np.isnan(streak_r_init)))
        ) and do_streak:
            for istreak in range(n_streaks):
                for irot in range(n_rots):
                    if not np.isnan(r_streakparticles[istreak, irot]):
                        # Linearly interpolate the speed
                        v_test = np.interp(
                            r_streakparticles[istreak, irot] - dr / 2, rgrid, v
                        )

                        # Advance the test particle
                        r_streakparticles[istreak, irot] = (
                            r_streakparticles[istreak, irot] + v_test * dt
                        )

                    if r_streakparticles[istreak, irot] > rgrid[-1]:
                        # If the leading edge is past the outer boundary, delete
                        r_streakparticles[istreak, irot] = np.nan

        # Save this frame to output if it is an output time step
        if time >= 0:
            iter_count = iter_count + 1
            if iter_count == dt_scale and t_out <= nt_out - 1:
                v_grid[t_out, :] = v.copy()
                cme_particles_r[:, t_out, :] = r_cmeparticles.copy()
                cme_particles_v[:, t_out, :] = v_cmeparticles.copy()
                hcs_particles[:, t_out, :] = r_hcsparticles.copy()
                hcs_count_out = hcs_count
                if do_streak:
                    streak_particles[t_out, :, :] = r_streakparticles.copy()

                t_out = t_out + 1
                iter_count = 0

    return (
        v_grid,
        cme_particles_r,
        cme_particles_v,
        hcs_particles,
        streak_particles,
        v,
        r_cmeparticles,
        v_cmeparticles,
        hcs_particles[:, -1, :].copy(),
        hcs_count_out,
        (streak_particles[-1].copy() if do_streak and nt_out > 0 else np.empty((0, 0))),
    )


@jit(nopython=True, cache=surf_constants()["numba_cache"])
def add_cmes_to_input_series(
    vinput,
    model_time,
    lon,
    r_boundary,
    cme_params,
    latitude,
    rhoinput=None,
    tempinput=None,
    compressible=False,
):
    """
    Add CMEs to the model input time series
    Args:
        vinput: Timeseries of inner boundary solar wind speeds.
        model_time: Array of model timesteps
        lon: The longitude of this radial
        r_boundary: The SURF inner boundary in rS
        cme_params: Array of ConeCME parameters to include in the solution. One row for each CME,
                    with columns as required by _is_in_cone_cme_boundary_expanding_
        latitude: Latitude (from the equator) of the SURF plane
        rhoinput: Timeseries of inner boundary density (optional, for compressible solver)
        tempinput: Timeseries of inner boundary temperature (optional, for compressible solver)
        compressible: Boolean flag indicating if compressible solver is being used
    Returns:
        v: vinput with CME speeds added
        isincme: Boolean time series of CME occurrence at inner boundary
        rho: rhoinput with CME densities added (if compressible=True)
        temp: tempinput with CME temperatures added (if compressible=True)
    """

    n_cme = cme_params.shape[0]
    v = vinput.copy()
    isincme = v * 0

    # Initialize density and temperature outputs (plain arrays without units)
    if compressible and rhoinput is not None:
        rho = rhoinput.copy()
    else:
        rho = None

    if compressible and tempinput is not None:
        temp = tempinput.copy()
    else:
        temp = None

    for t, time in enumerate(model_time):
        # Compute boundary speed of each CME at this time.
        # Set boundary to the maximum CME speed at this time.
        if time > 0:
            v_update_cme = np.zeros(n_cme) * np.nan
            rho_update_cme = np.zeros(n_cme) * np.nan
            temp_update_cme = np.zeros(n_cme) * np.nan

            for n in range(n_cme):
                cme = cme_params[n, :]
                cme_expansion = cme[9]
                profile_flag = cme[14]  # 0 = square, 1 = sinusoidal

                # Check if this point is within the cone CME
                iscme, dist_from_nose = _is_in_cme_boundary_(
                    r_boundary, lon, latitude, time, cme
                )
                if iscme:
                    # Get the unmodified boundary values at this time.
                    v_ambient = vinput[t]
                    rho_ambient_val = 0.0
                    temp_ambient_val = 0.0

                    if compressible:
                        if rhoinput is not None:
                            rho_ambient_val = rhoinput[t]
                        if tempinput is not None:
                            temp_ambient_val = tempinput[t]

                    # Compute modulation factor based on profile type
                    if profile_flag > 0.5:  # sinusoidal profile
                        # Use sine function: 0 at edges (dist=0 or dist=1), 1 at center (dist=0.5)
                        # sin(pi * dist_from_nose) gives: 0 at dist=0, 1 at dist=0.5, 0 at dist=1
                        modulation = np.sin(np.pi * dist_from_nose)
                    else:  # square profile (default)
                        modulation = 1.0

                    # Apply velocity profile
                    if cme_expansion:
                        # use Owens2005 empirical relations
                        v_cme = cme[4] * (1 - dist_from_nose) + 200 * dist_from_nose
                    else:
                        v_cme = cme[4]

                    # Interpolate between ambient and CME value using modulation
                    v_update_cme[n] = v_ambient + modulation * (v_cme - v_ambient)

                    # Add CME density and temperature if compressible
                    if compressible:
                        # CME density is at index 12, temperature at index 13 in cme_params
                        rho_cme = cme[12]
                        temp_cme = cme[13]

                        # Apply modulation to density and temperature as well
                        rho_update_cme[n] = rho_ambient_val + modulation * (
                            rho_cme - rho_ambient_val
                        )
                        temp_update_cme[n] = temp_ambient_val + modulation * (
                            temp_cme - temp_ambient_val
                        )

                    # record the CME number
                    isincme[t] = n + 1

            # Find the index of the largest non-NaN CME velocity.
            id_max = -1
            v_max = -np.inf

            for i in range(v_update_cme.size):
                candidate = v_update_cme[i]
                if not np.isnan(candidate) and (id_max == -1 or candidate > v_max):
                    id_max = i
                    v_max = candidate

            # A CME update exists.
            if id_max != -1:
                v[t] = v_update_cme[id_max]

                if compressible and rho is not None:
                    if np.isfinite(rho_update_cme[id_max]):
                        rho[t] = rho_update_cme[id_max]
                    else:
                        raise ValueError("Cannot set CME density in time series as is nan")

                if compressible and temp is not None:
                    if np.isfinite(temp_update_cme[id_max]):
                        temp[t] = temp_update_cme[id_max]
                    else:
                        raise ValueError("Cannot set CME temperature in time series as is nan")

    return v, isincme, rho, temp


@jit(nopython=True, cache=surf_constants()["numba_cache"])
def _upwind_step_(v_up, v_dn, dtdr, alpha, r_accel, rrel):
    """
    Compute the next step in the upwind scheme of Burgers equation with added acceleration of the
    solar wind.
    Args:
        v_up: A numpy array of the upwind radial values. Units of km/s.
        v_dn: A numpy array of the downwind radial values. Units of km/s.
        dtdr: Ratio of SURF time step and radial grid step. Units of s/km.
        alpha: Scale parameter for residual Solar wind acceleration.
        r_accel: Spatial scale parameter of residual solar wind acceleration. Units of km.
        rrel: The model radial grid relative to the radial inner boundary coordinate. Units of km.
    Returns:
         v_up_next: The upwind values at the next time step, numpy array with units of km/s.
    """

    # Arguments for computing the acceleration factor
    accel_arg = -rrel[:-1] / r_accel
    accel_arg_p = -rrel[1:] / r_accel

    # Get estimate of next time step
    v_up_next = v_up - dtdr * v_up * (v_up - v_dn)
    # Compute the probable speed at 30rS from the observed speed at r
    v_source = v_dn / (1.0 + alpha * (1.0 - np.exp(accel_arg)))
    # Then compute the speed gain between r and r+dr
    v_diff = alpha * v_source * (np.exp(accel_arg) - np.exp(accel_arg_p))
    # Add the residual acceleration over this grid cell
    v_up_next = v_up_next + (v_dn * dtdr * v_diff)

    return v_up_next


@jit(nopython=True)
def _upwind_step_pui_(v_up, v_dn, dtdr, alpha, r_accel, rrel, rgrid):
    """Advance HUXt with observation-calibrated PUI deceleration from 1 AU.

    Elliott et al. (2026, ApJ 1001, 55) find a mean simulated slowdown of
    0.27 percent per AU, reaching about 13--15 percent at 50--58.5 AU.
    """
    au_km = 1.496e8
    reference_radius_km = au_km
    slowdown_per_au = 0.0027

    v_up_next = _upwind_step_(v_up, v_dn, dtdr, alpha, r_accel, rrel)
    dt = dtdr * (rgrid[1] - rgrid[0])
    for i in range(len(v_up_next)):
        radius_km = rgrid[i + 1]
        if radius_km > reference_radius_km:
            distance_au = (radius_km - reference_radius_km) / au_km
            trend = max(1.0 - slowdown_per_au * distance_au, 1e-6)
            # Apply only the slowdown accumulated over the distance travelled
            # during this timestep.  Applying a whole radial-cell ratio here
            # over-counts the source by approximately the inverse CFL number.
            travelled_au = abs(v_up_next[i]) * dt / au_km
            trend_next = max(trend - slowdown_per_au * travelled_au, 1e-6)
            v_up_next[i] *= trend_next / trend
    return v_up_next


@jit(nopython=True, cache=surf_constants()["numba_cache"])
def _is_in_cme_boundary_(r_boundary, lon, lat, time, cme_params):
    """
    Check whether a given lat, lon point on the inner boundary is within a given CME.
    Returns the fraction of the distance between nose and tail, which can be used to
    produce a declining speed profile mimicking expansion
    Args:
        r_boundary: Height of model inner boundary.
        lon: A HEEQ latitude, in radians.
        lat: A HEEQ longitude, in radians.
        time: Model time step, in seconds
        cme_params: An array containing the cme parameters
    Returns:
         isincme: Boolean, True if coordinate is on or inside the CME domain.
         dist_from_nose: Float, fractional distance from nose to tail.
    """

    cme_t_launch = cme_params[0]
    cme_lon = cme_params[1]
    cme_lat = cme_params[2]
    cme_v = cme_params[4]
    cme_radius = cme_params[6]  # the physical width at the inner boundary
    cme_thickness = cme_params[7]
    cme_fixed_duration = cme_params[10]
    fixed_duration = cme_params[11]

    # change the cme speed so that it produces the correct pulse duration
    if cme_fixed_duration:
        cme_v = (cme_radius * 2 + cme_thickness) / fixed_duration

    isincme = False
    dist_from_nose = 0.0

    # Compute y, the height of CME nose above the surface
    y = cme_v * (time - cme_t_launch)

    # compute x, the radius of the cme currently threading the inner boundary
    if (y >= 0) & (y < cme_radius):
        # this is the front hemisphere of the spherical CME
        x = np.sqrt(
            y * (2 * cme_radius - y)
        )  # compute x, the longitude to nose distance
    elif (y >= (cme_radius + cme_thickness)) & (y <= (2 * cme_radius + cme_thickness)):
        # this is the back hemisphere of the spherical CME
        y = y - cme_thickness
        x = np.sqrt(y * (2 * cme_radius - y))
    elif (cme_thickness > 0) & (y >= cme_radius) & (y <= (cme_radius + cme_thickness)):
        # this is the "mass" between the hemispheres
        x = cme_radius
    else:
        # the CME is not threading the inner boundary
        return False, dist_from_nose

    # convert x back to an angular width
    ang_width = np.arctan(x / r_boundary)

    # compute the angle between the given point and the CME centre
    delta_long = lon - cme_lon
    # Calculate the central angle between the reference point and the cme centroid
    # using the spherical law of cosines
    central_angle = np.arccos(
        np.sin(lat) * np.sin(cme_lat)
        + np.cos(lat) * np.cos(cme_lat) * np.cos(delta_long)
    )

    if central_angle <= ang_width:
        isincme = True
        # also compute the fractional distance from nose to tail
        r_of_nose = cme_v * (time - cme_t_launch)
        nose_to_tail_r = 2 * cme_radius + cme_thickness
        dist_from_nose = r_of_nose / nose_to_tail_r

    return isincme, dist_from_nose


def load_SURF_run(filepath):
    """
    Load in data from a saved SURF run. If Br fields are not saved, pads with
    NaN to avoid conflicts with other SURF routines.
    Args:
        filepath: The full path to a HDF5 file containing the output from SURF.save()
    Returns:
        model: An instance of SURF containing loaded results.
        cme_list: A list of instances of ConeCME
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), filepath)

    # Parse each unit string once; the CME coordinates repeat the same few units many times.
    unit = functools.lru_cache(maxsize=None)(u.Unit)

    with h5py.File(filepath, "r") as data:
        cr_num = np.int32(data["cr_num"])
        cr_lon_init = data["cr_lon_init"][()] * unit(data["cr_lon_init"].attrs["unit"])
        simtime = data["simtime"][()] * unit(data["simtime"].attrs["unit"])
        simtime = simtime.to(u.day)
        dt_scale = data["dt_scale"][()]
        v_boundary = data["_v_boundary_init_"][()] * unit(
            data["_v_boundary_init_"].attrs["unit"]
        )
        r = data["r"][()] * unit(data["r"].attrs["unit"])
        dr = data["dr"][()] * unit(data["dr"].attrs["unit"])
        v_max = data["v_max"][()] * unit(data["v_max"].attrs["unit"])
        lon = data["lon"][()] * unit(data["lon"].attrs["unit"])
        lat = data["latitude"][()] * unit(data["latitude"].attrs["unit"])
        nlon = lon.size
        if "nlon_full" in data:
            nlon_full = int(data["nlon_full"][()])
        elif "nlong" in data:
            nlon_full = int(data["nlong"][()])
        else:
            nlon_full = len(v_boundary)
        frame = data["frame"][()].decode("utf-8")
        track_cmes = bool(data["track_cmes"][()])
        track_b = bool(data["track_b"][()])
        track_streak = bool(data["track_streak"][()])

        # Load compressible flag if it exists (for backward compatibility with older saved files)
        compressible = (
            bool(data["compressible"][()]) if "compressible" in data else False
        )

        # Load solver if it exists (for backward compatibility with older saved files)
        loaded_solver = (
            data["solver"][()].decode("utf-8") if "solver" in data else "huxt"
        )
        legacy_solver_map = {
            "upwind": "huxt",
            "hllc": "hydro",
            "hllc-plm-rk2": "hydro",
            "hllc-pcm": "hydro-pcm",
            "cgf": "hydro",
        }
        solver = legacy_solver_map.get(loaded_solver, loaded_solver)
        gamma = float(data["gamma"][()]) if "gamma" in data else 1.5

        if track_b:
            b_boundary = data["_b_boundary_init_"][()]
            b_boundary_lons = data["b_boundary_lons"][()] * unit(
                data["b_boundary_lons"].attrs["unit"]
            )

        # Load compressible boundaries if they exist (for backward compatibility with older files)
        if compressible:
            if "_rho_boundary_init_" in data:
                rho_boundary = data["_rho_boundary_init_"][()]
                rho_boundary_lons = data["rho_boundary_lons"][()] * unit(
                    data["rho_boundary_lons"].attrs["unit"]
                )
            else:
                rho_boundary = np.nan

            if "_temp_boundary_init_" in data:
                temp_boundary = data["_temp_boundary_init_"][()]
                temp_boundary_lons = data["temp_boundary_lons"][()] * unit(
                    data["temp_boundary_lons"].attrs["unit"]
                )
            else:
                temp_boundary = np.nan

        # Create the model class
        # Build kwargs for constructor based on what's available
        constructor_kwargs = {
            "v_boundary": v_boundary,
            "cr_num": cr_num,
            "cr_lon_init": cr_lon_init,
            "r_min": r.min(),
            "r_max": r.max(),
            "simtime": simtime,
            "dt_scale": dt_scale,
            "latitude": lat,
            "frame": frame,
            "track_cmes": track_cmes,
            "solver": solver,
            "gamma": gamma,
            "nlon": nlon_full,
            "dr": dr,
            "v_max": v_max,
        }
        if solver in ("mhd", "mhd-pcm", "mhd-2d", "mhd-3d"):
            constructor_kwargs["mhd_boundary"] = {
                key: dataset[()] for key, dataset in data["mhd_boundary"].items()
            }
            constructor_kwargs["mhd_gravity"] = bool(data["mhd_gravity"][()])
        if "tracers_2d" in data:
            constructor_kwargs["tracers_2d"] = bool(data["tracers_2d"][()])

        if track_b:
            constructor_kwargs["b_boundary"] = b_boundary

        if compressible:
            # Note: compressible boundaries are provided but model doesn't have a compressible flag
            # They will be handled after model creation
            if "rho_boundary" in locals():
                constructor_kwargs["rho_boundary"] = rho_boundary
            if "temp_boundary" in locals():
                constructor_kwargs["temp_boundary"] = temp_boundary

        if nlon == 1:
            constructor_kwargs["lon_out"] = lon
            model = SURF(**constructor_kwargs)
        elif nlon > 1:
            constructor_kwargs["lon_start"] = lon.min()
            constructor_kwargs["lon_stop"] = lon.max()
            model = SURF(**constructor_kwargs)

        # Reset the longitudes, as when onlyt a wedge is simulated, it gets confused.
        model.lon = lon
        model.nlon = nlon

        model.v_grid = data["v_grid"][()] << unit(data["v_boundary"].attrs["unit"])
        if model.mhd:
            for key in ("br", "bt", "bn"):
                dataset = data[key + "_grid"]
                setattr(
                    model, key + "_grid", dataset[()] << unit(dataset.attrs["unit"])
                )
        model.cme_particles_r = data["cme_particles_r"][()]
        model.cme_particles_v = data["cme_particles_v"][()]

        if track_b:
            model.b_boundary_lons = b_boundary_lons
            model.b_grid = data["b_grid"][()]
            model.hcs_particles_r = data["hcs_particles_r"][()] * unit(
                data["hcs_particles_r"].attrs["unit"]
            )

        if compressible:
            if "_rho_boundary_init_" in data:
                model.rho_boundary_lons = rho_boundary_lons
            if "_temp_boundary_init_" in data:
                model.temp_boundary_lons = temp_boundary_lons

            # Load rho_grid and temp_grid if they exist
            if "rho_grid" in data:
                model.rho_grid = data["rho_grid"][()] << unit(
                    data["rho_grid"].attrs["unit"]
                )
            if "temp_grid" in data:
                model.temp_grid = data["temp_grid"][()] << unit(
                    data["temp_grid"].attrs["unit"]
                )
            for name in ("vt_grid", "vn_grid"):
                if name in data:
                    setattr(
                        model, name, data[name][()] << unit(data[name].attrs["unit"])
                    )

        if track_streak:
            model.track_streak = track_streak
            model.streak_particles_r = data["streak_particles_r"][()] * unit(
                data["streak_particles_r"].attrs["unit"]
            )
            model.streak_lon_r0 = data["streak_lon_r0"][()]

        # Longitudes of tracers that moved through the plane
        for name in ("cme_particles_lon", "hcs_particles_lon", "streak_particles_lon"):
            if name in data:
                setattr(model, name, data[name][()] * unit(data[name].attrs["unit"]))

        # Create list of the ConeCMEs
        cme_list = []
        all_cmes = data["ConeCMEs"]
        for k in all_cmes:
            cme_data = all_cmes[k]
            t_launch = cme_data["t_launch"][()] * unit(
                cme_data["t_launch"].attrs["unit"]
            )
            lon = cme_data["longitude"][()] * unit(cme_data["longitude"].attrs["unit"])
            lat = cme_data["latitude"][()] * unit(cme_data["latitude"].attrs["unit"])
            width = cme_data["width"][()] * unit(cme_data["width"].attrs["unit"])
            thickness = cme_data["thickness"][()] * unit(
                cme_data["thickness"].attrs["unit"]
            )
            thickness = thickness.to("solRad")
            initial_height = cme_data["initial_height"][()] * unit(
                cme_data["initial_height"].attrs["unit"]
            )
            v = cme_data["v"][()] * unit(cme_data["v"].attrs["unit"])

            cme_kwargs = {
                "t_launch": t_launch,
                "longitude": lon,
                "latitude": lat,
                "v": v,
                "width": width,
                "thickness": thickness,
                "initial_height": initial_height,
            }

            # Parameters added in later versions; older files fall back to the defaults
            if "cme_expansion" in cme_data:
                cme_kwargs["cme_expansion"] = bool(cme_data["cme_expansion"][()])
                cme_kwargs["cme_fixed_duration"] = bool(
                    cme_data["cme_fixed_duration"][()]
                )
                cme_kwargs["fixed_duration"] = cme_data["fixed_duration"][()] * unit(
                    cme_data["fixed_duration"].attrs["unit"]
                )
            for key in ("cme_density", "cme_temperature"):
                if key in cme_data:
                    cme_kwargs[key] = cme_data[key][()] * unit(
                        cme_data[key].attrs["unit"]
                    )
            if "profile_type" in cme_data:
                cme_kwargs["profile_type"] = cme_data["profile_type"][()].decode(
                    "utf-8"
                )
            for key in ("flux_rope_field", "flux_rope_tilt"):
                if key in cme_data:
                    cme_kwargs[key] = cme_data[key][()] * unit(
                        cme_data[key].attrs["unit"]
                    )
            if "flux_rope_handedness" in cme_data:
                cme_kwargs["flux_rope_handedness"] = int(
                    cme_data["flux_rope_handedness"][()]
                )
                cme_kwargs["flux_rope_twist"] = float(cme_data["flux_rope_twist"][()])
            if "flux_rope_balance" in cme_data:
                cme_kwargs["flux_rope_balance"] = bool(
                    cme_data["flux_rope_balance"][()]
                )
            cme = ConeCME(**cme_kwargs)

            cme.frame = cme_data["frame"][()].decode("utf-8")

            label = cme_data["label"][()].decode("utf-8")
            if label == "None":
                cme.label = None
            else:
                cme.label = label

            # Now sort out coordinates.
            # Use the same dictionary structure as defined in ConeCME._track_
            coords_group = cme_data["coords"]
            coords_data = {
                j: {
                    "time": empty_array,
                    "model_time": empty_array * u.s,
                    "lon": empty_array * model.lon.unit,
                    "r": empty_array * u.km,
                    "lat": empty_array * u.rad,
                    "v": empty_array * v_unit,
                }
                for j in range(len(coords_group))
            }

            # Parse all the coordinate times at once; one Time per entry is slow.
            time_keys = list(coords_group.keys())
            if time_keys:
                times_out = Time(
                    [coords_group[key]["time"][()] for key in time_keys], format="isot"
                )
                times_out.format = "jd"
            for i_key, time_key in enumerate(time_keys):
                pos = coords_group[time_key]
                t = int(time_key.split("_")[2])
                coords_data[t]["time"] = times_out[i_key]
                coords_data[t]["model_time"] = pos["model_time"][()] * unit(
                    pos["model_time"].attrs["unit"]
                )
                coords_data[t]["lon"] = pos["lon"][()] * unit(pos["lon"].attrs["unit"])
                coords_data[t]["r"] = pos["r"][()] * unit(pos["r"].attrs["unit"])
                coords_data[t]["v"] = pos["v"][()] * unit(pos["v"].attrs["unit"])
                coords_data[t]["lat"] = pos["lat"][()] * unit(pos["lat"].attrs["unit"])
                coords_data[t]["front_id"] = pos["front_id"][()] * unit(
                    pos["front_id"].attrs["unit"]
                )

            cme.coords = coords_data
            cme_list.append(cme)

        # Update CMEs in model output
        model.cmes = cme_list

    return model, cme_list


@jit(nopython=True, cache=surf_constants()["numba_cache"])
def _hcs_radial_index(r_hcs, r_grid, dr):
    """
    Return the radial grid index of an HCS crossing. This is the first minimum of
    abs(r_hcs - r_grid + dr / 2), as np.argmin gives, found by searching from the cell
    containing the crossing. The distance falls and then rises along the grid.
    Args:
        r_hcs: Radius of the HCS crossing, in km.
        r_grid: Equally spaced radial grid, in km.
        dr: Radial grid spacing, in km.
    Returns:
        The radial index.
    """
    nr = r_grid.size
    k = int(min(max((r_hcs + dr / 2 - r_grid[0]) / dr, 0.0), nr - 1.0))
    # step outwards to the end of the minimum, then back to its first point
    while k < nr - 1 and (
        abs(r_hcs - r_grid[k + 1] + dr / 2) <= abs(r_hcs - r_grid[k] + dr / 2)
    ):
        k += 1
    while k > 0 and (
        abs(r_hcs - r_grid[k - 1] + dr / 2) <= abs(r_hcs - r_grid[k] + dr / 2)
    ):
        k -= 1
    return k


@jit(nopython=True, cache=surf_constants()["numba_cache"])
def bgrid_from_hcs(hcs_particles_r, input_b_ts, model_time, time_out, r_grid, lons):
    """
    Create the b polarity grid from the tracked HCS positions
    Args:
        hcs_particles_r: HCS radii as a function of longitude and time, in km.
        input_b_ts : Inner boundary b polarity time series (model.input_b_ts)
        model_time: Time (rel to model start) of inner boundary values (model.model_time)
        time_out : model output time steps
        r_grid: Radial grid in km
        lons : model output longitudes, in radians
    Returns:
        bgrid : b polarity grid as function of long, time, r
    """
    nt = len(time_out)
    nr = len(r_grid)
    nlon = len(lons)
    n_hcs = hcs_particles_r.shape[0]
    dr = r_grid[1] - r_grid[0]

    bgrid = np.empty((nt, nr, nlon))
    for t in range(nt):
        # find the closest input time to the current snapshot time
        id_t = np.argmin(np.abs(model_time - time_out[t]))

        # make all the bgrid equal to the inner boundary polarity
        for ir in range(nr):
            bgrid[t, ir, :] = input_b_ts[id_t, :]

        # step through each HCS inversion and flip everything beyond each one.
        # hcs crossings are ordered so the furthest is the first, so apply them from the last.
        for ilon in range(nlon):
            for ihcs in range(n_hcs - 1, -1, -1):
                r_hcs = hcs_particles_r[ihcs, t, 0, ilon]
                if np.isfinite(r_hcs):
                    r_i = _hcs_radial_index(r_hcs, r_grid, dr)
                    if hcs_particles_r[ihcs, t, 1, ilon] > 0:
                        bgrid[t, r_i:, ilon] = -1.0
                    else:
                        bgrid[t, r_i:, ilon] = 1.0
    return bgrid


def get_version():
    """Return the installed SURF package version, or 'unknown' if SURF is not pip-installed."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("surfs-up")
    except PackageNotFoundError:
        return "unknown"
