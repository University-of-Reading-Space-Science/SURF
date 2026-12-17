"""
This module contains the SyntheticImager class, which generates synthetic heliospheric images from
SURF model output.
"""

import copy

import astropy.constants as const
import astropy.units as u
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import skimage as ski
from astropy.coordinates import SkyCoord, spherical_to_cartesian
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator
from sunpy.coordinates import frames

from surf import surf as s


class SyntheticImager:
    """
    Class to generate synthetic heliospheric images from SURF model output.
    """

    def __init__(
            self,
            observer,
            pa=90.0,
            elon_min=5.0,
            elon_max=30.0,
            dz=0.35,
            de=0.1,
            z_min=0.01,
            z_max=2.0,
    ):
        """
        Parameters
        ----------
        observer : Observer
            The observer ephemeris object.
        pa : float, optional
            Position angle of the field of view, in degrees. Default is 90.0. Must be in range [
            0,360].
        elon_min : float, optional
            Minimum elongation of the field of view, in degrees. Default is 5.0.
        elon_max : float, optional
            Maximum elongation of the field of view, in degrees. Default is 30.0.
            Must be greater than elon_min, and both values must have the same sign.
        de : float, optional
            Elongation step in degrees. Default is 0.1.
        dz : float, optional
            Line-of-sight distance step in solar radii. Default is 0.35. Must be positive and
            smaller than the line-of-sight extent (z_max - z_min).
        z_min : float, optional
            Minimum line-of-sight distance from the observer, in solar radii. Default is 0.01.
            Must be positive.
        z_max : float, optional
            Maximum line-of-sight distance from the observer, in AU. Default is 2.0.
            Must be positive and greater than z_min.
        """
        if elon_min <= 0:
            raise ValueError(f"elon_min ({elon_min}) must be positive. ")
        if elon_max <= 0:
            raise ValueError(f"elon_max ({elon_max}) must be positive. ")
        if elon_min >= elon_max:
            raise ValueError(
                f"elon_min ({elon_min}) must be less than elon_max ({elon_max})."
            )
        if dz <= 0:
            raise ValueError(f"dz ({dz}) must be positive.")
        if de <= 0:
            raise ValueError(f"de ({de}) must be positive.")
        if z_min <= 0:
            raise ValueError(f"z_min ({z_min}) must be positive.")
        if z_max <= 0:
            raise ValueError(f"z_max ({z_max}) must be positive.")
        # z_min is in solar radii and z_max is in AU, so compare in common units.
        z_max_rs = (z_max * u.AU).to_value(u.solRad)
        if z_min >= z_max_rs:
            raise ValueError(
                f"z_min ({z_min} solar radii) must be less than z_max "
                f"({z_max} AU = {z_max_rs:.2f} solar radii)."
            )
        if dz >= z_max_rs - z_min:
            raise ValueError(
                f"dz ({dz} solar radii) must be smaller than the line-of-sight extent "
                f"z_max - z_min ({z_max_rs - z_min:.2f} solar radii)."
            )
        if elon_min < 4 and dz > 0.35:
            raise ValueError(
                "dz must be less than or equal to 0.35 solar radii when "
                "elon_min is below 4 degrees."
            )

        if (pa < 0) | (pa > 360):
            raise ValueError(f"pa ({pa}) must be in the range of 0 to 360. ")

        self.sigma_e = 7.95 * 10 ** (-30) * u.m ** 2 / u.steradian
        self.u_ld = 0.63  # Limb darkening coefficient. For 5500 angstroms.

        # Store the pa.
        self.pa = pa * u.deg

        # Store full observer ephemeris
        self.position = copy.deepcopy(observer)
        self.position.r = self.position.r.to(u.m)
        self.position.lon = self.position.lon.to(u.rad)
        self.position.lat = self.position.lat.to(u.rad)

        # Set up elongation arrays (time-independent)
        self.e_min, self.e_max, self.e, self.de = self.elon_grid(
            elon_min, elon_max, de=de
        )

        # Set up LOS distance arrays (time-independent)
        # Note - if you want to look at TS theory, it helps to have Z(elon), so you can define Z
        # to be on the TS and vary as distance away from the TS. Not necessary for this though.
        self.z_min, self.z_max, self.z, self.dz = self.los_distance_grid(
            dz=dz, z_min=z_min, z_max=z_max
        )

        # Create mesh grid as these don't change with time
        self.e_grid, self.z_grid = np.meshgrid(self.e, self.z)

        # Astropy/Sunpy HPR needs delta not elon.
        self.delta_grid = self.e_grid - 90 * u.deg

        self.pa_grid = np.full_like(self.e_grid, self.pa)

        # Initialise FOV geometry using the first time step
        self._compute_fov_geometry(0)

        # Create flag for whether imager compatability with a SURF3D instance has been checked.
        self._latitude_compatible_check = False

    def _compute_fov_geometry(self, time_step):
        """
        Compute all field-of-view geometry quantities for the observer position
        at the given time step index.

        Updates instance attributes: observer_time, observer_lon, observer_r,
        observer_x, observer_y, omega, e_grid, z_grid, r_grid, chi_grid,
        lon_grid, x_grid, y_grid, g, gr, gt, gp.

        Parameters
        ----------
        time_step : int
            Index of the observer ephemeris used to calculate the geometry.
        """

        observer_heeq = SkyCoord(
            lon=self.position.lon[time_step],
            lat=self.position.lat[time_step],
            radius=self.position.r[time_step],
            obstime=self.position.time[time_step],
            frame=frames.HeliographicStonyhurst,
        )

        los_hpr = SkyCoord(
            psi=self.pa_grid,
            delta=self.delta_grid,
            distance=self.z_grid,
            observer=observer_heeq,
            obstime=observer_heeq.obstime,
            frame=frames.HelioprojectiveRadial,
        )

        los_heeq = los_hpr.transform_to(
            frames.HeliographicStonyhurst(obstime=los_hpr.obstime)
        )

        self.r_grid = los_heeq.radius.to(u.m)
        # Normalise longitudes to 0-360, as it plays nicer with SURF
        self.lon_grid = (
            np.rad2deg(np.mod(los_heeq.lon.to_value(u.rad), 2.0 * np.pi)) * u.deg
        )
        self.lat_grid = los_heeq.lat.to(u.deg)

        # Scattering angle of radial illumination at each LOS - using cosine rule
        r_o = self.position.r[time_step]
        r_p = self.r_grid
        r_op = self.z_grid
        cos_chi = (r_op**2 + r_p**2 - r_o**2) / (2.0 * r_p * r_op)
        self.chi_grid = np.arccos(np.clip(cos_chi, -1.0, 1.0))

        # Compute the angular halfwidth of the sun from each LOS element
        self.omega = np.arcsin(np.clip((const.R_sun / self.r_grid).decompose().value, 0, 1)) * u.rad

        # Compute the geometric factor for each LOS element
        self.g, self.gr, self.gt, self.gp = self.compute_ts_intensity_factors()

    def elon_grid(self, elon_min=5.0, elon_max=30.0, de=0.1):
        """
        Set up the elongation grid for the synthetic imager.

        Parameters
        ----------
        elon_min : float
            Minimum elongation in degrees.
        elon_max : float
            Maximum elongation in degrees.
        de : float
            Elongation step in degrees.

        Returns
        -------
        tuple
            ``(elon_min, elon_max, elon, de)`` as angular astropy Quantities;
            ``elon`` is the sampled elongation array.
        """

        # Define field of view using absolute elongation values
        elon_min = np.deg2rad(elon_min) * u.rad
        elon_max = np.deg2rad(elon_max) * u.rad
        de = np.deg2rad(de) * u.rad

        n_steps = int(np.round((elon_max.value - elon_min.value) / de.value))
        elon = np.linspace(
            elon_min.value,
            elon_min.value + n_steps * de.value,
            n_steps + 1,
        ) * de.unit

        return elon_min, elon_max, elon, de

    def los_distance_grid(self, dz=0.35, z_min=0.01, z_max=2.0):
        """
        Set up the line-of-sight distance grid for the synthetic imager.

        Parameters
        ----------
        dz : float
            Line-of-sight distance step in solar radii. Default is 0.35.
        z_min : float
            Minimum line-of-sight distance from the observer, in solar radii. Default is 0.01.
        z_max : float
            Maximum line-of-sight distance from the observer, in AU. Default is 2.0.

        Returns
        -------
        tuple
            (z_min, z_max, z, dz) as astropy Quantities in metres, where z is the array of
            line-of-sight distances.
        """
        z_min = z_min * u.solRad.to(u.m) * u.m
        z_max = z_max * u.AU.to(u.m) * u.m
        dz = dz * u.solRad.to(u.m) * u.m

        n_steps = int(np.round((z_max.value - z_min.value) / dz.value))
        z = np.linspace(
            z_min.value,
            z_min.value + n_steps * dz.value,
            n_steps + 1,
        ) * dz.unit

        return z_min, z_max, z, dz

    def van_de_hulst_coeffs(self):
        """
        Compute the van de Hulst coefficients.
        Returns:
            tuple: Four van de Hulst coefficients (a, b, c, d)
        """

        so = np.sin(self.omega.to(u.rad).value)
        co = np.cos(self.omega.to(u.rad).value)

        so2 = so * so
        co2 = co * co

        with np.errstate(divide="ignore", invalid="ignore"):
            G = co2 * np.log((1.0 + so) / co) / so
        G = np.nan_to_num(G, nan=0.0, posinf=0.0)

        a = co * so2

        b = -(1.0 - 3.0 * so2 - (1.0 + 3.0 * so2) * G) / 8.0

        c = (4.0 - co * (3.0 + co2)) / 3.0

        d = (5.0 + so2 - (5.0 - so2) * G) / 8.0

        return a, b, c, d

    def compute_ts_intensity_factors(self):
        """
        Compute Thomson Scattering intensity factors for this FoV. Following equations in Xiong et
        al. 2013.
        Returns:
            tuple: Total, Radial, Tangential and Auxillary geometry factors (g, gr, gt, gp)
        """

        scatter_coeff = np.pi * self.sigma_e / 2

        a, b, c, d = self.van_de_hulst_coeffs()
        sc2 = np.sin(self.chi_grid.to(u.rad).value) ** 2

        gt = (np.zeros(sc2.shape) * scatter_coeff.unit) + scatter_coeff * (
            (1 - self.u_ld) * c + self.u_ld * d
        )  # EQ 1(
        # C) # in Xiong et al. 2013

        gp = (
            scatter_coeff * sc2 * ((1 - self.u_ld) * a + self.u_ld * b)
        )  # EQ 1(D) in Xiong et al.
        # 2013

        g = 2 * gt - gp  # EQ 1 in Xiong et al. 2013

        gr = g - gt  # EQ 1B in Xiong et al. 2013

        return g, gr, gt, gp

    def compute_los_intensity_profile(self, density, elon):
        """
        Compute the total, radial, tangential and polarized intensity for a given density field.
        The density field here is defined along a single line of sight. So has the same
        dimensions as self.z.

        Parameters
        ----------
        density : array-like
            Electron number density sampled along the line of sight.
        elon : `~astropy.units.Quantity`
            Elongation of the line of sight. It must match an imager elongation
            sample within half a grid step.

        Returns
        -------
        tuple
            ``(I, Ir, It, Ip, polarisation)`` arrays along the line of sight:
            total, radial, tangential, polarized intensity, and polarization.
        """
        elon_val = elon.to(self.e.unit).value
        diffs = np.abs(self.e.value - elon_val)
        id_e = np.array([np.argmin(diffs)])
        if diffs[id_e[0]] > 0.5 * self.de.value:
            raise ValueError(
                f"Requested elongation {elon} does not match any value in self.e "
                f"(nearest is {self.e[id_e[0]]:.6f}, difference {diffs[id_e[0]]:.2e})"
            )

        I = density * self.g[:, id_e].ravel()  # EQ 5 in Xiong et al. 2013
        Ir = density * self.gr[:, id_e].ravel()
        It = density * self.gt[:, id_e].ravel()
        polarisation = (It - Ir) / (It + Ir)  # EQ 7 in Xiong et al. 2013
        Ip = polarisation * I

        return I, Ir, It, Ip, polarisation

    def compute_all_los_intensity_profile(self, model, time_step):
        """
        Compute the total, radial, tangential and polarized intensity profiles for each LoS.

        Parameters
        ----------
        model : SURF3d
            Solved three-dimensional SURF model.
        time_step : int
            Model output and observer ephemeris index.

        Returns
        -------
        tuple
            ``(I_fov, It_fov, Ir_fov, Ip_fov, pol_fov)`` arrays over
            line-of-sight distance and elongation.
        """
        # Check that the model is compatible with this Observer and FoV.
        self._check_latitude_compatibility(model)
        self._check_time_compatibility(model)

        # Update FOV geometry for the observer position at this time step
        self._compute_fov_geometry(time_step)

        I_fov = np.zeros(self.z_grid.shape) * np.nan
        It_fov = np.zeros(self.z_grid.shape) * np.nan
        Ir_fov = np.zeros(self.z_grid.shape) * np.nan
        Ip_fov = np.zeros(self.z_grid.shape) * np.nan
        pol_fov = np.zeros(self.z_grid.shape) * np.nan

        interpolator = self._density_interpolator(model, time_step)
        fov_mask = self._fov_mask(model)

        # Minimum elongation permitted by the model inner boundary
        elon_min_model = np.arcsin(
            model.SURFlat[0].r[0].to(u.solRad).value
            / self.position.r[time_step].to(u.solRad).value
        )

        for i in range(I_fov.shape[1]):
            elon = self.e[i]

            # Skip LoS that cross the model inner boundary — leave columns as NaN
            if elon.to(u.rad).value < elon_min_model:
                continue

            mask = fov_mask[:, i]
            n_e_los = self.get_los_density(interpolator, elon, replace_nans=True)
            n_e_los[mask] = 0.0
            I, Ir, It, Ip, polarisation = self.compute_los_intensity_profile(
                n_e_los, elon
            )
            I_fov[:, i] = I
            It_fov[:, i] = It
            Ir_fov[:, i] = Ir
            Ip_fov[:, i] = Ip
            pol_fov[:, i] = polarisation

        return I_fov, It_fov, Ir_fov, Ip_fov, pol_fov

    def get_los_density(self, interpolator, elon, replace_nans=True):
        """
        Use the density interpolator to compute the density along a single line of sight.

        Parameters
        ----------
        interpolator : scipy.interpolate.RegularGridInterpolator
            Interpolator returned by :meth:`_density_interpolator`.
        elon : `~astropy.units.Quantity`
            Elongation of the requested line of sight.
        replace_nans : bool, optional
            Replace out-of-domain and non-finite values with zero. Default is
            True.

        Returns
        -------
        numpy.ndarray
            Electron number density sampled along the line of sight.
        """
        id_elon = np.argmin(np.abs(self.e - elon))
        # Get interpolated density along this LOS.
        # SURF longitudes are on [0, 2*pi); normalise transformed HEEQ
        # longitudes before querying the periodic padded axis.
        lon = np.mod(self.lon_grid[:, id_elon].to_value(u.rad), 2.0 * np.pi)
        coords = [
            self.r_grid[:, id_elon].to_value(u.m).ravel(),
            lon.ravel(),
            self.lat_grid[:, id_elon].to_value(u.rad).ravel(),
        ]
        coords = np.column_stack(coords)
        n_e_los = interpolator(coords).reshape(self.z.shape)  # * (1.0 / u.m ** 3)

        # Handle any NaNs
        if replace_nans:
            n_e_los = np.nan_to_num(n_e_los, nan=0.0, posinf=0.0, neginf=0.0)

        return n_e_los

    def compute_total_intensity(self, model, time_step):
        """
        Compute the total intensity as a function of elongation, e.g. the total intensity along
        each line of sight.

        Parameters
        ----------
        model : SURF3d
            Solved three-dimensional SURF model.
        time_step : int
            Model output and observer ephemeris index.

        Returns
        -------
        numpy.ndarray
            Line-of-sight-integrated intensity at each elongation.
        """

        I_fov, _, _, _, _ = self.compute_all_los_intensity_profile(model, time_step)
        I_fov = np.nan_to_num(I_fov, nan=0.0, posinf=0.0, neginf=0.0)
        I = trapezoid(I_fov, self.z.value, axis=0)
        return I

    def compute_jmap(self, model):
        """
        Compute the time-elongation intensity map for a given model instance.

        Parameters
        ----------
        model : SURF3d
            Solved three-dimensional SURF model.

        Returns
        -------
        tuple
            ``(jmap, djmap)`` time-elongation intensity map and its temporal
            difference map, each indexed by elongation then time.
        """

        # Check that the model is compatible with this Observer and FoV.
        self._check_latitude_compatibility(model)
        self._check_time_compatibility(model)

        time_out = model.SURFlat[0].time_out
        jmap = np.full((self.e.size, time_out.size), np.nan)

        for time_step in range(time_out.size):
            # compute_total_intensity -> compute_all_los_intensity_profile ->
            # _compute_fov_geometry updates geometry for this time step
            I = self.compute_total_intensity(model, time_step)
            jmap[:, time_step] = I

            # Mask elongations that cross the model inner boundary
            elon_min_model = np.arcsin(
                model.SURFlat[0].r[0].to(u.solRad).value
                / self.position.r[time_step].to(u.solRad).value
            )
            invalid = self.e.to(u.rad).value < elon_min_model
            jmap[invalid, time_step] = np.nan

        djmap = np.diff(jmap, axis=1, prepend=jmap[:, :1])

        return jmap, djmap

    def plot_jmap(self, model, jmap):
        """
        Render an image from the Jmap array. Optionally add on the CME profiles.

        Parameters
        ----------
        model : SURF3d
            Model providing output times.
        jmap : numpy.ndarray
            Time-elongation intensity map, indexed by elongation then time.

        Returns
        -------
        tuple
            ``(fig, ax)`` containing the Matplotlib figure and axes.
        """

        times = (model.SURFlat[0].time_init + model.SURFlat[0].time_out).datetime
        elons = self.e.to(u.deg).value

        cmap = plt.cm.gray.copy()
        cmap.set_bad(color="midnightblue")

        fig, ax = plt.subplots(figsize=(15, 5))
        vmin, vmax = np.nanpercentile(jmap, [2, 98])
        ax.pcolormesh(times, elons, jmap, cmap=cmap, vmin=vmin, vmax=vmax)

        ax.set_ylim(self.e_min.to(u.deg).value, self.e_max.to(u.deg).value)
        ax.set_xlim(times[0], times[-1])
        ax.set_xlabel(f"Date in {times[0].year}")
        ax.set_ylabel("Elongation [deg]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%dT%H"))

        fig.subplots_adjust(left=0.08, bottom=0.12, right=0.98, top=0.98)

        return fig, ax

    def plot_diff_jmap(self, model, jmap, track_cmes=False):
        """
        Render an image from the Jmap array. Optionally add on the CME profiles extracted from
        the differenced image jmap.

        Parameters
        ----------
        model : SURF3d
            Model providing output times and, when requested, CME data.
        jmap : numpy.ndarray
            Differenced time-elongation intensity map, indexed by elongation
            then time.
        track_cmes : bool, optional
            Overlay detected CME profiles when True. Default is False.

        Returns
        -------
        tuple
            ``(fig, ax)`` containing the Matplotlib figure and axes.
        """

        times = (model.SURFlat[0].time_init + model.SURFlat[0].time_out).datetime
        elons = self.e.to(u.deg).value

        cmap = plt.cm.gray.copy()
        cmap.set_bad(color="midnightblue")

        fig, ax = plt.subplots(figsize=(15, 5))
        vmin, vmax = np.nanpercentile(jmap, [2, 98])
        ax.pcolormesh(times, elons, jmap, cmap=cmap, vmin=vmin, vmax=vmax)

        ax.set_ylim(self.e_min.to(u.deg).value, self.e_max.to(u.deg).value)
        ax.set_xlim(times[0], times[-1])
        ax.set_xlabel(f"Date in {times[0].year}")
        ax.set_ylabel("Elongation [deg]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%dT%H"))

        fig.subplots_adjust(left=0.08, bottom=0.12, right=0.98, top=0.98)

        if track_cmes:
            cme_profiles = self.track_cmes(model, jmap)
            for cme in cme_profiles:
                for key, val in cme.items():
                    t = (model.SURFlat[0].time_init + val["t"] * u.day).datetime
                    ax.plot(t, val["e"], "r.", label=key)

        return fig, ax

    def track_cmes(self, model, djmap):
        """
        Use image processing techniques to track the CME front in the differenced Jmap. This code is
        still experimental and may not work as expected.

        Parameters
        ----------
        model : SURF3d
            Solved three-dimensional SURF model containing ``ConeCME`` objects.
        djmap : numpy.ndarray
            Differenced time-elongation intensity map, indexed by elongation
            then time.

        Returns
        -------
        list of dict
            Detected feature profiles for each CME. Each profile maps a feature
            name to time and elongation samples.
        """
        # Check that the model is compatible with this Observer and FoV.
        self._check_latitude_compatibility(model)
        self._check_time_compatibility(model)

        # Check a ConeCME object exists.
        if not model.SURFlat[0].cmes:
            raise ValueError(
                "model.cmes is empty. Solve the model with at least one ConeCME before calling "
                "track_cmes."
            )
        if not all(isinstance(cme, s.ConeCME) for cme in model.SURFlat[0].cmes):
            raise TypeError(
                f"All entries in model.cmes must be instances of s.ConeCME. "
                f"Got types: {[type(cme).__name__ for cme in model.SURFlat[0].cmes]}."
            )

        times = model.SURFlat[0].time_out.to(u.day).value
        elons = self.e.to(u.deg).value

        # Clip and scale the jmap. Find ridges.
        djmap = np.nan_to_num(djmap, nan=0.0, posinf=0.0, neginf=0.0)

        # ToDo Add a test here for if there is no structure in the jmap to identify as a CME

        vmin, vmax = np.nanpercentile(np.abs(djmap), [0, 100])
        djmap_clipped = np.clip(djmap, vmin, vmax)
        djmap_norm = (djmap_clipped - vmin) / (vmax - vmin)

        ridge = ski.filters.frangi(djmap_norm, sigmas=[1], black_ridges=False)
        ridge[ridge > np.percentile(ridge, 95)] = 1
        ridge[ridge < 1] = 0
        # Now do edge detection on the ridge.
        grad_t = ski.filters.sobel_v(djmap_norm)
        pos_grad = grad_t > 0

        # Build a mask to limit the search region for this CMEs t-e profile.
        # Base this on max/min elongation from propagating along the plane of the sky at v +/- dv
        cme_profiles = []
        for cme in model.SURFlat[0].cmes:
            # Only look for features that begin during CME injection
            t_launch = cme.t_launch.to(u.day).value
            r_min = cme.initial_height.to(u.m).value
            cme_mask = np.zeros(djmap.shape, dtype=bool)
            dt_pad = (2 * u.hour).to_value(u.s)
            for id_t, t in enumerate(times):
                travel_time = (t - t_launch) * 86400
                if travel_time < -dt_pad:
                    continue

                r_obs = self.position.r[id_t].to(u.m).value
                r_nose_fast = r_min + 1.25 * cme.v.to(u.m / u.s).value * (
                    travel_time + dt_pad
                )
                r_nose_slow = r_min + 0.75 * cme.v.to(u.m / u.s).value * (
                    travel_time - dt_pad
                )

                e_fast = np.rad2deg(np.arctan(r_nose_fast / r_obs))
                e_slow = np.rad2deg(np.arctan(r_nose_slow / r_obs))
                e_fast = min(e_fast, self.e_max.to(u.deg).value)

                e_slow = min(e_slow, self.e_max.to(u.deg).value)

                if e_slow == e_fast:
                    # Leave this loop, as CME has almost certainly left the field of view.
                    break

                id_good = (elons > e_slow) & (elons < e_fast)
                cme_mask[id_good, id_t] = True

            edges = ski.feature.canny(ridge, sigma=1, mask=cme_mask) & pos_grad
            label = ski.measure.label(edges)
            regions = ski.measure.regionprops(label)
            # Sort regions from largest to smallest (by number of coordinates)
            # This increases the chance the t-e profiles are in the correct order.
            regions = sorted(regions, key=lambda r: r.area, reverse=True)

            # For each region convert pixel coords to map coords and average multiple elons at fixed
            # times
            profiles = {}
            for id_r, region in enumerate(regions):
                # Do not include small regions
                if region.area < 5:
                    continue

                c = np.array(region.coords)
                # Get map coords from pixel coords.
                t_pix = times[c[:, 1]]
                e_pix = elons[c[:, 0]]
                # Now average the e_pix values for each unique t_pix value.
                t_pix_unique = np.unique(t_pix)
                e_pix_mean = np.zeros(t_pix_unique.shape)
                for id_tu, tu in enumerate(t_pix_unique):
                    id_t = np.where(t_pix == tu)[0]
                    e_pix_mean[id_tu] = np.nanmean(e_pix[id_t])

                t_real = t_pix_unique + model.SURFlat[0].time_init.jd
                profiles[f"feature_{id_r:02d}"] = {
                    "t": t_pix_unique,
                    "t_real": t_real,
                    "e": e_pix_mean,
                }

            cme_profiles.append(profiles)

        return cme_profiles

    def _density_interpolator(self, model, time_step):
        """
        Construct a 3D density interpolator from a :class:`SURF3d` model.

        The individual SURF runs in ``model.SURFlat`` are collated into a
        ``(radius, longitude, latitude)`` field.  Coordinates passed to the
        returned interpolator must have that same order and use SI/radian
        units (metres, radians, radians).

        Parameters
        ----------
        model : SURF3d
            Solved three-dimensional SURF model.
        time_step : int
            Model output index used to extract the density field.

        Returns
        -------
        scipy.interpolate.RegularGridInterpolator
            Interpolator of electron number density in ``(radius, longitude,
            latitude)`` coordinates.
        """

        if not isinstance(model, s.SURF3d):
            raise TypeError("model must be an instance of SURF3d")
        if not model.SURFlat or any(
            not hasattr(run, "rho_grid") for run in model.SURFlat
        ):
            raise ValueError("SURF3d must contain solved compressible SURF runs")

        reference = model.SURFlat[0]
        r = reference.r.to_value(u.m)
        lon = reference.lon.to_value(u.rad)
        lat = model.lat.to_value(u.rad)

        # Stack the latitude-plane fields. The resulting shape is
        # (latitude, radius, longitude).
        density = np.stack([run.rho_grid[time_step] for run in model.SURFlat], axis=0)

        # Reorder the axes to (radius, longitude, latitude), as expected by
        # RegularGridInterpolator.
        density = density.transpose(1, 2, 0)

        # Convert proton mass density to electron number density, assuming
        # quasi-neutrality: n_e = n_p = rho / m_p.
        density = (density / const.m_p).to_value(u.m**-3)

        # Pad longitude axis with wrap-around ghost cells to stop edge effects
        # ToDo: Padding might be unnecessary for a wedge solution.
        lon_pad = np.concatenate([[lon[-1] - 2.0 * np.pi], lon, [lon[0] + 2.0 * np.pi]])
        density_pad = np.concatenate(
            [density[:, -1:, :], density, density[:, :1, :]], axis=1
        )

        interpolator = RegularGridInterpolator(
            (r, lon_pad, lat),
            density_pad,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )

        return interpolator

    def _fov_mask(self, model):
        """
        Return a mask for the imager field of view, with points outside the model domain set True

        Parameters
        ----------
        model : SURF3d
            Model defining the valid radial, longitudinal, and latitudinal
            domain.

        Returns
        -------
        numpy.ndarray
            Boolean array matching the field-of-view grid; True marks points
            outside the model domain.
        """
        fov_mask = np.full_like(self.e_grid.value, False, dtype=bool)
        r = model.SURFlat[0].r.to(u.solRad).value.copy()
        lon = model.SURFlat[0].lon.to(u.rad).value.copy()
        lat = model.lat.to(u.rad).value.copy()

        # Find bad radii
        r_img = self.r_grid.to(u.solRad).value.copy()
        id_bad_r = (r_img < r.min()) | (r_img > r.max())

        # A limited SURF longitude grid may straddle zero.  Infer the solved
        # arc from the largest circular gap between its grid points, rather
        # than moving the longitude discontinuity to an imager-dependent
        # location.
        lon = np.sort(np.mod(lon, 2.0 * np.pi))
        lon_imgr = self.lon_grid.to_value(u.rad)
        if lon.size < 2:
            # A one-longitude model has support only at its sampled longitude.
            id_bad_lon = ~np.isclose(
                np.mod(lon_imgr - lon[0], 2.0 * np.pi),
                0.0,
            )
        else:
            gaps = np.diff(np.concatenate((lon, [lon[0] + 2.0 * np.pi])))
            if np.allclose(gaps, gaps[0]):
                # Uniform gaps mean that the grid spans the full circle.
                id_bad_lon = np.zeros(self.lon_grid.shape, dtype=bool)
            else:
                gap_index = np.argmax(gaps)
                lon_start = lon[(gap_index + 1) % lon.size]
                lon_stop = lon[gap_index]
                span = np.mod(lon_stop - lon_start, 2.0 * np.pi)
                offset = np.mod(lon_imgr - lon_start, 2.0 * np.pi)
                id_bad_lon = offset > span

        # Find bad latitudes.
        lat_img = self.lat_grid.to(u.rad).value.copy()
        id_bad_lat = (lat_img < lat.min()) | (lat_img > lat.max())

        # Join the bad values.
        fov_mask[id_bad_r | id_bad_lon | id_bad_lat] = True

        return fov_mask

    def _check_latitude_compatibility(self, model):
        """
        Ensure the 3D model latitude range covers the imager FOV.

        It's expensive to check at every time step, so this only checks at the beginning,
        middle and end of the time steps.

        For short runs (~ a week or so) for observers like STEREO, this will be fine, as latitude
        varies slowly with time. For other craft e.g. SolO and PSP, this might be insufficient.

        Parameters
        ----------
        model : SURF3d
            Model whose latitude domain is checked against the imager field of
            view.
        """

        if not isinstance(model, s.SURF3d):
            raise TypeError("model must be an instance of SURF3d")

        if not self._latitude_compatible_check:
            n_t = self.position.time.size
            steps = [0, n_t // 2, n_t - 1]
            for time_step in steps:
                self._compute_fov_geometry(time_step)
                if (
                    self.lat_grid.min() < model.lat.min()
                    or self.lat_grid.max() > model.lat.max()
                ):
                    raise ValueError(
                        "SURF3d latitude range does not cover the imager FOV"
                    )

            # Update the latitude check flag
            self._latitude_compatible_check = True

    def _check_time_compatibility(self, model):
        """Ensure observer positions correspond to the model output times.

        Parameters
        ----------
        model : SURF3d
            Model whose output times are compared with the observer ephemeris.
        """
        model_times = model.SURFlat[0].time_init + model.SURFlat[0].time_out

        if self.position.time.size != model_times.size or not np.all(
                self.position.time == model_times
        ):
            raise ValueError(
                "The observer ephemeris times must match the model output times "
                "exactly. Build the Observer using "
                "model.time_init + model.time_out."
            )

    def plot_los_3d(self, time_step, ert):
        """Plot a line of sight in heliocentric spherical-polar coordinates.

        The LOS is calculated in Helioprojective Radial coordinates and transformed
        to Heliographic Stonyhurst by :meth:`_compute_fov_geometry`.  The returned
        Matplotlib axes use heliocentric Cartesian coordinates in solar radii; the
        spherical-polar coordinates are ``(r, longitude, latitude)``.

        Parameters
        ----------
        time_step : int
            Observer ephemeris index.
        ert : Observer
            Earth ephemeris used to plot Earth's position at ``time_step``.

        Returns
        -------
        tuple
            ``(fig, ax)`` containing the plot.
        """
        self._compute_fov_geometry(time_step)

        # Observer Cartesian coords
        x_o, y_o, z_o = spherical_to_cartesian(
            self.position.r[time_step],
            self.position.lat[time_step],
            self.position.lon[time_step],
        )

        x_o = x_o.to(u.solRad)
        y_o = y_o.to(u.solRad)
        z_o = z_o.to(u.solRad)

        # Observer Cartesian coords
        x_e, y_e, z_e = spherical_to_cartesian(
            ert.r[time_step], ert.lat[time_step], ert.lon[time_step]
        )

        x_e = x_e.to(u.solRad)
        y_e = y_e.to(u.solRad)
        z_e = z_e.to(u.solRad)

        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter([0], [0], [0], color="gold", edgecolor="black", s=80, label="Sun")
        ax.scatter(x_o, y_o, z_o, color="tab:red", s=50, label="Observer")
        ax.scatter(x_e, y_e, z_e, color="tab:blue", s=50, label="Earth")

        # LOS Cartesian coords
        x, y, z = spherical_to_cartesian(
            self.r_grid[::20, ::10],
            self.lat_grid[::20, ::10],
            self.lon_grid[::20, ::10],
        )

        x = x.to(u.solRad)
        y = y.to(u.solRad)
        z = z.to(u.solRad)

        ax.plot(x, y, z, "k.", markersize=0.3)

        ax.set_xlabel("x [R$_\\odot$]")
        ax.set_ylabel("y [R$_\\odot$]")
        ax.set_zlabel("z [R$_\\odot$]")
        ax.set_xlim(-260, 260)
        ax.set_ylim(-260, 260)
        ax.set_zlim(-30, 30)
        ax.legend()
        ax.view_init(azim=0, elev=90, roll=0)
        return (fig, ax)


def compute_target_hpr_coords(observer, target):
    """
    Compute the position angle of a target relative to the observer. Both the observer and target
    must be instances of the Observer class that span the same time range.

    Parameters
    ----------
    observer : Observer
        Observer ephemeris.
    target : Observer
        Target ephemeris sampled at the same times as ``observer``.

    Returns
    -------
    tuple
        ``(psi, elon)`` position angle and elongation of the target relative
        to the observer, in degrees.
    """

    # Get skycoord obj for the observer.
    psi = np.zeros(observer.time.size)
    elon = np.zeros(observer.time.size)

    for i in range(observer.time.size):
        observer_heeq = SkyCoord(
            lon=observer.lon[i],
            lat=observer.lat[i],
            radius=observer.r[i],
            obstime=observer.time[i],
            frame=frames.HeliographicStonyhurst,
        )

        target_heeq = SkyCoord(
            lon=target.lon[i],
            lat=target.lat[i],
            radius=target.r[i],
            obstime=target.time[i],
            frame=frames.HeliographicStonyhurst,
        )

        # Convert the HEEQ CME coords to HPR.
        target_hpr = target_heeq.transform_to(
            frames.HelioprojectiveRadial(
                observer=observer_heeq, obstime=target_heeq.obstime
            )
        )

        psi[i] = target_hpr.psi.to(u.deg).value
        elon[i] = target_hpr.theta.to(u.deg).value

    psi = psi * u.deg
    elon = elon * u.deg
    return psi, elon
