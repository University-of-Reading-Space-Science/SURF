"""Ideal-MHD solvers for SURF.

In the one-dimensional radial solver, radial magnetic flux is fixed by
``r**2 Br = constant``. The conserved state is ``[rho, rho*vr, E, Bt, Bn]`` in SI
units.

The two-dimensional solver, for radius and longitude in the solar equatorial plane,
solves for all three components of the velocity and of the magnetic field.
"""

import numpy as np
from numba import njit

from surf.surf_solvers import (
    K_B_SI,
    M_P_SI,
    NUMBA_CACHE,
    SMALL_P,
    SMALL_RHO,
    CompressibleSolver,
    CompressibleSolver2D,
    _catch_up_particles_huxt_batch,
    _eval_boundary,
    _mc_limiter,
    _move_tracers_2d,
    _record_particles,
    _record_tracer_longitudes,
    constant_boundary,
    periodic_boundary,
    time_series_boundary,
)

MU0 = 4e-7 * np.pi
GM_SUN = 1.32712440018e20  # m^3 s^-2
MHD_COMPONENTS = ("br", "bt", "bn")


def normalize_boundary(boundary, nlon_full, nlon, planar=False):
    """Validate an MHD boundary mapping and convert quantities to SI.

    Parameters
    ----------
    boundary : mapping or None
        Magnetic boundary values, optionally including sample times.
    nlon_full, nlon : int
        Full boundary size and number of solved longitudes.
    planar : bool, optional
        Whether the boundary is for the 2D solver. Its Br and Bn are scalars or
        Carrington maps, and its Bt follows from the rotation of the Sun.

    Returns
    -------
    dict
        Copied boundary arrays in tesla and seconds.
    """
    from astropy import units as u

    boundary = dict(boundary or {})
    unknown = set(boundary) - set(MHD_COMPONENTS) - {"time"}
    if unknown:
        raise ValueError(f"Unknown mhd_boundary keys: {sorted(unknown)}")

    result = {}
    for key, value in boundary.items():
        unit = u.s if key == "time" else u.T
        value = np.asarray(
            value.to_value(unit) if isinstance(value, u.Quantity) else value,
            dtype=float,
        )
        if not np.all(np.isfinite(value)):
            raise ValueError(f"mhd_boundary[{key!r}] must be finite")
        result[key] = value.copy()

    times = result.get("time")
    if times is not None and (
        times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "mhd_boundary time must contain at least two increasing seconds"
        )

    if planar:
        if times is not None or np.any(result.get("bt", 0.0)):
            raise ValueError(
                "The 2D MHD solver takes br and bn in mhd_boundary, with no bt or time: "
                "bt follows from the rotation of the Sun"
            )
        for key in MHD_COMPONENTS:
            value = result.setdefault(key, np.asarray(0.0))
            if value.ndim != 0 and value.shape != (nlon_full,):
                raise ValueError(
                    f"mhd_boundary[{key!r}] needs a scalar or shape {(nlon_full,)}"
                )
        return result

    for key in MHD_COMPONENTS:
        value = result.setdefault(key, np.asarray(0.0))
        if key == "br" and value.ndim != 0:
            raise ValueError(
                "br must be scalar and time independent in strict radial MHD"
            )
        if value.ndim == 0:
            continue
        shapes = (
            [(nlon_full,)] if times is None else [(len(times),), (len(times), nlon)]
        )
        if value.shape not in shapes:
            raise ValueError(
                f"mhd_boundary[{key!r}] needs a scalar or shape in {shapes}"
            )
    return result


def boundary_for_longitude(model, i):
    """Return SI boundary values for one SURF longitude.

    Parameters
    ----------
    model : SURF
        Model containing the normalized MHD boundary.
    i : int
        Longitude index.

    Returns
    -------
    dict
        Radial field, tabulated transverse boundaries, and gravity flag.
    """
    config = model.mhd_boundary
    offset = getattr(model, "_mhd_time_offset", 0.0)
    boundary = {}
    for key in ("bt", "bn"):
        value = config[key]
        if value.ndim == 0:
            boundary[key] = float(value)
        elif "time" in config:
            series = value if value.ndim == 1 else value[:, i]
            boundary[key] = time_series_boundary(config["time"], series, offset)
        else:
            # Carrington bin centres, same convention as v_boundary. Vectors
            # are inertial RTN components; frame only changes longitude mapping.
            lons = (np.arange(len(value)) + 0.5) * 2 * np.pi / len(value)
            lon0 = model.cr_lon_init.to_value("rad") + model.lon[i].to_value("rad")
            omega = 2 * np.pi / model.rotation_period.to_value("s")
            boundary[key] = periodic_boundary(lons, value, lon0, omega, offset)
    return {
        "br": float(config["br"]),
        "boundary": boundary,
        "gravity": model.mhd_gravity,
    }


def gold_hoyle_boundary(cme_params, times, lon_corners, lon_centres):
    """Return the inner-boundary field of the Gold-Hoyle flux ropes of cone CMEs.

    Each rope fills its cone CME as the CME passes through the inner boundary in the
    solar equatorial plane: a sphere in the cone, as for the plasma of the CME. Inside
    it, at normalised distance rho from the centre of the sphere, the field is that of
    a Gold-Hoyle (uniform twist) flux rope,

        B_axial = B0 / (1 + (tau rho)**2),  B_poloidal = H B0 tau rho / (1 + (tau rho)**2),

    where tau is the twist at the edge of the rope and H its handedness. The axis lies in
    the plane perpendicular to the radial direction, at the tilt angle from the
    direction of increasing longitude (T) towards the north (N).

    In the plane, the field can only vary in radius and longitude, so the part of the
    axial field that lies in the plane, B0 cos(tilt) along T, is left out: its flux
    would have to return to the Sun through the legs of the rope. The poloidal field in
    the plane is given by a flux function, which keeps its divergence at zero. Bn holds
    the rest.

    For the ropes that are to be in balance with the plasma of their CME, the drop in gas
    pressure that balances them is returned. The total pressure at the edge of a rope
    is then that of its CME without the rope, and inside the rope the gas pressure
    gradient, the magnetic pressure gradient and the tension of the poloidal field in
    the plane are in balance. A rope whose axis points north is force free, and needs
    the same drop throughout. The field of a rope whose axis lies in the plane is along
    n, with no tension, and needs a drop of its magnetic pressure.

    Parameters
    ----------
    cme_params : ndarray
        Parameters of the CMEs, one row each, as from ConeCME.parameter_array.
    times : ndarray
        Model times, in s.
    lon_corners, lon_centres : ndarray
        Longitudes of the corners of the cells and of their centres, in rad, in the
        frame of the model.

    Returns
    -------
    psi : ndarray
        Flux function at the corners, in T m, with shape (len(times), len(lon_corners)).
    bn : ndarray
        Bn at the cell centres, in T, with shape (len(times), len(lon_centres)).
    pressure : ndarray
        Drop in gas pressure that balances the ropes, at the cell centres, in Pa, with
        the shape of ``bn``.
    """
    psi = np.zeros((len(times), len(lon_corners)))
    bn = np.zeros((len(times), len(lon_centres)))
    pressure = np.zeros((len(times), len(lon_centres)))
    for cme in np.atleast_2d(cme_params):
        b0, tilt, handedness, twist = cme[15], cme[16], cme[17], cme[18]
        if b0 == 0:
            continue
        r0 = cme[5] * 1e3
        radius = cme[6] * 1e3
        thickness = cme[7] * 1e3
        # The speed at which the sphere of the cone moves through the boundary
        if cme[10]:
            speed = (2 * radius + thickness) / cme[11]
        else:
            speed = cme[4] * 1e3
        height = speed * (times - cme[0])
        # Distance from the centre of the sphere to the boundary, positive while the front
        # of the sphere is passing, with the middle that the thickness adds
        ahead = np.where(
            height < radius,
            radius - height,
            np.where(height <= radius + thickness, 0.0, radius + thickness - height),
        )
        passing = (height >= 0) & (height <= 2 * radius + thickness)
        radial = (ahead / radius)[:, None]

        def place(lon, cme=cme, passing=passing, radial=radial, r0=r0, radius=radius):
            offset = (lon - cme[1] + np.pi) % (2 * np.pi) - np.pi
            angle = np.arccos(np.clip(np.cos(cme[2]) * np.cos(offset), -1.0, 1.0))
            lateral = np.where(
                angle < 0.5 * np.pi, r0 * np.tan(np.minimum(angle, 1.5)), np.inf
            )
            rho2 = radial**2 + (lateral / radius)[None, :] ** 2
            return rho2, passing[:, None] & (rho2 <= 1.0)

        rho2, inside = place(np.asarray(lon_corners, dtype=float))
        scale = handedness * np.sin(tilt) * b0 * radius / (2 * twist)
        psi += np.where(
            inside,
            scale * (np.log1p(twist**2) - np.log1p(twist**2 * np.minimum(rho2, 1.0))),
            0.0,
        )
        rho2, inside = place(np.asarray(lon_centres, dtype=float))
        profile = b0 / (1 + twist**2 * np.minimum(rho2, 1.0))
        field = profile * (np.sin(tilt) - handedness * np.cos(tilt) * twist * radial)
        bn += np.where(inside, field, 0.0)
        if cme[19]:
            plane2 = (np.sin(tilt) * profile * twist) ** 2 * np.minimum(rho2, 1.0)
            # Tension of the poloidal field, integrated from the point to the edge
            tension = (np.sin(tilt) * b0) ** 2 * (
                1 / (1 + twist**2 * np.minimum(rho2, 1.0)) - 1 / (1 + twist**2)
            )
            drop = (field**2 + plane2 - tension) / (2 * MU0)
            pressure += np.where(inside, drop, 0.0)
    return psi, bn, pressure


# Pointwise MHD kernels. States are tuples (rho, rho*vr, E, Bt, Bn) for conserved
# variables and (rho, vr, p, Bt, Bn) for primitives.


@njit(cache=NUMBA_CACHE)
def _primitive_s(U0, U1, U2, U3, U4, gamma):
    """Convert a conserved state to primitive variables."""
    kinetic = 0.5 * U1**2 / U0
    magnetic = (U3**2 + U4**2) / (2 * MU0)
    return U0, U1 / U0, (gamma - 1) * (U2 - kinetic - magnetic), U3, U4


@njit(cache=NUMBA_CACHE)
def _conserved_s(q0, q1, q2, q3, q4, gamma):
    """Convert a primitive state to conserved variables."""
    energy = q2 / (gamma - 1) + 0.5 * q0 * q1**2 + (q3**2 + q4**2) / (2 * MU0)
    return q0, q1 * q0, energy, q3, q4


@njit(cache=NUMBA_CACHE)
def _fast_speed_s(q0, q2, q3, q4, gamma):
    """Return the reduced system's radial fast-mode speed."""
    a2 = gamma * q2 / q0
    bt2 = (q3**2 + q4**2) / (MU0 * q0)
    # With transverse momentum removed, force-free Br has no radial wave
    # characteristic. Only gas and transverse magnetic pressure contribute.
    return np.sqrt(a2 + bt2)


@njit(cache=NUMBA_CACHE)
def _flux_s(q, gamma):
    """Return the physical flux for a primitive state tuple."""
    U = _conserved_s(q[0], q[1], q[2], q[3], q[4], gamma)
    pt = q[2] + (q[3] ** 2 + q[4] ** 2) / (2 * MU0)
    # The analytic radial background stress cancels its geometric source.
    return U[1], U[1] * q[1] + pt, (U[2] + pt) * q[1], q[1] * q[3], q[1] * q[4]


@njit(cache=NUMBA_CACHE)
def _hll_flux_s(ql, qr, gamma):
    """Return the two-wave HLL flux between two primitive state tuples."""
    cl = _fast_speed_s(ql[0], ql[2], ql[3], ql[4], gamma)
    cr = _fast_speed_s(qr[0], qr[2], qr[3], qr[4], gamma)
    sl = min(ql[1] - cl, qr[1] - cr)
    sr = max(ql[1] + cl, qr[1] + cr)
    fl = _flux_s(ql, gamma)
    fr = _flux_s(qr, gamma)
    if sl >= 0:
        return fl
    if sr <= 0:
        return fr
    Ul = _conserved_s(ql[0], ql[1], ql[2], ql[3], ql[4], gamma)
    Ur = _conserved_s(qr[0], qr[1], qr[2], qr[3], qr[4], gamma)
    width = sr - sl
    return (
        (sr * fl[0] - sl * fr[0] + sl * sr * (Ur[0] - Ul[0])) / width,
        (sr * fl[1] - sl * fr[1] + sl * sr * (Ur[1] - Ul[1])) / width,
        (sr * fl[2] - sl * fr[2] + sl * sr * (Ur[2] - Ul[2])) / width,
        (sr * fl[3] - sl * fr[3] + sl * sr * (Ur[3] - Ul[3])) / width,
        (sr * fl[4] - sl * fr[4] + sl * sr * (Ur[4] - Ul[4])) / width,
    )


# Array forms of the kernels, for analysis and tests


@njit(cache=NUMBA_CACHE)
def _primitive(U, gamma):
    """Convert a conserved state to primitive variables.

    Parameters
    ----------
    U : ndarray
        Conserved state ``[rho, rho*vr, E, Bt, Bn]``.
    gamma : float
        Adiabatic index.

    Returns
    -------
    ndarray
        Primitive state ``[rho, vr, p, Bt, Bn]``.
    """
    q = np.empty(5)
    q[0], q[1], q[2], q[3], q[4] = _primitive_s(U[0], U[1], U[2], U[3], U[4], gamma)
    return q


@njit(cache=NUMBA_CACHE)
def _conserved(q, gamma):
    """Convert a primitive MHD state to conserved variables.

    Parameters
    ----------
    q : ndarray
        Primitive state ``[rho, vr, p, Bt, Bn]``.
    gamma : float
        Adiabatic index.

    Returns
    -------
    ndarray
        Conserved state ``[rho, rho*vr, E, Bt, Bn]``.
    """
    U = np.empty(5)
    U[0], U[1], U[2], U[3], U[4] = _conserved_s(q[0], q[1], q[2], q[3], q[4], gamma)
    return U


@njit(cache=NUMBA_CACHE)
def _fast_speed(q, br, gamma):
    """Return the reduced system's radial fast-mode speed.

    Parameters
    ----------
    q : ndarray
        Primitive MHD state.
    br : float
        Radial magnetic field, retained for the MHD flux interface.
    gamma : float
        Adiabatic index.

    Returns
    -------
    float
        Radial fast-mode speed, in m/s.
    """
    return _fast_speed_s(q[0], q[2], q[3], q[4], gamma)


@njit(cache=NUMBA_CACHE)
def _flux(q, br, gamma):
    """Return the physical flux for a primitive MHD state.

    Parameters
    ----------
    q : ndarray
        Primitive MHD state.
    br : float
        Radial magnetic field at the interface.
    gamma : float
        Adiabatic index.

    Returns
    -------
    ndarray
        Mass, momentum, energy, and transverse induction fluxes.
    """
    F = np.empty(5)
    F[0], F[1], F[2], F[3], F[4] = _flux_s((q[0], q[1], q[2], q[3], q[4]), gamma)
    return F


@njit(cache=NUMBA_CACHE)
def _hll_flux(ql, qr, br, gamma):
    """Compute the two-wave HLL flux across an interface.

    Parameters
    ----------
    ql, qr : ndarray
        Left and right primitive states.
    br : float
        Common divergence-free radial field.
    gamma : float
        Adiabatic index.

    Returns
    -------
    ndarray
        HLL interface flux.
    """
    F = np.empty(5)
    F[0], F[1], F[2], F[3], F[4] = _hll_flux_s(
        (ql[0], ql[1], ql[2], ql[3], ql[4]), (qr[0], qr[1], qr[2], qr[3], qr[4]), gamma
    )
    return F


# Finite-volume operator and time stepping


@njit(cache=NUMBA_CACHE)
def _rhs_into(U, bc, r, faces, gamma, plm, gravity, result, q, slopes, fluxes):
    """Evaluate the finite-volume spatial operator for the MHD state.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    bc : ndarray
        Primitive inner-boundary state.
    r, faces : ndarray
        Cell-centre and interface radii, in m.
    gamma : float
        Adiabatic index.
    plm, gravity : bool
        Whether to use PLM reconstruction and solar gravity.
    result : ndarray
        Time derivative of each conserved cell state, filled in place.
    q, slopes, fluxes : ndarray
        Work arrays.

    Returns
    -------
    None
    """
    nr = len(r)
    for i in range(nr):
        q[i, 0], q[i, 1], q[i, 2], q[i, 3], q[i, 4] = _primitive_s(
            U[i, 0], U[i, 1], U[i, 2], U[i, 3], U[i, 4], gamma
        )
    slopes[:, :] = 0.0
    if plm:
        for i in range(1, nr - 1):
            for k in range(5):
                slopes[i, k] = _mc_limiter(
                    (q[i, k] - q[i - 1, k]) / (r[i] - r[i - 1]),
                    (q[i + 1, k] - q[i, k]) / (r[i + 1] - r[i]),
                )
            # Fall back locally to PCM if reconstruction is not admissible.
            for face in (faces[i], faces[i + 1]):
                if (
                    q[i, 0] + slopes[i, 0] * (face - r[i]) <= SMALL_RHO
                    or q[i, 2] + slopes[i, 2] * (face - r[i]) <= SMALL_P
                ):
                    slopes[i, :] = 0.0

    for j in range(nr + 1):
        if j == 0:
            ql = (bc[0], bc[1], bc[2], bc[3], bc[4])
            qr = (q[0, 0], q[0, 1], q[0, 2], q[0, 3], q[0, 4])
        elif j == nr:
            # zero-gradient outflow
            ql = (q[nr - 1, 0], q[nr - 1, 1], q[nr - 1, 2], q[nr - 1, 3], q[nr - 1, 4])
            qr = ql
        else:
            dl = faces[j] - r[j - 1]
            dr = faces[j] - r[j]
            ql = (
                q[j - 1, 0] + slopes[j - 1, 0] * dl,
                q[j - 1, 1] + slopes[j - 1, 1] * dl,
                q[j - 1, 2] + slopes[j - 1, 2] * dl,
                q[j - 1, 3] + slopes[j - 1, 3] * dl,
                q[j - 1, 4] + slopes[j - 1, 4] * dl,
            )
            qr = (
                q[j, 0] + slopes[j, 0] * dr,
                q[j, 1] + slopes[j, 1] * dr,
                q[j, 2] + slopes[j, 2] * dr,
                q[j, 3] + slopes[j, 3] * dr,
                q[j, 4] + slopes[j, 4] * dr,
            )
        (fluxes[j, 0], fluxes[j, 1], fluxes[j, 2], fluxes[j, 3], fluxes[j, 4]) = (
            _hll_flux_s(ql, qr, gamma)
        )

    for i in range(nr):
        lo, hi = faces[i], faces[i + 1]
        # Difference-of-powers factorizations avoid cancellation for thin shells.
        w2 = (hi - lo) * (hi * hi + hi * lo + lo * lo) / 3
        w1 = (hi - lo) * (hi + lo) / 2
        for k in range(5):
            if k == 3 or k == 4:  # transverse induction: d(r F)/dr
                result[i, k] = -(hi * fluxes[i + 1, k] - lo * fluxes[i, k]) / w1
            else:
                result[i, k] = -(hi**2 * fluxes[i + 1, k] - lo**2 * fluxes[i, k]) / w2
        inv_r = w1 / w2
        result[i, 1] += 2 * q[i, 2] * inv_r
        if gravity:
            acceleration = -GM_SUN / r[i] ** 2
            result[i, 1] += U[i, 0] * acceleration
            result[i, 2] += U[i, 1] * acceleration


@njit(cache=NUMBA_CACHE)
def _rhs(U, bc, r, faces, magnetic_flux, gamma, plm, gravity):
    """Return the finite-volume spatial operator for the MHD state.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    bc : ndarray
        Primitive inner-boundary state.
    r, faces : ndarray
        Cell-centre and interface radii, in m.
    magnetic_flux : float
        Constant value of ``r**2 * Br``. Br is force free, so it does not enter.
    gamma : float
        Adiabatic index.
    plm, gravity : bool
        Whether to use PLM reconstruction and solar gravity.

    Returns
    -------
    ndarray
        Time derivative of each conserved cell state.
    """
    nr = len(r)
    result = np.empty((nr, 5))
    _rhs_into(
        U,
        bc,
        r,
        faces,
        gamma,
        plm,
        gravity,
        result,
        np.empty((nr, 5)),
        np.empty((nr, 5)),
        np.empty((nr + 1, 5)),
    )
    return result


@njit(cache=NUMBA_CACHE)
def _admissible(U, gamma):
    """Check whether every cell has a finite, positive plasma state.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    gamma : float
        Adiabatic index.

    Returns
    -------
    bool
        True when all states are physically admissible.
    """
    for i in range(len(U)):
        for k in range(5):
            if not np.isfinite(U[i, k]):
                return False
        if U[i, 0] <= SMALL_RHO:
            return False
        if (
            _primitive_s(U[i, 0], U[i, 1], U[i, 2], U[i, 3], U[i, 4], gamma)[2]
            <= SMALL_P
        ):
            return False
    return True


@njit(cache=NUMBA_CACHE)
def _mhd_dt(U, br, dx, gamma, cfl):
    """Return the CFL-limited MHD time step.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    br, dx : ndarray
        Radial field and cell width for each cell.
    gamma, cfl : float
        Adiabatic index and CFL number.

    Returns
    -------
    float
        Stable time step, in s.
    """
    dt = np.inf
    for i in range(len(U)):
        q = _primitive_s(U[i, 0], U[i, 1], U[i, 2], U[i, 3], U[i, 4], gamma)
        speed = abs(q[1]) + _fast_speed_s(q[0], q[2], q[3], q[4], gamma)
        dt = min(dt, cfl * dx[i] / speed)
    return dt


@njit(cache=NUMBA_CACHE)
def _mhd_boundary(
    t,
    bc_times,
    bc_v,
    bc_rho,
    bc_T,
    bt_mode,
    bt_x,
    bt_y,
    bt_par,
    bn_mode,
    bn_x,
    bn_y,
    bn_par,
    q,
):
    """Fill the primitive inner-boundary state at a model time.

    Parameters
    ----------
    t : float
        Model time, in s.
    bc_times, bc_v, bc_rho, bc_T : ndarray
        Plasma boundary sample times and values in SI units.
    bt_mode, bt_x, bt_y, bt_par, bn_mode, bn_x, bn_y, bn_par
        Tabulated transverse field boundaries, as for ``_eval_boundary``.
    q : ndarray
        Primitive boundary state, filled in place.

    Returns
    -------
    None
    """
    rho = np.interp(t, bc_times, bc_rho)
    vr = np.interp(t, bc_times, bc_v)
    temperature = np.interp(t, bc_times, bc_T)
    bt = _eval_boundary(bt_mode, bt_x, bt_y, bt_par, t)
    bn = _eval_boundary(bn_mode, bn_x, bn_y, bn_par, t)
    if not (np.isfinite(bt) and np.isfinite(bn)):
        raise ValueError("MHD boundary values must be finite")
    q[0] = rho
    q[1] = vr
    q[2] = rho * K_B_SI * temperature / M_P_SI
    q[3] = bt
    q[4] = bn
    for k in range(5):
        if not np.isfinite(q[k]):
            raise ValueError(
                "MHD inflow density and temperature must be positive and finite"
            )
    if q[0] <= SMALL_RHO or q[2] <= SMALL_P:
        raise ValueError(
            "MHD inflow density and temperature must be positive and finite"
        )


@njit(cache=NUMBA_CACHE, nogil=True)
def _run_mhd(
    U,
    time,
    t_grid,
    bc_times,
    bc_v,
    bc_rho,
    bc_T,
    bt_mode,
    bt_x,
    bt_y,
    bt_par,
    bn_mode,
    bn_x,
    bn_y,
    bn_par,
    r,
    faces,
    dx,
    min_dx,
    magnetic_flux,
    br_cells,
    gamma,
    cfl,
    plm_default,
    rk2,
    gravity,
    p_r,
    p_v,
    p_active,
    p_injected,
    p_inj_times,
    p_rel_times,
    p_behaviors,
    p_positive_time,
    p_step_times,
    v_out,
    rho_out,
    T_out,
    b_out,
    rec_r,
    rec_v,
    rec_t,
    rec_on,
):
    """Advance the MHD solution through every output time.

    Each step is limited by the CFL condition, including the changing inflow. Steps that
    give a nonphysical state are retried with PCM and half the time step; negative thermal
    energy is never hidden by clipping it.

    Parameters
    ----------
    U : ndarray
        Conserved cell states, updated in place.
    time : float
        Initial time, in s.
    t_grid : ndarray
        Output times, in s.
    bc_times, bc_v, bc_rho, bc_T : ndarray
        Plasma boundary sample times and values in SI units.
    bt_mode, bt_x, bt_y, bt_par, bn_mode, bn_x, bn_y, bn_par
        Tabulated transverse field boundaries, as for ``_eval_boundary``.
    r, faces, dx : ndarray
        Cell-centre radii, interface radii and cell widths, in m.
    min_dx, magnetic_flux : float
        Smallest cell width and ``r**2 * Br``.
    br_cells : ndarray
        Radial field at each cell centre, in T.
    gamma, cfl : float
        Adiabatic index and CFL number.
    plm_default, rk2, gravity : bool
        PLM reconstruction, RK2 integration and solar gravity switches.
    p_r, p_v, p_active, p_injected : ndarray
        Tracer state, updated in place.
    p_inj_times, p_rel_times, p_behaviors, p_positive_time : ndarray
        Tracer injection and release times and boundary behaviour.
    p_step_times : ndarray
        Fixed tracer-update times, in s.
    v_out, rho_out, T_out, b_out : ndarray
        Plasma and magnetic field output at each output time, filled in place.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Tracer output, filled in place.

    Returns
    -------
    time : float
        Final time, in s.
    rejected : int
        Number of rejected step attempts.
    """
    nr = r.size
    nt = t_grid.size
    face_br = magnetic_flux / faces[:-1] ** 2
    k1 = np.empty_like(U)
    stage = np.empty_like(U)
    result = np.empty_like(U)
    q = np.empty_like(U)
    slopes = np.empty_like(U)
    fluxes = np.empty((nr + 1, 5))
    bc0 = np.empty(5)
    bc1 = np.empty(5)
    rejected = 0

    p_step_idx = np.searchsorted(p_step_times, time, side="right")
    previous_particle_time = time

    t_idx = 0
    if abs(t_grid[0] - time) < 1e-5:
        _mhd_snapshot(
            U,
            gamma,
            br_cells,
            time,
            0,
            v_out,
            rho_out,
            T_out,
            b_out,
            p_r,
            p_v,
            p_active,
            rec_r,
            rec_v,
            rec_t,
            rec_on,
        )
        t_idx = 1

    while t_idx < nt:
        target_time = t_grid[t_idx]
        while time < target_time:
            dt = _mhd_dt(U, face_br, dx, gamma, cfl)
            if time + dt > target_time:
                dt = target_time - time

            plm = plm_default
            accepted = False
            for attempt in range(24):
                _mhd_boundary(
                    time,
                    bc_times,
                    bc_v,
                    bc_rho,
                    bc_T,
                    bt_mode,
                    bt_x,
                    bt_y,
                    bt_par,
                    bn_mode,
                    bn_x,
                    bn_y,
                    bn_par,
                    bc0,
                )
                _mhd_boundary(
                    time + dt,
                    bc_times,
                    bc_v,
                    bc_rho,
                    bc_T,
                    bt_mode,
                    bt_x,
                    bt_y,
                    bt_par,
                    bn_mode,
                    bn_x,
                    bn_y,
                    bn_par,
                    bc1,
                )
                speed = max(
                    abs(bc0[1]) + _fast_speed_s(bc0[0], bc0[2], bc0[3], bc0[4], gamma),
                    abs(bc1[1]) + _fast_speed_s(bc1[0], bc1[2], bc1[3], bc1[4], gamma),
                )
                limit = cfl * min_dx / speed
                if dt > limit * (1 + 1e-12):
                    dt = limit
                    continue
                _rhs_into(U, bc0, r, faces, gamma, plm, gravity, k1, q, slopes, fluxes)
                for i in range(nr):
                    for k in range(5):
                        stage[i, k] = U[i, k] + dt * k1[i, k]
                if _admissible(stage, gamma):
                    if rk2:
                        _rhs_into(
                            stage,
                            bc1,
                            r,
                            faces,
                            gamma,
                            plm,
                            gravity,
                            k1,
                            q,
                            slopes,
                            fluxes,
                        )
                        for i in range(nr):
                            for k in range(5):
                                result[i, k] = 0.5 * (
                                    U[i, k] + stage[i, k] + dt * k1[i, k]
                                )
                    else:
                        result[:, :] = stage
                    if _admissible(result, gamma):
                        if time + dt == time:
                            raise RuntimeError("MHD timestep underflow")
                        U[:, :] = result
                        time += dt
                        rejected += attempt
                        accepted = True
                        break
                dt *= 0.5
                plm = False
            if not accepted:
                raise RuntimeError(
                    "MHD could not find a positive finite update after 24 retries"
                )

            if (
                p_r.size
                and p_step_idx < p_step_times.size
                and p_step_times[p_step_idx] <= time + 1e-7 * max(1.0, abs(time))
            ):
                p_step_idx, previous_particle_time = _catch_up_particles_huxt_batch(
                    p_r,
                    p_v,
                    p_active,
                    p_injected,
                    p_inj_times,
                    p_rel_times,
                    p_behaviors,
                    p_positive_time,
                    U,
                    r,
                    p_step_times,
                    p_step_idx,
                    previous_particle_time,
                    time,
                )

        _mhd_snapshot(
            U,
            gamma,
            br_cells,
            time,
            t_idx,
            v_out,
            rho_out,
            T_out,
            b_out,
            p_r,
            p_v,
            p_active,
            rec_r,
            rec_v,
            rec_t,
            rec_on,
        )
        t_idx += 1
    return time, rejected


@njit(cache=NUMBA_CACHE)
def _mhd_snapshot(
    U,
    gamma,
    br_cells,
    time,
    t_idx,
    v_out,
    rho_out,
    T_out,
    b_out,
    p_r,
    p_v,
    p_active,
    rec_r,
    rec_v,
    rec_t,
    rec_on,
):
    """Store the plasma and magnetic fields and the active tracers at an output time.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    gamma : float
        Adiabatic index.
    br_cells : ndarray
        Radial field at each cell centre, in T.
    time : float
        Current time, in s.
    t_idx : int
        Output time index.
    v_out, rho_out, T_out, b_out : ndarray
        Plasma and field output, filled in place.
    p_r, p_v, p_active : ndarray
        Tracer positions, speeds and activity.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Tracer output, filled in place.

    Returns
    -------
    None
    """
    for i in range(len(U)):
        q = _primitive_s(U[i, 0], U[i, 1], U[i, 2], U[i, 3], U[i, 4], gamma)
        v_out[t_idx, i] = q[1]
        rho_out[t_idx, i] = q[0]
        T_out[t_idx, i] = q[2] * M_P_SI / (q[0] * K_B_SI)
        b_out[t_idx, i, 0] = br_cells[i]
        b_out[t_idx, i, 1] = q[3]
        b_out[t_idx, i, 2] = q[4]
    _record_particles(time, t_idx, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on)


class MHDSolver(CompressibleSolver):
    """Propagate a radial-flow ideal-MHD state in SI units.

    ``br`` fixes radial magnetic flux. ``boundary`` and ``mhd_init`` accept
    only the transverse magnetic components ``bt`` and ``bn``.
    """

    def __init__(
        self,
        r_grid,
        gamma=1.5,
        cfl=None,
        reconstruction="plm",
        time_integration="rk2",
        verbose=False,
        pui=False,
        br=0.0,
        boundary=None,
        gravity=False,
    ):
        """Initialise a radial ideal-MHD solver.

        Parameters
        ----------
        r_grid : ndarray
            Radial cell centres, in m.
        gamma : float
            Adiabatic index.
        cfl : float, optional
            CFL number; defaults to 0.35.
        reconstruction, time_integration : str
            Spatial reconstruction and time-integration methods.
        verbose : bool
            Compatibility flag; no terminal output is produced.
        pui : bool
            Unsupported hydro PUI flag; must be False.
        br : float
            Radial field at the inner cell centre, in T.
        boundary : mapping, optional
            Transverse magnetic boundary values: numbers, in T, or the tabulated forms
            from ``time_series_boundary`` and ``periodic_boundary``.
        gravity : bool
            Whether to include solar gravity.

        Returns
        -------
        None
        """
        r_grid = np.asarray(r_grid, dtype=float)
        if (
            r_grid.ndim != 1
            or len(r_grid) < 3
            or not np.all(np.isfinite(r_grid))
            or np.any(np.diff(r_grid) <= 0)
            or r_grid[0] - 0.5 * (r_grid[1] - r_grid[0]) <= 0
        ):
            raise ValueError(
                "MHD requires at least 3 increasing positive shell centres"
            )
        if not np.isfinite(gamma) or gamma <= 1:
            raise ValueError("MHD gamma must exceed 1")
        if reconstruction not in ("plm", "pcm") or time_integration not in (
            "rk2",
            "euler",
        ):
            raise ValueError(
                "MHD supports pcm/plm reconstruction and euler/rk2 integration"
            )
        if cfl is None:
            cfl = 0.35
        if not np.isfinite(cfl) or not 0 < cfl <= 0.5:
            raise ValueError("MHD CFL must be in (0, 0.5]")
        if pui:
            raise ValueError(
                "The empirical hydro PUI source is not an MHD pickup-ion model"
            )
        if np.ndim(br) != 0 or not np.isfinite(br):
            raise ValueError(
                "br must be a finite scalar: r^2 Br is fixed in space and time"
            )
        super().__init__(
            r_grid,
            gamma,
            cfl,
            reconstruction=reconstruction,
            time_integration=time_integration,
            verbose=verbose,
        )
        self.magnetic_flux = float(br) * self.r[0] ** 2
        self.br = self.magnetic_flux / self.r**2
        self.gravity = bool(gravity)
        boundary = dict(boundary or {})
        if set(boundary) - {"bt", "bn"}:
            raise ValueError(
                "MHD boundary keys must be bt and bn; specify br separately"
            )
        self.boundary = {}
        for key in ("bt", "bn"):
            value = boundary.get(key, 0.0)
            if callable(value):
                raise TypeError(
                    "MHD boundary values must be numbers or tabulated boundaries"
                )
            self.boundary[key] = (
                value if isinstance(value, tuple) else constant_boundary(value)
            )
        self.U = np.zeros((self.nr, 5))

    def _set_initial_conditions(self, rho, v, T):
        """Set the initial plasma and magnetic profiles.

        Parameters
        ----------
        rho, v, T : ndarray
            Density, radial velocity, and temperature in SI units.

        Returns
        -------
        None
            ``self.U`` is updated in place.
        """
        q = np.zeros((self.nr, 5))
        q[:, 0], q[:, 1] = rho, v
        q[:, 2] = np.asarray(rho) * K_B_SI * np.asarray(T) / M_P_SI
        for k, key in ((3, "bt"), (4, "bn")):
            b = _eval_boundary(*self.boundary[key], self._initial_time)
            if not np.isfinite(b):
                raise ValueError("MHD boundary values must be finite")
            profile = self._mhd_init.get(key, b * self.r[0] / self.r)
            profile = np.asarray(profile, dtype=float)
            if profile.shape != (self.nr,):
                raise ValueError(f"mhd_init[{key!r}] must have shape ({self.nr},)")
            q[:, k] = profile
        if (
            not np.all(np.isfinite(q))
            or np.any(q[:, 0] <= SMALL_RHO)
            or np.any(q[:, 2] <= SMALL_P)
        ):
            raise ValueError(
                "Initial MHD density and pressure must be positive and finite"
            )
        for i in range(self.nr):
            self.U[i] = _conserved(q[i], self.gamma)

    def _run(self, t_grid, boundary, particles, outputs):
        """Advance the solution through the output times in compiled code.

        Parameters
        ----------
        t_grid : ndarray
            Output times, in s.
        boundary : tuple of ndarray
            Boundary sample times, velocity, density and temperature.
        particles : tuple of ndarray
            Packed tracer state and settings.
        outputs : tuple of ndarray
            Plasma and tracer output arrays, filled in place.

        Returns
        -------
        None
            ``self.U``, ``self.time`` and ``self.rejected_steps`` are updated.
        """
        v_out, rho_out, T_out = outputs[:3]
        self._b_out = np.zeros((len(t_grid), self.nr, 3))
        self.time, self.rejected_steps = _run_mhd(
            self.U,
            self.time,
            t_grid,
            *boundary,
            *self.boundary["bt"],
            *self.boundary["bn"],
            self.r,
            self.r_int,
            self.dx,
            self.min_dx,
            self.magnetic_flux,
            self.br,
            self.gamma,
            self.cfl,
            self.reconstruction == "plm",
            self.time_integration == "rk2",
            self.gravity,
            *particles,
            v_out,
            rho_out,
            T_out,
            self._b_out,
            *outputs[3:],
        )

    def solve(self, t_grid, v_bc, rho_bc, T_bc, *, mhd_init=None, **kwargs):
        """Run the MHD solver over an output-time grid.

        Parameters
        ----------
        t_grid : ndarray
            Strictly increasing output times, in s.
        v_bc, rho_bc, T_bc : float or ndarray
            Radial velocity, density, and temperature boundary conditions, constant or
            sampled at ``bc_times``.
        mhd_init : mapping, optional
            Initial ``bt`` and ``bn`` radial profiles, in T.
        **kwargs
            ``bc_times``, initial plasma profiles and particle options accepted by
            :meth:`CompressibleSolver.solve`.

        Returns
        -------
        dict
            Plasma, magnetic-field, solver, and optional particle results.
        """
        t_grid = np.asarray(t_grid, dtype=float)
        if (
            t_grid.ndim != 1
            or not len(t_grid)
            or not np.all(np.isfinite(t_grid))
            or np.any(np.diff(t_grid) <= 0)
        ):
            raise ValueError("MHD output times must be finite and strictly increasing")
        self._initial_time = t_grid[0]
        self._mhd_init = dict(mhd_init or {})
        if set(self._mhd_init) - {"bt", "bn"}:
            raise ValueError("mhd_init keys must be bt and bn")
        supplied = [
            kwargs.get(key) is not None for key in ("v_init", "rho_init", "T_init")
        ]
        if any(supplied) and not all(supplied):
            raise ValueError("Provide all of v_init, rho_init and T_init for a restart")
        if all(supplied):
            for key in ("v_init", "rho_init", "T_init"):
                if np.shape(kwargs[key]) != (self.nr,):
                    raise ValueError(f"{key} must have shape ({self.nr},)")
        result = super().solve(t_grid, v_bc, rho_bc, T_bc, **kwargs)
        for i, key in enumerate(MHD_COMPONENTS):
            result[key] = self._b_out[:, :, i]
        result["solver_info"].update(
            physics="ideal-mhd",
            riemann="hll",
            gravity=self.gravity,
            rejected_steps=self.rejected_steps,
        )
        return result


# Two-dimensional (radius, longitude) solver
#
# Cell states are [rho, rho*vr, E, rho*r*vt, rho*r*vn, Bn] (conserved) and
# [rho, vr, p, vt, vn, Bn, Br, Bt] (primitive), where t is towards increasing longitude
# and n is towards the north. Br is held on the radial faces of the cells and Bt on
# their longitude faces. Both are advanced by constrained transport, from the electric
# field along n at the corners of the cells, which keeps the divergence of B at zero.
# Fluxes are ordered [mass, radial momentum, energy, t momentum, n momentum, Bn,
# in-plane field], where the last is the flux of the field component that lies in the
# face and in the plane.
#
# The inner-boundary state of each longitude, bc, holds [rho, vr, p, Bn, Br, Br of a
# flux rope], where the last is on the innermost radial face of the domain. A flux rope
# is given by its flux function psi at the corners of the cells, with Br = dpsi / r dphi
# and Bt = -dpsi / dr. The array rope holds the electric field along n that carries it
# in, -dpsi / dt, and its Bt, at each corner.


@njit(cache=NUMBA_CACHE)
def _hll_flux_2d(
    rho_l,
    vx_l,
    va_l,
    vb_l,
    p_l,
    ba_l,
    bb_l,
    rho_r,
    vx_r,
    va_r,
    vb_r,
    p_r,
    ba_r,
    bb_r,
    bx,
    gamma,
):
    """Compute the HLL flux of ideal MHD through a face.

    x is the direction normal to the face, and a and b are the two directions that
    follow it in the cycle (r, t, n).

    Parameters
    ----------
    rho_l, vx_l, va_l, vb_l, p_l, ba_l, bb_l : float
        Left density, velocities, pressure and magnetic field in the face.
    rho_r, vx_r, va_r, vb_r, p_r, ba_r, bb_r : float
        The same for the right state.
    bx : float
        Magnetic field normal to the face, which the two states share.
    gamma : float
        Adiabatic index.

    Returns
    -------
    tuple of float
        Fluxes of mass, x, a and b momentum, energy, Ba and Bb.
    """
    bx2 = bx * bx / MU0
    bl2 = (ba_l * ba_l + bb_l * bb_l) / MU0
    br2 = (ba_r * ba_r + bb_r * bb_r) / MU0

    # Fast speeds along x
    a2 = gamma * p_l / rho_l
    total = a2 + (bx2 + bl2) / rho_l
    root = np.sqrt(max(total * total - 4.0 * a2 * bx2 / rho_l, 0.0))
    c_l = np.sqrt(0.5 * (total + root))
    a2 = gamma * p_r / rho_r
    total = a2 + (bx2 + br2) / rho_r
    root = np.sqrt(max(total * total - 4.0 * a2 * bx2 / rho_r, 0.0))
    c_r = np.sqrt(0.5 * (total + root))
    S_l = min(vx_l - c_l, vx_r - c_r)
    S_r = max(vx_l + c_l, vx_r + c_r)

    m_l = fx_l = fa_l = fb_l = e_l = fe_l = ga_l = gb_l = 0.0
    if S_r > 0.0:
        pt = p_l + 0.5 * (bx2 + bl2)
        m_l = rho_l * vx_l
        e_l = p_l / (gamma - 1.0) + 0.5 * (bx2 + bl2)
        e_l += 0.5 * rho_l * (vx_l * vx_l + va_l * va_l + vb_l * vb_l)
        fx_l = m_l * vx_l + pt - bx2
        fa_l = m_l * va_l - bx * ba_l / MU0
        fb_l = m_l * vb_l - bx * bb_l / MU0
        fe_l = (e_l + pt) * vx_l - bx * (vx_l * bx + va_l * ba_l + vb_l * bb_l) / MU0
        ga_l = vx_l * ba_l - va_l * bx
        gb_l = vx_l * bb_l - vb_l * bx
        if S_l >= 0.0:
            # Every wave moves in the positive direction
            return m_l, fx_l, fa_l, fb_l, fe_l, ga_l, gb_l

    pt = p_r + 0.5 * (bx2 + br2)
    m_r = rho_r * vx_r
    e_r = p_r / (gamma - 1.0) + 0.5 * (bx2 + br2)
    e_r += 0.5 * rho_r * (vx_r * vx_r + va_r * va_r + vb_r * vb_r)
    fx_r = m_r * vx_r + pt - bx2
    fa_r = m_r * va_r - bx * ba_r / MU0
    fb_r = m_r * vb_r - bx * bb_r / MU0
    fe_r = (e_r + pt) * vx_r - bx * (vx_r * bx + va_r * ba_r + vb_r * bb_r) / MU0
    ga_r = vx_r * ba_r - va_r * bx
    gb_r = vx_r * bb_r - vb_r * bx
    if S_r <= 0.0:
        return m_r, fx_r, fa_r, fb_r, fe_r, ga_r, gb_r

    scale = 1.0 / (S_r - S_l)
    both = S_l * S_r
    return (
        (S_r * m_l - S_l * m_r + both * (rho_r - rho_l)) * scale,
        (S_r * fx_l - S_l * fx_r + both * (m_r - m_l)) * scale,
        (S_r * fa_l - S_l * fa_r + both * (rho_r * va_r - rho_l * va_l)) * scale,
        (S_r * fb_l - S_l * fb_r + both * (rho_r * vb_r - rho_l * vb_l)) * scale,
        (S_r * fe_l - S_l * fe_r + both * (e_r - e_l)) * scale,
        (S_r * ga_l - S_l * ga_r + both * (ba_r - ba_l)) * scale,
        (S_r * gb_l - S_l * gb_r + both * (bb_r - bb_l)) * scale,
    )


@njit(cache=NUMBA_CACHE)
def _primitives_mhd_2d(U, br_f, bt_f, r, r_int, right, gamma, q):
    """Convert the conserved states and face fields of the plane to primitive variables.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nr, 6).
    br_f : ndarray
        Br on the radial faces, with shape (nlon, nr + 1).
    bt_f : ndarray
        Bt on the longitude faces, with shape (2 * nlon, nr). Row j is the face on the
        left of longitude j. Row nlon + j is the face on its right, and is only used
        at an open side.
    r, r_int : ndarray
        Cell-centre and interface radii.
    right : ndarray
        Index of the cell on the right of every longitude, or -1 at an open side.
    gamma : float
        Adiabatic index.
    q : ndarray
        Primitive states, with shape (nlon, nr, 8), filled in place.

    Returns
    -------
    None
    """
    nlon = U.shape[0]
    for j in range(nlon):
        jp = right[j] if right[j] >= 0 else nlon + j
        for i in range(U.shape[1]):
            rho = max(U[j, i, 0], SMALL_RHO)
            vr = U[j, i, 1] / rho
            vt = U[j, i, 3] / (rho * r[i])
            vn = U[j, i, 4] / (rho * r[i])
            bn = U[j, i, 5]
            # The mean of the radial flux through the two faces, so that a field that
            # falls as r**-2 is exact
            lo = r_int[i]
            hi = r_int[i + 1]
            br = 0.5 * (lo * lo * br_f[j, i] + hi * hi * br_f[j, i + 1]) / (r[i] * r[i])
            bt = 0.5 * (bt_f[j, i] + bt_f[jp, i])
            kinetic = 0.5 * rho * (vr * vr + vt * vt + vn * vn)
            magnetic = (br * br + bt * bt + bn * bn) / (2.0 * MU0)
            q[j, i, 0] = rho
            q[j, i, 1] = vr
            q[j, i, 2] = max((gamma - 1.0) * (U[j, i, 2] - kinetic - magnetic), SMALL_P)
            q[j, i, 3] = vt
            q[j, i, 4] = vn
            q[j, i, 5] = bn
            q[j, i, 6] = br
            q[j, i, 7] = bt


@njit(cache=NUMBA_CACHE)
def _radial_fluxes_mhd_2d(q, br_f, gamma, use_plm, slopes, fluxes):
    """Compute the fluxes through the radial faces of one longitude.

    The reconstruction is that of the hydro solvers: limited slopes in the interior, a
    one-sided slope in the boundary cell and linear extrapolation to the outer face.

    Parameters
    ----------
    q : ndarray
        Primitive states of the longitude, with shape (nr, 8).
    br_f : ndarray
        Br on the nr + 1 radial faces.
    gamma : float
        Adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    slopes : ndarray
        Work array, with shape (nr, 8).
    fluxes : ndarray
        Fluxes through the radial faces, with shape (nr + 1, 7), filled in place. The
        inner face of the boundary cell is not used.

    Returns
    -------
    None
    """
    nr = q.shape[0]
    plm = use_plm and nr >= 3
    for k in range(8):
        slopes[0, k] = q[1, k] - q[0, k] if plm else 0.0
        slopes[nr - 1, k] = 0.0
    for i in range(1, nr - 1):
        for k in range(8):
            if plm:
                slopes[i, k] = _mc_limiter(q[i, k] - q[i - 1, k], q[i + 1, k] - q[i, k])
            else:
                slopes[i, k] = 0.0

    weight = 0.5 if use_plm else 0.0
    prev = max(nr - 2, 0)
    for i in range(1, nr + 1):
        lo = i - 1
        if i < nr:
            rho_l = max(q[lo, 0] + 0.5 * slopes[lo, 0], SMALL_RHO)
            vr_l = q[lo, 1] + 0.5 * slopes[lo, 1]
            p_l = max(q[lo, 2] + 0.5 * slopes[lo, 2], SMALL_P)
            vt_l = q[lo, 3] + 0.5 * slopes[lo, 3]
            vn_l = q[lo, 4] + 0.5 * slopes[lo, 4]
            bn_l = q[lo, 5] + 0.5 * slopes[lo, 5]
            bt_l = q[lo, 7] + 0.5 * slopes[lo, 7]
            rho_r = max(q[i, 0] - 0.5 * slopes[i, 0], SMALL_RHO)
            vr_r = q[i, 1] - 0.5 * slopes[i, 1]
            p_r = max(q[i, 2] - 0.5 * slopes[i, 2], SMALL_P)
            vt_r = q[i, 3] - 0.5 * slopes[i, 3]
            vn_r = q[i, 4] - 0.5 * slopes[i, 4]
            bn_r = q[i, 5] - 0.5 * slopes[i, 5]
            bt_r = q[i, 7] - 0.5 * slopes[i, 7]
        else:
            # Outer boundary - 2nd order extrapolation of the last two cells
            rho_l = max(q[lo, 0] + weight * (q[lo, 0] - q[prev, 0]), SMALL_RHO)
            vr_l = q[lo, 1] + weight * (q[lo, 1] - q[prev, 1])
            p_l = max(q[lo, 2] + weight * (q[lo, 2] - q[prev, 2]), SMALL_P)
            vt_l = q[lo, 3] + weight * (q[lo, 3] - q[prev, 3])
            vn_l = q[lo, 4] + weight * (q[lo, 4] - q[prev, 4])
            bn_l = q[lo, 5] + weight * (q[lo, 5] - q[prev, 5])
            bt_l = q[lo, 7] + weight * (q[lo, 7] - q[prev, 7])
            rho_r, vr_r, p_r, vt_r, vn_r = rho_l, vr_l, p_l, vt_l, vn_l
            bn_r, bt_r = bn_l, bt_l
        # Along r, the directions that follow are t and n
        (
            fluxes[i, 0],
            fluxes[i, 1],
            fluxes[i, 3],
            fluxes[i, 4],
            fluxes[i, 2],
            fluxes[i, 6],
            fluxes[i, 5],
        ) = _hll_flux_2d(
            rho_l,
            vr_l,
            vt_l,
            vn_l,
            p_l,
            bt_l,
            bn_l,
            rho_r,
            vr_r,
            vt_r,
            vn_r,
            p_r,
            bt_r,
            bn_r,
            br_f[i],
            gamma,
        )


@njit(cache=NUMBA_CACHE)
def _azimuthal_fluxes_mhd_2d(q, i, bt_f, gamma, use_plm, left, right, slopes, fluxes):
    """Compute the fluxes through the longitude faces of one radial shell.

    Parameters
    ----------
    q : ndarray
        Primitive states of the plane, with shape (nlon, nr, 8).
    i : int
        Radial index of the shell.
    bt_f : ndarray
        Bt on the longitude faces, with shape (2 * nlon, nr).
    gamma : float
        Adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    slopes : ndarray
        Work array, with shape (nlon, 8).
    fluxes : ndarray
        Fluxes, with shape (2 * nlon, 7), filled in place. Entry j is the face on
        the left of longitude j. Entry nlon + j is the face on its right, and is
        only filled at an open side.

    Returns
    -------
    None
    """
    nlon = q.shape[0]
    for j in range(nlon):
        jm = left[j]
        jp = right[j]
        for k in range(8):
            # The state beyond an open side is the cell's own, leaving no slope
            if use_plm and jm >= 0 and jp >= 0:
                slopes[j, k] = _mc_limiter(
                    q[j, i, k] - q[jm, i, k], q[jp, i, k] - q[j, i, k]
                )
            else:
                slopes[j, k] = 0.0

    for j in range(nlon):
        jm = left[j]
        rho_r = max(q[j, i, 0] - 0.5 * slopes[j, 0], SMALL_RHO)
        vr_r = q[j, i, 1] - 0.5 * slopes[j, 1]
        p_r = max(q[j, i, 2] - 0.5 * slopes[j, 2], SMALL_P)
        vt_r = q[j, i, 3] - 0.5 * slopes[j, 3]
        vn_r = q[j, i, 4] - 0.5 * slopes[j, 4]
        bn_r = q[j, i, 5] - 0.5 * slopes[j, 5]
        br_r = q[j, i, 6] - 0.5 * slopes[j, 6]
        if jm >= 0:
            rho_l = max(q[jm, i, 0] + 0.5 * slopes[jm, 0], SMALL_RHO)
            vr_l = q[jm, i, 1] + 0.5 * slopes[jm, 1]
            p_l = max(q[jm, i, 2] + 0.5 * slopes[jm, 2], SMALL_P)
            vt_l = q[jm, i, 3] + 0.5 * slopes[jm, 3]
            vn_l = q[jm, i, 4] + 0.5 * slopes[jm, 4]
            bn_l = q[jm, i, 5] + 0.5 * slopes[jm, 5]
            br_l = q[jm, i, 6] + 0.5 * slopes[jm, 6]
        else:
            rho_l, vr_l, p_l, vt_l, vn_l = rho_r, vr_r, p_r, vt_r, vn_r
            bn_l, br_l = bn_r, br_r
        # Along t, the directions that follow are n and r
        (
            fluxes[j, 0],
            fluxes[j, 3],
            fluxes[j, 4],
            fluxes[j, 1],
            fluxes[j, 2],
            fluxes[j, 5],
            fluxes[j, 6],
        ) = _hll_flux_2d(
            rho_l,
            vt_l,
            vn_l,
            vr_l,
            p_l,
            bn_l,
            br_l,
            rho_r,
            vt_r,
            vn_r,
            vr_r,
            p_r,
            bn_r,
            br_r,
            bt_f[j, i],
            gamma,
        )

        if right[j] < 0:
            # An open side on the right: the cell has no slope, so its own state
            f = nlon + j
            (
                fluxes[f, 0],
                fluxes[f, 3],
                fluxes[f, 4],
                fluxes[f, 1],
                fluxes[f, 2],
                fluxes[f, 5],
                fluxes[f, 6],
            ) = _hll_flux_2d(
                q[j, i, 0],
                q[j, i, 3],
                q[j, i, 4],
                q[j, i, 1],
                q[j, i, 2],
                q[j, i, 5],
                q[j, i, 6],
                q[j, i, 0],
                q[j, i, 3],
                q[j, i, 4],
                q[j, i, 1],
                q[j, i, 2],
                q[j, i, 5],
                q[j, i, 6],
                bt_f[f, i],
                gamma,
            )


@njit(cache=NUMBA_CACHE)
def _corner_fields_mhd_2d(q, flux_r, flux_lon, left, right, emf):
    """Compute the electric field along n at the corners of the cells.

    The field at a corner is the mean of that at the four faces that meet there, with
    corrections that take its gradients from the upwind side (Gardiner & Stone, 2005).
    For a flow along the grid this is the upwind field of the 1D scheme.

    Parameters
    ----------
    q : ndarray
        Primitive states of the plane, with shape (nlon, nr, 8).
    flux_r : ndarray
        Fluxes through the radial faces, with shape (nlon, nr + 1, 7).
    flux_lon : ndarray
        Fluxes through the longitude faces, with shape (nr, 2 * nlon, 7).
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    emf : ndarray
        Electric field along n, with shape (2 * nlon, nr + 1), filled in place.
        Entry (f, i) is the corner of longitude face f at the inner face of radial
        cell i, with the longitude faces numbered as for Bt. The corners of the
        boundary cells, with i below 2, are not set.

    Returns
    -------
    None
    """
    nlon = q.shape[0]
    nr = q.shape[1]
    for f in range(2 * nlon):
        # Cells on the low and high sides of the face. At an open side both are the
        # cell beside it.
        if f < nlon:
            jh = f
            jl = left[f] if left[f] >= 0 else f
        else:
            jl = f - nlon
            if right[jl] >= 0:
                continue
            jh = jl
        for i in range(2, nr + 1):
            # Cells inside and outside the corner. Beyond the outer boundary is a
            # copy of the last cell.
            lo = i - 1
            hi = min(i, nr - 1)
            # The electric field is minus the flux of Bt through a radial face, and
            # the flux of Br through a longitude face
            e_l = -flux_r[jl, i, 6]
            e_h = -flux_r[jh, i, 6]
            e_lo = flux_lon[lo, f, 6]
            e_hi = flux_lon[hi, f, 6]
            c_l_lo = q[jl, lo, 3] * q[jl, lo, 6] - q[jl, lo, 1] * q[jl, lo, 7]
            c_h_lo = q[jh, lo, 3] * q[jh, lo, 6] - q[jh, lo, 1] * q[jh, lo, 7]
            c_l_hi = q[jl, hi, 3] * q[jl, hi, 6] - q[jl, hi, 1] * q[jl, hi, 7]
            c_h_hi = q[jh, hi, 3] * q[jh, hi, 6] - q[jh, hi, 1] * q[jh, hi, 7]
            field = e_l + e_h + e_lo + e_hi

            # Gradients in longitude, from the cells upwind in radius
            mass = flux_r[jl, i, 0]
            if mass > 0.0:
                field += e_lo - c_l_lo
            elif mass < 0.0:
                field += e_hi - c_l_hi
            else:
                field += 0.5 * (e_lo - c_l_lo + e_hi - c_l_hi)
            mass = flux_r[jh, i, 0]
            if mass > 0.0:
                field += e_lo - c_h_lo
            elif mass < 0.0:
                field += e_hi - c_h_hi
            else:
                field += 0.5 * (e_lo - c_h_lo + e_hi - c_h_hi)

            # Gradients in radius, from the cells upwind in longitude
            mass = flux_lon[lo, f, 0]
            if mass > 0.0:
                field += e_l - c_l_lo
            elif mass < 0.0:
                field += e_h - c_h_lo
            else:
                field += 0.5 * (e_l - c_l_lo + e_h - c_h_lo)
            mass = flux_lon[hi, f, 0]
            if mass > 0.0:
                field += e_l - c_l_hi
            elif mass < 0.0:
                field += e_h - c_h_hi
            else:
                field += 0.5 * (e_l - c_l_hi + e_h - c_h_hi)
            emf[f, i] = 0.25 * field


@njit(cache=NUMBA_CACHE)
def _boundary_field_mhd_2d(bc, br_f, rope, omega, r, r_int, dphi, dt, left, right, emf):
    """Set the electric field at the corners of the innermost radial faces of the domain.

    The differences between the corners take Br on those faces to its boundary values
    at the end of the step. Their mean is that of a boundary which rotates with the Sun,
    and of the flux ropes that come through it.

    Parameters
    ----------
    bc : ndarray
        Inner-boundary state of each longitude at the end of the step, with shape
        (nlon, 6).
    br_f : ndarray
        Br on the radial faces at the start of the step.
    rope : ndarray
        The electric field of the flux ropes, and their Bt, at each corner, with shape
        (2, 2 * nlon).
    omega : float
        Rotation rate of the Sun, in rad/s.
    r, r_int : ndarray
        Cell-centre and interface radii.
    dphi : float
        Cell width in longitude, in rad.
    dt : float
        Time step.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    emf : ndarray
        Electric field along n at the corners, as in :func:`_corner_fields_mhd_2d`.
        The entries with radial index 1 are filled in place.

    Returns
    -------
    None
    """
    nlon = bc.shape[0]
    scale = (r[0] / r_int[1]) ** 2
    step = r_int[1] * dphi / dt
    rotation = omega * r[0] * r[0] / r_int[1]

    # A range of longitudes with open sides starts at a cell with nothing on its left
    periodic = True
    for start in range(nlon):
        if left[start] >= 0:
            continue
        periodic = False
        j = start
        f = start
        value = 0.0
        total = 0.0
        count = 0
        while True:
            emf[f, 1] = value
            edge = bc[j, 4] if left[j] < 0 else 0.5 * (bc[left[j], 4] + bc[j, 4])
            total += rotation * edge + rope[0, f] - value
            count += 1
            value -= step * (scale * bc[j, 4] + bc[j, 5] - br_f[j, 1])
            if right[j] < 0:
                f = nlon + j
                emf[f, 1] = value
                total += rotation * bc[j, 4] + rope[0, f] - value
                count += 1
                break
            j = right[j]
            f = j
        shift = total / count
        j = start
        emf[j, 1] += shift
        while right[j] >= 0:
            j = right[j]
            emf[j, 1] += shift
        emf[nlon + j, 1] += shift

    if periodic:
        # The flux through the inner boundary cannot change all the way round the Sun
        excess = 0.0
        for j in range(nlon):
            excess += scale * bc[j, 4] + bc[j, 5] - br_f[j, 1]
        excess /= nlon
        j = 0
        value = 0.0
        total = 0.0
        for _ in range(nlon):
            emf[j, 1] = value
            total += rotation * 0.5 * (bc[left[j], 4] + bc[j, 4]) + rope[0, j] - value
            value -= step * (scale * bc[j, 4] + bc[j, 5] - br_f[j, 1] - excess)
            j = right[j]
        shift = total / nlon
        for j in range(nlon):
            emf[j, 1] += shift


@njit(cache=NUMBA_CACHE)
def _get_dt_mhd_2d(q, min_dx, inv_arc, gamma, cfl):
    """Return the CFL-limited time step for the plane.

    Parameters
    ----------
    q : ndarray
        Primitive states of the plane, with shape (nlon, nr, 8).
    min_dx : float
        Smallest radial cell width.
    inv_arc : ndarray
        Reciprocal of each cell's width in longitude.
    gamma, cfl : float
        Adiabatic index and CFL number.

    Returns
    -------
    float
        Stable time step. The signal rates of the two directions are summed, as they
        are updated together. The fast speed is taken as its largest over all
        directions, which saves finding it along each one.
    """
    max_rate = 0.0
    for j in range(q.shape[0]):
        for i in range(q.shape[1]):
            rho = q[j, i, 0]
            field = q[j, i, 5] ** 2 + q[j, i, 6] ** 2 + q[j, i, 7] ** 2
            c = np.sqrt((gamma * q[j, i, 2] + field / MU0) / rho)
            rate = (abs(q[j, i, 1]) + c) / min_dx + (abs(q[j, i, 3]) + c) * inv_arc[i]
            max_rate = max(max_rate, rate)

    if max_rate == 0:
        return 1.0

    return cfl / max_rate


@njit(cache=NUMBA_CACHE)
def _boundary_state_mhd_2d(
    t, bc_times, bc_v, bc_rho, bc_T, bc_bn, bc_br, bc_psi, r_int, dphi, right, bc, psi
):
    """Interpolate the inner-boundary state of every longitude to a time.

    Parameters
    ----------
    t : float
        Time, in s.
    bc_times : ndarray
        Sample times of the boundary conditions.
    bc_v, bc_rho, bc_T, bc_bn, bc_br : ndarray
        Inner-boundary samples in SI units, with shape (nlon, len(bc_times)).
    bc_psi : ndarray
        Flux function of the flux ropes at the corners, in T m, with shape
        (2 * nlon, len(bc_times)).
    r_int : ndarray
        Interface radii.
    dphi : float
        Cell width in longitude, in rad.
    right : ndarray
        Index of the cell on the right of every longitude, or -1 at an open side.
    bc : ndarray
        Inner-boundary density, radial velocity, pressure, Bn, Br, and Br of the flux
        ropes of each longitude, with shape (nlon, 6), filled in place.
    psi : ndarray
        Flux function at the corners, with shape (2 * nlon), filled in place.

    Returns
    -------
    None
    """
    n = bc_times.size
    if n == 1 or t <= bc_times[0]:
        lower, upper, weight = 0, 0, 0.0
    elif t >= bc_times[n - 1]:
        lower, upper, weight = n - 1, n - 1, 0.0
    else:
        upper = np.searchsorted(bc_times, t, side="right")
        lower = upper - 1
        weight = (t - bc_times[lower]) / (bc_times[upper] - bc_times[lower])
    for j in range(bc.shape[0]):
        rho = bc_rho[j, lower] + weight * (bc_rho[j, upper] - bc_rho[j, lower])
        T = bc_T[j, lower] + weight * (bc_T[j, upper] - bc_T[j, lower])
        bc[j, 0] = rho
        bc[j, 1] = bc_v[j, lower] + weight * (bc_v[j, upper] - bc_v[j, lower])
        bc[j, 2] = rho * K_B_SI * T / M_P_SI
        bc[j, 3] = bc_bn[j, lower] + weight * (bc_bn[j, upper] - bc_bn[j, lower])
        bc[j, 4] = bc_br[j, lower] + weight * (bc_br[j, upper] - bc_br[j, lower])
    nlon = bc.shape[0]
    for f in range(2 * nlon):
        psi[f] = bc_psi[f, lower] + weight * (bc_psi[f, upper] - bc_psi[f, lower])
    for j in range(nlon):
        jp = right[j] if right[j] >= 0 else nlon + j
        bc[j, 5] = (psi[jp] - psi[j]) / (r_int[1] * dphi)


@njit(cache=NUMBA_CACHE)
def _set_boundary_mhd_2d(U, br_f, bt_f, bc, rope, omega, r, r_int, left, right, gamma):
    """Set the inner-boundary cells, which rotate with the Sun.

    In the inertial frame of the solver, the flow in the cells is radial and the field
    lines trail behind the rotation, with Bt = -omega * r * Br / vr.

    Parameters
    ----------
    U : ndarray
        Conserved states, updated in place.
    br_f, bt_f : ndarray
        Br on the radial faces and Bt on the longitude faces. Those of the boundary
        cells that lie on the inner boundary are updated in place.
    bc : ndarray
        Inner-boundary state of each longitude.
    rope : ndarray
        The electric field of the flux ropes, and their Bt, at each corner.
    omega : float
        Rotation rate of the Sun, in rad/s.
    r, r_int : ndarray
        Cell-centre and interface radii.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    gamma : float
        Adiabatic index.

    Returns
    -------
    None
    """
    nlon = U.shape[0]
    spiral = -omega * r[0]
    for j in range(nlon):
        br_f[j, 0] = bc[j, 4] * (r[0] / r_int[0]) ** 2
        br_f[j, 0] += bc[j, 5] * (r_int[1] / r_int[0]) ** 2
        bt = spiral * bc[j, 4] / bc[j, 1]
        if left[j] >= 0:
            jm = left[j]
            bt_f[j, 0] = 0.5 * (bt + spiral * bc[jm, 4] / bc[jm, 1]) + rope[1, j]
        else:
            bt_f[j, 0] = bt + rope[1, j]
        if right[j] < 0:
            bt_f[nlon + j, 0] = bt + rope[1, nlon + j]
    for j in range(nlon):
        jp = right[j] if right[j] >= 0 else nlon + j
        rho = bc[j, 0]
        vr = bc[j, 1]
        bn = bc[j, 3]
        # The energy is for the field that the faces of the cell give at its centre
        lo = r_int[0]
        hi = r_int[1]
        br = 0.5 * (lo * lo * br_f[j, 0] + hi * hi * br_f[j, 1]) / (r[0] * r[0])
        bt = 0.5 * (bt_f[j, 0] + bt_f[jp, 0])
        U[j, 0, 0] = rho
        U[j, 0, 1] = rho * vr
        U[j, 0, 2] = bc[j, 2] / (gamma - 1.0) + 0.5 * rho * vr * vr
        U[j, 0, 2] += (br * br + bt * bt + bn * bn) / (2.0 * MU0)
        U[j, 0, 3] = 0.0
        U[j, 0, 4] = 0.0
        U[j, 0, 5] = bn


@njit(cache=NUMBA_CACHE)
def _step_euler_mhd_2d(
    U,
    br_f,
    bt_f,
    U_new,
    br_new,
    bt_new,
    bc,
    rope,
    omega,
    r,
    r_int,
    A,
    V,
    dphi,
    dt,
    gamma,
    use_plm,
    gravity,
    left,
    right,
    q,
    slopes_r,
    slopes_lon,
    flux_r,
    flux_lon,
    emf,
):
    """Take an unsplit Euler step of the plane, including spherical geometry.

    Parameters
    ----------
    U, br_f, bt_f : ndarray
        Conserved states, with shape (nlon, nr, 6), Br on the radial faces and Bt on
        the longitude faces.
    U_new, br_new, bt_new : ndarray
        The same after the step, filled in place.
    bc : ndarray
        Inner-boundary state of each longitude.
    rope : ndarray
        The electric field of the flux ropes, and their Bt, at each corner.
    omega : float
        Rotation rate of the Sun, in rad/s.
    r, r_int, A, V : ndarray
        Cell-centre radii, interface radii, interface areas and cell volumes.
    dphi : float
        Cell width in longitude, in rad.
    dt, gamma : float
        Time step and adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    gravity : bool
        Whether to include the gravity of the Sun.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    q : ndarray
        Primitive states of U, as from :func:`_primitives_mhd_2d`.
    slopes_r, slopes_lon, flux_r, flux_lon : ndarray
        Work arrays.
    emf : ndarray
        Electric field along n at the corners. Its entries with radial index 1 are
        those from :func:`_boundary_field_mhd_2d`. The others are work space.

    Returns
    -------
    None
    """
    nlon = U.shape[0]
    nr = U.shape[1]
    for j in range(nlon):
        _radial_fluxes_mhd_2d(q[j], br_f[j], gamma, use_plm, slopes_r, flux_r[j])
    for i in range(1, nr):
        _azimuthal_fluxes_mhd_2d(
            q, i, bt_f, gamma, use_plm, left, right, slopes_lon, flux_lon[i]
        )
    _corner_fields_mhd_2d(q, flux_r, flux_lon, left, right, emf)

    for j in range(nlon):
        # Face on the right of this longitude
        jp = right[j] if right[j] >= 0 else nlon + j
        for i in range(1, nr):
            if V[i] <= 0:
                U_new[j, i, :] = U[j, i, :]
                continue

            inv_V = 1.0 / V[i]
            rho = q[j, i, 0]
            vr = q[j, i, 1]
            vt = q[j, i, 3]
            vn = q[j, i, 4]
            lo = r_int[i]
            hi = r_int[i + 1]
            # (A[i + 1] - A[i]) / V[i] is 2 / r for a thin shell
            bend = (A[i + 1] - A[i]) * inv_V
            inv_arc = 0.5 * bend / dphi
            # Area of the cell in the plane, for each radian of longitude
            area = 0.5 * (hi - lo) * (hi + lo)
            f_lo = flux_r[j, i]
            f_hi = flux_r[j, i + 1]
            g_lo = flux_lon[i, j]
            g_hi = flux_lon[i, jp]

            d_rho = -(A[i + 1] * f_hi[0] - A[i] * f_lo[0]) * inv_V
            d_rho -= inv_arc * (g_hi[0] - g_lo[0])

            # Geometric source terms: the pressure, the tension of the radial field
            # and the centrifugal force. The tension is written with the field on the
            # two radial faces, so that it balances the stress of a field that falls
            # as r**-2.
            d_mom = -(A[i + 1] * f_hi[1] - A[i] * f_lo[1]) * inv_V
            d_mom -= inv_arc * (g_hi[1] - g_lo[1])
            d_mom += bend * (q[j, i, 2] + br_f[j, i] * br_f[j, i + 1] / (2.0 * MU0))
            d_mom += 0.5 * bend * rho * (vt * vt + vn * vn)

            d_ener = -(A[i + 1] * f_hi[2] - A[i] * f_lo[2]) * inv_V
            d_ener -= inv_arc * (g_hi[2] - g_lo[2])

            # Angular momentum, and the n momentum times radius, have no source terms
            d_axial = -(A[i + 1] * hi * f_hi[3] - A[i] * lo * f_lo[3]) * inv_V
            d_axial -= (g_hi[3] - g_lo[3]) / dphi
            d_north = -(A[i + 1] * hi * f_hi[4] - A[i] * lo * f_lo[4]) * inv_V
            d_north -= (g_hi[4] - g_lo[4]) / dphi

            # Bn is the flux through the area of the cell in the plane
            d_bn = -(hi * f_hi[5] - lo * f_lo[5]) / area
            d_bn -= (g_hi[5] - g_lo[5]) * (hi - lo) / (area * dphi)

            if gravity:
                pull = -GM_SUN / (r[i] * r[i])
                d_mom += rho * pull
                d_ener += rho * vr * pull

            U_new[j, i, 0] = U[j, i, 0] + dt * d_rho
            U_new[j, i, 1] = U[j, i, 1] + dt * d_mom
            U_new[j, i, 2] = U[j, i, 2] + dt * d_ener
            U_new[j, i, 3] = U[j, i, 3] + dt * d_axial
            U_new[j, i, 4] = U[j, i, 4] + dt * d_north
            U_new[j, i, 5] = U[j, i, 5] + dt * d_bn

            # Reset if unphysical
            if U_new[j, i, 0] < SMALL_RHO or U_new[j, i, 2] < SMALL_P:
                U_new[j, i, :] = U[j, i, :]

    # Constrained transport: the field through a face changes by the electric field
    # along its edges, each of which is shared with the next face
    for j in range(nlon):
        jp = right[j] if right[j] >= 0 else nlon + j
        for i in range(1, nr + 1):
            br_new[j, i] = br_f[j, i] - dt * (emf[jp, i] - emf[j, i]) / (
                r_int[i] * dphi
            )
    for f in range(2 * nlon):
        if f >= nlon and right[f - nlon] >= 0:
            continue
        for i in range(1, nr):
            lo = r_int[i]
            hi = r_int[i + 1]
            area = 0.5 * (hi - lo) * (hi + lo)
            bt_new[f, i] = (
                bt_f[f, i] + dt * (hi * emf[f, i + 1] - lo * emf[f, i]) / area
            )

    _set_boundary_mhd_2d(
        U_new, br_new, bt_new, bc, rope, omega, r, r_int, left, right, gamma
    )


@njit(cache=NUMBA_CACHE)
def _mhd_snapshot_2d(q, row, out):
    """Store the plasma and magnetic field of the plane at one output time.

    Parameters
    ----------
    q : ndarray
        Primitive states of the plane, with shape (nlon, nr, 8).
    row : int
        Output time index.
    out : ndarray
        Radial velocity, density, temperature, t and n velocity, Br, Bt and Bn, with
        shape (8, nt, nr, nlon), filled in place.

    Returns
    -------
    None
    """
    for i in range(q.shape[1]):
        for j in range(q.shape[0]):
            rho = q[j, i, 0]
            out[0, row, i, j] = q[j, i, 1]
            out[1, row, i, j] = rho
            out[2, row, i, j] = q[j, i, 2] * M_P_SI / (rho * K_B_SI)
            out[3, row, i, j] = q[j, i, 3]
            out[4, row, i, j] = q[j, i, 4]
            out[5, row, i, j] = q[j, i, 6]
            out[6, row, i, j] = q[j, i, 7]
            out[7, row, i, j] = q[j, i, 5]


@njit(cache=NUMBA_CACHE, nogil=True)
def _run_mhd_2d(
    U,
    br_f,
    bt_f,
    time,
    t_grid,
    n_skip,
    bc_times,
    bc_v,
    bc_rho,
    bc_T,
    bc_bn,
    bc_br,
    bc_psi,
    omega,
    gravity,
    r,
    r_int,
    A,
    V,
    min_dx,
    dphi,
    left,
    right,
    gamma,
    cfl,
    use_plm,
    rk2,
    p_r,
    p_v,
    p_active,
    p_injected,
    p_inj_times,
    p_rel_times,
    p_behaviors,
    p_positive_time,
    p_start,
    p_step_times,
    tracers_2d,
    lon_grid,
    p_lon,
    p_cells,
    p_homes,
    out,
    rec_r,
    rec_v,
    rec_t,
    rec_on,
    rec_lon,
):
    """Advance the plane through every output time, with the tracers of all longitudes.

    Parameters
    ----------
    U, br_f, bt_f : ndarray
        Conserved states, with shape (nlon, nr, 6), Br on the radial faces and Bt on
        the longitude faces, updated in place.
    time : float
        Initial time, in s.
    t_grid : ndarray
        Output times, in s.
    n_skip : int
        Number of leading output times whose plasma is not stored.
    bc_times, bc_v, bc_rho, bc_T, bc_bn, bc_br : ndarray
        Inner-boundary sample times, and samples in SI units with shape
        (nlon, len(bc_times)).
    bc_psi : ndarray
        Flux function of the flux ropes at the corners, in T m, with shape
        (2 * nlon, len(bc_times)).
    omega : float
        Rotation rate of the Sun, in rad/s.
    gravity : bool
        Whether to include the gravity of the Sun.
    r, r_int, A, V : ndarray
        Cell-centre radii, interface radii, interface areas and cell volumes.
    min_dx, dphi : float
        Smallest radial cell width and cell width in longitude.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    gamma, cfl : float
        Adiabatic index and CFL number.
    use_plm, rk2 : bool
        PLM reconstruction and RK2 integration switches.
    p_r, p_v, p_active, p_injected : ndarray
        Tracer positions, speeds, and active and injected flags, updated in place.
    p_inj_times, p_rel_times, p_behaviors, p_positive_time : ndarray
        Tracer injection and release times, behaviours and positive-time flags.
    p_start : ndarray
        Index of the first tracer of each longitude, with the total count appended.
    p_step_times : ndarray
        Times at which the tracers are moved, in s.
    tracers_2d : bool
        Whether the tracers move in longitude as well as radius.
    lon_grid : ndarray
        Longitude of each cell centre, in rad.
    p_lon, p_cells, p_homes : ndarray
        Tracer longitudes and cell indices, updated in place when ``tracers_2d`` is
        set, and the index of the longitude at which each tracer is injected.
    out : ndarray
        Plasma and magnetic field at each kept output time, as in
        :func:`_mhd_snapshot_2d`, filled in place.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Recorded tracer radii, speeds, times and active flags, filled in place.
    rec_lon : ndarray
        Recorded tracer longitudes, filled in place when ``tracers_2d`` is set.

    Returns
    -------
    float
        Final simulation time, in s.
    """
    nlon = U.shape[0]
    nr = U.shape[1]
    nt = t_grid.size
    U1 = np.empty_like(U)
    U2 = np.empty_like(U)
    br_1 = br_f.copy()
    br_2 = br_f.copy()
    bt_1 = bt_f.copy()
    bt_2 = bt_f.copy()
    q = np.empty((nlon, nr, 8))
    slopes_r = np.empty((nr, 8))
    slopes_lon = np.empty((nlon, 8))
    flux_r = np.zeros((nlon, nr + 1, 7))
    flux_lon = np.zeros((nr, 2 * nlon, 7))
    emf = np.zeros((2 * nlon, nr + 1))
    bc = np.empty((nlon, 6))
    rope = np.zeros((2, 2 * nlon))
    psi = np.empty(2 * nlon)
    psi_old = np.empty(2 * nlon)
    _boundary_state_mhd_2d(
        time,
        bc_times,
        bc_v,
        bc_rho,
        bc_T,
        bc_bn,
        bc_br,
        bc_psi,
        r_int,
        dphi,
        right,
        bc,
        psi_old,
    )

    # A single longitude has no neighbours, so no limit from the longitude direction
    inv_arc = np.zeros(nr)
    if nlon > 1:
        for i in range(nr):
            if V[i] > 0:
                inv_arc[i] = 0.5 * (A[i + 1] - A[i]) / V[i] / dphi

    p_step_idx = np.searchsorted(p_step_times, time, side="right")
    previous_particle_time = time

    t_idx = 0
    if abs(t_grid[0] - time) < 1e-5:
        if n_skip == 0:
            _primitives_mhd_2d(U, br_f, bt_f, r, r_int, right, gamma, q)
            _mhd_snapshot_2d(q, 0, out)
        _record_particles(time, 0, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on)
        if tracers_2d:
            _record_tracer_longitudes(0, p_lon, p_active, rec_lon)
        t_idx = 1

    while t_idx < nt:
        target_time = t_grid[t_idx]

        while time < target_time:
            _primitives_mhd_2d(U, br_f, bt_f, r, r_int, right, gamma, q)
            dt = _get_dt_mhd_2d(q, min_dx, inv_arc, gamma, cfl)
            if time + dt > target_time:
                dt = target_time - time

            # Inner boundary at the end of the step. The electric field that takes
            # Br there is the same for each stage of the step.
            _boundary_state_mhd_2d(
                time + dt,
                bc_times,
                bc_v,
                bc_rho,
                bc_T,
                bc_bn,
                bc_br,
                bc_psi,
                r_int,
                dphi,
                right,
                bc,
                psi,
            )
            # The flux ropes are carried in by the flow through the boundary, so their
            # Bt there follows from how fast their flux function changes
            for f in range(2 * nlon):
                inside = f if f < nlon else f - nlon
                beside = left[f] if f < nlon and left[f] >= 0 else inside
                change = (psi[f] - psi_old[f]) / dt
                rope[0, f] = -change
                rope[1, f] = 2.0 * change / (bc[inside, 1] + bc[beside, 1])
                psi_old[f] = psi[f]
            _boundary_field_mhd_2d(
                bc, br_f, rope, omega, r, r_int, dphi, dt, left, right, emf
            )

            _step_euler_mhd_2d(
                U,
                br_f,
                bt_f,
                U1,
                br_1,
                bt_1,
                bc,
                rope,
                omega,
                r,
                r_int,
                A,
                V,
                dphi,
                dt,
                gamma,
                use_plm,
                gravity,
                left,
                right,
                q,
                slopes_r,
                slopes_lon,
                flux_r,
                flux_lon,
                emf,
            )
            if rk2:
                # Heun's method: average the state with the result of two Euler steps
                _primitives_mhd_2d(U1, br_1, bt_1, r, r_int, right, gamma, q)
                _step_euler_mhd_2d(
                    U1,
                    br_1,
                    bt_1,
                    U2,
                    br_2,
                    bt_2,
                    bc,
                    rope,
                    omega,
                    r,
                    r_int,
                    A,
                    V,
                    dphi,
                    dt,
                    gamma,
                    use_plm,
                    gravity,
                    left,
                    right,
                    q,
                    slopes_r,
                    slopes_lon,
                    flux_r,
                    flux_lon,
                    emf,
                )
                for j in range(nlon):
                    for i in range(nr):
                        for k in range(6):
                            U[j, i, k] = 0.5 * (U[j, i, k] + U2[j, i, k])
                    for i in range(nr + 1):
                        br_f[j, i] = 0.5 * (br_f[j, i] + br_2[j, i])
                for f in range(2 * nlon):
                    for i in range(nr):
                        bt_f[f, i] = 0.5 * (bt_f[f, i] + bt_2[f, i])
                _set_boundary_mhd_2d(
                    U, br_f, bt_f, bc, rope, omega, r, r_int, left, right, gamma
                )
            else:
                U[:, :, :] = U1
                br_f[:, :] = br_1
                bt_f[:, :] = bt_1
            time += dt

            p_step_idx, previous_particle_time = _move_tracers_2d(
                time,
                p_step_idx,
                previous_particle_time,
                p_r,
                p_v,
                p_active,
                p_injected,
                p_inj_times,
                p_rel_times,
                p_behaviors,
                p_positive_time,
                p_start,
                p_step_times,
                tracers_2d,
                lon_grid,
                p_lon,
                p_cells,
                p_homes,
                U,
                r,
                dphi,
                left,
                right,
            )

        if t_idx >= n_skip:
            _primitives_mhd_2d(U, br_f, bt_f, r, r_int, right, gamma, q)
            _mhd_snapshot_2d(q, t_idx - n_skip, out)
        _record_particles(time, t_idx, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on)
        if tracers_2d:
            _record_tracer_longitudes(t_idx, p_lon, p_active, rec_lon)
        t_idx += 1
    return time


class MHDSolver2D(CompressibleSolver2D):
    """Solve ideal MHD in radius and longitude with HLL fluxes and constrained transport.

    The plane is the solar equator and the frame is inertial. The velocity and the
    magnetic field have three components, which vary only in the plane. Angular
    momentum is evolved in place of the momentum in longitude.

    Br and Bt are held on the faces of the cells, and are advanced from the electric
    field at their corners, so the divergence of the field stays at zero to rounding
    error. Br at the inner boundary follows the values given for it, and the field
    lines there rotate with the Sun, which winds them into the Parker spiral. Flux ropes,
    given by their flux function, are carried in through the inner boundary by the flow.

    The choices are for speed: the HLL flux needs no wave decomposition, constrained
    transport needs no extra equation to clean the divergence, and the supersonic
    radial flow means that most radial fluxes are those of the upwind state alone.

    Parameters
    ----------
    r_grid : ndarray
        Radial cell centres, in m.
    nlon : int
        Number of longitudes. Without ``lon`` they are equally spaced around 360
        degrees.
    gamma : float, optional
        Adiabatic index.
    cfl : float, optional
        CFL number, applied to the sum of the radial and longitudinal signal rates.
    reconstruction : str, optional
        ``'pcm'`` or ``'plm'``.
    time_integration : str, optional
        ``'euler'`` or ``'rk2'``.
    lon : array_like, optional
        Longitude of each cell centre, in rad, for a limited range of longitudes, as
        for :class:`~surf.surf_solvers.CompressibleSolver2D`.
    dphi : float, optional
        Cell width in longitude, in rad. Required with ``lon``.
    omega : float, optional
        Rotation rate of the Sun, in rad/s.
    gravity : bool, optional
        Whether to include the gravity of the Sun.
    """

    def __init__(
        self,
        r_grid,
        nlon,
        gamma=1.5,
        cfl=None,
        reconstruction="plm",
        time_integration="rk2",
        lon=None,
        dphi=None,
        omega=0.0,
        gravity=False,
    ):
        """Initialise an MHD solver for the plane.

        Parameters
        ----------
        r_grid : ndarray
            Radial cell centres, in m.
        nlon : int
            Number of longitudes.
        gamma : float
            Adiabatic index.
        cfl : float, optional
            CFL number; selected from the reconstruction when omitted.
        reconstruction, time_integration : str
            Spatial reconstruction and time-integration methods.
        lon : array_like, optional
            Longitude of each cell centre, in rad.
        dphi : float, optional
            Cell width in longitude, in rad. Required with ``lon``.
        omega : float
            Rotation rate of the Sun, in rad/s.
        gravity : bool
            Whether to include the gravity of the Sun.

        Returns
        -------
        None
        """
        super().__init__(
            r_grid,
            nlon,
            gamma=gamma,
            cfl=cfl,
            reconstruction=reconstruction,
            time_integration=time_integration,
            lon=lon,
            dphi=dphi,
        )
        self.omega = float(omega)
        self.gravity = bool(gravity)

        # State array [rho, rho*vr, E, rho*r*vt, rho*r*vn, Bn] for each longitude, Br
        # on the radial faces and Bt on the longitude faces
        self.U = np.zeros((self.nlon, self.nr, 6))
        self.br_faces = np.zeros((self.nlon, self.nr + 1))
        self.bt_faces = np.zeros((2 * self.nlon, self.nr))

    def divergence(self):
        """Return the divergence of the magnetic field in every cell.

        Returns
        -------
        ndarray
            The magnetic flux out of each cell for each unit of its volume, in T/m,
            with shape (nlon, nr).
        """
        lo = self.r_int[:-1]
        hi = self.r_int[1:]
        high = np.where(self.right >= 0, self.right, self.nlon + np.arange(self.nlon))
        radial = (
            hi**2 * self.br_faces[:, 1:] - lo**2 * self.br_faces[:, :-1]
        ) * self.dphi
        across = (
            0.5 * (hi**2 - lo**2) * (self.bt_faces[high] - self.bt_faces[: self.nlon])
        )
        return (radial + across) / ((hi**3 - lo**3) / 3.0 * self.dphi)

    def solve(
        self,
        t_grid,
        v_bc,
        rho_bc,
        T_bc,
        bc_times,
        br_bc=None,
        bn_bc=None,
        rope_flux=None,
        tracers=None,
        particle_step_times=None,
        n_skip=0,
        tracers_2d=False,
    ):
        """Advance the plane through the output times.

        Each longitude starts from its boundary state expanding at constant speed, with
        a radial magnetic field.

        Parameters
        ----------
        t_grid : array_like
            Output times, in s.
        v_bc, rho_bc, T_bc : array_like
            Inner-boundary radial velocity, density and temperature in SI units, with
            shape (len(bc_times), nlon).
        bc_times : array_like
            Sample times of the boundary conditions, in s.
        br_bc, bn_bc : array_like, optional
            Inner-boundary Br and Bn, in T, with the same shape. They default to zero.
            Around 360 degrees, the mean of Br stays at its first value.
        rope_flux : array_like, optional
            Flux function of flux ropes that come through the inner boundary, in T m,
            with shape (len(bc_times), 2 * nlon). Column j is its value at the corner on
            the left of longitude j, and column nlon + j that on the right, which is
            only used at an open side. The ropes add Br = dpsi / r dphi and
            Bt = -dpsi / dr to the field, with psi carried radially at the boundary
            speed. Their Bn is part of ``bn_bc``.
        tracers : sequence, optional
            One entry per longitude: None, or the tuple (num_particles,
            injection_times, release_times, initial_positions) of dictionaries that
            configure the tracer groups of that longitude.
        particle_step_times : array_like, optional
            Times at which the tracers are moved. Defaults to the output times.
        n_skip : int, optional
            Number of leading output times whose plasma is not stored.
        tracers_2d : bool, optional
            Whether the tracers move in longitude with the plasma.

        Returns
        -------
        dict
            Output times and radii; ``'v'``, ``'rho'``, ``'T'``, the speeds ``'vt'``
            towards increasing longitude and ``'vn'`` towards the north, and the
            field components ``'br'``, ``'bt'`` and ``'bn'`` at the cell centres, each
            with shape (len(t_grid) - n_skip, nr, nlon); and ``'particles'``, as from
            :class:`~surf.surf_solvers.CompressibleSolver2D`.
        """
        t_grid = np.ascontiguousarray(t_grid, dtype=float)
        bc_times = np.ascontiguousarray(bc_times, dtype=float)
        if bc_times.ndim != 1 or np.any(np.diff(bc_times) <= 0):
            raise ValueError("bc_times must be one-dimensional and strictly increasing")
        no_field = np.zeros((bc_times.size, self.nlon))
        boundary = self._boundary_rows(
            bc_times,
            v_bc=v_bc,
            rho_bc=rho_bc,
            T_bc=T_bc,
            bn_bc=no_field if bn_bc is None else bn_bc,
            br_bc=no_field if br_bc is None else br_bc,
        )
        if rope_flux is None:
            rope_flux = np.zeros((bc_times.size, 2 * self.nlon))
        rope_flux = np.asarray(rope_flux, dtype=float)
        if rope_flux.shape != (bc_times.size, 2 * self.nlon):
            raise ValueError(
                f"rope_flux must have shape {(bc_times.size, 2 * self.nlon)}"
            )
        if not all(np.all(np.isfinite(samples)) for samples in (*boundary, rope_flux)):
            raise ValueError("The inner-boundary samples must be finite")

        # Initialize state with power-law scaling of each longitude's boundary state
        v0, rho0, T0, bn0, br0 = (
            np.array([np.interp(t_grid[0], bc_times, row) for row in samples])[:, None]
            for samples in boundary
        )
        r_ratio = self.r[0] / self.r
        rho = rho0 * r_ratio**2
        temperature = T0 * r_ratio ** (2 * (self.gamma - 1))
        p = np.maximum(rho * K_B_SI * temperature / M_P_SI, SMALL_P)
        br = br0 * r_ratio**2
        bn = bn0 * r_ratio
        self.U[:] = 0.0
        self.U[:, :, 0] = rho
        self.U[:, :, 1] = rho * v0
        self.U[:, :, 2] = p / (self.gamma - 1.0) + 0.5 * rho * v0**2
        self.U[:, :, 2] += (br**2 + bn**2) / (2.0 * MU0)
        self.U[:, :, 5] = bn
        self.br_faces[:] = br0 * (self.r[0] / self.r_int) ** 2
        self.bt_faces[:] = 0.0
        self.time = t_grid[0]

        particles, groups, p_start, p_homes = self._pack_plane_tracers(tracers)
        if particle_step_times is None:
            particle_step_times = t_grid

        nt = len(t_grid)
        n_tracers = int(p_start[-1])
        out = np.zeros((8, nt - n_skip, self.nr, self.nlon))
        records = (
            np.full((n_tracers, nt), np.nan),
            np.full((n_tracers, nt), np.nan),
            np.full((n_tracers, nt), np.nan),
            np.zeros((n_tracers, nt), dtype=bool),
        )
        rec_lon = np.full((n_tracers if tracers_2d else 0, nt), np.nan)
        self.time = _run_mhd_2d(
            self.U,
            self.br_faces,
            self.bt_faces,
            self.time,
            t_grid,
            n_skip,
            bc_times,
            *boundary,
            np.ascontiguousarray(rope_flux.T),
            self.omega,
            self.gravity,
            self.r,
            self.r_int,
            self.A,
            self.V,
            self.min_dx,
            self.dphi,
            self.left,
            self.right,
            self.gamma,
            self.cfl,
            self.reconstruction == "plm",
            self.time_integration == "rk2",
            *particles,
            p_start,
            np.ascontiguousarray(particle_step_times, dtype=float),
            bool(tracers_2d),
            self.lon,
            self.lon[p_homes],
            p_homes.copy(),
            p_homes,
            out,
            *records,
            rec_lon,
        )

        tracer_results = self._unpack_plane_tracers(
            groups, p_start, particles, records, rec_lon if tracers_2d else None
        )
        results = {"t": t_grid[n_skip:], "r": self.r}
        for k, name in enumerate(("v", "rho", "T", "vt", "vn", "br", "bt", "bn")):
            results[name] = out[k]
        results["particles"] = tracer_results
        results["solver_info"] = {
            "reconstruction": self.reconstruction,
            "time_integration": self.time_integration,
        }
        return results
