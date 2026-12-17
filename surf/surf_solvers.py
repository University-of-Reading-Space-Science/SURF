"""One-dimensional spherical hydrodynamic solvers for SURF."""

import numpy as np
from numba import njit, prange

from surf.surf import surf_constants

__all__ = [
    "K_B_SI",
    "M_P_SI",
    "CompressibleSolver",
    "CompressibleSolver2D",
    "CompressibleSolver3D",
    "benchmark_solvers",
    "create_solver",
    "list_available_methods",
]

_CONSTANTS = surf_constants()
K_B_SI = _CONSTANTS["boltzmann_constant"]
M_P_SI = _CONSTANTS["proton_mass"]
SMALL_RHO = _CONSTANTS["min_density"]
SMALL_P = _CONSTANTS["min_pressure"]
# Fractional change in pressure across a cell that marks it as within a shock
SHOCK_JUMP = 1.0
# Radial faces within this many cells of a radial shock use the HLL flux, not HLLC
SHOCK_HLL_CELLS = 2
NUMBA_CACHE = _CONSTANTS["numba_cache"]
AU_M = 1.496e11
PUI_REFERENCE_RADIUS_M = AU_M
PUI_SLOWDOWN_PER_AU = 0.0027
TWO_PI = 2 * np.pi
del _CONSTANTS


# Particle advection


@njit(cache=NUMBA_CACHE)
def _advect_cme_particle_huxt(r_p, v_grid, r_grid, dt):
    """Advance a CME tracer using HUXt's integration convention.

    Parameters
    ----------
    r_p : float
        Current radius, in m.
    v_grid, r_grid : ndarray
        Radial velocity and position grids, in m/s and m.
    dt : float
        Time step, in s.

    Returns
    -------
    tuple of float
        Updated radius and sampled velocity.
    """
    dr = r_grid[1] - r_grid[0]
    v_p = np.interp(r_p - 0.5 * dr, r_grid, v_grid)
    r_new = r_p + v_p * dt
    r_new = min(r_new, r_grid[-1])
    return r_new, v_p


@njit(cache=NUMBA_CACHE)
def _advance_particles_huxt_batch(
    r_particles,
    v_particles,
    active,
    injected,
    injection_times,
    release_times,
    behaviors,
    require_positive_time,
    U,
    r_grid,
    time,
    dt,
):
    """Advance all hydro tracers in one compiled HUXt-style batch.

    Parameters
    ----------
    r_particles, v_particles : ndarray
        Particle radii and velocities, updated in place.
    active, injected : ndarray
        Particle state flags, updated in place.
    injection_times, release_times : ndarray
        Injection and release times, in s.
    behaviors, require_positive_time : ndarray
        Boundary behavior codes and positive-time requirements.
    U : ndarray
        Conserved hydrodynamic state.
    r_grid : ndarray
        Radial grid, in m.
    time, dt : float
        Current time and time step, in s.

    Returns
    -------
    None
        Input particle arrays are modified in place.
    """
    dr = r_grid[1] - r_grid[0]
    n_grid = r_grid.size
    for particle_id in range(r_particles.size):
        if not injected[particle_id]:
            time_is_valid = not require_positive_time[particle_id] or time > 0.0
            if time >= injection_times[particle_id] and time_is_valid:
                r_particles[particle_id] = r_grid[0]
                active[particle_id] = True
                injected[particle_id] = True
            else:
                continue

        if not active[particle_id]:
            continue

        if time <= release_times[particle_id]:
            r_particles[particle_id] = r_grid[0]

        sample_r = r_particles[particle_id] - 0.5 * dr
        if sample_r <= r_grid[0]:
            velocity = U[0, 1] / U[0, 0]
        elif sample_r >= r_grid[-1]:
            velocity = U[-1, 1] / U[-1, 0]
        else:
            upper = np.searchsorted(r_grid, sample_r)
            lower = upper - 1
            weight = (sample_r - r_grid[lower]) / (r_grid[upper] - r_grid[lower])
            v_lower = U[lower, 1] / U[lower, 0]
            v_upper = U[upper, 1] / U[upper, 0]
            velocity = v_lower + weight * (v_upper - v_lower)

        radius = r_particles[particle_id] + velocity * dt
        if radius > r_grid[n_grid - 1]:
            if behaviors[particle_id] == 1:
                radius = r_grid[n_grid - 1]
            else:
                active[particle_id] = False
        r_particles[particle_id] = radius
        v_particles[particle_id] = velocity


@njit(cache=NUMBA_CACHE)
def _catch_up_particles_huxt_batch(
    r_particles,
    v_particles,
    active,
    injected,
    injection_times,
    release_times,
    behaviors,
    require_positive_time,
    U,
    r_grid,
    particle_step_times,
    particle_step_idx,
    previous_particle_time,
    plasma_time,
):
    """Advance fixed-clock particle steps crossed by a hydro CFL step.

    Parameters
    ----------
    r_particles, v_particles, active, injected : ndarray
        Particle state arrays, updated in place.
    injection_times, release_times : ndarray
        Injection and release times, in s.
    behaviors, require_positive_time : ndarray
        Boundary behavior codes and positive-time requirements.
    U, r_grid : ndarray
        Conserved hydrodynamic state and radial grid.
    particle_step_times : ndarray
        Fixed particle-update times, in s.
    particle_step_idx : int
        Index of the next particle update.
    previous_particle_time, plasma_time : float
        Previous particle time and current plasma time, in s.

    Returns
    -------
    tuple
        Next particle-step index and most recent particle time.
    """
    tolerance = 1e-7 * max(1.0, abs(plasma_time))
    while (
        particle_step_idx < particle_step_times.size
        and particle_step_times[particle_step_idx] <= plasma_time + tolerance
    ):
        particle_time = particle_step_times[particle_step_idx]
        particle_dt = particle_time - previous_particle_time
        _advance_particles_huxt_batch(
            r_particles,
            v_particles,
            active,
            injected,
            injection_times,
            release_times,
            behaviors,
            require_positive_time,
            U,
            r_grid,
            particle_time,
            particle_dt,
        )
        previous_particle_time = particle_time
        particle_step_idx += 1
    return particle_step_idx, previous_particle_time


# Tracer bookkeeping


def _pack_tracers(
    r, v_initial, num_particles, injection_times, release_times, initial_positions
):
    """Flatten named tracer groups into the arrays used by the compiled loops.

    Parameters
    ----------
    r, v_initial : ndarray
        Radial cell centres, in m, and the initial radial velocity there, in m/s.
    num_particles : mapping or None
        Number of tracers in each named group.
    injection_times, release_times : mapping or None
        Injection and release times of each group's tracers, in s. A group with no
        release times is released as it is injected.
    initial_positions : mapping or None
        Radii of the tracers that start inside the domain, in m.

    Returns
    -------
    tuple
        Tracer radii, velocities, active and injected flags, injection and release
        times, boundary behaviours and positive-time flags, as flat arrays.
    dict
        Each group's size, times and first index in the flat arrays.
    """
    num_particles = dict(num_particles or {})
    p_r, p_v, p_active, p_inj_times, p_rel_times = [], [], [], [], []
    p_behaviors, p_positive_time = [], []
    groups = {}
    for group_name, n_p in num_particles.items():
        inj_times = list(injection_times[group_name])
        rel_times = (
            release_times[group_name]
            if release_times and group_name in release_times
            else inj_times
        )
        is_cme = "cme" in group_name.lower()
        positions = list(
            initial_positions.get(group_name, []) if initial_positions else []
        )
        groups[group_name] = {
            "n_particles": n_p,
            "injection_times": inj_times,
            "release_times": rel_times,
            "start": len(p_r),
        }
        for particle_id in range(n_p):
            has_initial = particle_id < len(positions)
            r_p = positions[particle_id] if has_initial else np.nan
            p_r.append(r_p)
            p_v.append(np.interp(r_p, r, v_initial) if has_initial else np.nan)
            p_active.append(has_initial)
            p_inj_times.append(inj_times[particle_id])
            p_rel_times.append(rel_times[particle_id])
            p_behaviors.append(1 if is_cme else 0)
            p_positive_time.append(is_cme)

    p_active = np.asarray(p_active, dtype=bool)
    arrays = (
        np.asarray(p_r, dtype=float),
        np.asarray(p_v, dtype=float),
        p_active,
        p_active.copy(),
        np.asarray(p_inj_times, dtype=float),
        np.asarray(p_rel_times, dtype=float),
        np.asarray(p_behaviors, dtype=np.int64),
        np.asarray(p_positive_time, dtype=bool),
    )
    return arrays, groups


def _unpack_tracers(
    groups, rec_r, rec_v, rec_t, rec_on, p_active, p_injected, rec_lon=None
):
    """Add each tracer group's recorded trajectories to its description.

    Each tracer's trajectory holds the output times at which it was active, padded
    with NaN to the longest trajectory in its group.

    Parameters
    ----------
    groups : dict
        Group descriptions from :func:`_pack_tracers`, updated in place.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Tracer radii, velocities and times at each output time, and whether each
        tracer was active then.
    p_active, p_injected : ndarray
        Final active and injected flags of each tracer.
    rec_lon : ndarray, optional
        Tracer longitudes at each output time, for tracers that move in longitude.

    Returns
    -------
    None
    """
    records = [("r", rec_r), ("v", rec_v), ("t", rec_t)]
    if rec_lon is not None:
        records.append(("lon", rec_lon))
    for group in groups.values():
        start = group.pop("start")
        stop = start + group["n_particles"]
        lengths = [int(np.count_nonzero(rec_on[k])) for k in range(start, stop)]
        max_len = max(lengths, default=0)
        for key, record in records:
            trajectories = np.full((len(lengths), max_len), np.nan)
            for row, k in enumerate(range(start, stop)):
                trajectories[row, : lengths[row]] = record[k, rec_on[k]]
            group[key] = trajectories
        group["t_inject"] = np.array(group["injection_times"])
        group["active"] = p_active[start:stop]
        group["particles_injected"] = int(np.sum(p_injected[start:stop]))


# Boundary conditions


@njit(cache=NUMBA_CACHE)
def _eval_boundary(mode, xs, ys, params, t):
    """Evaluate a tabulated boundary condition at a model time.

    Parameters
    ----------
    mode : int
        0 for a constant ``ys[0]``; 1 for a time series sampled at
        ``xs + params[0]``; 2 for a Carrington longitude map, with ``xs`` and
        ``ys`` padded as by :func:`periodic_boundary`.
    xs, ys : ndarray
        Sample positions and values.
    params : ndarray
        Time offset, longitude at the offset time (rad) and angular speed
        (rad/s). Only the time offset is used for mode 1.
    t : float
        Model time, in s.

    Returns
    -------
    float
        Boundary value at ``t``.
    """
    if mode == 0:
        return ys[0]
    if mode == 1:
        return np.interp(t + params[0], xs, ys)
    lon = (params[1] - params[2] * (t + params[0])) % TWO_PI
    return np.interp(lon, xs, ys)


def constant_boundary(value):
    """Return the tabulated form of a constant boundary condition.

    Parameters
    ----------
    value : float
        Boundary value.

    Returns
    -------
    tuple
        ``(mode, xs, ys, params)`` for :func:`_eval_boundary`.
    """
    return 0, np.zeros(1), np.array([float(value)]), np.zeros(3)


def time_series_boundary(times, values, offset=0.0):
    """Return the tabulated form of a boundary time series.

    Parameters
    ----------
    times, values : array_like
        Increasing sample times, in s, and boundary values.
    offset : float, optional
        Added to the model time before interpolating, in s.

    Returns
    -------
    tuple
        ``(mode, xs, ys, params)`` for :func:`_eval_boundary`.
    """
    return (
        1,
        np.ascontiguousarray(times, dtype=float),
        np.ascontiguousarray(values, dtype=float),
        np.array([float(offset), 0.0, 0.0]),
    )


def periodic_boundary(lons, values, lon0, omega, offset=0.0):
    """Return the tabulated form of a Carrington longitude map.

    The boundary at time ``t`` is the map at longitude ``lon0 - omega * (t + offset)``,
    interpolated periodically, as by ``np.interp(..., period=2*pi)``.

    Parameters
    ----------
    lons, values : array_like
        Map longitudes, in rad, and boundary values.
    lon0 : float
        Longitude at time ``-offset``, in rad.
    omega : float
        Rotation rate, in rad/s.
    offset : float, optional
        Added to the model time, in s.

    Returns
    -------
    tuple
        ``(mode, xs, ys, params)`` for :func:`_eval_boundary`.
    """
    xs = np.asarray(lons, dtype=float) % TWO_PI
    order = np.argsort(xs)
    xs = xs[order]
    ys = np.asarray(values, dtype=float)[order]
    xs = np.concatenate((xs[-1:] - TWO_PI, xs, xs[:1] + TWO_PI))
    ys = np.concatenate((ys[-1:], ys, ys[:1]))
    return 2, xs, ys, np.array([float(offset), float(lon0), float(omega)])


def _plasma_boundary(t_grid, v_bc, rho_bc, T_bc, bc_times):
    """Check and tabulate the velocity, density and temperature boundary conditions.

    Parameters
    ----------
    t_grid : ndarray
        Output times, in s.
    v_bc, rho_bc, T_bc : float or array_like
        Boundary values, constant or sampled at ``bc_times``.
    bc_times : array_like or None
        Sample times of array boundary conditions, in s.

    Returns
    -------
    tuple of ndarray
        Sample times, velocity, density and temperature, as contiguous float arrays.
    """
    values = (v_bc, rho_bc, T_bc)
    if any(callable(value) for value in values):
        raise TypeError(
            "Boundary conditions must be numbers, or arrays sampled at bc_times"
        )
    if bc_times is None:
        if any(np.ndim(value) != 0 for value in values):
            raise ValueError("bc_times is required for array boundary conditions")
        bc_times = [t_grid[0]]
    bc_times = np.ascontiguousarray(bc_times, dtype=float)
    if bc_times.ndim != 1 or np.any(np.diff(bc_times) <= 0):
        raise ValueError("bc_times must be one-dimensional and strictly increasing")
    tabulated = []
    for value in values:
        value = np.ascontiguousarray(
            np.broadcast_to(value, bc_times.shape), dtype=float
        )
        tabulated.append(value)
    return (bc_times, *tabulated)


# Equation of state


@njit(cache=NUMBA_CACHE)
def _prim_to_cons(rho, v, p, gamma):
    """Convert primitive variables to conserved variables.

    Parameters
    ----------
    rho, v, p : float
        Density, velocity and pressure.
    gamma : float
        Adiabatic index.

    Returns
    -------
    tuple of float
        Conserved state ``(rho, rho*v, E)``.
    """
    mom = rho * v
    rhoe = p / (gamma - 1.0)
    ener = rhoe + 0.5 * rho * v**2
    return rho, mom, ener


# HLLC Riemann solver


@njit(cache=NUMBA_CACHE)
def _riemann_hllc(rho_l, mom_l, E_l, rho_r, mom_r, E_r, gamma, contact=True):
    """Return the HLLC interface flux for two conserved states.

    Parameters
    ----------
    rho_l, mom_l, E_l : float
        Left conserved state.
    rho_r, mom_r, E_r : float
        Right conserved state.
    gamma : float
        Adiabatic index.
    contact : bool, optional
        Whether to resolve the contact wave (HLLC). If False the flux is HLL, which is used
        near strong shocks, where HLLC oscillates.

    Returns
    -------
    tuple of float
        Mass, momentum, and energy fluxes.
    """
    U_l0 = rho_l
    U_r0 = rho_r
    # Left state primitives
    rho_l = max(U_l0, SMALL_RHO)
    v_l = mom_l / rho_l
    p_l = max((E_l - 0.5 * rho_l * v_l**2) * (gamma - 1.0), SMALL_P)
    c_l = np.sqrt(gamma * p_l / rho_l)

    # Right state primitives
    rho_r = max(U_r0, SMALL_RHO)
    v_r = mom_r / rho_r
    p_r = max((E_r - 0.5 * rho_r * v_r**2) * (gamma - 1.0), SMALL_P)
    c_r = np.sqrt(gamma * p_r / rho_r)

    # Wave speed estimates
    S_l = min(v_l - c_l, v_r - c_r)
    S_r = max(v_l + c_l, v_r + c_r)

    if S_l >= 0:
        # Supersonic flow to the right
        return rho_l * v_l, rho_l * v_l * v_l + p_l, (E_l + p_l) * v_l
    elif S_r <= 0:
        # Supersonic flow to the left
        return rho_r * v_r, rho_r * v_r * v_r + p_r, (E_r + p_r) * v_r

    if not contact:
        inv = 1.0 / (S_r - S_l)
        return (
            (S_r * rho_l * v_l - S_l * rho_r * v_r + S_l * S_r * (U_r0 - U_l0)) * inv,
            (
                S_r * (rho_l * v_l * v_l + p_l)
                - S_l * (rho_r * v_r * v_r + p_r)
                + S_l * S_r * (mom_r - mom_l)
            )
            * inv,
            (S_r * (E_l + p_l) * v_l - S_l * (E_r + p_r) * v_r + S_l * S_r * (E_r - E_l))
            * inv,
        )
    # Contact wave speed
    denom = rho_l * (S_l - v_l) - rho_r * (S_r - v_r)
    if abs(denom) < 1e-14:
        S_c = 0.5 * (v_l + v_r)
    else:
        S_c = (
            p_r - p_l + rho_l * v_l * (S_l - v_l) - rho_r * v_r * (S_r - v_r)
        ) / denom

    if S_c >= 0:
        # Left star state
        factor = rho_l * (S_l - v_l) / (S_l - S_c)
        U_star_0 = factor
        U_star_1 = factor * S_c
        U_star_2 = factor * (
            E_l / rho_l + (S_c - v_l) * (S_c + p_l / (rho_l * (S_l - v_l)))
        )
        return (
            rho_l * v_l + S_l * (U_star_0 - U_l0),
            rho_l * v_l * v_l + p_l + S_l * (U_star_1 - mom_l),
            (E_l + p_l) * v_l + S_l * (U_star_2 - E_l),
        )
    # Right star state
    factor = rho_r * (S_r - v_r) / (S_r - S_c)
    U_star_0 = factor
    U_star_1 = factor * S_c
    U_star_2 = factor * (
        E_r / rho_r + (S_c - v_r) * (S_c + p_r / (rho_r * (S_r - v_r)))
    )
    return (
        rho_r * v_r + S_r * (U_star_0 - U_r0),
        rho_r * v_r * v_r + p_r + S_r * (U_star_1 - mom_r),
        (E_r + p_r) * v_r + S_r * (U_star_2 - E_r),
    )


@njit(cache=NUMBA_CACHE)
def _set_flux(fluxes, i, U_l, U_r, gamma, contact=True):
    """Store the HLLC flux between two rows of conserved states.

    Parameters
    ----------
    fluxes : ndarray
        Interface fluxes, updated in place.
    i : int
        Interface index.
    U_l, U_r : ndarray
        Left and right conserved states.
    gamma : float
        Adiabatic index.
    contact : bool, optional
        Whether to resolve the contact wave; see :func:`_riemann_hllc`.

    Returns
    -------
    None
    """
    fluxes[i, 0], fluxes[i, 1], fluxes[i, 2] = _riemann_hllc(
        U_l[0], U_l[1], U_l[2], U_r[0], U_r[1], U_r[2], gamma, contact
    )


# Reconstruction


@njit(cache=NUMBA_CACHE)
def _outer_face_value(q, k):
    """Return quantity k of a column of cells, extrapolated to its outer face.

    The slope is the minmod of the last two differences between cells, so the extrapolation
    is second order where the column is smooth, but falls to the last cell's value where it
    turns over or jumps.

    Parameters
    ----------
    q : ndarray
        Primitive states along the column, with shape (nr, n_quantities).
    k : int
        Index of the quantity.

    Returns
    -------
    float
        The value at the outer face.
    """
    nr = q.shape[0]
    if nr < 3:
        return q[nr - 1, k]
    a = q[nr - 1, k] - q[nr - 2, k]
    b = q[nr - 2, k] - q[nr - 3, k]
    if a * b <= 0:
        return q[nr - 1, k]
    return q[nr - 1, k] + 0.5 * (a if abs(a) < abs(b) else b)


@njit(cache=NUMBA_CACHE)
def _radial_shock(q, i):
    """Return whether cell i of a column of primitive states lies in a radial shock.

    Parameters
    ----------
    q : ndarray
        Primitive states along the column, with the radial velocity in column 1 and the
        pressure in column 2.
    i : int
        Cell index. The first and last cells are never flagged.

    Returns
    -------
    bool
        True where the flow converges across the cell and the pressure changes by more
        than SHOCK_JUMP times the lower of its neighbours' pressures.
    """
    if i <= 0 or i >= q.shape[0] - 1:
        return False
    p_lo = q[i - 1, 2]
    p_hi = q[i + 1, 2]
    return q[i + 1, 1] < q[i - 1, 1] and abs(p_hi - p_lo) > SHOCK_JUMP * min(p_lo, p_hi)


@njit(cache=NUMBA_CACHE)
def _near_radial_shock(shocks, i):
    """Return whether radial face i lies within SHOCK_HLL_CELLS cells of a radial shock.

    HLLC oscillates at strong shocks, and the oscillations can grow in the thin, hot
    plasma behind a fast CME, so faces near a shock use the HLL flux.

    Parameters
    ----------
    shocks : ndarray
        Whether each cell of the column lies in a radial shock.
    i : int
        Face index; face i lies between cells i - 1 and i.

    Returns
    -------
    bool
    """
    lo = max(i - 1 - SHOCK_HLL_CELLS, 0)
    hi = min(i + SHOCK_HLL_CELLS, shocks.shape[0] - 1)
    for c in range(lo, hi + 1):
        if shocks[c]:
            return True
    return False


@njit(cache=NUMBA_CACHE)
def _mc_limiter(a, b):
    """Return the monotonized-central slope for two differences.

    Parameters
    ----------
    a, b : float
        Adjacent one-sided differences.

    Returns
    -------
    float
        Limited central slope.
    """
    c = 0.5 * (a + b)
    if a * b <= 0:
        return 0.0
    return np.sign(c) * min(abs(c), 2 * abs(a), 2 * abs(b))


@njit(cache=NUMBA_CACHE)
def _compute_fluxes_pcm(U, nr, gamma, fluxes):
    """Compute first-order piecewise-constant interface fluxes.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    nr : int
        Number of radial cells.
    gamma : float
        Adiabatic index.
    fluxes : ndarray
        HLLC flux at each cell interface, filled in place.

    Returns
    -------
    None
    """
    _set_flux(fluxes, 0, U[0], U[0], gamma)
    for i in range(1, nr):
        _set_flux(fluxes, i, U[i - 1], U[i], gamma)
    _set_flux(fluxes, nr, U[nr - 1], U[nr - 1], gamma)


@njit(cache=NUMBA_CACHE)
def _plm_face_flux(fluxes, i, q_l, dq_l, q_r, dq_r, gamma, contact=True):
    """Store the HLLC flux between two reconstructed primitive states.

    The face states are ``q_l + 0.5 * dq_l`` and ``q_r - 0.5 * dq_r``, floored to the
    minimum density and pressure.

    Parameters
    ----------
    fluxes : ndarray
        Interface fluxes, updated in place.
    i : int
        Interface index.
    q_l, dq_l, q_r, dq_r : tuple of float
        Cell primitives ``(rho, v, p)`` and their limited slopes either side of the face.
    gamma : float
        Adiabatic index.
    contact : bool, optional
        Whether to resolve the contact wave; see :func:`_riemann_hllc`.

    Returns
    -------
    None
    """
    rho_l = max(q_l[0] + 0.5 * dq_l[0], SMALL_RHO)
    v_l = q_l[1] + 0.5 * dq_l[1]
    p_l = max(q_l[2] + 0.5 * dq_l[2], SMALL_P)
    rho_r = max(q_r[0] - 0.5 * dq_r[0], SMALL_RHO)
    v_r = q_r[1] - 0.5 * dq_r[1]
    p_r = max(q_r[2] - 0.5 * dq_r[2], SMALL_P)
    U_l = _prim_to_cons(rho_l, v_l, p_l, gamma)
    U_r = _prim_to_cons(rho_r, v_r, p_r, gamma)
    fluxes[i, 0], fluxes[i, 1], fluxes[i, 2] = _riemann_hllc(
        U_l[0], U_l[1], U_l[2], U_r[0], U_r[1], U_r[2], gamma, contact
    )


@njit(cache=NUMBA_CACHE)
def _compute_fluxes_plm(U, nr, gamma, fluxes, q_all, q_valid):
    """Compute second-order piecewise-linear interface fluxes.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    nr : int
        Number of radial cells.
    gamma : float
        Adiabatic index.
    fluxes : ndarray
        Reconstructed HLLC flux at each cell interface, filled in place. Faces near a
        radial shock use the HLL flux instead.
    q_all, q_valid : ndarray
        Work arrays for the cell primitives and their validity.

    Returns
    -------
    None
    """
    # Convert all cells to primitives [rho, v, p]
    for j in range(nr):
        rho = max(U[j, 0], SMALL_RHO)
        v = U[j, 1] / rho
        eint = (U[j, 2] - 0.5 * rho * v * v) / rho
        p = max(rho * eint * (gamma - 1.0), SMALL_P)
        q_all[j, 0] = rho
        q_all[j, 1] = v
        q_all[j, 2] = p
        q_valid[j] = 0 if (rho <= 0 or p <= 0) else 1

    shocks = np.zeros(nr, dtype=np.bool_)
    _flag_radial_shocks(q_all, shocks)
    # Inner boundary
    _set_flux(fluxes, 0, U[0], U[0], gamma)

    # First interior face: one-sided slope in the boundary cell
    if nr >= 2:
        contact = not _near_radial_shock(shocks, 1)
        if nr < 3 or q_valid[0] == 0 or q_valid[1] == 0 or q_valid[2] == 0:
            _set_flux(fluxes, 1, U[0], U[1], gamma, contact)
        else:
            q0 = (q_all[0, 0], q_all[0, 1], q_all[0, 2])
            q1 = (q_all[1, 0], q_all[1, 1], q_all[1, 2])
            slope_0 = (
                q_all[1, 0] - q_all[0, 0],
                q_all[1, 1] - q_all[0, 1],
                q_all[1, 2] - q_all[0, 2],
            )
            dq_1 = (
                _mc_limiter(q_all[1, 0] - q_all[0, 0], q_all[2, 0] - q_all[1, 0]),
                _mc_limiter(q_all[1, 1] - q_all[0, 1], q_all[2, 1] - q_all[1, 1]),
                _mc_limiter(q_all[1, 2] - q_all[0, 2], q_all[2, 2] - q_all[1, 2]),
            )
            _plm_face_flux(fluxes, 1, q0, slope_0, q1, dq_1, gamma, contact)

    # Standard internal interfaces
    for i in range(2, nr):
        idx = i - 1  # left cell of interface
        contact = not _near_radial_shock(shocks, i)
        if q_valid[idx - 1] == 0 or q_valid[idx] == 0 or q_valid[idx + 1] == 0:
            _set_flux(fluxes, i, U[idx], U[idx + 1], gamma, contact)
            continue
        dq_l = (
            _mc_limiter(
                q_all[idx, 0] - q_all[idx - 1, 0], q_all[idx + 1, 0] - q_all[idx, 0]
            ),
            _mc_limiter(
                q_all[idx, 1] - q_all[idx - 1, 1], q_all[idx + 1, 1] - q_all[idx, 1]
            ),
            _mc_limiter(
                q_all[idx, 2] - q_all[idx - 1, 2], q_all[idx + 1, 2] - q_all[idx, 2]
            ),
        )
        if idx < nr - 2:
            dq_r = (
                _mc_limiter(
                    q_all[idx + 1, 0] - q_all[idx, 0],
                    q_all[idx + 2, 0] - q_all[idx + 1, 0],
                ),
                _mc_limiter(
                    q_all[idx + 1, 1] - q_all[idx, 1],
                    q_all[idx + 2, 1] - q_all[idx + 1, 1],
                ),
                _mc_limiter(
                    q_all[idx + 1, 2] - q_all[idx, 2],
                    q_all[idx + 2, 2] - q_all[idx + 1, 2],
                ),
            )
        else:
            dq_r = (0.0, 0.0, 0.0)
        q_l = (q_all[idx, 0], q_all[idx, 1], q_all[idx, 2])
        q_r = (q_all[idx + 1, 0], q_all[idx + 1, 1], q_all[idx + 1, 2])
        _plm_face_flux(fluxes, i, q_l, dq_l, q_r, dq_r, gamma, contact)

    # Outer boundary: the last cell's state on both sides (zero gradient). Extrapolating
    # from the last cells fails when a strong shock reaches the boundary.
    _set_flux(fluxes, nr, U[nr - 1], U[nr - 1], gamma)


# Time integration


@njit(cache=NUMBA_CACHE)
def _get_dt(U, nr, min_dx, gamma, cfl):
    """Compute the CFL-limited time step.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    nr : int
        Number of radial cells.
    min_dx : float
        Smallest cell width, in m.
    gamma, cfl : float
        Adiabatic index and CFL number.

    Returns
    -------
    float
        Stable time step, in s.
    """
    max_speed = 0.0
    for i in range(nr):
        rho = max(U[i, 0], SMALL_RHO)
        v = U[i, 1] / rho
        eint = (U[i, 2] - 0.5 * rho * v * v) / rho
        p = max(rho * eint * (gamma - 1.0), SMALL_P)
        c = np.sqrt(gamma * p / rho)
        speed = abs(v) + c
        max_speed = max(max_speed, speed)

    if max_speed == 0:
        return 1.0

    return cfl * min_dx / max_speed


@njit(cache=NUMBA_CACHE)
def _apply_pui_source(U, r, nr, dt, enabled):
    """Apply the 1 AU-anchored PUI trend while preserving internal energy.

    Parameters
    ----------
    U : ndarray
        Conserved states, updated in place.
    r : ndarray
        Radial cell centres, in m.
    nr : int
        Number of radial cells.
    dt : float
        Time step, in s.
    enabled : bool
        Whether to apply the source term.

    Returns
    -------
    None
    """
    if not enabled:
        return
    for i in range(nr):
        if r[i] <= PUI_REFERENCE_RADIUS_M:
            continue
        rho = max(U[i, 0], SMALL_RHO)
        velocity = U[i, 1] / rho
        internal_energy = U[i, 2] - 0.5 * rho * velocity * velocity
        distance_au = max((r[i] - PUI_REFERENCE_RADIUS_M) / AU_M, 0.0)
        trend = max(1.0 - PUI_SLOWDOWN_PER_AU * distance_au, 1e-6)
        # The radius-dependent rate integrates to the paper's linear radial trend.
        rate_per_m = (PUI_SLOWDOWN_PER_AU / AU_M) / trend
        factor = max(1.0 - rate_per_m * abs(velocity) * dt, 0.0)
        velocity_new = velocity * factor
        U[i, 1] = rho * velocity_new
        U[i, 2] = internal_energy + 0.5 * rho * velocity_new * velocity_new


@njit(cache=NUMBA_CACHE)
def _step_euler(
    U, U_new, U_bc, nr, A, V, r, dt, gamma, use_plm, pui, fluxes, q_all, q_valid
):
    """Take an Euler step including spherical geometry and PUI forcing.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    U_new : ndarray
        Conserved state after the step, filled in place.
    U_bc : tuple of float
        Conserved inner-boundary state.
    nr : int
        Number of radial cells.
    A, V, r : ndarray
        Interface areas, cell volumes, and cell-centre radii.
    dt, gamma : float
        Time step and adiabatic index.
    use_plm, pui : bool
        Whether to use PLM reconstruction and PUI forcing.
    fluxes, q_all, q_valid : ndarray
        Work arrays.

    Returns
    -------
    None
    """
    if use_plm:
        _compute_fluxes_plm(U, nr, gamma, fluxes, q_all, q_valid)
    else:
        _compute_fluxes_pcm(U, nr, gamma, fluxes)

    for i in range(nr):
        if V[i] <= 0:
            U_new[i, :] = U[i, :]
            continue

        # Geometric source term (momentum equation only)
        rho = max(U[i, 0], SMALL_RHO)
        v = U[i, 1] / rho
        eint = (U[i, 2] - 0.5 * rho * v * v) / rho
        p = max(rho * eint * (gamma - 1.0), SMALL_P)
        S_mom = p * (A[i + 1] - A[i]) / V[i]

        inv_V = 1.0 / V[i]
        for j in range(3):
            dUdt = -(A[i + 1] * fluxes[i + 1, j] - A[i] * fluxes[i, j]) * inv_V
            if j == 1:
                dUdt += S_mom
            U_new[i, j] = U[i, j] + dt * dUdt

        # Reset if unphysical
        if U_new[i, 0] < SMALL_RHO or U_new[i, 2] < SMALL_P:
            U_new[i, :] = U[i, :]

    U_new[0, 0], U_new[0, 1], U_new[0, 2] = U_bc
    _apply_pui_source(U_new, r, nr, dt, pui)


@njit(cache=NUMBA_CACHE, nogil=True)
def _run_hydro(
    U,
    time,
    t_grid,
    bc_times,
    bc_v,
    bc_rho,
    bc_T,
    r,
    A,
    V,
    min_dx,
    gamma,
    cfl,
    use_plm,
    rk2,
    pui,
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
    rec_r,
    rec_v,
    rec_t,
    rec_on,
):
    """Advance the hydrodynamic solution through every output time.

    Parameters
    ----------
    U : ndarray
        Conserved cell states, updated in place.
    time : float
        Initial time, in s.
    t_grid : ndarray
        Output times, in s.
    bc_times, bc_v, bc_rho, bc_T : ndarray
        Inner-boundary sample times and values in SI units.
    r, A, V : ndarray
        Cell-centre radii, interface areas and cell volumes.
    min_dx, gamma, cfl : float
        Smallest cell width, adiabatic index and CFL number.
    use_plm, rk2, pui : bool
        PLM reconstruction, RK2 integration and PUI forcing switches.
    p_r, p_v, p_active, p_injected : ndarray
        Tracer state, updated in place.
    p_inj_times, p_rel_times, p_behaviors, p_positive_time : ndarray
        Tracer injection and release times and boundary behaviour.
    p_step_times : ndarray
        Fixed tracer-update times, in s.
    v_out, rho_out, T_out : ndarray
        Plasma output at each output time, filled in place.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Tracer position, speed and time at each output time, and whether the
        tracer was active, filled in place.

    Returns
    -------
    float
        Final time, in s.
    """
    nr = r.size
    nt = t_grid.size
    U1 = np.empty_like(U)
    U2 = np.empty_like(U)
    fluxes = np.empty((nr + 1, 3))
    q_all = np.empty((nr, 3))
    q_valid = np.empty(nr, dtype=np.int32)

    p_step_idx = np.searchsorted(p_step_times, time, side="right")
    previous_particle_time = time

    t_idx = 0
    if abs(t_grid[0] - time) < 1e-5:
        _hydro_snapshot(
            U,
            nr,
            gamma,
            time,
            0,
            v_out,
            rho_out,
            T_out,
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
            dt = _get_dt(U, nr, min_dx, gamma, cfl)
            if time + dt > target_time:
                dt = target_time - time

            t_bc = time + dt
            rho_bc = np.interp(t_bc, bc_times, bc_rho)
            v_bc = np.interp(t_bc, bc_times, bc_v)
            T_bc = np.interp(t_bc, bc_times, bc_T)
            p_bc = rho_bc * K_B_SI * T_bc / M_P_SI
            U_bc = _prim_to_cons(rho_bc, v_bc, p_bc, gamma)

            if rk2:
                # Heun's method: average the state with the result of two Euler steps
                _step_euler(
                    U,
                    U1,
                    U_bc,
                    nr,
                    A,
                    V,
                    r,
                    dt,
                    gamma,
                    use_plm,
                    pui,
                    fluxes,
                    q_all,
                    q_valid,
                )
                _step_euler(
                    U1,
                    U2,
                    U_bc,
                    nr,
                    A,
                    V,
                    r,
                    dt,
                    gamma,
                    use_plm,
                    pui,
                    fluxes,
                    q_all,
                    q_valid,
                )
                for i in range(nr):
                    for j in range(3):
                        U[i, j] = 0.5 * (U[i, j] + U2[i, j])
                U[0, 0], U[0, 1], U[0, 2] = U_bc
            else:
                _step_euler(
                    U,
                    U1,
                    U_bc,
                    nr,
                    A,
                    V,
                    r,
                    dt,
                    gamma,
                    use_plm,
                    pui,
                    fluxes,
                    q_all,
                    q_valid,
                )
                U[:, :] = U1
            time += dt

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

        _hydro_snapshot(
            U,
            nr,
            gamma,
            time,
            t_idx,
            v_out,
            rho_out,
            T_out,
            p_r,
            p_v,
            p_active,
            rec_r,
            rec_v,
            rec_t,
            rec_on,
        )
        t_idx += 1
    return time


@njit(cache=NUMBA_CACHE)
def _hydro_snapshot(
    U,
    nr,
    gamma,
    time,
    t_idx,
    v_out,
    rho_out,
    T_out,
    p_r,
    p_v,
    p_active,
    rec_r,
    rec_v,
    rec_t,
    rec_on,
):
    """Store the plasma fields and active tracers at an output time.

    Parameters
    ----------
    U : ndarray
        Conserved cell states.
    nr : int
        Number of radial cells.
    gamma, time : float
        Adiabatic index and current time, in s.
    t_idx : int
        Output time index.
    v_out, rho_out, T_out : ndarray
        Plasma output, filled in place.
    p_r, p_v, p_active : ndarray
        Tracer positions, speeds and activity.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Tracer output, filled in place.

    Returns
    -------
    None
    """
    for i in range(nr):
        rho = max(U[i, 0], SMALL_RHO)
        v = U[i, 1] / rho
        eint = (U[i, 2] - 0.5 * rho * v * v) / rho
        p = max(rho * eint * (gamma - 1.0), SMALL_P)
        v_out[t_idx, i] = v
        rho_out[t_idx, i] = rho
        T_out[t_idx, i] = p * M_P_SI / (rho * K_B_SI)
    _record_particles(time, t_idx, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on)


@njit(cache=NUMBA_CACHE)
def _record_particles(time, t_idx, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on):
    """Record the active tracers at an output time.

    Parameters
    ----------
    time : float
        Current time, in s.
    t_idx : int
        Output time index.
    p_r, p_v, p_active : ndarray
        Tracer positions, speeds and activity.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Tracer output, filled in place.

    Returns
    -------
    None
    """
    for k in range(p_r.size):
        if p_active[k]:
            rec_on[k, t_idx] = True
            rec_r[k, t_idx] = p_r[k]
            rec_v[k, t_idx] = p_v[k]
            rec_t[k, t_idx] = time


class CompressibleSolver:
    """Solve the 1D spherical Euler equations with an HLLC flux.

    Parameters
    ----------
    r_grid : ndarray
        Radial cell centres, in m.
    gamma : float, optional
        Adiabatic index.
    cfl : float, optional
        CFL number. Defaults to 0.4 for PLM and 0.8 for PCM.
    reconstruction : str, optional
        ``'pcm'`` or ``'plm'``.
    time_integration : str, optional
        ``'euler'`` or ``'rk2'``.
    verbose : bool, optional
        Retained for compatibility; the solver does not write terminal output.
    """

    def __init__(
        self,
        r_grid,
        gamma=1.5,
        cfl=None,
        reconstruction="plm",
        time_integration="euler",
        verbose=False,
        pui=False,
    ):
        """Initialise a hydrodynamic solver.

        Parameters
        ----------
        r_grid : ndarray
            Radial cell centres, in m.
        gamma : float
            Adiabatic index.
        cfl : float, optional
            CFL number; selected from the reconstruction when omitted.
        reconstruction, time_integration : str
            Spatial reconstruction and time-integration methods.
        verbose : bool
            Compatibility flag; no terminal output is produced.
        pui : bool
            Whether to apply empirical pick-up-ion deceleration.

        Returns
        -------
        None
        """
        self.r = np.ascontiguousarray(r_grid, dtype=float)
        self.nr = len(r_grid)
        self.gamma = gamma
        self.verbose = verbose
        self.pui = bool(pui)

        self.reconstruction = reconstruction.lower()
        self.time_integration = time_integration.lower()

        # Set CFL based on reconstruction order
        if cfl is None:
            self.cfl = 0.4 if self.reconstruction == "plm" else 0.8
        else:
            self.cfl = cfl

        # Grid geometry
        self.dr = np.diff(r_grid)
        self.r_int = np.zeros(self.nr + 1)
        self.r_int[1:-1] = 0.5 * (self.r[1:] + self.r[:-1])
        self.r_int[0] = self.r[0] - 0.5 * self.dr[0]
        self.r_int[-1] = self.r[-1] + 0.5 * self.dr[-1]
        self.dx = np.diff(self.r_int)

        # Interface areas and cell volumes (spherical geometry)
        self.A = 4.0 * np.pi * self.r_int**2
        self.V = 4.0 / 3.0 * np.pi * (self.r_int[1:] ** 3 - self.r_int[:-1] ** 3)

        # State array [rho, rho*v, E]
        self.U = np.zeros((self.nr, 3))
        self.time = 0.0

        # Precompute min_dx for CFL
        self.min_dx = np.min(self.dx)

    def _set_initial_conditions(self, rho, v, T):
        """Set initial conditions from primitive variables.

        Parameters
        ----------
        rho, v, T : ndarray
            Density, velocity, and temperature profiles in SI units.

        Returns
        -------
        None
            ``self.U`` is updated in place.
        """
        for i in range(self.nr):
            p = rho[i] * K_B_SI * T[i] / M_P_SI
            p = max(p, SMALL_P)
            self.U[i] = _prim_to_cons(rho[i], v[i], p, self.gamma)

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
            ``self.U`` and ``self.time`` are updated.
        """
        self.time = _run_hydro(
            self.U,
            self.time,
            t_grid,
            *boundary,
            self.r,
            self.A,
            self.V,
            self.min_dx,
            self.gamma,
            self.cfl,
            self.reconstruction == "plm",
            self.time_integration == "rk2",
            self.pui,
            *particles,
            *outputs,
        )

    def solve(
        self,
        t_grid,
        v_bc,
        rho_bc,
        T_bc,
        bc_times=None,
        num_particles=None,
        particle_injection_rate=None,
        particle_release_rate=None,
        particle_initial_positions=None,
        v_init=None,
        rho_init=None,
        T_init=None,
        particle_step_times=None,
    ):
        """Run the solver and optional tracers over an output-time grid.

        Parameters
        ----------
        t_grid : ndarray
            Output times, in s.
        v_bc : float or ndarray
            Velocity boundary condition, in m/s. Constant, or sampled at ``bc_times``.
        rho_bc : float or ndarray
            Density boundary condition, in kg/m³. Constant, or sampled at ``bc_times``.
        T_bc : float or ndarray
            Temperature boundary condition, in K. Constant, or sampled at ``bc_times``.
        bc_times : ndarray, optional
            Increasing sample times of array boundary conditions, in s. The boundary is
            interpolated linearly between them and held constant outside them.
        num_particles : dict or None, optional
            Number of tracers in each named group. None for no tracers.
        particle_injection_rate : dict, optional
            Injection times, in s, by group.
        particle_release_rate : dict, optional
            Release times, in s, by group. Defaults to the injection times.
        particle_initial_positions : dict, optional
            Initial tracer radii by group, in m.
        v_init, rho_init, T_init : ndarray, optional
            Initial plasma profiles. When all three are supplied they restart
            the solution; otherwise profiles are derived from boundary values.
        particle_step_times : ndarray, optional
            Fixed tracer-update times, in s. Defaults to ``t_grid``.

        Returns
        -------
        dict
            Plasma results and, when requested, particle trajectories.
        """
        t_grid = np.ascontiguousarray(t_grid, dtype=float)
        boundary = _plasma_boundary(t_grid, v_bc, rho_bc, T_bc, bc_times)
        bc_times, bc_v, bc_rho, bc_T = boundary

        # Initialize state: use provided profiles or power-law scaling
        if v_init is not None and rho_init is not None and T_init is not None:
            self._set_initial_conditions(rho_init, v_init, T_init)
        else:
            v0 = np.interp(t_grid[0], bc_times, bc_v)
            rho0 = np.interp(t_grid[0], bc_times, bc_rho)
            T0 = np.interp(t_grid[0], bc_times, bc_T)

            r0 = self.r[0]
            v_def = np.ones_like(self.r) * v0
            rho_def = np.zeros_like(self.r)
            T_def = np.zeros_like(self.r)
            alpha = 2 * (self.gamma - 1)

            for i, r in enumerate(self.r):
                r_ratio = r0 / r
                rho_def[i] = rho0 * r_ratio**2
                T_def[i] = T0 * r_ratio**alpha

            self._set_initial_conditions(rho_def, v_def, T_def)
        self.time = t_grid[0]

        # Pack every named tracer group into flat arrays, so the compiled loop
        # updates CME, HCS and streakline tracers together.
        particles, groups = _pack_tracers(
            self.r,
            self.U[:, 1] / self.U[:, 0],
            num_particles,
            particle_injection_rate,
            particle_release_rate,
            particle_initial_positions,
        )
        if particle_step_times is None:
            particle_step_times = t_grid
        particles = (
            *particles,
            np.ascontiguousarray(particle_step_times, dtype=float),
        )

        nt = len(t_grid)
        n_tracers = particles[0].size
        outputs = (
            np.zeros((nt, self.nr)),
            np.zeros((nt, self.nr)),
            np.zeros((nt, self.nr)),
            np.full((n_tracers, nt), np.nan),
            np.full((n_tracers, nt), np.nan),
            np.full((n_tracers, nt), np.nan),
            np.zeros((n_tracers, nt), dtype=bool),
        )
        self._run(t_grid, boundary, particles, outputs)
        v_out, rho_out, T_out, rec_r, rec_v, rec_t, rec_on = outputs

        results = {
            "t": t_grid,
            "r": self.r,
            "v": v_out,
            "rho": rho_out,
            "T": T_out,
            "solver_info": {
                "reconstruction": self.reconstruction,
                "time_integration": self.time_integration,
                "pui": self.pui,
            },
        }

        if groups:
            _unpack_tracers(
                groups, rec_r, rec_v, rec_t, rec_on, particles[2], particles[3]
            )
            results["particles"] = {"groups": groups}

        return results


# Two-dimensional (radius, longitude) solver
#
# Conserved states are [rho, rho*vr, E, rho*r*vt] and primitive states are
# [rho, vr, p, vt], where vt is the velocity towards increasing longitude. Fluxes
# are ordered [mass, radial momentum, energy, tangential momentum].


@njit(cache=NUMBA_CACHE)
def _flag_radial_shocks(q, shocks):
    """Mark the cells of a column that lie within a strong radial shock.

    A shock front that lies along the faces between neighbouring columns is unstable
    with the HLLC flux: differences between the columns grow, and leave noise behind
    the shock. The faces of the marked cells use the HLL flux instead.

    Parameters
    ----------
    q : ndarray
        Primitive states of the column, with radial velocity and pressure as its
        second and third variables.
    shocks : ndarray
        Whether each cell lies within a shock, filled in place.

    Returns
    -------
    None
    """
    nr = q.shape[0]
    shocks[0] = False
    shocks[nr - 1] = False
    for i in range(1, nr - 1):
        shocks[i] = _radial_shock(q, i)


@njit(cache=NUMBA_CACHE)
def _riemann_hllc_2d(rho_l, vn_l, vt_l, p_l, rho_r, vn_r, vt_r, p_r, gamma, contact):
    """Compute the HLLC flux through a face for states with a transverse velocity.

    Parameters
    ----------
    rho_l, vn_l, vt_l, p_l : float
        Left density, velocities normal and transverse to the face, and pressure.
    rho_r, vn_r, vt_r, p_r : float
        Right density, velocities normal and transverse to the face, and pressure.
    gamma : float
        Adiabatic index.
    contact : bool
        Whether to resolve the contact wave. Without it this is the more diffusive HLL
        flux, for the faces that lie along a shock.

    Returns
    -------
    tuple of float
        Mass, normal-momentum, energy, and transverse-momentum flux.
    """
    c_l = np.sqrt(gamma * p_l / rho_l)
    c_r = np.sqrt(gamma * p_r / rho_r)
    E_l = p_l / (gamma - 1.0) + 0.5 * rho_l * vn_l**2 + 0.5 * rho_l * vt_l**2
    E_r = p_r / (gamma - 1.0) + 0.5 * rho_r * vn_r**2 + 0.5 * rho_r * vt_r**2

    # Wave speed estimates
    S_l = min(vn_l - c_l, vn_r - c_r)
    S_r = max(vn_l + c_l, vn_r + c_r)

    if S_l >= 0:
        # Supersonic flow in the positive direction
        mass = rho_l * vn_l
        return mass, mass * vn_l + p_l, (E_l + p_l) * vn_l, mass * vt_l
    elif S_r <= 0:
        # Supersonic flow in the negative direction
        mass = rho_r * vn_r
        return mass, mass * vn_r + p_r, (E_r + p_r) * vn_r, mass * vt_r

    if not contact:
        # HLL flux, written so that identical states give exactly their own flux
        mean = 0.5 * (S_r + S_l) / (S_r - S_l)
        spread = S_l * S_r / (S_r - S_l)
        m_l = rho_l * vn_l
        m_r = rho_r * vn_r
        f_l = m_l * vn_l + p_l
        f_r = m_r * vn_r + p_r
        g_l = (E_l + p_l) * vn_l
        g_r = (E_r + p_r) * vn_r
        return (
            0.5 * (m_l + m_r) - mean * (m_r - m_l) + spread * (rho_r - rho_l),
            0.5 * (f_l + f_r) - mean * (f_r - f_l) + spread * (m_r - m_l),
            0.5 * (g_l + g_r) - mean * (g_r - g_l) + spread * (E_r - E_l),
            0.5 * (m_l * vt_l + m_r * vt_r)
            - mean * (m_r * vt_r - m_l * vt_l)
            + spread * (rho_r * vt_r - rho_l * vt_l),
        )

    # Contact wave speed. The denominator is at most -(rho_l * c_l + rho_r * c_r), so
    # it is negative for any physical pair of states.
    denom = rho_l * (S_l - vn_l) - rho_r * (S_r - vn_r)
    if denom < 0:
        S_c = (
            p_r - p_l + rho_l * vn_l * (S_l - vn_l) - rho_r * vn_r * (S_r - vn_r)
        ) / denom
    else:
        S_c = 0.5 * (vn_l + vn_r)

    if S_c >= 0:
        # Left star state. The transverse velocity is carried with the mass flux.
        factor = rho_l * (S_l - vn_l) / (S_l - S_c)
        E_star = factor * (
            E_l / rho_l + (S_c - vn_l) * (S_c + p_l / (rho_l * (S_l - vn_l)))
        )
        mass = rho_l * vn_l + S_l * (factor - rho_l)
        return (
            mass,
            rho_l * vn_l * vn_l + p_l + S_l * (factor * S_c - rho_l * vn_l),
            (E_l + p_l) * vn_l + S_l * (E_star - E_l),
            mass * vt_l,
        )
    # Right star state
    factor = rho_r * (S_r - vn_r) / (S_r - S_c)
    E_star = factor * (
        E_r / rho_r + (S_c - vn_r) * (S_c + p_r / (rho_r * (S_r - vn_r)))
    )
    mass = rho_r * vn_r + S_r * (factor - rho_r)
    return (
        mass,
        rho_r * vn_r * vn_r + p_r + S_r * (factor * S_c - rho_r * vn_r),
        (E_r + p_r) * vn_r + S_r * (E_star - E_r),
        mass * vt_r,
    )


@njit(cache=NUMBA_CACHE, parallel=True)
def _primitives_2d(U, r, gamma, q):
    """Convert the conserved states of the plane to primitive variables.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nr, 4).
    r : ndarray
        Cell-centre radii.
    gamma : float
        Adiabatic index.
    q : ndarray
        Primitive states, filled in place.

    Returns
    -------
    None
    """
    for j_ in prange(U.shape[0]):
        j = np.int64(j_)
        for i in range(U.shape[1]):
            rho = max(U[j, i, 0], SMALL_RHO)
            vr = U[j, i, 1] / rho
            vt = U[j, i, 3] / (rho * r[i])
            eint = (U[j, i, 2] - 0.5 * rho * vr * vr - 0.5 * rho * vt * vt) / rho
            q[j, i, 0] = rho
            q[j, i, 1] = vr
            q[j, i, 2] = max(rho * eint * (gamma - 1.0), SMALL_P)
            q[j, i, 3] = vt


@njit(cache=NUMBA_CACHE)
def _radial_fluxes_2d(q, nr, gamma, use_plm, shocks, slopes, fluxes):
    """Compute the fluxes through the radial faces of one longitude.

    The reconstruction is that of the 1D solver: limited slopes in the interior, a
    one-sided slope in the boundary cell and the last cell's state at the outer face. As
    there, faces near a radial shock use the HLL flux, as HLLC oscillates there.

    Parameters
    ----------
    q : ndarray
        Primitive states of the longitude, with shape (nr, 4).
    nr : int
        Number of radial cells.
    gamma : float
        Adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    shocks : ndarray
        Whether each cell lies in a radial shock, as from :func:`_flag_radial_shocks`.
    slopes : ndarray
        Work array, with shape (nr, 4).
    fluxes : ndarray
        Fluxes through the nr + 1 radial faces, filled in place.

    Returns
    -------
    None
    """
    plm = use_plm and nr >= 3
    for k in range(4):
        slopes[0, k] = q[1, k] - q[0, k] if plm else 0.0
        slopes[nr - 1, k] = 0.0
    for i in range(1, nr - 1):
        for k in range(4):
            if plm:
                slopes[i, k] = _mc_limiter(q[i, k] - q[i - 1, k], q[i + 1, k] - q[i, k])
            else:
                slopes[i, k] = 0.0

    # Inner boundary
    fluxes[0, 0], fluxes[0, 1], fluxes[0, 2], fluxes[0, 3] = _riemann_hllc_2d(
        q[0, 0],
        q[0, 1],
        q[0, 3],
        q[0, 2],
        q[0, 0],
        q[0, 1],
        q[0, 3],
        q[0, 2],
        gamma,
        True,
    )

    # Internal interfaces
    for i in range(1, nr):
        rho_l = max(q[i - 1, 0] + 0.5 * slopes[i - 1, 0], SMALL_RHO)
        vr_l = q[i - 1, 1] + 0.5 * slopes[i - 1, 1]
        p_l = max(q[i - 1, 2] + 0.5 * slopes[i - 1, 2], SMALL_P)
        vt_l = q[i - 1, 3] + 0.5 * slopes[i - 1, 3]
        rho_r = max(q[i, 0] - 0.5 * slopes[i, 0], SMALL_RHO)
        vr_r = q[i, 1] - 0.5 * slopes[i, 1]
        p_r = max(q[i, 2] - 0.5 * slopes[i, 2], SMALL_P)
        vt_r = q[i, 3] - 0.5 * slopes[i, 3]
        contact = not _near_radial_shock(shocks, i)
        fluxes[i, 0], fluxes[i, 1], fluxes[i, 2], fluxes[i, 3] = _riemann_hllc_2d(
            rho_l, vr_l, vt_l, p_l, rho_r, vr_r, vt_r, p_r, gamma, contact
        )

    # Outer boundary: the last cell's state on both sides (zero gradient)
    last = nr - 1
    fluxes[nr, 0], fluxes[nr, 1], fluxes[nr, 2], fluxes[nr, 3] = _riemann_hllc_2d(
        q[last, 0],
        q[last, 1],
        q[last, 3],
        q[last, 2],
        q[last, 0],
        q[last, 1],
        q[last, 3],
        q[last, 2],
        gamma,
        True,
    )


@njit(cache=NUMBA_CACHE)
def _azimuthal_fluxes_2d(q, i, gamma, use_plm, left, right, shocks, slopes, fluxes):
    """Compute the fluxes through the longitude faces of one radial shell.

    Parameters
    ----------
    q : ndarray
        Primitive states of the plane, with shape (nlon, nr, 4).
    i : int
        Radial index of the shell.
    gamma : float
        Adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    shocks : ndarray
        Whether each cell of the plane lies within a radial shock, as from
        :func:`_flag_radial_shocks`. The faces of these cells use the HLL flux.
    slopes : ndarray
        Work array, with shape (nlon, 4).
    fluxes : ndarray
        Fluxes, with shape (2 * nlon, 4), filled in place. Entry j is the face on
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
        for k in range(4):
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
        if jm >= 0:
            rho_l = max(q[jm, i, 0] + 0.5 * slopes[jm, 0], SMALL_RHO)
            vr_l = q[jm, i, 1] + 0.5 * slopes[jm, 1]
            p_l = max(q[jm, i, 2] + 0.5 * slopes[jm, 2], SMALL_P)
            vt_l = q[jm, i, 3] + 0.5 * slopes[jm, 3]
            contact = not (shocks[j, i] or shocks[jm, i])
        else:
            rho_l, vr_l, p_l, vt_l = rho_r, vr_r, p_r, vt_r
            contact = True
        # The tangential velocity is normal to these faces
        fluxes[j, 0], fluxes[j, 3], fluxes[j, 2], fluxes[j, 1] = _riemann_hllc_2d(
            rho_l, vt_l, vr_l, p_l, rho_r, vt_r, vr_r, p_r, gamma, contact
        )

        if right[j] < 0:
            k = nlon + j
            fluxes[k, 0], fluxes[k, 3], fluxes[k, 2], fluxes[k, 1] = _riemann_hllc_2d(
                rho_r, vt_r, vr_r, p_r, rho_r, vt_r, vr_r, p_r, gamma, True
            )


@njit(cache=NUMBA_CACHE, parallel=True)
def _get_dt_2d(U, r, min_dx, inv_arc, gamma, cfl):
    """Return the CFL-limited time step for the plane.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nr, 4).
    r : ndarray
        Cell-centre radii.
    min_dx : float
        Smallest radial cell width.
    inv_arc : ndarray
        Reciprocal of each shell's cell width in longitude.
    gamma, cfl : float
        Adiabatic index and CFL number.

    Returns
    -------
    float
        Stable time step. The radial and longitudinal signal rates are summed, as
        both directions are updated together.
    """
    rates = np.zeros(U.shape[0])
    for j in prange(U.shape[0]):
        for i in range(U.shape[1]):
            rho = max(U[j, i, 0], SMALL_RHO)
            vr = U[j, i, 1] / rho
            vt = U[j, i, 3] / (rho * r[i])
            eint = (U[j, i, 2] - 0.5 * rho * vr * vr - 0.5 * rho * vt * vt) / rho
            p = max(rho * eint * (gamma - 1.0), SMALL_P)
            c = np.sqrt(gamma * p / rho)
            rate = (abs(vr) + c) / min_dx + (abs(vt) + c) * inv_arc[i]
            rates[j] = max(rates[j], rate)
    max_rate = rates.max()

    if max_rate == 0:
        return 1.0

    return cfl / max_rate


@njit(cache=NUMBA_CACHE)
def _boundary_state_2d(t, bc_times, bc_v, bc_rho, bc_T, bc):
    """Interpolate the inner-boundary state of every longitude to a model time.

    Parameters
    ----------
    t : float
        Model time, in s.
    bc_times : ndarray
        Boundary sample times, in s.
    bc_v, bc_rho, bc_T : ndarray
        Boundary samples in SI units, with shape (nlon, len(bc_times)).
    bc : ndarray
        Boundary density, radial velocity and pressure of each longitude, filled in
        place.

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
        v = bc_v[j, lower] + weight * (bc_v[j, upper] - bc_v[j, lower])
        T = bc_T[j, lower] + weight * (bc_T[j, upper] - bc_T[j, lower])
        bc[j, 0] = rho
        bc[j, 1] = v
        bc[j, 2] = rho * K_B_SI * T / M_P_SI


@njit(cache=NUMBA_CACHE, parallel=True)
def _step_euler_2d(
    U,
    U_new,
    bc,
    r,
    r_int,
    A,
    V,
    dphi,
    dt,
    gamma,
    use_plm,
    left,
    right,
    q,
    shocks,
    flux_r,
    flux_lon,
):
    """Take an unsplit Euler step of the plane, including spherical geometry.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nr, 4).
    U_new : ndarray
        Conserved states after the step, filled in place.
    bc : ndarray
        Inner-boundary density, radial velocity and pressure of each longitude.
    r, r_int, A, V : ndarray
        Cell-centre radii, interface radii, interface areas and cell volumes.
    dphi : float
        Cell width in longitude, in rad.
    dt, gamma : float
        Time step and adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    q, shocks, flux_r, flux_lon : ndarray
        Work arrays.

    Returns
    -------
    None
    """
    nlon = U.shape[0]
    nr = U.shape[1]
    _primitives_2d(U, r, gamma, q)
    # The loops over longitude or radius run in parallel, each with its own slopes
    for j_ in prange(nlon):
        j = np.int64(j_)
        slopes = np.empty((nr, 4))
        _flag_radial_shocks(q[j], shocks[j])
        _radial_fluxes_2d(q[j], nr, gamma, use_plm, shocks[j], slopes, flux_r[j])
    for i in prange(1, nr):
        slopes = np.empty((nlon, 4))
        _azimuthal_fluxes_2d(
            q, i, gamma, use_plm, left, right, shocks, slopes, flux_lon[i]
        )

    for j_ in prange(nlon):
        j = np.int64(j_)
        # Face on the right of this longitude
        jp = right[j] if right[j] >= 0 else nlon + j
        for i in range(1, nr):
            if V[i] <= 0:
                U_new[j, i, :] = U[j, i, :]
                continue

            inv_V = 1.0 / V[i]
            rho = q[j, i, 0]
            p = q[j, i, 2]
            vt = q[j, i, 3]
            # (A[i + 1] - A[i]) / V[i] is 2 / r for a thin shell
            inv_r = 0.5 * (A[i + 1] - A[i]) * inv_V
            inv_arc = inv_r / dphi

            d_rho = -(
                A[i + 1] * flux_r[j, i + 1, 0] - A[i] * flux_r[j, i, 0]
            ) * inv_V - inv_arc * (flux_lon[i, jp, 0] - flux_lon[i, j, 0])

            # Geometric source terms: pressure and the centrifugal force
            d_mom = -(A[i + 1] * flux_r[j, i + 1, 1] - A[i] * flux_r[j, i, 1]) * inv_V
            d_mom += p * (A[i + 1] - A[i]) / V[i]
            d_mom += rho * vt * vt * inv_r
            d_mom -= inv_arc * (flux_lon[i, jp, 1] - flux_lon[i, j, 1])

            d_ener = -(
                A[i + 1] * flux_r[j, i + 1, 2] - A[i] * flux_r[j, i, 2]
            ) * inv_V - inv_arc * (flux_lon[i, jp, 2] - flux_lon[i, j, 2])

            # Angular momentum has no source term, so it is conserved exactly
            d_ang = (
                -(
                    A[i + 1] * r_int[i + 1] * flux_r[j, i + 1, 3]
                    - A[i] * r_int[i] * flux_r[j, i, 3]
                )
                * inv_V
                - (flux_lon[i, jp, 3] - flux_lon[i, j, 3]) / dphi
            )

            U_new[j, i, 0] = U[j, i, 0] + dt * d_rho
            U_new[j, i, 1] = U[j, i, 1] + dt * d_mom
            U_new[j, i, 2] = U[j, i, 2] + dt * d_ener
            U_new[j, i, 3] = U[j, i, 3] + dt * d_ang

            # Reset if unphysical
            if U_new[j, i, 0] < SMALL_RHO or U_new[j, i, 2] < SMALL_P:
                U_new[j, i, :] = U[j, i, :]

    _set_boundary_2d(U_new, bc, gamma)


@njit(cache=NUMBA_CACHE)
def _set_boundary_2d(U, bc, gamma):
    """Set the inner-boundary cells, which have no tangential velocity.

    Parameters
    ----------
    U : ndarray
        Conserved states, updated in place.
    bc : ndarray
        Inner-boundary density, radial velocity and pressure of each longitude.
    gamma : float
        Adiabatic index.

    Returns
    -------
    None
    """
    for j in range(U.shape[0]):
        U[j, 0, 0], U[j, 0, 1], U[j, 0, 2] = _prim_to_cons(
            bc[j, 0], bc[j, 1], bc[j, 2], gamma
        )
        U[j, 0, 3] = 0.0


@njit(cache=NUMBA_CACHE)
def _hydro_snapshot_2d(U, r, gamma, row, v_out, rho_out, T_out, vt_out):
    """Store the plasma state of the plane at one output time.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nr, 4).
    r : ndarray
        Cell-centre radii.
    gamma : float
        Adiabatic index.
    row : int
        Output-time index.
    v_out, rho_out, T_out, vt_out : ndarray
        Radial velocity, density, temperature and tangential velocity outputs, with
        shape (nt, nr, nlon), filled in place.

    Returns
    -------
    None
    """
    for i in range(U.shape[1]):
        for j in range(U.shape[0]):
            rho = max(U[j, i, 0], SMALL_RHO)
            vr = U[j, i, 1] / rho
            vt = U[j, i, 3] / (rho * r[i])
            eint = (U[j, i, 2] - 0.5 * rho * vr * vr - 0.5 * rho * vt * vt) / rho
            p = max(rho * eint * (gamma - 1.0), SMALL_P)
            v_out[row, i, j] = vr
            rho_out[row, i, j] = rho
            T_out[row, i, j] = p * M_P_SI / (rho * K_B_SI)
            vt_out[row, i, j] = vt


@njit(cache=NUMBA_CACHE)
def _sample_velocity_2d(U, r_grid, j, sample_r):
    """Interpolate one longitude's radial and tangential velocity to a radius.

    Parameters
    ----------
    U : ndarray
        Conserved states of the plane, with shape (nlon, nr, 4).
    r_grid : ndarray
        Radial cell centres.
    j : int
        Longitude index.
    sample_r : float
        Radius to sample at. The end cells are used beyond the grid.

    Returns
    -------
    tuple of float
        Radial and tangential velocity.
    """
    n_grid = r_grid.size
    if sample_r <= r_grid[0]:
        lower, upper, weight = 0, 0, 0.0
    elif sample_r >= r_grid[n_grid - 1]:
        lower, upper, weight = n_grid - 1, n_grid - 1, 0.0
    else:
        upper = np.searchsorted(r_grid, sample_r)
        lower = upper - 1
        weight = (sample_r - r_grid[lower]) / (r_grid[upper] - r_grid[lower])
    vr_lower = U[j, lower, 1] / U[j, lower, 0]
    vr_upper = U[j, upper, 1] / U[j, upper, 0]
    vt_lower = U[j, lower, 3] / (U[j, lower, 0] * r_grid[lower])
    vt_upper = U[j, upper, 3] / (U[j, upper, 0] * r_grid[upper])
    return (
        vr_lower + weight * (vr_upper - vr_lower),
        vt_lower + weight * (vt_upper - vt_lower),
    )


@njit(cache=NUMBA_CACHE)
def _advance_particles_2d_batch(
    r_particles,
    v_particles,
    lon_particles,
    cells,
    homes,
    active,
    injected,
    injection_times,
    release_times,
    behaviors,
    require_positive_time,
    U,
    r_grid,
    lon_grid,
    dphi,
    left,
    right,
    time,
    dt,
):
    """Advance tracers one step in radius and longitude.

    This follows :func:`_advance_particles_huxt_batch`, with the velocity also
    interpolated in longitude and the tracers carried by the tangential flow. A
    tracer that passes an open side of the longitudes is lost.

    Parameters
    ----------
    r_particles, v_particles, lon_particles : ndarray
        Tracer radii, radial velocities and longitudes, updated in place.
    cells : ndarray
        Index of the longitude cell holding each tracer, updated in place.
    homes : ndarray
        Index of the longitude each tracer is injected on.
    active, injected : ndarray
        Tracer status flags, updated in place.
    injection_times, release_times : ndarray
        Injection and inner-boundary release times, in s.
    behaviors : ndarray
        Outer-boundary behaviour: 1 clamps at the boundary, otherwise deactivate.
    require_positive_time : ndarray
        Whether injection must wait until time is positive.
    U : ndarray
        Conserved states of the plane, with shape (nlon, nr, 4).
    r_grid, lon_grid : ndarray
        Radial cell centres and the longitude of each cell centre, in rad.
    dphi : float
        Cell width in longitude, in rad.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    time, dt : float
        End time and duration of the tracer step, in s.

    Returns
    -------
    None
    """
    two_pi = 2.0 * np.pi
    dr = r_grid[1] - r_grid[0]
    n_grid = r_grid.size
    for k in range(r_particles.size):
        if not injected[k]:
            time_is_valid = not require_positive_time[k] or time > 0.0
            if time >= injection_times[k] and time_is_valid:
                r_particles[k] = r_grid[0]
                active[k] = True
                injected[k] = True
            else:
                continue

        if not active[k]:
            continue

        if time <= release_times[k]:
            r_particles[k] = r_grid[0]
            lon_particles[k] = lon_grid[homes[k]]
            cells[k] = homes[k]

        # Find the cell holding the tracer, and how far it is from that cell's centre
        cell = cells[k]
        offset = lon_particles[k] - lon_grid[cell]
        offset = ((offset + np.pi) % two_pi - np.pi) / dphi
        lost = False
        while offset > 0.5:
            if right[cell] < 0:
                lost = True
                break
            cell = right[cell]
            offset -= 1.0
        while offset < -0.5:
            if left[cell] < 0:
                lost = True
                break
            cell = left[cell]
            offset += 1.0
        if lost:
            active[k] = False
            continue
        cells[k] = cell

        # Interpolate towards the neighbouring cell on the tracer's side. Beyond an
        # open side the plasma matches the cell at that side.
        neighbour = right[cell] if offset >= 0 else left[cell]
        if neighbour < 0:
            neighbour = cell
        weight = abs(offset)
        sample_r = r_particles[k] - 0.5 * dr
        vr_cell, vt_cell = _sample_velocity_2d(U, r_grid, cell, sample_r)
        vr_next, vt_next = _sample_velocity_2d(U, r_grid, neighbour, sample_r)
        velocity = vr_cell + weight * (vr_next - vr_cell)
        tangential = vt_cell + weight * (vt_next - vt_cell)

        radius = r_particles[k] + velocity * dt
        lon_particles[k] = (
            lon_particles[k] + tangential / r_particles[k] * dt
        ) % two_pi
        if radius > r_grid[n_grid - 1]:
            if behaviors[k] == 1:
                radius = r_grid[n_grid - 1]
            else:
                active[k] = False
        r_particles[k] = radius
        v_particles[k] = velocity


@njit(cache=NUMBA_CACHE)
def _record_tracer_longitudes(t_idx, p_lon, p_active, rec_lon):
    """Store the longitude of every active tracer at one output time.

    Parameters
    ----------
    t_idx : int
        Output-time index.
    p_lon, p_active : ndarray
        Tracer longitudes and activity flags.
    rec_lon : ndarray
        Recorded tracer longitudes, filled in place.

    Returns
    -------
    None
    """
    for k in range(p_lon.size):
        if p_active[k]:
            rec_lon[k, t_idx] = p_lon[k]


@njit(cache=NUMBA_CACHE)
def _move_tracers_2d(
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
):
    """Move the tracers of the plane through the particle steps that have been reached.

    Parameters
    ----------
    time : float
        Current simulation time, in s.
    p_step_idx : int
        Index of the next particle step.
    previous_particle_time : float
        Time that the tracers have been moved to, in s.
    p_r, p_v, p_active, p_injected : ndarray
        Tracer positions, speeds, and active and injected flags, updated in place.
    p_inj_times, p_rel_times, p_behaviors, p_positive_time : ndarray
        Tracer injection and release times, behaviours and positive-time flags.
    p_start : ndarray
        Index of the first tracer of each longitude, with the total count appended.
    p_step_times : ndarray
        Times of the particle steps, in s.
    tracers_2d : bool
        Whether the tracers move in longitude as well as radius.
    lon_grid : ndarray
        Longitude of each cell centre, in rad.
    p_lon, p_cells, p_homes : ndarray
        Tracer longitudes and cell indices, updated in place when ``tracers_2d`` is
        set, and the index of the longitude at which each tracer is injected.
    U : ndarray
        Conserved states, that start with [rho, rho*vr, E, rho*r*vt], with shape
        (nlon, nr, n).
    r : ndarray
        Cell-centre radii.
    dphi : float
        Cell width in longitude, in rad.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.

    Returns
    -------
    tuple
        The index of the next particle step, and the time that the tracers have been
        moved to.
    """
    nlon = U.shape[0]
    if (
        p_r.size
        and p_step_idx < p_step_times.size
        and p_step_times[p_step_idx] <= time + 1e-7 * max(1.0, abs(time))
    ):
        next_idx = p_step_idx
        next_time = previous_particle_time
        if tracers_2d:
            # Tracers move through the plane with the plasma
            tolerance = 1e-7 * max(1.0, abs(time))
            while (
                next_idx < p_step_times.size
                and p_step_times[next_idx] <= time + tolerance
            ):
                _advance_particles_2d_batch(
                    p_r,
                    p_v,
                    p_lon,
                    p_cells,
                    p_homes,
                    p_active,
                    p_injected,
                    p_inj_times,
                    p_rel_times,
                    p_behaviors,
                    p_positive_time,
                    U,
                    r,
                    lon_grid,
                    dphi,
                    left,
                    right,
                    p_step_times[next_idx],
                    p_step_times[next_idx] - next_time,
                )
                next_time = p_step_times[next_idx]
                next_idx += 1
        else:
            # Tracers stay on their own longitude and move with its radial
            # velocity
            for j in range(nlon):
                start = p_start[j]
                stop = p_start[j + 1]
                if stop == start:
                    continue
                next_idx, next_time = _catch_up_particles_huxt_batch(
                    p_r[start:stop],
                    p_v[start:stop],
                    p_active[start:stop],
                    p_injected[start:stop],
                    p_inj_times[start:stop],
                    p_rel_times[start:stop],
                    p_behaviors[start:stop],
                    p_positive_time[start:stop],
                    U[j],
                    r,
                    p_step_times,
                    p_step_idx,
                    previous_particle_time,
                    time,
                )
        p_step_idx = next_idx
        previous_particle_time = next_time
    return p_step_idx, previous_particle_time


@njit(cache=NUMBA_CACHE, nogil=True)
def _run_hydro_2d(
    U,
    time,
    t_grid,
    n_skip,
    bc_times,
    bc_v,
    bc_rho,
    bc_T,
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
    v_out,
    rho_out,
    T_out,
    vt_out,
    rec_r,
    rec_v,
    rec_t,
    rec_on,
    rec_lon,
):
    """Advance the plane through every output time.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nr, 4), updated in place.
    time : float
        Initial time, in s.
    t_grid : ndarray
        Output times, in s.
    n_skip : int
        Number of leading output times at which only tracers are recorded.
    bc_times, bc_v, bc_rho, bc_T : ndarray
        Inner-boundary sample times, and samples in SI units with shape
        (nlon, len(bc_times)).
    r, r_int, A, V : ndarray
        Cell-centre radii, interface radii, interface areas and cell volumes.
    min_dx, dphi, gamma, cfl : float
        Smallest radial cell width, cell width in longitude, adiabatic index and CFL
        number.
    left, right : ndarray
        Index of the cell on each side of every longitude, or -1 at an open side.
    use_plm, rk2 : bool
        PLM reconstruction and RK2 integration switches.
    p_r, p_v, p_active, p_injected : ndarray
        Tracer state of every longitude, updated in place.
    p_inj_times, p_rel_times, p_behaviors, p_positive_time : ndarray
        Tracer injection and release times and boundary behaviour.
    p_start : ndarray
        Index of each longitude's first tracer, with a final entry for the total.
    p_step_times : ndarray
        Fixed tracer-update times, in s.
    tracers_2d : bool
        Whether the tracers also move in longitude. Otherwise each stays on the
        longitude it is injected on and moves with that longitude's radial velocity.
    lon_grid : ndarray
        Longitude of each cell centre, in rad.
    p_lon, p_cells, p_homes : ndarray
        Longitude of each tracer, and the indices of the cell holding it and of the
        longitude it is injected on. Only used when the tracers move in longitude.
    v_out, rho_out, T_out, vt_out : ndarray
        Plasma output at each kept output time, filled in place.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Tracer records at each output time, filled in place.
    rec_lon : ndarray
        Tracer longitudes at each output time, filled in place when they move.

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
    q = np.empty((nlon, nr, 4))
    shocks = np.zeros((nlon, nr), dtype=np.bool_)
    flux_r = np.empty((nlon, nr + 1, 4))
    flux_lon = np.zeros((nr, 2 * nlon, 4))
    bc = np.empty((nlon, 3))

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
            _hydro_snapshot_2d(U, r, gamma, 0, v_out, rho_out, T_out, vt_out)
        _record_particles(time, 0, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on)
        if tracers_2d:
            _record_tracer_longitudes(0, p_lon, p_active, rec_lon)
        t_idx = 1

    while t_idx < nt:
        target_time = t_grid[t_idx]

        while time < target_time:
            dt = _get_dt_2d(U, r, min_dx, inv_arc, gamma, cfl)
            if time + dt > target_time:
                dt = target_time - time

            _boundary_state_2d(time + dt, bc_times, bc_v, bc_rho, bc_T, bc)

            if rk2:
                # Heun's method: average the state with the result of two Euler steps
                _step_euler_2d(
                    U,
                    U1,
                    bc,
                    r,
                    r_int,
                    A,
                    V,
                    dphi,
                    dt,
                    gamma,
                    use_plm,
                    left,
                    right,
                    q,
                    shocks,
                    flux_r,
                    flux_lon,
                )
                _step_euler_2d(
                    U1,
                    U2,
                    bc,
                    r,
                    r_int,
                    A,
                    V,
                    dphi,
                    dt,
                    gamma,
                    use_plm,
                    left,
                    right,
                    q,
                    shocks,
                    flux_r,
                    flux_lon,
                )
                for j in range(nlon):
                    for i in range(nr):
                        for k in range(4):
                            U[j, i, k] = 0.5 * (U[j, i, k] + U2[j, i, k])
                _set_boundary_2d(U, bc, gamma)
            else:
                _step_euler_2d(
                    U,
                    U1,
                    bc,
                    r,
                    r_int,
                    A,
                    V,
                    dphi,
                    dt,
                    gamma,
                    use_plm,
                    left,
                    right,
                    q,
                    shocks,
                    flux_r,
                    flux_lon,
                )
                U[:, :, :] = U1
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
            _hydro_snapshot_2d(
                U, r, gamma, t_idx - n_skip, v_out, rho_out, T_out, vt_out
            )
        _record_particles(time, t_idx, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on)
        if tracers_2d:
            _record_tracer_longitudes(t_idx, p_lon, p_active, rec_lon)
        t_idx += 1
    return time


def _longitude_neighbours(nlon, lon=None, dphi=None):
    """Lay out the longitudes of a solver and find each cell's neighbours.

    Parameters
    ----------
    nlon : int
        Number of longitudes.
    lon : array_like, optional
        Longitude of each cell centre, in rad. Defaults to equally spaced longitudes
        around 360 degrees. Cells one width apart are neighbours, in whatever order
        they are given and across 360 degrees.
    dphi : float, optional
        Cell width in longitude, in rad. Required with ``lon``.

    Returns
    -------
    tuple
        The number of longitudes, their cell centres and width in rad, and the
        indices of the cells on the left and right of each, with -1 at an open side.
    """
    if not isinstance(nlon, (int, np.integer)) or nlon < 1:
        raise ValueError("nlon must be a positive integer")
    nlon = int(nlon)

    # Number each cell by its place around the circle, in units of the cell width
    if lon is None:
        dphi = 2.0 * np.pi / nlon
        lon = (np.arange(nlon) + 0.5) * dphi
        places = np.arange(nlon)
        n_circle = nlon
    else:
        lon = np.ascontiguousarray(lon, dtype=float)
        if lon.shape != (nlon,) or dphi is None or dphi <= 0:
            raise ValueError("lon needs nlon longitudes and a positive dphi")
        dphi = float(dphi)
        offsets = (lon - lon[0]) / dphi
        places = np.rint(offsets).astype(np.int64)
        if np.any(np.abs(offsets - places) > 1e-6):
            raise ValueError("lon must be spaced by whole multiples of dphi")
        # Cells only meet across 360 degrees if a whole number of them fit round it
        n_circle = int(np.rint(2.0 * np.pi / dphi))
        if abs(n_circle * dphi - 2.0 * np.pi) > 1e-6 * dphi:
            n_circle = 0
    if n_circle:
        places = places % n_circle
    index = {int(place): j for j, place in enumerate(places)}
    if len(index) != nlon:
        raise ValueError("lon must not repeat a longitude")

    left = np.empty(nlon, dtype=np.int64)
    right = np.empty(nlon, dtype=np.int64)
    for j, place in enumerate(places):
        before, after = int(place) - 1, int(place) + 1
        if n_circle:
            before, after = before % n_circle, after % n_circle
        left[j] = index.get(before, -1)
        right[j] = index.get(after, -1)
    return nlon, lon, dphi, left, right


class CompressibleSolver2D(CompressibleSolver):
    """Solve the Euler equations in radius and longitude with an HLLC flux.

    The domain is the equatorial plane of a spherical grid. The flow expands
    spherically, with no variation or velocity in latitude. The frame is inertial,
    so there are no Coriolis or centrifugal forces from the frame and the inner
    boundary has no tangential velocity. Angular momentum is evolved in place of
    tangential momentum, which conserves it exactly.

    The longitudes either span 360 degrees, where they are periodic, or cover a
    limited range. The two sides of a limited range are open boundaries: the plasma
    beyond a side is taken to match the cell at that side, so flow and waves leave
    freely and nothing comes in from outside the range.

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
        Defaults to 0.4 for PLM and 0.8 for PCM.
    reconstruction : str, optional
        ``'pcm'`` or ``'plm'``.
    time_integration : str, optional
        ``'euler'`` or ``'rk2'``.
    lon : array_like, optional
        Longitude of each cell centre, in rad, for a limited range of longitudes.
        Cells one width apart are neighbours, in whatever order they are given and
        across 360 degrees.
    dphi : float, optional
        Cell width in longitude, in rad. Required with ``lon``.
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
    ):
        """Initialise a hydrodynamic solver for the (radius, longitude) plane.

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
            Longitude of each cell centre, in rad. Defaults to equally spaced
            longitudes around 360 degrees.
        dphi : float, optional
            Cell width in longitude, in rad. Required with ``lon``.

        Returns
        -------
        None
        """
        super().__init__(
            r_grid,
            gamma=gamma,
            cfl=cfl,
            reconstruction=reconstruction,
            time_integration=time_integration,
        )
        self.nlon, self.lon, self.dphi, self.left, self.right = _longitude_neighbours(
            nlon, lon, dphi
        )

        # State array [rho, rho*vr, E, rho*r*vt] for each longitude
        self.U = np.zeros((self.nlon, self.nr, 4))

    def _boundary_rows(self, bc_times, **samples):
        """Check inner-boundary samples and lay them out with one row per longitude.

        Parameters
        ----------
        bc_times : ndarray
            Sample times of the boundary conditions.
        **samples : array_like
            Named boundary samples, each with shape (len(bc_times), nlon).

        Returns
        -------
        list of ndarray
            The samples in the order given, each with shape (nlon, len(bc_times)).
        """
        shape = (bc_times.size, self.nlon)
        rows = []
        for name, value in samples.items():
            value = np.asarray(value, dtype=float)
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            rows.append(np.ascontiguousarray(value.T))
        return rows

    def _pack_plane_tracers(self, tracers):
        """Pack the tracers of each longitude one after another in flat arrays.

        Parameters
        ----------
        tracers : sequence, optional
            One entry per longitude: None, or the tuple (num_particles,
            injection_times, release_times, initial_positions).

        Returns
        -------
        tuple
            The flat tracer arrays, the tracer groups of each longitude, the index of
            the first tracer of each longitude with the total count appended, and the
            index of the longitude at which each tracer is injected.
        """
        packed = []
        groups = []
        p_start = np.zeros(self.nlon + 1, dtype=np.int64)
        for j in range(self.nlon):
            spec = tracers[j] if tracers is not None else None
            arrays, lon_groups = _pack_tracers(
                self.r, self.U[j, :, 1] / self.U[j, :, 0], *(spec or (None,) * 4)
            )
            packed.append(arrays)
            groups.append(lon_groups)
            p_start[j + 1] = p_start[j] + arrays[0].size
        particles = tuple(np.concatenate(parts) for parts in zip(*packed, strict=True))
        p_homes = np.repeat(np.arange(self.nlon), np.diff(p_start))
        return particles, groups, p_start, p_homes

    def _unpack_plane_tracers(self, groups, p_start, particles, records, rec_lon):
        """Return the recorded tracers of each longitude in their groups.

        Parameters
        ----------
        groups : list
            The tracer groups of each longitude, from :meth:`_pack_plane_tracers`.
        p_start : ndarray
            Index of the first tracer of each longitude, with the total count appended.
        particles : tuple of ndarray
            The flat tracer arrays, as left by the run.
        records : tuple of ndarray
            Recorded tracer radii, speeds, times and active flags.
        rec_lon : ndarray, optional
            Recorded tracer longitudes, for tracers that move in longitude.

        Returns
        -------
        list
            One entry per longitude: None, or ``{'groups': ...}``.
        """
        tracer_results = [None] * self.nlon
        for j, lon_groups in enumerate(groups):
            if lon_groups:
                span = slice(p_start[j], p_start[j + 1])
                _unpack_tracers(
                    lon_groups,
                    *(record[span] for record in records),
                    particles[2][span],
                    particles[3][span],
                    rec_lon[span] if rec_lon is not None else None,
                )
                tracer_results[j] = {"groups": lon_groups}
        return tracer_results

    def _set_initial_conditions(self, rho, v, T, vt):
        """Initialise the conserved state from primitive fields.

        Parameters
        ----------
        rho, v, T, vt : ndarray
            Density, radial velocity, temperature and tangential velocity in SI
            units, with shape (nr, nlon).

        Returns
        -------
        None
        """
        p = np.maximum(rho * K_B_SI * T / M_P_SI, SMALL_P)
        energy = p / (self.gamma - 1.0) + 0.5 * rho * v**2 + 0.5 * rho * vt**2
        self.U[:, :, 0] = rho.T
        self.U[:, :, 1] = (rho * v).T
        self.U[:, :, 2] = energy.T
        self.U[:, :, 3] = (rho * self.r[:, None] * vt).T

    def solve(
        self,
        t_grid,
        v_bc,
        rho_bc,
        T_bc,
        bc_times,
        tracers=None,
        particle_step_times=None,
        v_init=None,
        rho_init=None,
        T_init=None,
        vt_init=None,
        n_skip=0,
        tracers_2d=False,
    ):
        """Advance the plane through the output times.

        Parameters
        ----------
        t_grid : array_like
            Output times, in s.
        v_bc, rho_bc, T_bc : array_like
            Inner-boundary radial velocity, density and temperature in SI units,
            with shape (len(bc_times), nlon).
        bc_times : array_like
            Sample times of the boundary conditions, in s.
        tracers : sequence, optional
            For each longitude, None or the ``(num_particles, injection_times,
            release_times, initial_positions)`` mappings of its named tracer groups.
        particle_step_times : array_like, optional
            Fixed tracer-update times, in s. Defaults to the output times.
        v_init, rho_init, T_init : ndarray, optional
            Initial radial velocity, density and temperature in SI units, with
            shape (nr, nlon). Without all three, each longitude starts from its
            boundary state expanding at constant speed.
        vt_init : ndarray, optional
            Initial tangential velocity, with shape (nr, nlon). Defaults to zero.
        n_skip : int, optional
            Number of leading output times at which only tracers are recorded.
        tracers_2d : bool, optional
            If True, tracers move through the plane with the plasma, and their
            trajectories include ``'lon'``, in rad. By default each tracer stays
            on the longitude it is injected on and moves with that longitude's
            radial velocity.

        Returns
        -------
        dict
            Output times and radii; ``'v'``, ``'rho'``, ``'T'`` and ``'vt'`` with
            shape (len(t_grid) - n_skip, nr, nlon); and ``'particles'``, holding
            the trajectories of the tracers injected on each longitude, or None
            where there are none.
        """
        t_grid = np.ascontiguousarray(t_grid, dtype=float)
        bc_times = np.ascontiguousarray(bc_times, dtype=float)
        if bc_times.ndim != 1 or np.any(np.diff(bc_times) <= 0):
            raise ValueError("bc_times must be one-dimensional and strictly increasing")
        boundary = [
            bc_times,
            *self._boundary_rows(bc_times, v_bc=v_bc, rho_bc=rho_bc, T_bc=T_bc),
        ]

        # Initialize state: use provided fields or power-law scaling
        plane = (self.nr, self.nlon)
        if v_init is not None and rho_init is not None and T_init is not None:
            if vt_init is None:
                vt_init = np.zeros(plane)
            fields = [
                np.asarray(field, dtype=float)
                for field in (rho_init, v_init, T_init, vt_init)
            ]
            if any(field.shape != plane for field in fields):
                raise ValueError(f"Initial fields must have shape {plane}")
            self._set_initial_conditions(*fields)
        else:
            v0, rho0, T0 = (
                np.array([np.interp(t_grid[0], bc_times, row) for row in samples])
                for samples in boundary[1:]
            )
            r_ratio = (self.r[0] / self.r)[:, None]
            alpha = 2 * (self.gamma - 1)
            self._set_initial_conditions(
                rho0 * r_ratio**2,
                v0 * np.ones(plane),
                T0 * r_ratio**alpha,
                np.zeros(plane),
            )
        self.time = t_grid[0]

        particles, groups, p_start, p_homes = self._pack_plane_tracers(tracers)
        if particle_step_times is None:
            particle_step_times = t_grid

        nt = len(t_grid)
        n_tracers = int(p_start[-1])
        plasma = tuple(np.zeros((nt - n_skip, *plane)) for _ in range(4))
        records = (
            np.full((n_tracers, nt), np.nan),
            np.full((n_tracers, nt), np.nan),
            np.full((n_tracers, nt), np.nan),
            np.zeros((n_tracers, nt), dtype=bool),
        )
        rec_lon = np.full((n_tracers if tracers_2d else 0, nt), np.nan)
        self.time = _run_hydro_2d(
            self.U,
            self.time,
            t_grid,
            n_skip,
            *boundary,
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
            *plasma,
            *records,
            rec_lon,
        )

        tracer_results = self._unpack_plane_tracers(
            groups, p_start, particles, records, rec_lon if tracers_2d else None
        )

        v_out, rho_out, T_out, vt_out = plasma
        return {
            "t": t_grid[n_skip:],
            "r": self.r,
            "v": v_out,
            "rho": rho_out,
            "T": T_out,
            "vt": vt_out,
            "particles": tracer_results,
            "solver_info": {
                "reconstruction": self.reconstruction,
                "time_integration": self.time_integration,
            },
        }


# Three-dimensional (radius, longitude, latitude) solver
#
# Conserved states are [rho, rho*vr, E, rho*r*cos(lat)*vlon, rho*r*vlat] and primitive
# states are [rho, vr, p, vlon, vlat], where vlon is the velocity towards increasing
# longitude and vlat the velocity towards the north. Fluxes are ordered
# [mass, radial momentum, energy, longitudinal momentum, latitudinal momentum].


@njit(cache=NUMBA_CACHE)
def _riemann_hllc_3d(
    rho_l, vn_l, va_l, vb_l, p_l, rho_r, vn_r, va_r, vb_r, p_r, gamma, contact
):
    """Compute the HLLC flux through a face for states with two transverse velocities.

    Parameters
    ----------
    rho_l, vn_l, va_l, vb_l, p_l : float
        Left density, velocity normal to the face, the two velocities transverse to
        it, and pressure.
    rho_r, vn_r, va_r, vb_r, p_r : float
        The same for the right state.
    gamma : float
        Adiabatic index.
    contact : bool
        Whether to resolve the contact wave. Without it this is the more diffusive HLL
        flux, for the faces that lie along a shock.

    Returns
    -------
    tuple of float
        Mass, normal-momentum, energy, and the two transverse-momentum fluxes.
    """
    c_l = np.sqrt(gamma * p_l / rho_l)
    c_r = np.sqrt(gamma * p_r / rho_r)
    E_l = p_l / (gamma - 1.0) + 0.5 * rho_l * vn_l**2
    E_l += 0.5 * rho_l * va_l**2 + 0.5 * rho_l * vb_l**2
    E_r = p_r / (gamma - 1.0) + 0.5 * rho_r * vn_r**2
    E_r += 0.5 * rho_r * va_r**2 + 0.5 * rho_r * vb_r**2

    # Wave speed estimates
    S_l = min(vn_l - c_l, vn_r - c_r)
    S_r = max(vn_l + c_l, vn_r + c_r)

    if S_l >= 0:
        mass = rho_l * vn_l
        return mass, mass * vn_l + p_l, (E_l + p_l) * vn_l, mass * va_l, mass * vb_l
    elif S_r <= 0:
        mass = rho_r * vn_r
        return mass, mass * vn_r + p_r, (E_r + p_r) * vn_r, mass * va_r, mass * vb_r

    if not contact:
        # HLL flux, written so that identical states give exactly their own flux
        mean = 0.5 * (S_r + S_l) / (S_r - S_l)
        spread = S_l * S_r / (S_r - S_l)
        m_l = rho_l * vn_l
        m_r = rho_r * vn_r
        f_l = m_l * vn_l + p_l
        f_r = m_r * vn_r + p_r
        g_l = (E_l + p_l) * vn_l
        g_r = (E_r + p_r) * vn_r
        return (
            0.5 * (m_l + m_r) - mean * (m_r - m_l) + spread * (rho_r - rho_l),
            0.5 * (f_l + f_r) - mean * (f_r - f_l) + spread * (m_r - m_l),
            0.5 * (g_l + g_r) - mean * (g_r - g_l) + spread * (E_r - E_l),
            0.5 * (m_l * va_l + m_r * va_r)
            - mean * (m_r * va_r - m_l * va_l)
            + spread * (rho_r * va_r - rho_l * va_l),
            0.5 * (m_l * vb_l + m_r * vb_r)
            - mean * (m_r * vb_r - m_l * vb_l)
            + spread * (rho_r * vb_r - rho_l * vb_l),
        )

    # Contact wave speed. The denominator is negative for any physical pair of states.
    denom = rho_l * (S_l - vn_l) - rho_r * (S_r - vn_r)
    if denom < 0:
        S_c = (
            p_r - p_l + rho_l * vn_l * (S_l - vn_l) - rho_r * vn_r * (S_r - vn_r)
        ) / denom
    else:
        S_c = 0.5 * (vn_l + vn_r)

    # The star states are written as changes from the outer states, so that a face
    # between identical states at rest carries exactly no mass or energy
    if S_c >= 0:
        # Left star state. The transverse velocities are carried with the mass flux.
        d_rho = rho_l * (S_c - vn_l) / (S_l - S_c)
        d_E = d_rho * E_l / rho_l + (rho_l + d_rho) * (S_c - vn_l) * (
            S_c + p_l / (rho_l * (S_l - vn_l))
        )
        mass = rho_l * vn_l + S_l * d_rho
        return (
            mass,
            rho_l * vn_l * vn_l + p_l + S_l * (d_rho * S_c + rho_l * (S_c - vn_l)),
            (E_l + p_l) * vn_l + S_l * d_E,
            mass * va_l,
            mass * vb_l,
        )
    # Right star state
    d_rho = rho_r * (S_c - vn_r) / (S_r - S_c)
    d_E = d_rho * E_r / rho_r + (rho_r + d_rho) * (S_c - vn_r) * (
        S_c + p_r / (rho_r * (S_r - vn_r))
    )
    mass = rho_r * vn_r + S_r * d_rho
    return (
        mass,
        rho_r * vn_r * vn_r + p_r + S_r * (d_rho * S_c + rho_r * (S_c - vn_r)),
        (E_r + p_r) * vn_r + S_r * d_E,
        mass * va_r,
        mass * vb_r,
    )


@njit(cache=NUMBA_CACHE, parallel=True)
def _primitives_3d(U, r, cos_lat, gamma, q):
    """Convert the conserved states of the volume to primitive variables.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nlat, nr, 5).
    r, cos_lat : ndarray
        Cell-centre radii and the cosine of each cell-centre latitude.
    gamma : float
        Adiabatic index.
    q : ndarray
        Primitive states, filled in place.

    Returns
    -------
    None
    """
    for j in prange(U.shape[0]):
        for k in range(U.shape[1]):
            for i in range(U.shape[2]):
                rho = max(U[j, k, i, 0], SMALL_RHO)
                vr = U[j, k, i, 1] / rho
                vlon = U[j, k, i, 3] / (rho * r[i] * cos_lat[k])
                vlat = U[j, k, i, 4] / (rho * r[i])
                kinetic = 0.5 * rho * vr * vr
                kinetic += 0.5 * rho * vlon * vlon + 0.5 * rho * vlat * vlat
                eint = (U[j, k, i, 2] - kinetic) / rho
                q[j, k, i, 0] = rho
                q[j, k, i, 1] = vr
                q[j, k, i, 2] = max(rho * eint * (gamma - 1.0), SMALL_P)
                q[j, k, i, 3] = vlon
                q[j, k, i, 4] = vlat


@njit(cache=NUMBA_CACHE)
def _radial_fluxes_3d(q, gamma, use_plm, shocks, slopes, fluxes):
    """Compute the fluxes through the radial faces of one column of cells.

    The reconstruction is that of the 1D solver: limited slopes in the interior, a
    one-sided slope in the boundary cell and the last cell's state at the outer face. As
    there, faces near a radial shock use the HLL flux, as HLLC oscillates there.

    Parameters
    ----------
    q : ndarray
        Primitive states of the column, with shape (nr, 5).
    gamma : float
        Adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    shocks : ndarray
        Whether each cell lies in a radial shock, as from :func:`_flag_radial_shocks`.
    slopes : ndarray
        Work array, with shape (nr, 5).
    fluxes : ndarray
        Fluxes through the nr + 1 radial faces, filled in place.

    Returns
    -------
    None
    """
    nr = q.shape[0]
    plm = use_plm and nr >= 3
    for m in range(5):
        slopes[0, m] = q[1, m] - q[0, m] if plm else 0.0
        slopes[nr - 1, m] = 0.0
    for i in range(1, nr - 1):
        for m in range(5):
            if plm:
                slopes[i, m] = _mc_limiter(q[i, m] - q[i - 1, m], q[i + 1, m] - q[i, m])
            else:
                slopes[i, m] = 0.0

    for i in range(nr + 1):
        if i == 0:
            # Inner boundary
            lo, hi, w_lo, w_hi = 0, 0, 0.0, 0.0
        elif i == nr:
            # Outer boundary: the last cell's state on both sides (zero gradient)
            lo, hi, w_lo, w_hi = nr - 1, nr - 1, 0.0, 0.0
        else:
            lo, hi, w_lo, w_hi = i - 1, i, 0.5, 0.5
        rho_l = max(q[lo, 0] + w_lo * slopes[lo, 0], SMALL_RHO)
        vr_l = q[lo, 1] + w_lo * slopes[lo, 1]
        p_l = max(q[lo, 2] + w_lo * slopes[lo, 2], SMALL_P)
        vlon_l = q[lo, 3] + w_lo * slopes[lo, 3]
        vlat_l = q[lo, 4] + w_lo * slopes[lo, 4]
        rho_r = max(q[hi, 0] - w_hi * slopes[hi, 0], SMALL_RHO)
        vr_r = q[hi, 1] - w_hi * slopes[hi, 1]
        p_r = max(q[hi, 2] - w_hi * slopes[hi, 2], SMALL_P)
        vlon_r = q[hi, 3] - w_hi * slopes[hi, 3]
        vlat_r = q[hi, 4] - w_hi * slopes[hi, 4]
        contact = not (0 < i < nr and _near_radial_shock(shocks, i))
        (
            fluxes[i, 0],
            fluxes[i, 1],
            fluxes[i, 2],
            fluxes[i, 3],
            fluxes[i, 4],
        ) = _riemann_hllc_3d(
            rho_l,
            vr_l,
            vlon_l,
            vlat_l,
            p_l,
            rho_r,
            vr_r,
            vlon_r,
            vlat_r,
            p_r,
            gamma,
            contact,
        )


@njit(cache=NUMBA_CACHE)
def _angular_fluxes_3d(q, normal, low, high, gamma, use_plm, shocks, slopes, fluxes):
    """Compute the fluxes through the faces along a line of cells in longitude or latitude.

    Parameters
    ----------
    q : ndarray
        Primitive states along the line, with shape (n, 5).
    normal : int
        Index of the velocity normal to the faces: 3 for a line in longitude and 4
        for a line in latitude.
    low, high : ndarray
        Index of the cell on each side of every cell, or -1 at an open side.
    gamma : float
        Adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    shocks : ndarray
        Whether each cell of the line lies within a radial shock, as from
        :func:`_flag_radial_shocks`. The faces of these cells use the HLL flux.
    slopes : ndarray
        Work array, with shape (n, 5).
    fluxes : ndarray
        Fluxes, with shape (2 * n, 5), filled in place. Entry j is the face on the
        low side of cell j. Entry n + j is the face on its high side, and is only
        filled at an open side.

    Returns
    -------
    None
    """
    n = q.shape[0]
    other = 7 - normal
    for j in range(n):
        jm = low[j]
        jp = high[j]
        for m in range(5):
            # The state beyond an open side is the cell's own, leaving no slope
            if use_plm and jm >= 0 and jp >= 0:
                slopes[j, m] = _mc_limiter(q[j, m] - q[jm, m], q[jp, m] - q[j, m])
            else:
                slopes[j, m] = 0.0

    for j in range(n):
        jm = low[j]
        rho_r = max(q[j, 0] - 0.5 * slopes[j, 0], SMALL_RHO)
        vr_r = q[j, 1] - 0.5 * slopes[j, 1]
        p_r = max(q[j, 2] - 0.5 * slopes[j, 2], SMALL_P)
        vn_r = q[j, normal] - 0.5 * slopes[j, normal]
        vo_r = q[j, other] - 0.5 * slopes[j, other]
        if jm >= 0:
            rho_l = max(q[jm, 0] + 0.5 * slopes[jm, 0], SMALL_RHO)
            vr_l = q[jm, 1] + 0.5 * slopes[jm, 1]
            p_l = max(q[jm, 2] + 0.5 * slopes[jm, 2], SMALL_P)
            vn_l = q[jm, normal] + 0.5 * slopes[jm, normal]
            vo_l = q[jm, other] + 0.5 * slopes[jm, other]
            contact = not (shocks[j] or shocks[jm])
        else:
            rho_l, vr_l, p_l, vn_l, vo_l = rho_r, vr_r, p_r, vn_r, vo_r
            contact = True
        (
            fluxes[j, 0],
            fluxes[j, normal],
            fluxes[j, 2],
            fluxes[j, 1],
            fluxes[j, other],
        ) = _riemann_hllc_3d(
            rho_l, vn_l, vr_l, vo_l, p_l, rho_r, vn_r, vr_r, vo_r, p_r, gamma, contact
        )

        if high[j] < 0:
            f = n + j
            (
                fluxes[f, 0],
                fluxes[f, normal],
                fluxes[f, 2],
                fluxes[f, 1],
                fluxes[f, other],
            ) = _riemann_hllc_3d(
                rho_r, vn_r, vr_r, vo_r, p_r, rho_r, vn_r, vr_r, vo_r, p_r, gamma, True
            )


@njit(cache=NUMBA_CACHE, parallel=True)
def _get_dt_3d(q, min_dx, inv_arc, inv_lat, gamma, cfl):
    """Return the CFL-limited time step for the volume.

    Parameters
    ----------
    q : ndarray
        Primitive states, with shape (nlon, nlat, nr, 5).
    min_dx : float
        Smallest radial cell width.
    inv_arc, inv_lat : ndarray
        Reciprocal of each cell's width in longitude and latitude, with shape
        (nlat, nr).
    gamma, cfl : float
        Adiabatic index and CFL number.

    Returns
    -------
    float
        Stable time step. The signal rates of the three directions are summed, as
        they are updated together.
    """
    # The largest rate of each longitude, so that the longitudes can run in parallel
    rates = np.zeros(q.shape[0])
    for j in prange(q.shape[0]):
        for k in range(q.shape[1]):
            for i in range(q.shape[2]):
                c = np.sqrt(gamma * q[j, k, i, 2] / q[j, k, i, 0])
                rate = (abs(q[j, k, i, 1]) + c) / min_dx
                rate += (abs(q[j, k, i, 3]) + c) * inv_arc[k, i]
                rate += (abs(q[j, k, i, 4]) + c) * inv_lat[k, i]
                rates[j] = max(rates[j], rate)
    max_rate = rates.max()

    if max_rate == 0:
        return 1.0

    return cfl / max_rate


@njit(cache=NUMBA_CACHE)
def _set_boundary_3d(U, bc, gamma):
    """Set the inner-boundary cells, where the flow is radial.

    Parameters
    ----------
    U : ndarray
        Conserved states, updated in place.
    bc : ndarray
        Inner-boundary density, radial velocity and pressure of each column, with
        shape (nlon, nlat, 3).
    gamma : float
        Adiabatic index.

    Returns
    -------
    None
    """
    for j in range(U.shape[0]):
        for k in range(U.shape[1]):
            U[j, k, 0, 0], U[j, k, 0, 1], U[j, k, 0, 2] = _prim_to_cons(
                bc[j, k, 0], bc[j, k, 1], bc[j, k, 2], gamma
            )
            U[j, k, 0, 3] = 0.0
            U[j, k, 0, 4] = 0.0


@njit(cache=NUMBA_CACHE, parallel=True)
def _step_euler_3d(
    U,
    U_new,
    bc,
    r,
    r_int,
    A,
    V,
    dphi,
    cos_lat,
    cos_face,
    dsin,
    dlat,
    dt,
    gamma,
    use_plm,
    left,
    right,
    below,
    above,
    q,
    shocks,
    flux_r,
    flux_lon,
    flux_lat,
):
    """Take an unsplit Euler step of the volume, including spherical geometry.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nlat, nr, 5).
    U_new : ndarray
        Conserved states after the step, filled in place.
    bc : ndarray
        Inner-boundary density, radial velocity and pressure of each column.
    r, r_int, A, V : ndarray
        Cell-centre radii, interface radii, interface areas and cell volumes of a
        full spherical shell.
    dphi : float
        Cell width in longitude, in rad.
    cos_lat, cos_face : ndarray
        Cosine of the latitude of each cell centre and of each face between cells.
    dsin, dlat : ndarray
        Width of each cell in the sine of latitude, and in latitude, in rad.
    dt, gamma : float
        Time step and adiabatic index.
    use_plm : bool
        Whether to use PLM reconstruction.
    left, right, below, above : ndarray
        Index of the cell on each side of every longitude and latitude, or -1 at an
        open side.
    q : ndarray
        Primitive states of U, as from :func:`_primitives_3d`.
    shocks, flux_r, flux_lon, flux_lat : ndarray
        Work arrays.

    Returns
    -------
    None
    """
    nlon = U.shape[0]
    nlat = U.shape[1]
    nr = U.shape[2]
    # The loops over longitude or latitude run in parallel, each with its own slopes
    for j in prange(nlon):
        slopes = np.empty((nr, 5))
        for k in range(nlat):
            _flag_radial_shocks(q[j, k], shocks[j, k])
            _radial_fluxes_3d(q[j, k], gamma, use_plm, shocks[j, k], slopes, flux_r[j, k])
    for k in prange(nlat):
        slopes = np.empty((nlon, 5))
        for i in range(1, nr):
            _angular_fluxes_3d(
                q[:, k, i, :],
                3,
                left,
                right,
                gamma,
                use_plm,
                shocks[:, k, i],
                slopes,
                flux_lon[k, i],
            )
    for j in prange(nlon):
        slopes = np.empty((nlat, 5))
        for i in range(1, nr):
            _angular_fluxes_3d(
                q[j, :, i, :],
                4,
                below,
                above,
                gamma,
                use_plm,
                shocks[j, :, i],
                slopes,
                flux_lat[j, i],
            )

    for j_ in prange(nlon):
        j = np.int64(j_)
        # Face on the high side of this longitude
        jp = right[j] if right[j] >= 0 else nlon + j
        for k in range(nlat):
            kp = above[k] if above[k] >= 0 else nlat + k
            cos_lo = cos_face[k]
            cos_hi = cos_face[k + 1]
            for i in range(1, nr):
                if V[i] <= 0:
                    U_new[j, k, i, :] = U[j, k, i, :]
                    continue

                inv_V = 1.0 / V[i]
                rho = q[j, k, i, 0]
                p = q[j, k, i, 2]
                vlon = q[j, k, i, 3]
                vlat = q[j, k, i, 4]
                # (A[i + 1] - A[i]) / V[i] is 2 / r for a thin shell
                inv_r = 0.5 * (A[i + 1] - A[i]) * inv_V
                inv_arc = inv_r * dlat[k] / (dphi * dsin[k])
                f_lo = flux_r[j, k, i]
                f_hi = flux_r[j, k, i + 1]
                g_lo = flux_lon[k, i, j]
                g_hi = flux_lon[k, i, jp]
                h_lo = flux_lat[j, i, k]
                h_hi = flux_lat[j, i, kp]

                d_rho = -(A[i + 1] * f_hi[0] - A[i] * f_lo[0]) * inv_V
                d_rho -= inv_arc * (g_hi[0] - g_lo[0])
                d_rho -= inv_r * (cos_hi * h_hi[0] - cos_lo * h_lo[0]) / dsin[k]

                # Geometric source terms: pressure and the centrifugal force
                d_mom = -(A[i + 1] * f_hi[1] - A[i] * f_lo[1]) * inv_V
                d_mom += p * (A[i + 1] - A[i]) / V[i]
                d_mom += rho * (vlon * vlon + vlat * vlat) * inv_r
                d_mom -= inv_arc * (g_hi[1] - g_lo[1])
                d_mom -= inv_r * (cos_hi * h_hi[1] - cos_lo * h_lo[1]) / dsin[k]

                d_ener = -(A[i + 1] * f_hi[2] - A[i] * f_lo[2]) * inv_V
                d_ener -= inv_arc * (g_hi[2] - g_lo[2])
                d_ener -= inv_r * (cos_hi * h_hi[2] - cos_lo * h_lo[2]) / dsin[k]

                # Angular momentum about the polar axis has no source term
                d_axial = (
                    -(A[i + 1] * r_int[i + 1] * f_hi[3] - A[i] * r_int[i] * f_lo[3])
                    * inv_V
                    * cos_lat[k]
                )
                d_axial -= (g_hi[3] - g_lo[3]) / dphi
                d_axial -= (
                    cos_hi * cos_hi * h_hi[3] - cos_lo * cos_lo * h_lo[3]
                ) / dsin[k]

                # Latitudinal momentum times radius. Its pressure source is written
                # like the pressure flux, so that they cancel in a uniform pressure.
                d_lat = (
                    -(A[i + 1] * r_int[i + 1] * f_hi[4] - A[i] * r_int[i] * f_lo[4])
                    * inv_V
                )
                d_lat -= (g_hi[4] - g_lo[4]) * dlat[k] / (dphi * dsin[k])
                d_lat -= (cos_hi * h_hi[4] - cos_lo * h_lo[4]) / dsin[k]
                d_lat += (cos_hi * p - cos_lo * p) / dsin[k]
                d_lat -= rho * vlon * vlon * (cos_lo - cos_hi) / dsin[k]

                U_new[j, k, i, 0] = U[j, k, i, 0] + dt * d_rho
                U_new[j, k, i, 1] = U[j, k, i, 1] + dt * d_mom
                U_new[j, k, i, 2] = U[j, k, i, 2] + dt * d_ener
                U_new[j, k, i, 3] = U[j, k, i, 3] + dt * d_axial
                U_new[j, k, i, 4] = U[j, k, i, 4] + dt * d_lat

                # Reset if unphysical
                if U_new[j, k, i, 0] < SMALL_RHO or U_new[j, k, i, 2] < SMALL_P:
                    U_new[j, k, i, :] = U[j, k, i, :]

    _set_boundary_3d(U_new, bc, gamma)


@njit(cache=NUMBA_CACHE)
def _move_tracers_3d(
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
    U,
    r,
):
    """Move the tracers of the volume through the particle steps that have been reached.

    Each tracer stays in its own column of the volume and moves with its radial
    velocity, as the tracers of the radial solvers do.

    Parameters
    ----------
    time : float
        Current simulation time, in s.
    p_step_idx : int
        Index of the next particle step.
    previous_particle_time : float
        Time that the tracers have been moved to, in s.
    p_r, p_v, p_active, p_injected : ndarray
        Tracer positions, speeds, and active and injected flags, updated in place.
    p_inj_times, p_rel_times, p_behaviors, p_positive_time : ndarray
        Tracer injection and release times, behaviours and positive-time flags.
    p_start : ndarray
        Index of the first tracer of each column, numbered k * nlon + j for latitude k
        and longitude j, with the total count appended.
    p_step_times : ndarray
        Times of the particle steps, in s.
    U : ndarray
        Conserved states, that start with [rho, rho*vr], with shape (nlon, nlat, nr, n).
    r : ndarray
        Cell-centre radii.

    Returns
    -------
    tuple
        The index of the next particle step, and the time that the tracers have been
        moved to.
    """
    nlon = U.shape[0]
    nlat = U.shape[1]
    if (
        p_r.size
        and p_step_idx < p_step_times.size
        and p_step_times[p_step_idx] <= time + 1e-7 * max(1.0, abs(time))
    ):
        next_idx = p_step_idx
        next_time = previous_particle_time
        for k in range(nlat):
            for j in range(nlon):
                start = p_start[k * nlon + j]
                stop = p_start[k * nlon + j + 1]
                if stop == start:
                    continue
                next_idx, next_time = _catch_up_particles_huxt_batch(
                    p_r[start:stop],
                    p_v[start:stop],
                    p_active[start:stop],
                    p_injected[start:stop],
                    p_inj_times[start:stop],
                    p_rel_times[start:stop],
                    p_behaviors[start:stop],
                    p_positive_time[start:stop],
                    U[j, k],
                    r,
                    p_step_times,
                    p_step_idx,
                    previous_particle_time,
                    time,
                )
        p_step_idx = next_idx
        previous_particle_time = next_time
    return p_step_idx, previous_particle_time


@njit(cache=NUMBA_CACHE, parallel=True)
def _average_3d(U, U2):
    """Replace U with the mean of U and U2, in parallel over longitude."""
    for j in prange(U.shape[0]):
        for k in range(U.shape[1]):
            for i in range(U.shape[2]):
                for m in range(U.shape[3]):
                    U[j, k, i, m] = 0.5 * (U[j, k, i, m] + U2[j, k, i, m])


@njit(cache=NUMBA_CACHE, parallel=True)
def _copy_3d(U, U1):
    """Copy U1 into U, in parallel over longitude."""
    for j in prange(U.shape[0]):
        for k in range(U.shape[1]):
            for i in range(U.shape[2]):
                for m in range(U.shape[3]):
                    U[j, k, i, m] = U1[j, k, i, m]


@njit(cache=NUMBA_CACHE, nogil=True)
def _run_hydro_3d(
    U,
    time,
    t_grid,
    n_skip,
    bc_times,
    bc_v,
    bc_rho,
    bc_T,
    r,
    r_int,
    A,
    V,
    min_dx,
    dphi,
    cos_lat,
    cos_face,
    dsin,
    dlat,
    left,
    right,
    below,
    above,
    gamma,
    cfl,
    use_plm,
    rk2,
    out,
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
    rec_r,
    rec_v,
    rec_t,
    rec_on,
):
    """Advance the volume through every output time, with the tracers of its columns.

    Parameters
    ----------
    U : ndarray
        Conserved states, with shape (nlon, nlat, nr, 5), updated in place.
    time : float
        Initial time, in s.
    t_grid : ndarray
        Output times, in s.
    n_skip : int
        Number of leading output times that are not stored.
    bc_times, bc_v, bc_rho, bc_T : ndarray
        Inner-boundary sample times, and samples in SI units with shape
        (nlon, nlat, len(bc_times)).
    r, r_int, A, V : ndarray
        Cell-centre radii, interface radii, interface areas and cell volumes.
    min_dx, dphi : float
        Smallest radial cell width and cell width in longitude.
    cos_lat, cos_face : ndarray
        Cosine of the latitude of each cell centre and of each face between cells.
    dsin, dlat : ndarray
        Width of each cell in the sine of latitude, and in latitude, in rad.
    left, right, below, above : ndarray
        Index of the cell on each side of every longitude and latitude, or -1 at an
        open side.
    gamma, cfl : float
        Adiabatic index and CFL number.
    use_plm, rk2 : bool
        PLM reconstruction and RK2 integration switches.
    out : ndarray
        Primitive states at each kept output time, with shape (nlat, 5, nt, nr, nlon),
        filled in place. Pressure is replaced by temperature.
    p_r, p_v, p_active, p_injected : ndarray
        Tracer positions, speeds, and active and injected flags, updated in place.
    p_inj_times, p_rel_times, p_behaviors, p_positive_time : ndarray
        Tracer injection and release times, behaviours and positive-time flags.
    p_start : ndarray
        Index of the first tracer of each column, as for :func:`_move_tracers_3d`.
    p_step_times : ndarray
        Times at which the tracers are moved, in s.
    rec_r, rec_v, rec_t, rec_on : ndarray
        Recorded tracer radii, speeds, times and active flags at each output time,
        filled in place.

    Returns
    -------
    float
        Final simulation time, in s.
    """
    nlon = U.shape[0]
    nlat = U.shape[1]
    nr = U.shape[2]
    nt = t_grid.size
    U1 = np.empty_like(U)
    U2 = np.empty_like(U)
    q = np.empty_like(U)
    p_step_idx = np.searchsorted(p_step_times, time, side="right")
    previous_particle_time = time
    flux_r = np.empty((nlon, nlat, nr + 1, 5))
    flux_lon = np.zeros((nlat, nr, 2 * nlon, 5))
    flux_lat = np.zeros((nlon, nr, 2 * nlat, 5))
    shocks = np.zeros((nlon, nlat, nr), dtype=np.bool_)
    bc = np.empty((nlon, nlat, 3))

    # A direction with a single cell has no neighbours, and so sets no limit
    inv_arc = np.zeros((nlat, nr))
    inv_lat = np.zeros((nlat, nr))
    for k in range(nlat):
        for i in range(nr):
            if V[i] > 0:
                inv_r = 0.5 * (A[i + 1] - A[i]) / V[i]
                if nlon > 1:
                    inv_arc[k, i] = inv_r * dlat[k] / (dphi * dsin[k])
                if nlat > 1:
                    inv_lat[k, i] = inv_r / dlat[k]

    t_idx = 0
    while t_idx < nt:
        target_time = t_grid[t_idx]

        while time < target_time - 1e-5:
            _primitives_3d(U, r, cos_lat, gamma, q)
            dt = _get_dt_3d(q, min_dx, inv_arc, inv_lat, gamma, cfl)
            if time + dt > target_time:
                dt = target_time - time

            # Inner boundary at the end of the step
            t_bc = time + dt
            n_bc = bc_times.size
            if n_bc == 1 or t_bc <= bc_times[0]:
                lower, upper, weight = 0, 0, 0.0
            elif t_bc >= bc_times[n_bc - 1]:
                lower, upper, weight = n_bc - 1, n_bc - 1, 0.0
            else:
                upper = np.searchsorted(bc_times, t_bc, side="right")
                lower = upper - 1
                weight = (t_bc - bc_times[lower]) / (bc_times[upper] - bc_times[lower])
            for j in range(nlon):
                for k in range(nlat):
                    rho = bc_rho[j, k, lower] + weight * (
                        bc_rho[j, k, upper] - bc_rho[j, k, lower]
                    )
                    T = bc_T[j, k, lower] + weight * (
                        bc_T[j, k, upper] - bc_T[j, k, lower]
                    )
                    bc[j, k, 0] = rho
                    bc[j, k, 1] = bc_v[j, k, lower] + weight * (
                        bc_v[j, k, upper] - bc_v[j, k, lower]
                    )
                    bc[j, k, 2] = rho * K_B_SI * T / M_P_SI

            _step_euler_3d(
                U,
                U1,
                bc,
                r,
                r_int,
                A,
                V,
                dphi,
                cos_lat,
                cos_face,
                dsin,
                dlat,
                dt,
                gamma,
                use_plm,
                left,
                right,
                below,
                above,
                q,
                shocks,
                flux_r,
                flux_lon,
                flux_lat,
            )
            if rk2:
                # Heun's method: average the state with the result of two Euler steps
                _primitives_3d(U1, r, cos_lat, gamma, q)
                _step_euler_3d(
                    U1,
                    U2,
                    bc,
                    r,
                    r_int,
                    A,
                    V,
                    dphi,
                    cos_lat,
                    cos_face,
                    dsin,
                    dlat,
                    dt,
                    gamma,
                    use_plm,
                    left,
                    right,
                    below,
                    above,
                    q,
                    shocks,
                    flux_r,
                    flux_lon,
                    flux_lat,
                )
                _average_3d(U, U2)
                _set_boundary_3d(U, bc, gamma)
            else:
                _copy_3d(U, U1)
            time += dt
            p_step_idx, previous_particle_time = _move_tracers_3d(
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
                U,
                r,
            )

        _record_particles(time, t_idx, p_r, p_v, p_active, rec_r, rec_v, rec_t, rec_on)
        if t_idx >= n_skip:
            row = t_idx - n_skip
            _primitives_3d(U, r, cos_lat, gamma, q)
            for k in range(nlat):
                for i in range(nr):
                    for j in range(nlon):
                        rho = q[j, k, i, 0]
                        out[k, 0, row, i, j] = q[j, k, i, 1]
                        out[k, 1, row, i, j] = rho
                        out[k, 2, row, i, j] = q[j, k, i, 2] * M_P_SI / (rho * K_B_SI)
                        out[k, 3, row, i, j] = q[j, k, i, 3]
                        out[k, 4, row, i, j] = q[j, k, i, 4]
        t_idx += 1
    return time


class CompressibleSolver3D(CompressibleSolver):
    """Solve the Euler equations in radius, longitude and latitude with an HLLC flux.

    The grid is spherical and the frame is inertial, so the inner boundary has no
    velocity in longitude or latitude. Angular momentum about the polar axis is
    evolved in place of the momentum in longitude, which conserves it exactly.

    The longitudes behave as in :class:`CompressibleSolver2D`. The latitudes cover a
    limited range that stops short of the poles, with open boundaries at its south
    and north sides. The loops over the volume run on all the cores that Numba may
    use.

    Parameters
    ----------
    r_grid : ndarray
        Radial cell centres, in m.
    lat_edges : array_like
        Latitudes of the faces between cells, in rad, from south to north.
    nlon : int
        Number of longitudes. Without ``lon`` they are equally spaced around 360
        degrees.
    gamma : float, optional
        Adiabatic index.
    cfl : float, optional
        CFL number, applied to the sum of the signal rates of the three directions.
        Defaults to 0.4 for PLM and 0.8 for PCM.
    reconstruction : str, optional
        ``'pcm'`` or ``'plm'``.
    time_integration : str, optional
        ``'euler'`` or ``'rk2'``.
    lon : array_like, optional
        Longitude of each cell centre, in rad, for a limited range of longitudes.
    dphi : float, optional
        Cell width in longitude, in rad. Required with ``lon``.
    """

    def __init__(
        self,
        r_grid,
        lat_edges,
        nlon,
        gamma=1.5,
        cfl=None,
        reconstruction="plm",
        time_integration="rk2",
        lon=None,
        dphi=None,
    ):
        """Initialise a hydrodynamic solver for a spherical volume.

        Parameters
        ----------
        r_grid : ndarray
            Radial cell centres, in m.
        lat_edges : array_like
            Latitudes of the faces between cells, in rad, from south to north.
        nlon : int
            Number of longitudes.
        gamma : float
            Adiabatic index.
        cfl : float, optional
            CFL number; selected from the reconstruction when omitted.
        reconstruction, time_integration : str
            Spatial reconstruction and time-integration methods.
        lon : array_like, optional
            Longitude of each cell centre, in rad. Defaults to equally spaced
            longitudes around 360 degrees.
        dphi : float, optional
            Cell width in longitude, in rad. Required with ``lon``.

        Returns
        -------
        None
        """
        super().__init__(
            r_grid,
            gamma=gamma,
            cfl=cfl,
            reconstruction=reconstruction,
            time_integration=time_integration,
        )
        self.lat_edges = np.ascontiguousarray(lat_edges, dtype=float)
        if (
            self.lat_edges.ndim != 1
            or self.lat_edges.size < 2
            or np.any(np.diff(self.lat_edges) <= 0)
            or np.abs(self.lat_edges).max() >= 0.5 * np.pi
        ):
            raise ValueError("lat_edges must increase and lie between the poles")
        self.nlat = self.lat_edges.size - 1
        self.nlon, self.lon, self.dphi, self.left, self.right = _longitude_neighbours(
            nlon, lon, dphi
        )

        # Latitude geometry. The south and north sides are open.
        self.cos_face = np.cos(self.lat_edges)
        self.cos_lat = np.cos(0.5 * (self.lat_edges[1:] + self.lat_edges[:-1]))
        self.dsin = np.diff(np.sin(self.lat_edges))
        self.dlat = np.diff(self.lat_edges)
        self.below = np.arange(self.nlat) - 1
        self.above = np.arange(self.nlat) + 1
        self.above[-1] = -1

        # State array [rho, rho*vr, E, rho*r*cos(lat)*vlon, rho*r*vlat] for each column
        self.U = np.zeros((self.nlon, self.nlat, self.nr, 5))

    def _pack_volume_tracers(self, tracers):
        """Pack the tracers of each column one after another in flat arrays.

        Parameters
        ----------
        tracers : sequence, optional
            One sequence per latitude, of one entry per longitude: None, or the tuple
            (num_particles, injection_times, release_times, initial_positions).

        Returns
        -------
        tuple
            The flat tracer arrays, the tracer groups of each column, and the index of
            the first tracer of each column, numbered k * nlon + j for latitude k and
            longitude j, with the total count appended.
        """
        packed = []
        groups = []
        p_start = np.zeros(self.nlat * self.nlon + 1, dtype=np.int64)
        for k in range(self.nlat):
            for j in range(self.nlon):
                spec = tracers[k][j] if tracers is not None else None
                arrays, column_groups = _pack_tracers(
                    self.r,
                    self.U[j, k, :, 1] / self.U[j, k, :, 0],
                    *(spec or (None,) * 4),
                )
                packed.append(arrays)
                groups.append(column_groups)
                c = k * self.nlon + j
                p_start[c + 1] = p_start[c] + arrays[0].size
        particles = tuple(np.concatenate(parts) for parts in zip(*packed, strict=True))
        return particles, groups, p_start

    def _unpack_volume_tracers(self, groups, p_start, particles, records):
        """Return the recorded tracers of each column in their groups.

        Parameters
        ----------
        groups : list
            The tracer groups of each column, from :meth:`_pack_volume_tracers`.
        p_start : ndarray
            Index of the first tracer of each column, with the total count appended.
        particles : tuple of ndarray
            The flat tracer arrays, as left by the run.
        records : tuple of ndarray
            Recorded tracer radii, speeds, times and active flags.

        Returns
        -------
        list
            One list per latitude, of one entry per longitude: None, or
            ``{'groups': ...}``.
        """
        results = [[None] * self.nlon for _ in range(self.nlat)]
        for c, column_groups in enumerate(groups):
            if column_groups:
                span = slice(p_start[c], p_start[c + 1])
                _unpack_tracers(
                    column_groups,
                    *(record[span] for record in records),
                    particles[2][span],
                    particles[3][span],
                    None,
                )
                results[c // self.nlon][c % self.nlon] = {"groups": column_groups}
        return results

    def _start_volume_tracers(self, tracers, particle_step_times, t_grid):
        """Pack the tracers and make the arrays that record them at each output time.

        Parameters
        ----------
        tracers : sequence, optional
            The tracers of each column, as for :meth:`solve`.
        particle_step_times : array_like, optional
            Times at which the tracers are moved. Defaults to the output times.
        t_grid : ndarray
            Output times, in s.

        Returns
        -------
        tuple
            The flat tracer arrays, their groups, the index of the first tracer of each
            column, the particle step times and the record arrays.
        """
        particles, groups, p_start = self._pack_volume_tracers(tracers)
        if particle_step_times is None:
            particle_step_times = t_grid
        n_tracers = int(p_start[-1])
        records = (
            np.full((n_tracers, t_grid.size), np.nan),
            np.full((n_tracers, t_grid.size), np.nan),
            np.full((n_tracers, t_grid.size), np.nan),
            np.zeros((n_tracers, t_grid.size), dtype=bool),
        )
        steps = np.ascontiguousarray(particle_step_times, dtype=float)
        return particles, groups, p_start, steps, records

    def solve(
        self,
        t_grid,
        v_bc,
        rho_bc,
        T_bc,
        bc_times,
        tracers=None,
        particle_step_times=None,
        n_skip=0,
    ):
        """Advance the volume through the output times.

        Each column starts from its boundary state expanding at constant speed.

        Parameters
        ----------
        t_grid : array_like
            Output times, in s.
        v_bc, rho_bc, T_bc : array_like
            Inner-boundary radial velocity, density and temperature in SI units,
            with shape (len(bc_times), nlat, nlon).
        bc_times : array_like
            Sample times of the boundary conditions, in s.
        tracers : sequence, optional
            Tracers of each column: one sequence per latitude, of one entry per
            longitude, each None or the tuple (num_particles, injection_times,
            release_times, initial_positions) of dictionaries that configure the tracer
            groups of that column. Each tracer moves out along its own column with the
            radial velocity there, as in the radial solvers.
        particle_step_times : array_like, optional
            Times at which the tracers are moved. Defaults to the output times.
        n_skip : int, optional
            Number of leading output times that are not stored.

        Returns
        -------
        dict
            Output times and radii; ``'v'``, ``'rho'``, ``'T'``, and the speeds
            ``'vt'`` towards increasing longitude and ``'vn'`` towards the north, with
            shape (nlat, len(t_grid) - n_skip, nr, nlon); and ``'particles'``, the
            tracers of each column, as for :meth:`_unpack_volume_tracers`.
        """
        t_grid = np.ascontiguousarray(t_grid, dtype=float)
        bc_times = np.ascontiguousarray(bc_times, dtype=float)
        if bc_times.ndim != 1 or np.any(np.diff(bc_times) <= 0):
            raise ValueError("bc_times must be one-dimensional and strictly increasing")
        shape = (bc_times.size, self.nlat, self.nlon)
        boundary = []
        for name, value in (("v_bc", v_bc), ("rho_bc", rho_bc), ("T_bc", T_bc)):
            value = np.asarray(value, dtype=float)
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            # One contiguous row of samples per column
            boundary.append(np.ascontiguousarray(value.transpose(2, 1, 0)))

        # Initialize state with power-law scaling of each column's boundary state
        first = np.searchsorted(bc_times, t_grid[0], side="right") - 1
        first = int(np.clip(first, 0, bc_times.size - 2)) if bc_times.size > 1 else 0
        last = min(first + 1, bc_times.size - 1)
        span = bc_times[last] - bc_times[first]
        weight = np.clip((t_grid[0] - bc_times[first]) / span, 0, 1) if span else 0.0
        v0, rho0, T0 = (
            samples[:, :, first] + weight * (samples[:, :, last] - samples[:, :, first])
            for samples in boundary
        )
        r_ratio = self.r[0] / self.r
        alpha = 2 * (self.gamma - 1)
        rho = rho0[:, :, None] * r_ratio**2
        v = v0[:, :, None] * np.ones(self.nr)
        p = np.maximum(
            rho * K_B_SI * (T0[:, :, None] * r_ratio**alpha) / M_P_SI, SMALL_P
        )
        self.U[:] = 0.0
        self.U[:, :, :, 0] = rho
        self.U[:, :, :, 1] = rho * v
        self.U[:, :, :, 2] = p / (self.gamma - 1.0) + 0.5 * rho * v**2
        self.time = t_grid[0]

        out = np.zeros((self.nlat, 5, len(t_grid) - n_skip, self.nr, self.nlon))
        particles, groups, p_start, steps, records = self._start_volume_tracers(
            tracers, particle_step_times, t_grid
        )
        self.time = _run_hydro_3d(
            self.U,
            self.time,
            t_grid,
            n_skip,
            bc_times,
            *boundary,
            self.r,
            self.r_int,
            self.A,
            self.V,
            self.min_dx,
            self.dphi,
            self.cos_lat,
            self.cos_face,
            self.dsin,
            self.dlat,
            self.left,
            self.right,
            self.below,
            self.above,
            self.gamma,
            self.cfl,
            self.reconstruction == "plm",
            self.time_integration == "rk2",
            out,
            *particles,
            p_start,
            steps,
            *records,
        )
        return {
            "t": t_grid[n_skip:],
            "r": self.r,
            "v": out[:, 0],
            "rho": out[:, 1],
            "T": out[:, 2],
            "vt": out[:, 3],
            "vn": out[:, 4],
            "particles": self._unpack_volume_tracers(groups, p_start, particles, records),
            "solver_info": {
                "reconstruction": self.reconstruction,
                "time_integration": self.time_integration,
            },
        }


def create_solver(
    r_grid, gamma=1.5, method="hllc-plm", cfl=None, verbose=False, pui=False, **kwargs
):
    """Create a configured hydrodynamic or MHD solver.

    Parameters
    ----------
    r_grid : ndarray
        Radial grid, in m.
    gamma : float, optional
        Adiabatic index.
    method : str, optional
        ``'hllc-{pcm|plm}[-{euler|rk2}]'`` for hydrodynamics or
        ``'mhd-{pcm|plm}[-{euler|rk2}]'`` for ideal MHD.
    cfl : float, optional
        CFL number. The default depends on the numerical method.
    verbose : bool, optional
        Retained for compatibility; solvers do not write terminal output.
    pui : bool, optional
        Apply empirical pick-up-ion deceleration to hydrodynamic solutions.
    **kwargs
        Additional MHD solver options.

    Returns
    -------
    CompressibleSolver or MHDSolver
        Configured solver.
    """
    parts = method.lower().split("-")

    if parts[0] == "mhd":
        from surf.surf_mhd import MHDSolver

        if len(parts) > 3:
            raise ValueError("MHD method format is mhd-{pcm|plm}-{euler|rk2}")
        return MHDSolver(
            r_grid,
            gamma=gamma,
            cfl=cfl,
            verbose=verbose,
            pui=pui,
            reconstruction=parts[1] if len(parts) > 1 else "plm",
            time_integration=parts[2] if len(parts) > 2 else "rk2",
            **kwargs,
        )
    if kwargs:
        raise TypeError(f"Unexpected hydro solver options: {', '.join(kwargs)}")

    reconstruction = parts[1] if len(parts) > 1 else "plm"
    time_int = parts[2] if len(parts) > 2 else "euler"

    return CompressibleSolver(
        r_grid,
        gamma=gamma,
        cfl=cfl,
        reconstruction=reconstruction,
        time_integration=time_int,
        verbose=verbose,
        pui=pui,
    )


def benchmark_solvers(
    r_grid, t_end, v_bc, rho_bc, T_bc, gamma=1.5, methods=None, reference="hllc-plm-rk2"
):
    """Compare solver configurations on a constant-boundary problem.

    Parameters
    ----------
    r_grid : ndarray
        Radial grid, in m.
    t_end : float
        End time, in s.
    v_bc, rho_bc, T_bc : float
        Constant boundary values.
    gamma : float, optional
        Adiabatic index.
    methods : list, optional
        Method strings to compare.
    reference : str, optional
        Method used as the error reference.

    Returns
    -------
    dict
        Results, timings, and errors by method.
    """
    import time as time_module

    if methods is None:
        methods = [
            "hllc-pcm",
            "hllc-plm",
            "hllc-plm-rk2",
        ]

    dt_out = t_end / 100
    t_grid = np.arange(0, t_end + dt_out, dt_out)

    results = {}

    print(f"Running reference: {reference}")
    solver = create_solver(r_grid, gamma=gamma, method=reference, verbose=False)
    t0 = time_module.time()
    ref_result = solver.solve(t_grid, v_bc, rho_bc, T_bc)
    ref_time = time_module.time() - t0
    results[reference] = {
        "result": ref_result,
        "time": ref_time,
        "error_v": 0.0,
        "error_rho": 0.0,
    }

    for method in methods:
        if method == reference:
            continue

        print(f"Running: {method}")
        solver = create_solver(r_grid, gamma=gamma, method=method, verbose=False)
        t0 = time_module.time()
        result = solver.solve(t_grid, v_bc, rho_bc, T_bc)
        elapsed = time_module.time() - t0

        error_v = np.sqrt(np.mean((result["v"][-1] - ref_result["v"][-1]) ** 2))
        error_rho = np.sqrt(np.mean((result["rho"][-1] - ref_result["rho"][-1]) ** 2))

        results[method] = {
            "result": result,
            "time": elapsed,
            "error_v": error_v,
            "error_rho": error_rho,
        }

    print("\n" + "=" * 70)
    print(f"{'Method':<20} {'Time (s)':<12} {'Error v':<15} {'Error rho':<15}")
    print("=" * 70)
    for method, data in results.items():
        print(
            f"{method:<20} {data['time']:<12.3f} {data['error_v']:<15.2e} "
            f"{data['error_rho']:<15.2e}"
        )

    return results


def list_available_methods():
    """Print solver choices and return the low-level configuration options.

    SURF(solver='hydro') uses HLLC + PLM + RK2, whereas create_solver()
    defaults to HLLC + PLM + Euler. Method strings below apply to the
    low-level factory; they are not public SURF solver names.

    Returns
    -------
    dict
        Available physics, reconstruction, and time-integration options.
    """
    print("""Available compressible solvers
    
SURF names:
  hydro      HLLC + PLM + RK2       mhd      HLL + PLM + RK2
  hydro-pcm  HLLC + PCM + Euler     mhd-pcm  HLL + PCM + Euler
  hydro-2d   HLLC + PLM + RK2, with the longitudes solved together (in SURF3d with
             lon_out, the latitudes of the meridional plane)
  hydro-3d   HLLC + PLM + RK2, with the longitudes and latitudes solved together
  mhd-2d     HLL + PLM + RK2 and constrained transport, with the longitudes solved together
             (in SURF3d with lon_out, the latitudes of the meridional plane)
  mhd-3d     HLL + PLM + RK2 and constrained transport, with the longitudes and latitudes
             solved together
  hydro and hydro-pcm also accept the -pui suffix.
    
create_solver() methods:
  hllc[-{pcm|plm}[-{euler|rk2}]]
  mhd[-{pcm|plm}[-{euler|rk2}]]
  Defaults: hllc-plm uses Euler; mhd uses PLM + RK2.
    
SURF() defaults to the incompressible huxt solver.""")

    return {
        "physics": ["hydro", "mhd"],
        "reconstruction": ["pcm", "plm"],
        "time_integrator": ["euler", "rk2"],
    }
