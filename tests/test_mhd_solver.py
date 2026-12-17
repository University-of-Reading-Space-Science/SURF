"""Physical verification of the native solver and its SURF integration."""

import warnings

import numpy as np
import pytest
from astropy import units as u
from astropy.utils import iers
from surf import surf as s
from surf.surf_mhd import (
    GM_SUN,
    MU0,
    MHDSolver,
    MHDSolver2D,
    MHDSolver3D,
    _boundary_field_mhd_2d,
    _conserved,
    _fast_speed,
    _flux,
    _hll_flux,
    _primitive,
    _primitives_mhd_2d,
    _rhs,
    _rope_field_3d,
    _step_euler_mhd_2d,
    gold_hoyle_boundary,
    gold_hoyle_volume,
    normalize_boundary,
)
from surf.surf_solvers import K_B_SI, M_P_SI, CompressibleSolver2D, create_solver


@pytest.fixture(autouse=True)
def no_iers_download():
    with iers.conf.set_temp("auto_download", False):
        yield


def test_mhd_energy_and_flux_in_si_units():
    q = np.array([1e-18, 4e5, 2e-11, -2e-8, 1e-8])
    br, gamma = 3e-8, 1.5
    conserved = _conserved(q, gamma)
    np.testing.assert_allclose(_primitive(conserved, gamma), q, rtol=1e-12)
    flux = _hll_flux(q, q, br, gamma)
    np.testing.assert_allclose(flux, _flux(q, br, gamma))
    assert flux[3] == pytest.approx(q[1] * q[3])
    hydro = q.copy()
    hydro[3:] = 0
    sound = np.sqrt(gamma * q[2] / q[0])
    assert _fast_speed(hydro, 0, gamma) == pytest.approx(sound)
    assert _fast_speed(hydro, br, gamma) == pytest.approx(sound)
    assert _fast_speed(q, br, gamma) > _fast_speed(hydro, br, gamma)


def test_radial_flux_constraint_and_force_free_radial_field():
    r = np.linspace(2e10, 4e10, 64)
    solver = MHDSolver(r, br=1e-6)
    out = solver.solve(
        [0, 1000],
        0,
        1e-18,
        1e5,
        rho_init=np.full(64, 1e-18),
        v_init=np.zeros(64),
        T_init=np.full(64, 1e5),
    )
    np.testing.assert_allclose(
        out["br"] * r**2, np.full((2, 64), 1e-6 * r[0] ** 2), rtol=1e-15
    )
    np.testing.assert_allclose(out["v"], 0, atol=1e-8)
    np.testing.assert_allclose(out["T"], 1e5, rtol=1e-12)


def test_spherical_flux_budgets_and_gravity_work():
    solver = MHDSolver(np.geomspace(2e10, 5e10, 50), br=1e-8)
    r, faces = solver.r, solver.r_int
    q = np.zeros((len(r), 5))
    q[:, 0] = 1e-18 * (r[0] / r) ** 2
    q[:, 1] = 4e5 + 1e4 * np.sin(r / r[0])
    q[:, 2] = 1e-10 * (r[0] / r) ** 3
    q[:, 3], q[:, 4] = 1e-8 * r[0] / r, -2e-8 * r[0] / r
    U = np.array([_conserved(row, 1.5) for row in q])
    args = (r, faces, solver.magnetic_flux, 1.5, True)
    rhs = _rhs(U, q[0], *args, False)
    f0 = _flux(q[0], solver.magnetic_flux / faces[0] ** 2, 1.5)
    f1 = _flux(q[-1], solver.magnetic_flux / faces[-1] ** 2, 1.5)
    for k, power in ((0, 2), (2, 2), (3, 1), (4, 1)):
        weights = np.diff(faces ** (power + 1)) / (power + 1)
        expected = faces[0] ** power * f0[k] - faces[-1] ** power * f1[k]
        np.testing.assert_allclose(np.sum(weights * rhs[:, k]), expected, rtol=1e-12)
    grav_rhs = _rhs(U, q[0], *args, True)
    np.testing.assert_allclose(
        grav_rhs[:, 1] - rhs[:, 1], -GM_SUN * U[:, 0] / r**2, rtol=1e-12
    )
    np.testing.assert_allclose(
        grav_rhs[:, 2] - rhs[:, 2], -GM_SUN * U[:, 1] / r**2, rtol=1e-12
    )


def test_radial_flow_state_has_no_transverse_velocity_degrees_of_freedom():
    solver = MHDSolver(np.linspace(2e10, 4e10, 32), boundary={"bt": 10e-9})
    out = solver.solve([0, 100], 4e5, 1e-18, 1e5)
    assert solver.U.shape == (32, 5)
    assert {"br", "bt", "bn"}.issubset(out)
    assert "vt" not in out and "vn" not in out
    with pytest.raises(ValueError, match="boundary keys"):
        MHDSolver(np.linspace(2e10, 4e10, 32), boundary={"vt": 0})


@pytest.mark.parametrize("method", ["mhd-plm-rk2", "mhd-pcm-euler"])
def test_reduced_perpendicular_shock_tube_is_positive(method):
    n = 240
    x = (np.arange(n) + 0.5) / n
    left = x < 0.5
    rho = np.where(left, 1.0, 0.125)
    pressure = np.where(left, 1.0, 0.1)
    bt = np.where(left, 1.0, -1.0) * np.sqrt(MU0)
    solver = create_solver(
        1e6 + x,
        gamma=2,
        method=method,
        br=0.75 * np.sqrt(MU0),
        boundary={"bt": np.sqrt(MU0)},
    )
    out = solver.solve(
        [0, 0.1],
        0,
        1,
        M_P_SI / K_B_SI,
        v_init=np.zeros(n),
        rho_init=rho,
        T_init=pressure / rho * M_P_SI / K_B_SI,
        mhd_init={"bt": bt, "bn": np.zeros(n)},
    )
    assert np.all(np.isfinite(out["T"])) and np.min(out["T"]) > 0
    assert np.min(out["rho"]) > 0
    # Undisturbed regions and the two field polarities survive the solve.
    np.testing.assert_allclose(out["rho"][-1, :20], 1, rtol=1e-4)
    # PCM's diffusive tail reaches farther ahead of the right-going wave.
    np.testing.assert_allclose(out["rho"][-1, -8:], 0.125, rtol=1e-4)
    assert out["bt"][-1, 20] > 0 and out["bt"][-1, -20] < 0


def test_invalid_inputs_fail_explicitly():
    r = np.linspace(2e10, 4e10, 10)
    for kwargs in ({"br": [1e-8, -1e-8]}, {"gamma": 1}, {"cfl": 0.9}, {"pui": True}):
        with pytest.raises(ValueError):
            MHDSolver(r, **kwargs)
    with pytest.raises(ValueError, match="strictly increasing"):
        MHDSolver(r).solve([0, 0], 4e5, 1e-18, 1e5)
    with pytest.raises(ValueError, match="scalar"):
        normalize_boundary({"br": np.ones(8)}, 8, 1)
    with pytest.raises(ValueError, match="finite"):
        normalize_boundary({"bt": np.nan}, 8, 1)


def test_perpendicular_fast_shock_rankine_hugoniot_solution():
    from scipy.optimize import brentq

    gamma = 5 / 3
    upstream = np.array([1.0, 3.0, 0.1, np.sqrt(MU0), 0.0])

    def downstream(compression):
        pressure = 0.1 + 9 * (1 - 1 / compression) + 0.5 * (1 - compression**2)
        return np.array(
            [compression, 3 / compression, pressure, compression * np.sqrt(MU0), 0.0]
        )

    # Solve mass, momentum, induction and energy jumps independently of HLL.
    energy_flux = _flux(upstream, 0.0, gamma)[2]
    compression = brentq(
        lambda c: _flux(downstream(c), 0.0, gamma)[2] - energy_flux, 2.0, 3.0
    )
    right = downstream(compression)
    np.testing.assert_allclose(
        _flux(right, 0.0, gamma), _flux(upstream, 0.0, gamma), atol=1e-12
    )
    n = 256
    x = (np.arange(n) + 0.5) / n
    initial = np.where((x < 0.5)[:, None], upstream, right)
    solver = MHDSolver(1e6 + x, gamma=gamma, boundary={"bt": upstream[3]})
    result = solver.solve(
        [0.0, 0.1],
        3.0,
        1.0,
        0.1 * M_P_SI / K_B_SI,
        v_init=initial[:, 1],
        rho_init=initial[:, 0],
        T_init=initial[:, 2] / initial[:, 0] * M_P_SI / K_B_SI,
        mhd_init={"bt": initial[:, 3]},
    )
    # Shock remains at its analytic position with correct asymptotic states.
    assert np.mean(np.abs(result["rho"][-1] - initial[:, 0])) < 0.02
    # Stay beyond the fast startup transient emitted by shock discretization.
    np.testing.assert_allclose(result["rho"][-1, x > 0.9], compression, rtol=1e-4)
    np.testing.assert_allclose(result["bt"][-1, x > 0.9], right[3], rtol=1e-4)


def test_spherical_transverse_field_expansion():
    r = np.linspace(2e10, 4e10, 100)
    solver = MHDSolver(r, boundary={"bt": 1e-10})
    # Negligible gas/magnetic pressure: rho~r^-2, Bt~r^-1, v~constant.
    result = solver.solve([0, 50000], 4e5, 1e-18, 10.0)
    interior = slice(5, -5)
    np.testing.assert_allclose(
        result["bt"][-1, interior], 1e-10 * r[0] / r[interior], rtol=0.015
    )
    np.testing.assert_allclose(
        result["rho"][-1, interior], 1e-18 * (r[0] / r[interior]) ** 2, rtol=0.015
    )


def make_model(**kwargs):
    options = {
        "v_boundary": np.full(8, 400.0) * u.km / u.s,
        "nlon": 8,
        "lon_out": 0 * u.deg,
        "r_min": 30 * u.solRad,
        "r_max": 45 * u.solRad,
        "dr": 1 * u.solRad,
        "simtime": 0.06 * u.day,
        "solver": "mhd",
        "track_cmes": False,
        "mhd_boundary": {"br": 10 * u.nT, "bt": -20 * u.nT},
    }
    options.update(kwargs)
    return s.SURF(**options)


def test_standard_mhd_plot_has_field_magnitude_fourth_panel():
    import matplotlib.pyplot as plt
    from surf import surf_analysis as sa

    model = make_model()
    model.solve([])
    fig, axes = sa.plot_compressible(
        model, model.time_out[-1], annotateplot=False, bodies=[]
    )
    assert len(axes) == 4
    assert len(fig.axes) == 8  # four polar panels and four colour bars
    assert axes[0].get_position().y0 > axes[2].get_position().y0
    plt.close(fig)


def test_surf_mhd_save_load_and_restart(tmp_path):
    model = make_model()
    model.solve([])
    assert model.compressible and model.bt_grid.shape == model.v_grid.shape
    assert np.all(model.temp_grid.value > 0)
    model._data_dir_ = str(tmp_path)
    path = model.save(tag="mhd")
    loaded, _ = s.load_SURF_run(path)
    for key in ("br", "bt", "bn"):
        np.testing.assert_array_equal(
            getattr(model, key + "_grid"), getattr(loaded, key + "_grid")
        )
    restart = make_model(simtime=0.02 * u.day)
    restart.set_initial_state(model.get_final_state())
    restart.solve([])
    np.testing.assert_allclose(
        restart.bt_grid[0].value, model.bt_grid[-1].value, rtol=1e-12
    )
    state = model.get_final_state()
    state["mhd"]["br"] *= -1
    with pytest.raises(ValueError, match="radial flux"):
        restart.set_initial_state(state)


def test_chunked_mhd_preserves_time_varying_fields():
    boundary = {
        "br": 10 * u.nT,
        "time": [-100000, 0, 1500, 2000, 10000] * u.s,
        "bt": [-20, -20, -40, -10, -10] * u.nT,
    }
    continuous, chunked = (
        make_model(mhd_boundary=boundary),
        make_model(mhd_boundary=boundary),
    )
    continuous.solve([])
    s.solve_chunked(chunked, [], chunk_simtime=0.03 * u.day, verbose=False)
    np.testing.assert_array_equal(chunked.time_out, continuous.time_out)
    for key in ("br", "bt", "bn", "v", "rho", "temp"):
        np.testing.assert_allclose(
            getattr(chunked, key + "_grid").value,
            getattr(continuous, key + "_grid").value,
            rtol=2e-7,
            atol=1e-25,
        )


def test_parallel_longitudes_and_cme_tracers():
    kwargs = {
        "lon_out": np.nan * u.rad,
        "parallel": True,
        "track_cmes": True,
        "mhd_boundary": {"bt": np.linspace(-10, -30, 8) * u.nT},
    }
    model = make_model(**kwargs)
    cme = s.ConeCME(
        t_launch=0.01 * u.day,
        longitude=0 * u.deg,
        latitude=0 * u.deg,
        width=90 * u.deg,
        v=800 * u.km / u.s,
        thickness=1 * u.solRad,
        initial_height=30 * u.solRad,
    )
    model.solve([cme])
    assert model.bt_grid.shape[-1] == 8
    assert np.all(np.isfinite(model.bt_grid.value))
    assert np.ptp(model.bt_grid[-1, 0].value) > 1e-9
    assert np.any(np.isfinite(model.cme_particles_r.value))


def test_observer_outputs_physical_magnetic_components(monkeypatch):
    from types import SimpleNamespace

    from surf.surf_analysis import get_observer_timeseries, get_SURF_at_position_HEEQ

    model = make_model()
    model.solve([])
    position = SimpleNamespace(
        lon=np.zeros(model.nt_out) * u.rad,
        lon_hae=np.zeros(model.nt_out) * u.rad,
        r=np.full(model.nt_out, 35.0) * u.solRad,
    )
    monkeypatch.setattr(model, "get_observer", lambda _: position)
    observed = get_observer_timeseries(model, suppress_warning=True)
    mjd = model.time_init.mjd + model.time_out.to_value(u.day)
    generic = get_SURF_at_position_HEEQ(
        model, mjd, position.r.value, position.lon.value
    )
    radial_index = np.argmin(abs(model.r.to_value(u.solRad) - 35))
    for key in ("br", "bt", "bn"):
        unit = u.nT
        expected = getattr(model, key + "_grid")[:, radial_index, 0].to_value(unit)
        np.testing.assert_allclose(observed[key], expected)
        np.testing.assert_allclose(generic[key], expected)


# ----------------------------------------------------------------------------
# Verification of the 2D (radius, longitude) MHD solver
# ----------------------------------------------------------------------------

R_SUN = 6.957e8
OMEGA_SUN = 2 * np.pi / (25.38 * 86400)


def solve_plane(solver, br, bn=0.0, v=4e5, rho=1e-18, T=2e6, days=4.5):
    """Run the 2D solver with a steady wind and a field that rotates with the Sun.

    ``br`` gives the boundary Br as a function of Carrington longitude.
    """
    bc_times = np.linspace(0.0, (days + 0.5) * 86400, 600)
    t_out = np.linspace(0.0, days * 86400, 4)
    ones = np.ones((bc_times.size, solver.nlon))
    br_bc = br(solver.lon[None, :] - solver.omega * bc_times[:, None]) * ones
    return solver.solve(
        t_out, v * ones, rho * ones, T * ones, bc_times, br_bc=br_bc, bn_bc=bn * ones
    )


def test_mhd_2d_winds_the_field_of_a_uniform_wind_into_the_parker_spiral():
    r = np.arange(21.5, 120.1, 1.5) * R_SUN
    solver = MHDSolver2D(r, 8, cfl=0.7, omega=OMEGA_SUN)
    result = solve_plane(solver, lambda lon: 3e-7 + 0 * lon)
    v, vt, br, bt = (result[key][-1] for key in ("v", "vt", "br", "bt"))

    # Every longitude is the same, and the run has reached a steady state
    for key in ("v", "rho", "T", "vt", "br", "bt"):
        assert np.ptp(result[key][-1], axis=1).max() == 0
    np.testing.assert_allclose(result["bt"][-2], bt, rtol=1e-5)

    # The radial flux is that of the boundary, and the field has no divergence
    np.testing.assert_allclose(br * r[:, None] ** 2, 3e-7 * r[0] ** 2, rtol=1e-12)
    assert np.abs(solver.divergence()[:, 1:] * r[1:] / 3e-7).max() < 1e-12

    # In the frame that rotates with the Sun, the field lies along the flow
    np.testing.assert_allclose(
        bt[1:], (vt[1:] - OMEGA_SUN * r[1:, None]) * br[1:] / v[1:], rtol=3e-3
    )
    # The field has pulled the wind a little way round with the Sun
    assert 0 < vt[1:].min() and vt.max() < 3e3
    assert not result["vn"].any() and not result["bn"].any()


def test_mhd_2d_limited_longitudes_match_all_longitudes_for_a_uniform_wind():
    r = np.arange(21.5, 80.1, 1.5) * R_SUN
    ring = MHDSolver2D(r, 16, cfl=0.7, omega=OMEGA_SUN)
    wedge = MHDSolver2D(
        r, 5, cfl=0.7, omega=OMEGA_SUN, lon=ring.lon[[14, 15, 0, 1, 2]], dphi=ring.dphi
    )
    full = solve_plane(ring, lambda lon: 3e-7 + 0 * lon, bn=2e-8, days=2)
    part = solve_plane(wedge, lambda lon: 3e-7 + 0 * lon, bn=2e-8, days=2)
    for key in ("v", "rho", "T", "vt", "vn", "br", "bt", "bn"):
        np.testing.assert_allclose(
            part[key],
            full[key][:, :, :5],
            rtol=1e-9,
            atol=1e-9 * np.abs(full[key]).max(),
        )
    assert np.abs(wedge.divergence()[:, 1:] * r[1:] / 3e-7).max() < 1e-12


def test_mhd_2d_solution_rotates_with_its_boundary():
    """Longitude is periodic, so shifting the boundary shifts the whole solution."""
    r = np.arange(21.5, 80.1, 1.5) * R_SUN

    def sectors(shift):
        solver = MHDSolver2D(r, 12, cfl=0.7, omega=OMEGA_SUN)
        return solver, solve_plane(
            solver,
            lambda lon: 3e-7 * np.tanh(np.sin(lon - shift * solver.dphi) / 0.3),
            bn=1e-8,
            days=2,
        )

    solver, original = sectors(0)
    _, shifted = sectors(5)
    # The electric field at a corner takes its gradients from the upwind side, which
    # rounding error can choose where there is no flow. The solutions then differ by
    # the truncation error of the scheme.
    for key in ("v", "rho", "T", "vt", "vn", "br", "bt", "bn"):
        np.testing.assert_allclose(
            shifted[key],
            np.roll(original[key], 5, axis=2),
            rtol=0,
            atol=2e-3 * np.abs(original[key]).max(),
        )

    # The two sectors of the field stay apart, with no divergence and no net flux
    br = original["br"][-1]
    assert np.abs(solver.divergence()[:, 1:] * r[1:] / 3e-7).max() < 1e-11
    assert np.abs(br.mean(axis=1)).max() < 1e-6 * np.abs(br).max()
    np.testing.assert_allclose(
        np.abs(br).max(axis=1) * r**2, 3e-7 * r[0] ** 2, rtol=0.05
    )
    # The field at the inner boundary is that given for the end of the run
    np.testing.assert_allclose(
        solver.br_faces[:, 1] * (solver.r_int[1] / r[0]) ** 2,
        3e-7 * np.tanh(np.sin(solver.lon - OMEGA_SUN * 2 * 86400) / 0.3),
        atol=3e-11,
    )


def test_mhd_2d_step_conserves_mass_energy_and_momentum_and_adds_no_divergence():
    rng = np.random.default_rng(3)
    r = np.arange(30.0, 70.1, 1.5) * R_SUN
    nlon, nr = 12, r.size
    solver = MHDSolver2D(r, nlon, omega=OMEGA_SUN)
    gamma, r_int = solver.gamma, solver.r_int
    lon = solver.lon[:, None]

    def noisy(scale):
        return scale * rng.standard_normal((nlon, nr))

    rho = 5e-19 * (r[0] / r) ** 2 * (1 + 0.3 * np.sin(lon) + noisy(0.05))
    vr = 4e5 * (1 + 0.2 * np.cos(2 * lon)) + noisy(1e4)
    vt = 3e4 * np.sin(3 * lon) + noisy(3e3)
    vn = noisy(2e4)
    bn = noisy(5e-8)
    p = rho * K_B_SI * 1e6 / M_P_SI * (1 + noisy(0.1))
    # A field with no divergence: the curl of a potential at the corners of the cells,
    # and a field that falls as r**-2
    potential = 2e-7 * r[0] ** 2 * np.sin(2 * lon + 3 * np.log(r_int / r[0]))
    area = 0.5 * (r_int[1:] ** 2 - r_int[:-1] ** 2)
    solver.br_faces[:] = (
        -(np.roll(potential, -1, axis=0) - potential) / (r_int**2 * solver.dphi)
        + 1.5e-7 * (r[0] / r_int) ** 2
    )
    solver.bt_faces[:nlon] = (potential[:, 1:] - potential[:, :-1]) / area
    assert np.abs(solver.divergence() * r / 2e-7).max() < 1e-12

    U = solver.U
    U[..., 0] = rho
    U[..., 1] = rho * vr
    U[..., 3] = rho * r * vt
    U[..., 4] = rho * r * vn
    U[..., 5] = bn
    q = np.empty((nlon, nr, 8))
    fields = (solver.br_faces, solver.bt_faces)
    _primitives_mhd_2d(U, *fields, r, r_int, solver.right, gamma, q)
    kinetic = 0.5 * rho * (vr**2 + vt**2 + vn**2)
    U[..., 2] = (
        p / (gamma - 1)
        + kinetic
        + (q[..., 6] ** 2 + q[..., 7] ** 2 + bn**2) / (2 * MU0)
    )
    _primitives_mhd_2d(U, *fields, r, r_int, solver.right, gamma, q)
    np.testing.assert_allclose(q[..., 2], p, rtol=1e-9)

    bc = np.zeros((nlon, 6))
    bc[:, :5] = q[:, 0, [0, 1, 2, 5, 6]]
    rope = np.zeros((2, 2 * nlon))
    U_new = np.empty_like(U)
    br_new, bt_new = solver.br_faces.copy(), solver.bt_faces.copy()
    flux_r = np.zeros((nlon, nr + 1, 7))
    emf = np.zeros((2 * nlon, nr + 1))
    dt = 50.0
    sides = (solver.left, solver.right)
    _boundary_field_mhd_2d(
        bc, solver.br_faces, rope, OMEGA_SUN, r, r_int, solver.dphi, dt, *sides, emf
    )
    _step_euler_mhd_2d(
        U,
        *fields,
        U_new,
        br_new,
        bt_new,
        bc,
        rope,
        OMEGA_SUN,
        r,
        r_int,
        solver.A,
        solver.V,
        solver.dphi,
        dt,
        gamma,
        True,
        False,
        *sides,
        q,
        np.empty((nr, 8)),
        np.empty((nlon, 8)),
        flux_r,
        np.zeros((nr, 2 * nlon, 7)),
        emf,
    )

    # Cell 0 holds the boundary state, so the budget is for the cells beyond it. The
    # momenta in t and n cross a radial face with the lever arm of that face.
    for k, arm in ((0, 1.0), (2, 1.0), (3, r_int), (4, r_int)):
        through = solver.A * arm * flux_r[:, :, k]
        gained = ((U_new[:, 1:, k] - U[:, 1:, k]) * solver.V[1:]).sum() / dt
        np.testing.assert_allclose(
            gained,
            (through[:, 1] - through[:, nr]).sum(),
            rtol=0,
            atol=1e-11 * nlon * np.abs(through).max(),
        )
    solver.br_faces[:] = br_new
    solver.bt_faces[:] = bt_new
    assert np.abs(solver.divergence()[:, 1:] * r[1:] / 2e-7).max() < 1e-12


def test_mhd_2d_pulse_of_bn_splits_into_two_alfven_waves():
    """The waves travel along the radial field at the Alfven speed, through the wind."""
    # Far from the Sun, the grid is close to planar and the wind to uniform
    r = (20000.0 + 0.25 * np.arange(400)) * R_SUN
    rho, v, alfven = 5e-21, 4e5, 1e5
    br = alfven * np.sqrt(MU0 * rho)
    bc_times = np.linspace(0, 1.2e5, 6000)
    ones = np.ones((bc_times.size, 1))
    pulse = 0.02 * br * np.exp(-(((bc_times - 1.5e4) / 2.5e3) ** 2))[:, None]
    solver = MHDSolver2D(r, 1, cfl=0.7)
    result = solver.solve(
        np.array([0.0, 1e5]),
        v * ones,
        rho * ones,
        1e5 * ones,
        bc_times,
        br_bc=br * ones,
        bn_bc=pulse,
    )

    # In a wave that moves along the field, the velocity is opposite to the field
    b = result["bn"][-1][:, 0] / np.sqrt(MU0 * result["rho"][-1][:, 0])
    vn = result["vn"][-1][:, 0]
    forward, backward = 0.5 * (b - vn), 0.5 * (b + vn)
    travelled = (r - r[0]) / R_SUN
    for wave, speed in ((forward, v + alfven), (backward, v - alfven)):
        centre = (travelled * wave).sum() / wave.sum()
        np.testing.assert_allclose(centre, speed * 8.5e4 / R_SUN, rtol=3e-3)
    np.testing.assert_allclose(forward.sum() / backward.sum(), 5 / 3, rtol=1e-2)
    np.testing.assert_allclose(
        vn[np.argmax(forward)] / b[np.argmax(forward)], -1, rtol=1e-2
    )
    np.testing.assert_allclose(
        vn[np.argmax(backward)] / b[np.argmax(backward)], 1, rtol=1e-2
    )


def test_mhd_2d_without_a_field_is_close_to_the_hydro_solver():
    """The two differ only in their fluxes: HLL here, and HLLC in the hydro solver."""
    r = np.arange(30.0, 150.1, 1.5) * R_SUN
    bc_times = np.linspace(0.0, 3 * 86400.0, 200)
    t_out = np.linspace(0.5 * 86400.0, 2.5 * 86400.0, 5)
    shape = np.zeros(12)
    shape[[4, 5, 6]] = [0.5, 1.0, 0.5]
    pulse = np.exp(-(((bc_times - 86400.0) / 2e4) ** 2))[:, None] * shape
    boundary = (4e5 * (1 + 1.5 * pulse), 5e-19 * (1 + 3 * pulse), 1e6 * (1 + 2 * pulse))
    mhd = MHDSolver2D(r, 12, cfl=0.7, omega=OMEGA_SUN).solve(t_out, *boundary, bc_times)
    hydro = CompressibleSolver2D(r, 12, cfl=0.7).solve(t_out, *boundary, bc_times)

    for key in ("br", "bt", "bn", "vn"):
        assert not mhd[key].any()
    for key, limit in (("v", 0.02), ("rho", 0.08)):
        assert np.sqrt(np.mean((mhd[key] / hydro[key] - 1) ** 2)) < limit
    assert np.abs(mhd["vt"]).max() > 2e4


def make_plane_model(**kwargs):
    """Return a small SURF model for the 2D MHD solver, with two sectors of field."""
    lon = (np.arange(32) + 0.5) * 2 * np.pi / 32
    options = {
        "v_boundary": (430 + 110 * np.sin(lon) + 40 * np.cos(3 * lon)) * u.km / u.s,
        "nlon": 32,
        "cr_num": 2080,
        "cr_lon_init": 180 * u.deg,
        "r_max": 110 * u.solRad,
        "simtime": 1.5 * u.day,
        "dt_scale": 8,
        "solver": "mhd-2d",
        "frame": "sidereal",
        "mhd_boundary": {"br": 250 * np.sign(np.cos(lon + 0.4)) * u.nT, "bn": 5 * u.nT},
    }
    options.update(kwargs)
    return s.SURF(**options)


def test_surf_mhd_2d_solves_a_cme_and_saves_its_fields(tmp_path):
    model = make_plane_model(mhd_gravity=True)
    cme = s.ConeCME(
        t_launch=0.2 * u.day,
        longitude=0 * u.deg,
        latitude=0 * u.deg,
        width=60 * u.deg,
        v=1000 * u.km / u.s,
        thickness=5 * u.solRad,
    )
    model.solve([cme])

    grids = ("v", "rho", "temp", "vt", "vn", "br", "bt", "bn")
    for key in grids:
        grid = getattr(model, key + "_grid")
        assert grid.shape == (model.nt_out, model.nr, model.nlon)
        assert np.all(np.isfinite(grid.value))
    assert model.br_grid.unit == u.T and model.vn_grid.unit == u.km / u.s
    assert model.v_grid.max() > 900 * u.km / u.s
    assert np.all(model.rho_grid.value > 0) and np.all(model.temp_grid.value > 0)

    # The field next to the inner boundary is that of the map, as it rotates
    expected = model._rotating_series(model.mhd_boundary["br"])
    inner = model.br_grid.to_value(u.T)[:, 1, :] * (model.r[1] / model.r[0]).value ** 2
    for row, time in zip(inner, model.time_out, strict=True):
        boundary = expected[np.argmin(np.abs(model.model_time - time))]
        assert np.mean(np.abs(row - boundary)) < 0.05 * 250e-9
    # Both sectors reach the outer boundary, with the spiral angle of the wind there
    outer = model.br_grid.value[-1, -1]
    assert outer.min() < 0 < outer.max()
    winding = (model.bt_grid.value / model.br_grid.value)[-1, -1]
    assert -1.0 < np.median(winding) < -0.3
    # The CME is tracked through the field
    assert np.isfinite(model.cme_particles_r.value).any()

    model._data_dir_ = str(tmp_path)  # keep the test output out of the user data folder
    loaded, _ = s.load_SURF_run(model.save(tag="plane"))
    assert loaded.solver == "mhd-2d" and loaded.mhd_gravity
    for key in grids:
        np.testing.assert_array_equal(
            getattr(loaded, key + "_grid").value, getattr(model, key + "_grid").value
        )

    # Runs cannot yet be restarted, or split into chunks
    with pytest.raises(ValueError, match="mhd-2d"):
        model.set_initial_state(model.get_final_state())
    with pytest.raises(ValueError, match="mhd-2d"):
        s.solve_chunked(model, [], chunk_simtime=1 * u.day, verbose=False)


def test_surf_mhd_2d_limited_longitudes_and_moving_tracers():
    settings = {"lon_start": 300 * u.deg, "lon_stop": 60 * u.deg, "tracers_2d": True}
    model = make_plane_model(**settings)
    cme = s.ConeCME(
        t_launch=0.2 * u.day,
        longitude=0 * u.deg,
        latitude=0 * u.deg,
        width=40 * u.deg,
        v=900 * u.km / u.s,
        thickness=5 * u.solRad,
    )
    model.solve([cme])
    assert model.nlon < 32
    for key in ("v", "rho", "temp", "vt", "br", "bt", "bn"):
        assert np.all(np.isfinite(getattr(model, key + "_grid").value))
    np.testing.assert_array_equal(
        np.isnan(model.cme_particles_lon.value), np.isnan(model.cme_particles_r.value)
    )
    assert np.isfinite(model.cme_particles_lon.value).any()


@pytest.mark.parametrize(
    "boundary",
    [
        {"br": 250 * u.nT, "bt": -20 * u.nT},
        {"br": 250 * u.nT, "time": [0, 1000] * u.s, "bn": [1, 2] * u.nT},
        {"br": np.full(8, 250.0) * u.nT},
    ],
    ids=["bt", "time-series", "wrong-size"],
)
def test_surf_mhd_2d_rejects_boundaries_it_does_not_support(boundary):
    with pytest.raises(ValueError, match="mhd_boundary"):
        make_plane_model(mhd_boundary=boundary)


def test_surf_mhd_2d_needs_the_sidereal_frame_and_a_wind_faster_than_fast_waves():
    with pytest.raises(ValueError, match="mhd-2d"):
        make_plane_model(frame="synodic")
    model = make_plane_model(mhd_boundary={"br": 1500 * u.nT}, simtime=0.05 * u.day)
    with pytest.warns(UserWarning, match="fast magnetosonic"):
        model.solve([])


# ----------------------------------------------------------------------------
# Gold-Hoyle flux ropes in the CMEs of the 2D MHD solver
# ----------------------------------------------------------------------------


def _middle_of_passage(params):
    """Time at which the sphere of a cone CME is centred on the inner boundary."""
    radius, thickness, duration = params[6] * 1e3, params[7] * 1e3, params[11]
    return (radius + thickness / 2) / ((2 * radius + thickness) / duration)


@pytest.mark.parametrize("tilt", [90, 0, 30])
def test_gold_hoyle_boundary_is_the_equatorial_cut_of_the_3d_rope(tilt):
    cme = s.ConeCME(
        t_launch=0 * u.s,
        width=60 * u.deg,
        flux_rope_field=800 * u.nT,
        flux_rope_tilt=tilt * u.deg,
        flux_rope_twist=2.0,
    )
    cme.longitude_surf = 0 * u.rad
    params = np.array([cme.parameter_array(None)])
    middle = _middle_of_passage(params[0])
    times = np.array([-1000.0, 0.4 * middle, middle, 1.5 * middle, 2 * middle + 1000.0])
    lon = np.linspace(-0.6, 0.6, 241)
    half = 0.5 * (lon[1] - lon[0])
    corners = np.concatenate([lon - half, lon + half])
    psi, bn, _ = gold_hoyle_boundary(params, times, corners, lon)

    # Nothing before or after the CME, or outside its cone
    assert not psi[[0, 4]].any() and not bn[[0, 4]].any()
    outside = np.abs(corners) > np.deg2rad(30.5)
    np.testing.assert_allclose(psi[1:4, outside], 0, rtol=0, atol=1e-12 * np.abs(psi).max())
    assert not bn[1:4, np.abs(lon) > np.deg2rad(30.5)].any()
    # The field in the plane is that of the 3D rope at the equator: Bn exactly, and
    # Br, from the flux function, to within the differencing of the two
    ropes, _, _ = gold_hoyle_volume(params, times, lon, np.array([0.0]))
    radius = ropes[0, 6]
    volume = np.array([[_rope_field_3d(radius, x, 0.0, t, ropes) for x in lon] for t in times])
    np.testing.assert_allclose(bn, volume[..., 2], rtol=0, atol=1e-6 * 800e-9)
    br = (psi[:, 241:] - psi[:, :241]) / (radius * 2 * half)
    np.testing.assert_allclose(br, volume[..., 0], rtol=0, atol=5e-3 * 800e-9)


def test_gold_hoyle_boundary_gives_a_gold_hoyle_core():
    cme = s.ConeCME(
        t_launch=0 * u.s,
        width=60 * u.deg,
        flux_rope_field=800 * u.nT,
        flux_rope_tilt=90 * u.deg,
        flux_rope_twist=2.0,
    )
    cme.longitude_surf = 0 * u.rad
    params = np.array([cme.parameter_array(None)])
    lon = np.linspace(-0.6, 0.6, 241)
    half = 0.5 * (lon[1] - lon[0])
    psi, bn, _ = gold_hoyle_boundary(
        params, np.array([_middle_of_passage(params[0])]),
        np.concatenate([lon - half, lon + half]), lon,
    )
    # The axial field is along north, with its full strength on the axis
    np.testing.assert_allclose(bn[0, 120], 800e-9, rtol=1e-5)
    # Near its axis the field is Gold-Hoyle, to within the curvature of the rope: Bn
    # northward, and a right-handed rope with its axis to the north has Br inwards to
    # the east of it. Over the outer half the field closes, and Bn turns south.
    radius = cme.radius.to_value(u.m)
    rho = 21.5 * R_SUN * np.tan(lon) / radius
    assert np.all(bn[0, np.abs(rho) < 0.5] > 0) and np.any(bn[0, np.abs(rho) > 0.7] < 0)
    br = (psi[0, 241:] - psi[0, :241]) / (21.5 * R_SUN * 2 * half)
    core = np.abs(rho) < 0.3
    for value, expected in ((br, -2.0 * rho / (1 + 4.0 * rho**2)), (bn[0], 1 / (1 + 4.0 * rho**2))):
        np.testing.assert_allclose(value[core], 800e-9 * expected[core], rtol=0, atol=3e-2 * 800e-9)


def test_mhd_2d_carries_a_flux_rope_out_without_changing_it():
    """Far from the Sun, in a uniform wind, a weak rope just moves with the plasma."""
    r = (20000.0 + 0.25 * np.arange(200)) * R_SUN
    nlon, dphi = 48, 0.25 / 20000
    lon = dphi * (np.arange(nlon) - 23.5)
    v, size, twist, b0, centre = 4e5, 4 * R_SUN, 1.5, 1e-11, 2e4
    times = np.linspace(0, 8e4, 4000)

    def flux(x, y):
        rho2 = np.minimum((x**2 + y**2) / size**2, 1.0)
        return (
            b0 * size / (2 * twist) * (np.log1p(twist**2) - np.log1p(twist**2 * rho2))
        )

    def axial(x, y):
        rho2 = (x**2 + y**2) / size**2
        return np.where(rho2 <= 1, b0 / (1 + twist**2 * rho2), 0.0)

    ahead = v * (centre - times)[:, None]
    corners = np.concatenate([lon - dphi / 2, lon + dphi / 2])
    ones = np.ones((times.size, nlon))
    solver = MHDSolver2D(r, nlon, cfl=0.7, lon=lon, dphi=dphi)
    result = solver.solve(
        np.array([0.0, 6e4]),
        v * ones,
        5e-21 * ones,
        1e6 * ones,
        times,
        br_bc=0 * ones,
        bn_bc=axial(ahead, r[0] * lon[None, :]),
        rope_flux=flux(ahead, r[0] * corners[None, :]),
    )
    assert np.abs(solver.divergence()[:, 1:] * size / b0).max() < 1e-10

    # The rope as it was carried in, now further out
    x = r[:, None] - (solver.r_int[1] + v * (6e4 - centre))
    y = r[0] * lon[None, :]
    step = 1e-3 * size
    expected = {
        "br": (flux(x, y + step) - flux(x, y - step)) / (2 * step),
        "bt": -(flux(x + step, y) - flux(x - step, y)) / (2 * step),
        "bn": axial(x, y),
    }
    area = 0.5 * (solver.r_int[1:] ** 2 - solver.r_int[:-1] ** 2)[:, None] * dphi
    # The errors are at the edge of the rope, where its field stops, and fall as the
    # square root of the cell size. They are 10-30% here, with 16 cells to the radius.
    for key, field in expected.items():
        error = result[key][-1] - field
        assert np.sqrt(np.sum(error**2) / np.sum(field**2)) < 0.3
    # The axial flux of the rope, to within how well the grid samples its edge
    np.testing.assert_allclose(
        (result["bn"][-1] * area).sum(), (expected["bn"] * area).sum(), rtol=1e-2
    )


@pytest.mark.parametrize(
    ("tilt", "handedness"), [(0, 1), (0, -1), (90, 1)], ids=["SN", "NS", "north"]
)
def test_surf_mhd_2d_flux_rope_rotates_the_field_as_its_tilt_and_handedness_say(
    tilt, handedness, tmp_path
):
    cme = s.ConeCME(
        t_launch=0.1 * u.day,
        longitude=0 * u.deg,
        latitude=0 * u.deg,
        width=60 * u.deg,
        v=900 * u.km / u.s,
        thickness=5 * u.solRad,
        flux_rope_field=200 * u.nT,
        flux_rope_tilt=tilt * u.deg,
        flux_rope_handedness=handedness,
    )
    model = make_plane_model(
        mhd_boundary={"br": 2 * u.nT},
        lon_start=300 * u.deg,
        lon_stop=60 * u.deg,
        track_cmes=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.solve([cme])

    # The field on the axis of the CME, at about 80 solar radii
    axis = np.argmin(np.abs(model.lon - model.cmes[0].longitude_surf))
    ring = np.argmin(np.abs(model.r - 80 * u.solRad))
    bn = model.bn_grid.to_value(u.nT)[:, ring, axis]
    bt = model.bt_grid.to_value(u.nT)[:, ring, axis]
    seen = np.flatnonzero(np.abs(bn) > 0.2 * np.abs(bn).max())
    first, last = seen[: seen.size // 3], seen[-(seen.size // 3) :]
    if tilt == 0:
        # A rope along the equator rotates Bn, from south to north if right-handed
        assert handedness * bn[first].mean() < 0 < handedness * bn[last].mean()
    else:
        # A rope along north has Bn to the north throughout, and rotates Bt
        assert np.all(bn[seen] > 0)
        assert bt[first].mean() > 0 > bt[last].mean()
    assert np.abs(model.vn_grid.value).max() > 0
    # Once the rope has passed, the field at the boundary is the ambient field again
    assert np.abs(model.br_grid.value[-1, 1] - model.br_grid.value[0, 1]).max() < 4e-11

    # The flux rope is saved with the CME
    model._data_dir_ = str(tmp_path)  # keep the test output out of the user data folder
    _, (loaded,) = s.load_SURF_run(model.save(tag="rope"))
    assert loaded.flux_rope_field == 200 * u.nT
    assert loaded.flux_rope_balance
    assert loaded.flux_rope_tilt == tilt * u.deg
    assert loaded.flux_rope_handedness == handedness


def test_flux_ropes_need_the_2d_mhd_solver_and_sensible_parameters():
    cme = s.ConeCME(
        t_launch=0.01 * u.day, initial_height=30 * u.solRad, flux_rope_field=500 * u.nT
    )
    model = make_model(solver="hydro", track_cmes=False, mhd_boundary=None)
    with pytest.warns(UserWarning, match="flux ropes"):
        model.solve([cme])
    with pytest.raises(ValueError, match="handedness"):
        s.ConeCME(flux_rope_field=500 * u.nT, flux_rope_handedness=0)
    with pytest.raises(ValueError, match="twist"):
        s.ConeCME(flux_rope_field=500 * u.nT, flux_rope_twist=-1)


def test_gold_hoyle_boundary_balances_its_ropes_as_the_3d_solver_does():
    lon = np.linspace(-0.4, 0.4, 161)
    core = np.abs(lon) < np.deg2rad(14)
    for tilt in (90, 0):
        cme = s.ConeCME(
            t_launch=0 * u.s,
            width=60 * u.deg,
            flux_rope_field=300 * u.nT,
            flux_rope_tilt=tilt * u.deg,
            flux_rope_twist=1.5,
        )
        cme.longitude_surf = 0 * u.rad
        params = np.array([cme.parameter_array(None)])
        times = np.array([_middle_of_passage(params[0])])
        _, _, drop = gold_hoyle_boundary(params, times, lon, lon)
        # The drop of the 3D rope at the equator, uniform across its force-free core
        _, _, volume = gold_hoyle_volume(params, times, lon, np.array([0.0]))
        np.testing.assert_allclose(drop, volume[:, 0, :])
        np.testing.assert_allclose(drop[0, core], 300e-9**2 / (2 * MU0 * (1 + 1.5**2)))
        # A rope that is not to be balanced needs no drop
        params[0, 19] = False
        assert not gold_hoyle_boundary(params, times, lon, lon)[2].any()


def test_surf_mhd_2d_balanced_flux_rope_changes_the_cme_less():
    """Balance removes the extra pressure of the rope at the boundary.

    The rope still differs from gas of the same pressure as it is squeezed or expands,
    so the CME arrives earlier than one without a rope, but by less.
    """

    def arrival(**rope):
        cme = s.ConeCME(
            t_launch=0.1 * u.day,
            longitude=0 * u.deg,
            latitude=0 * u.deg,
            width=60 * u.deg,
            v=900 * u.km / u.s,
            thickness=5 * u.solRad,
            **rope,
        )
        model = make_plane_model(
            r_max=240 * u.solRad,
            simtime=3 * u.day,
            dt_scale=4,
            mhd_boundary={"br": 1 * u.nT},
            lon_start=300 * u.deg,
            lon_stop=60 * u.deg,
            track_cmes=False,
        )
        model.solve([cme])
        # When the speed on the axis of the CME, at 1 AU, first rises by 50 km/s
        axis = np.argmin(np.abs(model.lon - model.cmes[0].longitude_surf))
        ring = np.argmin(np.abs(model.r - 215 * u.solRad))
        speed = model.v_grid.to_value(u.km / u.s)[:, ring, axis]
        return model.time_out[np.flatnonzero(speed > speed[0] + 50)[0]]

    plain = arrival()
    rope = {"flux_rope_field": 230 * u.nT, "flux_rope_tilt": 90 * u.deg}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        balanced = arrival(**rope)
    pushed = arrival(flux_rope_balance=False, **rope)
    assert pushed < balanced < plain
    assert plain - balanced < 0.75 * (plain - pushed)

    # A rope too strong to balance is reported
    with pytest.warns(UserWarning, match="pressure balance"):
        arrival(flux_rope_field=800 * u.nT)


# ----------------------------------------------------------------------------
# The 3D MHD solver
# ----------------------------------------------------------------------------


def solve_volume(solver, br, v=4e5, days=2.0):
    """Run the 3D solver with a wind and a field that rotate with the Sun.

    ``v`` and ``br`` give the boundary speed and Br as functions of Carrington
    longitude and latitude, or ``v`` a constant.
    """
    bc_times = np.linspace(0.0, (days + 0.5) * 86400, 400)
    lat = np.arcsin(
        0.5 * (np.sin(solver.lat_edges[1:]) + np.sin(solver.lat_edges[:-1]))
    )
    carrington = solver.lon[None, None, :] - solver.omega * bc_times[:, None, None]
    lat = lat[None, :, None]
    shape = (bc_times.size, solver.nlat, solver.nlon)
    speed = v(carrington, lat) if callable(v) else v
    return solver.solve(
        np.linspace(0.0, days * 86400, 3),
        speed * np.ones(shape),
        np.full(shape, 1e-18),
        np.full(shape, 2e6),
        bc_times,
        br_bc=br(carrington, lat) * np.ones(shape),
    )


def test_mhd_3d_thin_band_about_the_equator_is_the_2d_solution():
    r = np.arange(21.5, 80.1, 1.5) * R_SUN
    band = MHDSolver3D(r, np.radians([-0.5, 0.5]), 16, cfl=0.7, omega=OMEGA_SUN)
    plane = MHDSolver2D(r, 16, cfl=0.7, omega=OMEGA_SUN)
    speed = lambda lon, lat: 4.5e5 + 1.5e5 * np.cos(lon)
    field = lambda lon, lat: 3e-7 * np.tanh(3 * np.sin(lon))
    volume = solve_volume(band, field, v=speed)
    bc_times = np.linspace(0.0, 2.5 * 86400, 400)
    carrington = plane.lon[None, :] - OMEGA_SUN * bc_times[:, None]
    ones = np.ones((bc_times.size, 16))
    flat = plane.solve(
        np.linspace(0.0, 2 * 86400, 3),
        speed(carrington, 0) * ones,
        np.full_like(ones, 1e-18),
        np.full_like(ones, 2e6),
        bc_times,
        br_bc=field(carrington, 0) * ones,
    )
    # The band differs from the plane by the curvature of its one degree of latitude
    for key in ("v", "rho", "T", "vt", "br", "bt"):
        np.testing.assert_allclose(
            volume[key][0], flat[key], rtol=0, atol=2e-4 * np.abs(flat[key]).max()
        )
    assert not volume["vn"].any() and not volume["bn"].any()
    assert np.abs(band.divergence()[:, :, 1:] * r[1:] / 3e-7).max() < 1e-11


def test_mhd_3d_winds_the_field_into_the_parker_spiral_at_every_latitude():
    r = np.arange(21.5, 80.1, 1.5) * R_SUN
    solver = MHDSolver3D(r, np.radians(np.linspace(-40, 40, 17)), 8, omega=OMEGA_SUN)
    result = solve_volume(solver, lambda lon, lat: 3e-7 + 0 * lon, days=2.5)
    v, vt, vn, br, bt, bn = (
        result[key][:, -1] for key in ("v", "vt", "vn", "br", "bt", "bn")
    )
    # In the frame that rotates with the Sun, the field lies along the flow. The open
    # sides in latitude are less accurate.
    lat = np.arcsin(
        0.5 * (np.sin(solver.lat_edges[1:]) + np.sin(solver.lat_edges[:-1]))
    )
    rotation = OMEGA_SUN * r[None, :, None] * np.cos(lat)[:, None, None]
    spiral = (vt - rotation) * br / v
    np.testing.assert_allclose(bt[4:-4, 1:], spiral[4:-4, 1:], rtol=3e-3)
    np.testing.assert_allclose(bt[:, 1:], spiral[:, 1:], rtol=4e-2)
    np.testing.assert_allclose(
        bn[:, 1:], (vn * br / v)[:, 1:], rtol=0, atol=2e-2 * np.abs(bt).max()
    )
    # The solution is mirrored about the equator, but for the choices of the upwind
    # edge fields where the flow across a face is zero, and the field has no divergence
    np.testing.assert_allclose(v[::-1], v, rtol=1e-6)
    np.testing.assert_allclose(vn[::-1], -vn, rtol=0, atol=1e-3 * np.abs(vn).max())
    assert np.abs(solver.divergence()[:, :, 1:] * r[1:] / 3e-7).max() < 1e-11


def test_mhd_3d_latitudes_are_the_2d_longitudes_turned_on_their_side():
    """A plane of radius and latitude near the equator is a plane of the 2D solver."""
    r = np.linspace(30, 80, 50) * R_SUN
    edges = np.radians(np.linspace(-6, 6, 21))
    centres = 0.5 * (edges[1:] + edges[:-1])
    bc_times = np.linspace(0, 2 * 86400, 200)
    pulse = np.exp(
        -(((centres[None, :] - np.radians(1.5)) / np.radians(1.5)) ** 2)
        - ((bc_times[:, None] - 0.4 * 86400) / (0.15 * 86400)) ** 2
    )
    v = 4e5 * (1 + pulse)
    rho = 1e-18 * (1 + 3 * pulse)
    T = np.full_like(v, 1e5)
    br = np.full_like(v, 4e-7)
    t_out = np.array([0.0, 1.5 * 86400])
    flat = MHDSolver2D(r, 20, lon=centres, dphi=np.radians(0.6))
    flat = flat.solve(t_out, v, rho, T, bc_times, br_bc=br)
    side = MHDSolver3D(r, edges, 1, lon=np.zeros(1), dphi=np.radians(0.3))
    side = side.solve(
        t_out, v[..., None], rho[..., None], T[..., None], bc_times, br_bc=br[..., None]
    )
    # Latitude takes the place of longitude: n of t, t of -n
    for key_3d, key_2d, sign in (
        ("v", "v", 1),
        ("rho", "rho", 1),
        ("br", "br", 1),
        ("vn", "vt", 1),
        ("bn", "bt", 1),
    ):
        turned = sign * side[key_3d][:, -1, :, 0].T
        scale = np.abs(flat[key_2d][-1]).max()
        assert scale > 0
        np.testing.assert_allclose(turned, flat[key_2d][-1], rtol=0, atol=2e-2 * scale)
    assert np.abs(flat["vt"][-1]).max() > 300
    assert not side["bt"].any() and not side["vt"].any()


@pytest.mark.parametrize("tilt", [0, 90])
def test_mhd_3d_carries_a_flux_rope_out_without_changing_it(tilt):
    """Far from the Sun, in a uniform wind, a weak rope moves out with the plasma."""
    step = 0.3
    r = (20000.0 + step * np.arange(40)) * R_SUN
    n, dphi = 30, step / 20000
    lon = dphi * (np.arange(n) - (n - 1) / 2)
    edges = dphi * (np.arange(n + 1) - n / 2)
    solver = MHDSolver3D(r, edges, n, lon=lon, dphi=dphi)
    v, radius, b0 = 4e5, 4 * R_SUN, 1e-11
    face = solver.r_int[1]
    ropes = [[0.0, 0.0, 0.0, radius, 0.0, v, face, b0, np.radians(tilt), 1.0, 1.5]]
    bc_times = np.linspace(0, 1e5, 50)
    shape = (bc_times.size, n, n)
    end = (2 * radius + 2 * R_SUN) / v
    result = solver.solve(
        np.array([0, end]),
        np.full(shape, v),
        np.full(shape, 1e-21),
        np.full(shape, 1e5),
        bc_times,
        ropes=np.array(ropes),
    )
    assert np.abs(solver.divergence()[:, :, 1:]).max() * step * R_SUN / b0 < 1e-10

    # The rope as it left the boundary
    lat = np.arcsin(0.5 * (np.sin(edges[1:]) + np.sin(edges[:-1])))
    expected = np.zeros((3, n, r.size, n))
    for k in range(n):
        for i in range(r.size):
            for j in range(n):
                time = end - (r[i] - face) / v
                expected[:, k, i, j] = _rope_field_3d(
                    face, lon[j], lat[k], time, np.array(ropes)
                )
    field = np.array([result[key][:, -1] for key in ("br", "bt", "bn")])
    error = np.sqrt(((field - expected) ** 2).sum() / (expected**2).sum())
    assert error < 0.2
    # The axial field, along t or n, keeps nearly all its strength
    axial = field[1 if tilt == 0 else 2]
    assert 0.9 * b0 < axial.max() < 1.05 * b0
    assert np.abs(field).max() < 1.05 * b0


def test_gold_hoyle_volume_balances_its_ropes_with_a_uniform_pressure_drop():
    cme = s.ConeCME(
        t_launch=0 * u.s,
        width=60 * u.deg,
        flux_rope_field=200 * u.nT,
        flux_rope_tilt=30 * u.deg,
        flux_rope_handedness=-1,
        flux_rope_twist=2.0,
    )
    cme.longitude_surf = 0.2 * u.rad
    params = np.array([cme.parameter_array(None)])
    middle = 0.5 * cme.fixed_duration.to_value(u.s)
    lon = np.linspace(-0.4, 0.8, 61)
    lat = np.linspace(-0.6, 0.6, 31)
    ropes, field, pressure = gold_hoyle_volume(
        params, np.array([-1.0, middle]), lon, lat
    )
    np.testing.assert_allclose(
        ropes,
        [
            [
                0,
                0.2,
                0,
                cme.radius.to_value(u.m),
                cme.thickness.to_value(u.m),
                (2 * cme.radius + cme.thickness).to_value(u.m)
                / cme.fixed_duration.to_value(u.s),
                cme.initial_height.to_value(u.m),
                200e-9,
                np.radians(30),
                -1,
                2,
            ]
        ],
    )
    # Nothing before the CME, or beyond its cone
    assert not field[0].any() and not pressure[0].any()
    angle = np.arccos(np.cos(lat)[:, None] * np.cos(lon - 0.2)[None, :])
    assert not field[1, angle > np.radians(30.5)].any()
    # The force-free core needs the drop of the field at its edge, and the shell less
    drop = (200e-9) ** 2 / (2 * MU0 * 5)
    assert pressure[1].max() == pytest.approx(drop)
    assert np.all(pressure[1] <= drop * (1 + 1e-12))
    np.testing.assert_allclose(field[1, pressure[1] > 0], 200e-9)


def make_volume_model(**kwargs):
    """Return a small SURF3d model of a wedge about Earth and the equator."""
    map_lat = np.linspace(-np.pi / 2, np.pi / 2, 19) * u.rad
    map_lon = np.linspace(0, 2 * np.pi, 37) * u.rad
    settings = {
        "v_map": (
            400.0 + 100 * np.sin(map_lon.value)[None, :] + 0 * map_lat.value[:, None]
        )
        * (u.km / u.s),
        "v_map_lat": map_lat,
        "v_map_long": map_lon,
        "cr_num": 2080,
        "cr_lon_init": 180 * u.deg,
        "latitude_min": -40 * u.deg,
        "latitude_max": 40 * u.deg,
        "lon_start": 320 * u.deg,
        "lon_stop": 40 * u.deg,
        "r_min": 21.5 * u.solRad,
        "r_max": 100 * u.solRad,
        "simtime": 1 * u.day,
        "dt_scale": 8,
        "nlon": 32,
        "nlat": 15,
        "frame": "sidereal",
        "solver": "mhd-3d",
        "mhd_boundary": {"br": 250 * u.nT},
    }
    settings.update(kwargs)
    return s.SURF3d(**settings)


def test_surf3d_mhd_3d_carries_a_flux_rope_in_a_cme(tmp_path):
    map_lat = np.linspace(-np.pi / 2, np.pi / 2, 19)
    # A map of Br with opposite field in the two hemispheres
    br_map = 250 * np.tanh(5 * map_lat)[:, None] * np.ones(37) * u.nT
    cme = s.ConeCME(
        t_launch=0.1 * u.day,
        width=40 * u.deg,
        v=1000 * (u.km / u.s),
        thickness=5 * u.solRad,
        flux_rope_field=200 * u.nT,
        flux_rope_tilt=90 * u.deg,
    )
    volume = make_volume_model(mhd_boundary={"br": br_map})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        volume.solve([cme])
    planes = volume.SURFlat
    assert len(planes) > 5
    for plane in planes:
        assert plane.bn_grid.shape == plane.v_grid.shape
        assert plane.br_grid.unit == u.T

    # Each latitude has the field of its own part of the map
    south, north = planes[0], planes[-1]
    assert np.all(south.br_grid[0, 1:] < 0) and np.all(north.br_grid[0, 1:] > 0)
    equator = planes[len(planes) // 2]
    axis = np.argmin(np.abs(equator.lon - equator.cmes[0].longitude_surf))
    # The axis of the rope points north, and its field closes round the core
    bn = equator.bn_grid[:, :, axis]
    assert bn.max() > 50 * u.nT
    assert -bn.min() < bn.max()
    # The CME drives plasma north and south
    vn = np.stack([plane.vn_grid.value for plane in planes])
    assert vn[-1].max() > 20 and vn[0].min() < -20

    # One latitude of the run can be saved and loaded
    equator._data_dir_ = str(tmp_path)
    loaded, _ = s.load_SURF_run(equator.save(tag="volume"))
    for name in ("v_grid", "br_grid", "bt_grid", "bn_grid"):
        np.testing.assert_array_equal(
            getattr(loaded, name).value, getattr(equator, name).value
        )


def test_surf3d_mhd_3d_rejects_boundaries_it_does_not_support():
    with pytest.raises(ValueError, match="br alone"):
        make_volume_model(mhd_boundary={"br": 250 * u.nT, "bn": 5 * u.nT})
    with pytest.raises(ValueError, match="shape of v_map"):
        make_volume_model(mhd_boundary={"br": np.ones((3, 3)) * u.nT})
    with pytest.raises(ValueError, match="mhd-3d"):
        make_volume_model(
            solver="hydro-3d", mhd_boundary={"br": np.ones((19, 37)) * u.nT}
        )
    # The meridional plane of the 2D solvers needs its longitude
    with pytest.raises(ValueError, match="lon_out"):
        make_volume_model(solver="mhd-2d")


def test_mhd_3d_one_longitude_wide_carries_out_the_sectors_that_rotate_past_it():
    """The meridional plane follows the Br of its longitude in the ring of the plane."""
    r = np.arange(21.5, 120.1, 1.5) * R_SUN
    ring = MHDSolver2D(r, 32, omega=OMEGA_SUN)
    bc_times = np.linspace(0, 5 * 86400, 500)
    carrington = ring.lon[None, :] - OMEGA_SUN * bc_times[:, None]
    br = 3e-7 * np.tanh(3 * np.cos(carrington + 1.0))
    v, rho, T = (np.full_like(br, value) for value in (4e5, 1e-18, 1e5))
    t_out = np.linspace(0, 4.5 * 86400, 19)
    flat = ring.solve(t_out, v, rho, T, bc_times, br_bc=br)
    j = 5
    wedge = MHDSolver3D(
        r,
        np.radians([-0.5, 0.5]),
        1,
        lon=ring.lon[[j]],
        dphi=ring.dphi,
        omega=OMEGA_SUN,
    )
    column = (slice(None), None, [j])
    thin = wedge.solve(
        t_out, v[column], rho[column], T[column], bc_times, br_bc=br[column]
    )
    # Sectors of both polarities pass out through the domain
    assert np.ptp(np.sign(flat["br"][6:, 1:, j])) == 2
    np.testing.assert_allclose(
        thin["br"][0, 6:, :, 0], flat["br"][6:, :, j], rtol=0, atol=3e-2 * 3e-7
    )
    assert np.abs(wedge.divergence()[:, :, 1:] * r[1:] / 3e-7).max() < 1e-10


def test_surf3d_meridional_mhd_2d_carries_a_flux_rope_in_a_cme():
    cme = s.ConeCME(
        t_launch=0.1 * u.day,
        width=40 * u.deg,
        v=1000 * (u.km / u.s),
        thickness=5 * u.solRad,
        flux_rope_field=200 * u.nT,
        flux_rope_tilt=0 * u.deg,
    )
    plane = make_volume_model(
        solver="mhd-2d",
        lon_out=0 * u.deg,
        lon_start=np.nan * u.rad,
        lon_stop=np.nan * u.rad,
    )
    plane.solve([cme])
    rows = plane.SURFlat
    assert rows[0].nlon == 1 and rows[0].solver == "mhd-3d"
    # The axis of the rope points east, out of the plane, and its poloidal field lies
    # in the plane
    equator = rows[len(rows) // 2]
    assert equator.bt_grid.max() > 50 * u.nT
    bn = np.stack([row.bn_grid.value for row in rows])
    assert bn.max() > 2e-8 and bn.min() < -2e-8
    vn = np.stack([row.vn_grid.value for row in rows])
    assert vn[-1].max() > 20 and vn[0].min() < -20
