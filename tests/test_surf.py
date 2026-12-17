"""Regression and verification tests for the SURF solvers.

Two kinds of test live here:

* Verification tests check behaviour that any correct version of SURF must
  reproduce, such as the analytic HUXt steady state, mass conservation in the
  hydro solver, and agreement between serial, parallel and saved/loaded runs.
* Regression tests rerun a set of reference simulations covering the HUXt,
  hydro and MHD solvers and compare them with
  ``reference_data/surf_regression.npz``. They flag any change in SURF's
  numerical output, intended or not.

If a change to the output is intended (for example a bug fix), regenerate the
reference data with ``python tests/generate_reference_data.py`` and record the
reason in the commit message.
"""

import datetime
import importlib.metadata
import os
import pathlib
import warnings

import h5py
import numpy as np
import pytest
import surf.surf as s
import surf.surf_analysis as sa
import surf.surf_inputs as sin
import surf.surf_solvers as ss
from astropy import units as u
from astropy.utils import iers

REFERENCE_FILE = (
    pathlib.Path(__file__).parent / "reference_data" / "surf_regression.npz"
)

# Relative tolerance for regression comparisons. Each field's absolute
# tolerance is RTOL times its largest magnitude, which allows for
# floating-point differences between platforms but not for real changes.
RTOL = 1e-6

# Regression outputs are subsampled in time and longitude to keep the
# reference file small. All radial points are kept.
N_TIME_SAMPLES = 12
N_LON_SAMPLES = 16

NLON = 128
_LONS = np.linspace(0, 2 * np.pi, NLON, endpoint=False)
# Boundary speeds stay above the 270 km/s the spin-up period is sized for
V_BOUNDARY = (430 + 110 * np.sin(_LONS) + 40 * np.cos(3 * _LONS)) * (u.km / u.s)
B_BOUNDARY = np.sign(np.cos(_LONS + 0.4))
STREAK_CARR = np.deg2rad([30.0, 150.0, 270.0]) * u.rad
MHD_BOUNDARY = {"br": 10 * u.nT, "bt": -20 * u.nT, "bn": 5 * u.nT}
# The 2D solver needs every longitude and an inertial frame. A coarse grid keeps it quick.
HYDRO_2D = {
    "solver": "hydro-2d",
    "frame": "sidereal",
    "nlon": 32,
    "v_boundary": V_BOUNDARY[::4],
}


@pytest.fixture(autouse=True)
def no_iers_download():
    """Keep the tests offline."""
    with iers.conf.set_temp("auto_download", False):
        yield


def make_cmes():
    """Return two CMEs that between them use every ConeCME option."""
    return [
        s.ConeCME(
            t_launch=0.4 * u.day,
            longitude=0 * u.deg,
            latitude=0 * u.deg,
            width=60 * u.deg,
            v=1000 * (u.km / u.s),
            thickness=5 * u.solRad,
        ),
        s.ConeCME(
            t_launch=1.2 * u.day,
            longitude=-40 * u.deg,
            latitude=5 * u.deg,
            width=45 * u.deg,
            v=700 * (u.km / u.s),
            thickness=2 * u.solRad,
            cme_expansion=True,
            cme_fixed_duration=False,
            profile_type="sinusoidal",
        ),
    ]


def _model(**kwargs):
    """Return a SURF model with the shared test defaults."""
    settings = {
        "v_boundary": V_BOUNDARY,
        "cr_num": 2080,
        "cr_lon_init": 180 * u.deg,
        "simtime": 3 * u.day,
        "dt_scale": 4,
    }
    settings.update(kwargs)
    return s.SURF(**settings)


# ----------------------------------------------------------------------------
# Reference simulations
# ----------------------------------------------------------------------------


def case_huxt_2d():
    model = _model(b_boundary=B_BOUNDARY)
    model.solve(make_cmes(), streak_carr=STREAK_CARR)
    return model


def case_huxt_sidereal_wedge():
    model = _model(
        b_boundary=B_BOUNDARY,
        frame="sidereal",
        lon_start=270 * u.deg,
        lon_stop=90 * u.deg,
    )
    model.solve(make_cmes())
    return model


def case_huxt_pui_1d():
    model = _model(solver="huxt-pui", lon_out=0 * u.deg, r_max=1500 * u.solRad)
    model.solve(make_cmes())
    return model


def case_huxt_time_dependent():
    n_days = 8
    time_grid = 59610.0 + np.arange(n_days)  # MJD, starting 2022-02-01
    drift = np.linspace(0, np.pi / 2, n_days)
    vgrid = 430 + 120 * np.sin(_LONS[:, None] + drift[None, :])
    bgrid = np.sign(np.cos(_LONS[:, None] + 0.4 + drift[None, :]))
    model = sin.set_time_dependent_boundary(
        vgrid * (u.km / u.s),
        time_grid,
        datetime.datetime(2022, 2, 3),
        3 * u.day,
        r_min=21.5 * u.solRad,
        r_max=240 * u.solRad,
        dt_scale=4,
        frame="sidereal",
        bgrid_Carr=bgrid,
    )
    model.solve(make_cmes())
    return model


def case_huxt_chunked():
    model = _model(b_boundary=B_BOUNDARY, lon_start=300 * u.deg, lon_stop=60 * u.deg)
    s.solve_chunked(
        model,
        make_cmes(),
        chunk_simtime=1 * u.day,
        streak_carr=STREAK_CARR,
        verbose=False,
    )
    return model


def case_hydro_wedge():
    model = _model(
        solver="hydro",
        b_boundary=B_BOUNDARY,
        lon_start=350 * u.deg,
        lon_stop=30 * u.deg,
    )
    model.solve(make_cmes(), streak_carr=STREAK_CARR)
    return model


def case_hydro_pcm_1d():
    model = _model(solver="hydro-pcm", lon_out=0 * u.deg)
    model.solve(make_cmes())
    return model


def case_hydro_pui_1d():
    model = _model(solver="hydro-pui", lon_out=0 * u.deg, r_max=600 * u.solRad)
    model.solve(make_cmes())
    return model


def case_hydro_chunked_1d():
    model = _model(solver="hydro", lon_out=0 * u.deg)
    s.solve_chunked(model, make_cmes(), chunk_simtime=1 * u.day, verbose=False)
    return model


def case_mhd_1d():
    model = _model(solver="mhd", lon_out=0 * u.deg, mhd_boundary=MHD_BOUNDARY)
    model.solve(make_cmes())
    return model


CASES = {
    "huxt_2d": case_huxt_2d,
    "huxt_sidereal_wedge": case_huxt_sidereal_wedge,
    "huxt_pui_1d": case_huxt_pui_1d,
    "huxt_time_dependent": case_huxt_time_dependent,
    "huxt_chunked": case_huxt_chunked,
    "hydro_wedge": case_hydro_wedge,
    "hydro_pcm_1d": case_hydro_pcm_1d,
    "hydro_pui_1d": case_hydro_pui_1d,
    "hydro_chunked_1d": case_hydro_chunked_1d,
    "mhd_1d": case_mhd_1d,
}


def _values(array, unit=None):
    """Return a plain float array, converting Quantities to ``unit`` if given."""
    if isinstance(array, u.Quantity):
        array = array.to_value(unit) if unit is not None else array.value
    return np.asarray(array, dtype=float)


def summarise(model):
    """Reduce a solved model to the arrays stored in the reference file."""
    it = np.unique(np.linspace(0, model.nt_out - 1, N_TIME_SAMPLES).round().astype(int))
    il = np.unique(
        np.linspace(0, model.nlon - 1, min(model.nlon, N_LON_SAMPLES))
        .round()
        .astype(int)
    )

    def grid(array, unit=None):  # (time, r, lon)
        return _values(array, unit)[it][:, :, il]

    def particles(array):  # (n, time, 2, lon)
        return _values(array)[:, it][..., il]

    out = {
        "time_out_s": _values(model.time_out, u.s),
        "lon_rad": np.atleast_1d(_values(model.lon, u.rad)),
        "v_kms": grid(model.v_grid, u.km / u.s),
        "cme_r_km": particles(model.cme_particles_r),
        "cme_v_kms": particles(model.cme_particles_v),
    }
    if model.compressible:
        out["rho_kgm3"] = grid(model.rho_grid, u.kg / u.m**3)
        out["temp_K"] = grid(model.temp_grid, u.K)
    if model.mhd:
        for key in ("br", "bt", "bn"):
            out[key + "_T"] = grid(getattr(model, key + "_grid"), u.T)
    if model.track_b:
        out["b_polarity"] = grid(model.b_grid)
        out["hcs_r_km"] = particles(model.hcs_particles_r)
    if model.track_streak:
        out["streak_r_km"] = _values(model.streak_particles_r)[it][..., il]

    arrivals = []
    for cme in model.cmes:
        stats = cme.compute_arrival_at_body("EARTH")
        arrivals.append(
            [
                float(stats["hit"]),
                stats["t_transit"].to_value(u.day),
                stats["v"].to_value(u.km / u.s),
                stats["r"].to_value(u.solRad),
            ]
        )
    out["cme_arrival"] = np.array(arrivals, dtype=float).reshape(-1, 4)
    return out


# ----------------------------------------------------------------------------
# Regression tests
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE_FILE.exists():
        pytest.fail(f"Missing {REFERENCE_FILE}; run tests/generate_reference_data.py")
    with np.load(REFERENCE_FILE) as data:
        return {key: data[key] for key in data.files}


def _assert_matches(actual, expected, name, rtol=RTOL):
    actual, expected = _values(actual), _values(expected)
    assert actual.shape == expected.shape, (
        f"{name}: shape {actual.shape} != {expected.shape}"
    )
    nan_actual, nan_expected = np.isnan(actual), np.isnan(expected)
    assert np.array_equal(nan_actual, nan_expected), (
        f"{name}: NaN pattern differs at {np.count_nonzero(nan_actual != nan_expected)} points"
    )
    finite = expected[~nan_expected]
    scale = np.max(np.abs(finite)) if finite.size else 0.0
    np.testing.assert_allclose(
        actual, expected, rtol=rtol, atol=rtol * scale, equal_nan=True, err_msg=name
    )


@pytest.mark.parametrize("case", CASES)
def test_regression(case, reference):
    actual = summarise(CASES[case]())
    prefix = case + "/"
    expected = {
        key[len(prefix) :]: value
        for key, value in reference.items()
        if key.startswith(prefix)
    }
    assert expected, (
        f"No reference data for {case}; run tests/generate_reference_data.py"
    )
    assert set(actual) == set(expected), "Different outputs from the reference run"
    for key in sorted(expected):
        _assert_matches(actual[key], expected[key], f"{case}/{key}")


# ----------------------------------------------------------------------------
# Verification tests
# ----------------------------------------------------------------------------


def test_huxt_steady_state_matches_analytic_acceleration():
    """A uniform boundary relaxes to HUXt's analytic residual-acceleration profile."""
    model = _model(
        v_boundary=np.full(NLON, 400.0) * (u.km / u.s),
        lon_out=0 * u.deg,
        simtime=1 * u.day,
    )
    model.solve([])

    constants = s.surf_constants()
    alpha = constants["alpha"].value
    r_accel = constants["r_accel"].to_value(u.solRad)
    profile = 1 + alpha * (1 - np.exp(-model.rrel.to_value(u.solRad) / r_accel))
    v_analytic = 400.0 * profile / profile[0]

    v_model = model.v_grid[-1, :, 0].to_value(u.km / u.s)
    np.testing.assert_allclose(v_model, v_analytic, rtol=1e-3)


def test_hydro_steady_state_conserves_mass_flux():
    """In a steady, uniform hydro wind rho * v * r**2 is constant with radius."""
    model = _model(
        v_boundary=np.full(NLON, 400.0) * (u.km / u.s),
        lon_out=0 * u.deg,
        simtime=2 * u.day,
        solver="hydro",
    )
    model.solve([])

    flux = (model.rho_grid[-1, :, 0] * model.v_grid[-1, :, 0] * model.r**2).value
    assert np.ptp(flux) / np.mean(flux) < 0.02
    assert np.all(np.diff(model.v_grid[-1, :, 0].value) >= 0)


def test_parallel_solve_matches_serial():
    def run(parallel):
        model = _model(
            b_boundary=B_BOUNDARY,
            lon_start=300 * u.deg,
            lon_stop=60 * u.deg,
            parallel=parallel,
        )
        model.solve(make_cmes(), streak_carr=STREAK_CARR)
        return model

    serial, parallel = run(False), run(True)
    np.testing.assert_array_equal(parallel.v_grid.value, serial.v_grid.value)
    np.testing.assert_array_equal(parallel.b_grid, serial.b_grid)
    np.testing.assert_array_equal(
        parallel.cme_particles_r.value, serial.cme_particles_r.value
    )
    np.testing.assert_array_equal(
        parallel.streak_particles_r.value, serial.streak_particles_r.value
    )


@pytest.mark.parametrize("solver", ["huxt", "hydro", "hydro-2d"])
def test_save_and_load_round_trip(solver, tmp_path):
    cme_list = make_cmes()
    cme_list[0].cme_density = 300 / u.cm**3
    cme_list[0].cme_temperature = 5e5 * u.K
    if solver == "huxt":
        model = _model(
            b_boundary=B_BOUNDARY, lon_start=330 * u.deg, lon_stop=30 * u.deg
        )
        model.solve(cme_list, streak_carr=STREAK_CARR)
    elif solver == "hydro-2d":
        model = _model(b_boundary=B_BOUNDARY[::4], **HYDRO_2D)
        model.solve(cme_list, streak_carr=STREAK_CARR)
    else:
        model = _model(solver="hydro", lon_out=0 * u.deg)
        model.solve(cme_list)
    model._data_dir_ = str(tmp_path)  # keep the test output out of the user data folder
    filepath = model.save(tag="roundtrip")
    loaded, cmes = s.load_SURF_run(filepath)

    # The file must be closed after loading, so it can be opened for writing again
    with h5py.File(filepath, "a"):
        pass

    assert loaded.solver == model.solver
    np.testing.assert_array_equal(loaded.time_out.value, model.time_out.value)
    np.testing.assert_array_equal(loaded.lon.value, model.lon.value)
    np.testing.assert_array_equal(loaded.v_grid.value, model.v_grid.value)
    np.testing.assert_array_equal(
        _values(loaded.cme_particles_r), _values(model.cme_particles_r)
    )
    if model.compressible:
        np.testing.assert_array_equal(loaded.rho_grid.value, model.rho_grid.value)
        np.testing.assert_array_equal(loaded.temp_grid.value, model.temp_grid.value)
    if model.solver_2d:
        np.testing.assert_array_equal(loaded.vt_grid.value, model.vt_grid.value)
    if model.track_b:
        np.testing.assert_array_equal(loaded.b_grid, model.b_grid)
        np.testing.assert_array_equal(
            _values(loaded.hcs_particles_r), _values(model.hcs_particles_r)
        )
    if model.track_streak:
        np.testing.assert_array_equal(
            _values(loaded.streak_particles_r), _values(model.streak_particles_r)
        )

    assert len(cmes) == len(model.cmes)
    for loaded_cme, cme in zip(cmes, model.cmes, strict=True):
        assert loaded_cme.v == cme.v
        assert loaded_cme.longitude == cme.longitude
        assert u.isclose(loaded_cme.cme_density, cme.cme_density)
        assert loaded_cme.cme_temperature == cme.cme_temperature
        assert loaded_cme.profile_type == cme.profile_type
        for j, coords in cme.coords.items():
            np.testing.assert_array_equal(
                loaded_cme.coords[j]["r"].to_value(u.km), coords["r"].to_value(u.km)
            )


@pytest.mark.parametrize(
    "settings, chunk_simtime",
    [
        (
            {
                "b_boundary": B_BOUNDARY,
                "lon_start": 300 * u.deg,
                "lon_stop": 60 * u.deg,
            },
            1 * u.day,
        ),
        (
            {
                "b_boundary": B_BOUNDARY,
                "lon_start": 300 * u.deg,
                "lon_stop": 60 * u.deg,
                "dt_scale": 3,
            },
            0.7 * u.day,
        ),
        (
            {
                "solver": "hydro",
                "b_boundary": B_BOUNDARY,
                "lon_start": 350 * u.deg,
                "lon_stop": 10 * u.deg,
            },
            1 * u.day,
        ),
        (
            {
                "solver": "mhd",
                "lon_out": 0 * u.deg,
                "mhd_boundary": MHD_BOUNDARY,
            },
            1 * u.day,
        ),
        (HYDRO_2D, 1 * u.day),
        ({**HYDRO_2D, "lon_start": 300 * u.deg, "lon_stop": 60 * u.deg}, 1 * u.day),
    ],
    ids=["huxt", "huxt-uneven-chunks", "hydro", "mhd", "hydro-2d", "hydro-2d-wedge"],
)
def test_chunked_solve_matches_single_solve(settings, chunk_simtime):
    """Splitting a run into chunks reproduces a single solve() to rounding error."""
    streaks = {} if settings.get("solver") == "mhd" else {"streak_carr": STREAK_CARR}
    single = _model(**settings)
    single.solve(make_cmes(), **streaks)
    chunked = _model(**settings)
    s.solve_chunked(
        chunked, make_cmes(), chunk_simtime=chunk_simtime, verbose=False, **streaks
    )

    np.testing.assert_allclose(
        chunked.time_out.value, single.time_out.value, rtol=1e-12
    )
    fields = ["v_grid", "cme_particles_r", "cme_particles_v"]
    if single.compressible:
        fields += ["rho_grid", "temp_grid"]
    if single.mhd:
        fields += ["br_grid", "bt_grid", "bn_grid"]
    if single.solver_2d:
        fields += ["vt_grid"]
    if single.track_b:
        fields += ["b_grid", "hcs_particles_r"]
    if single.track_streak:
        fields += ["streak_particles_r"]
    for field in fields:
        _assert_matches(
            getattr(chunked, field), getattr(single, field), field, rtol=1e-9
        )
    for chunked_cme, single_cme in zip(chunked.cmes, single.cmes, strict=True):
        np.testing.assert_allclose(
            chunked_cme.compute_arrival_at_body("EARTH")["t_transit"].to_value(u.s),
            single_cme.compute_arrival_at_body("EARTH")["t_transit"].to_value(u.s),
            rtol=1e-9,
            equal_nan=True,
        )


# ----------------------------------------------------------------------------
# Verification of the 2D (radius, longitude) hydro solver
# ----------------------------------------------------------------------------


def _pulse_inputs(shape):
    """Return a radial grid, output times and a pulsed inner boundary, in SI units.

    The boundary speed, density and temperature all rise and fall around t = 1 day.
    ``shape`` is the size of the pulse at each longitude.
    """
    r = np.arange(30.0, 150.1, 1.5) * 6.957e8
    bc_times = np.linspace(0.0, 3 * 86400.0, 200)
    t_out = np.linspace(0.5 * 86400.0, 2.5 * 86400.0, 5)
    pulse = np.exp(-(((bc_times - 86400.0) / 2e4) ** 2))[:, None] * np.asarray(shape)
    v_bc = 4e5 * (1 + 1.5 * pulse)
    rho_bc = 5e-19 * (1 + 3 * pulse)
    T_bc = 1e6 * (1 + 2 * pulse)
    return r, t_out, v_bc, rho_bc, T_bc, bc_times


def _solve_plane(shape):
    """Run the 2D solver for a boundary pulse of the given shape in longitude."""
    r, *inputs = _pulse_inputs(shape)
    return ss.CompressibleSolver2D(r, len(shape), cfl=0.7).solve(*inputs)


def test_hydro_2d_with_one_longitude_matches_the_1d_solver():
    """A single longitude has no neighbours, leaving the 1D solver's equations."""
    r, t_out, v_bc, rho_bc, T_bc, bc_times = _pulse_inputs([1.0])
    plane = ss.CompressibleSolver2D(r, 1, cfl=0.7).solve(
        t_out, v_bc, rho_bc, T_bc, bc_times
    )
    radial = ss.CompressibleSolver(r, cfl=0.7, time_integration="rk2").solve(
        t_out, v_bc[:, 0], rho_bc[:, 0], T_bc[:, 0], bc_times=bc_times
    )
    for key in ("v", "rho", "T"):
        np.testing.assert_allclose(plane[key][:, :, 0], radial[key], rtol=1e-9)
    assert not plane["vt"].any()


def test_hydro_2d_uniform_wind_matches_hydro():
    """With no structure in longitude there is no flow between longitudes."""
    settings = {
        "v_boundary": np.full(16, 400.0) * (u.km / u.s),
        "nlon": 16,
        "simtime": 1 * u.day,
    }
    plane = _model(solver="hydro-2d", frame="sidereal", **settings)
    plane.solve([])
    radial = _model(solver="hydro", lon_out=0 * u.deg, **settings)
    radial.solve([])

    assert not plane.vt_grid.value.any()
    for name in ("v_grid", "rho_grid", "temp_grid"):
        grid = getattr(plane, name).value
        assert np.ptp(grid, axis=2).max() == 0
        np.testing.assert_allclose(
            grid[:, :, 0], getattr(radial, name).value[:, :, 0], rtol=1e-9
        )


def test_hydro_2d_step_conserves_mass_energy_and_angular_momentum():
    """These change only by what crosses the inner and outer radial boundaries."""
    rng = np.random.default_rng(1)
    r = np.arange(30.0, 100.1, 1.5) * 6.957e8
    nlon, nr = 12, r.size
    solver = ss.CompressibleSolver2D(r, nlon)
    lon = (np.arange(nlon) + 0.5) * solver.dphi
    noise = 0.05 * rng.standard_normal((nr, nlon))
    rho = 5e-19 * (r[0] / r[:, None]) ** 2 * (1 + 0.3 * np.sin(lon) + noise)
    v = 4e5 * (1 + 0.2 * np.cos(2 * lon)) * np.ones((nr, 1))
    T = 1e6 * (r[0] / r[:, None]) * (1 + 0.2 * np.sin(lon + 1))
    vt = 3e4 * np.sin(3 * lon) * np.ones((nr, 1))
    solver._set_initial_conditions(rho, v, T, vt)

    U = solver.U.copy()
    U_new = np.empty_like(U)
    bc = np.column_stack([rho[0], v[0], rho[0] * ss.K_B_SI * T[0] / ss.M_P_SI])
    flux_r = np.empty((nlon, nr + 1, 4))
    dt = 50.0
    ss._step_euler_2d(
        U,
        U_new,
        bc,
        r,
        solver.r_int,
        solver.A,
        solver.V,
        solver.dphi,
        dt,
        solver.gamma,
        True,
        solver.left,
        solver.right,
        np.empty((nlon, nr, 4)),
        np.zeros((nlon, nr), dtype=bool),
        flux_r,
        np.zeros((nr, 2 * nlon, 4)),
    )

    # Cell 0 holds the boundary state, so the budget is for the cells beyond it.
    # Angular momentum crosses a radial face with the lever arm of that face.
    for k, arm in ((0, 1.0), (2, 1.0), (3, solver.r_int)):
        through = solver.A * arm * flux_r[:, :, k]
        gained = ((U_new[:, 1:, k] - U[:, 1:, k]) * solver.V[1:]).sum() / dt
        np.testing.assert_allclose(
            gained,
            (through[:, 1] - through[:, nr]).sum(),
            rtol=0,
            atol=1e-11 * nlon * np.abs(through).max(),
        )


def test_hydro_2d_solution_rotates_with_its_boundary():
    """Longitude is periodic, so shifting the boundary shifts the whole solution."""
    shape = np.zeros(12)
    shape[[4, 5, 6]] = [0.5, 1.0, 0.5]
    original = _solve_plane(shape)
    shifted = _solve_plane(np.roll(shape, 7))  # the pulse now straddles longitude 0
    for key in ("v", "rho", "T", "vt"):
        np.testing.assert_array_equal(shifted[key], np.roll(original[key], 7, axis=2))


def test_hydro_2d_pulse_spreads_evenly_into_neighbouring_longitudes():
    """A pulse drives flow away from itself, with mirror symmetry about its centre."""
    shape = np.zeros(12)
    shape[[4, 5, 6]] = [0.5, 1.0, 0.5]
    pulse = _solve_plane(shape)
    quiet = _solve_plane(np.zeros(12))

    mirror = (10 - np.arange(12)) % 12  # reflection about longitude 5
    for key in ("v", "rho", "T"):
        np.testing.assert_allclose(pulse[key][:, :, mirror], pulse[key], rtol=1e-9)
    vt = pulse["vt"]
    np.testing.assert_allclose(vt[:, :, mirror], -vt, atol=1e-9 * np.abs(vt).max())

    # Longitudes 3 and 7 have a quiet boundary. The 1D solvers would leave them
    # undisturbed, but here the pulse pushes plasma into them.
    assert vt[:, :, 7].max() > 1e4
    assert vt[:, :, 3].min() < -1e4
    assert np.abs(pulse["rho"][:, :, 7] / quiet["rho"][:, :, 7] - 1).max() > 0.1


def _solve_wedge(lon, shape):
    """Run the 2D solver for 10-degree cells at the given longitudes, in rad."""
    r, *inputs = _pulse_inputs(shape)
    solver = ss.CompressibleSolver2D(
        r, len(lon), cfl=0.7, lon=lon, dphi=np.deg2rad(10.0)
    )
    return solver.solve(*inputs)


def test_hydro_2d_open_sides_leave_a_uniform_wind_alone_and_act_alike():
    """The sides of a limited range of longitudes add no structure of their own."""
    lon = np.deg2rad(10.0) * (np.arange(9) - 4)  # 40 degrees either side of zero
    quiet = _solve_wedge(lon, np.zeros(9))
    assert not quiet["vt"].any()
    for key in ("v", "rho", "T"):
        assert np.ptp(quiet[key], axis=2).max() == 0

    # A pulse in the middle spreads towards both sides in the same way
    shape = np.zeros(9)
    shape[[3, 4, 5]] = [0.5, 1.0, 0.5]
    pulse = _solve_wedge(lon, shape)
    for key in ("v", "rho", "T"):
        np.testing.assert_allclose(pulse[key][:, :, ::-1], pulse[key], rtol=1e-9)
    vt = pulse["vt"]
    assert np.abs(vt[:, :, [0, -1]]).max() > 1e3  # the pulse reaches the sides
    np.testing.assert_allclose(vt[:, :, ::-1], -vt, atol=1e-9 * np.abs(vt).max())


def test_hydro_2d_finds_neighbours_whatever_the_order_of_the_longitudes():
    """SURF stores a range that crosses 0 degrees in two parts, 0 upwards first."""
    lon = np.deg2rad(10.0) * (np.arange(9) - 4)
    shape = np.zeros(9)
    shape[[2, 3, 4]] = [0.5, 1.0, 0.5]
    in_order = _solve_wedge(lon, shape)

    stored = np.argsort(lon % (2 * np.pi))
    reordered = _solve_wedge((lon % (2 * np.pi))[stored], shape[stored])
    for key in ("v", "rho", "T", "vt"):
        np.testing.assert_array_equal(reordered[key], in_order[key][:, :, stored])


def test_hydro_2d_limited_longitudes_match_all_longitudes_away_from_the_sides():
    """The open sides only affect the solution close to them."""
    settings = {**HYDRO_2D, "nlon": 64, "v_boundary": V_BOUNDARY[::2]}
    full = _model(**settings)
    full.solve(make_cmes())
    wedge = _model(lon_start=270 * u.deg, lon_stop=90 * u.deg, **settings)
    wedge.solve(make_cmes())
    assert wedge.nlon == 32

    # Longitudes within 45 degrees of Earth, and so at least 45 degrees from a side
    inner = np.cos(wedge.lon.value) > np.cos(np.deg2rad(45))
    match = np.array([np.argmin(np.abs(full.lon - lon)) for lon in wedge.lon[inner]])
    for name, rtol in (("v_grid", 1e-3), ("rho_grid", 5e-3), ("temp_grid", 5e-3)):
        np.testing.assert_allclose(
            getattr(wedge, name).value[:, :, inner],
            getattr(full, name).value[:, :, match],
            rtol=rtol,
        )
    np.testing.assert_allclose(
        wedge.vt_grid.value[:, :, inner],
        full.vt_grid.value[:, :, match],
        atol=1e-3 * np.abs(full.vt_grid.value).max(),
    )
    np.testing.assert_allclose(
        wedge.cmes[0].compute_arrival_at_body("EARTH")["t_transit"].to_value(u.s),
        full.cmes[0].compute_arrival_at_body("EARTH")["t_transit"].to_value(u.s),
        rtol=1e-5,
    )


def test_hydro_2d_leaves_no_noise_behind_a_cme_shock():
    """The plasma behind a CME's shock varies smoothly from one longitude to the next.

    The shock lies along the faces between longitudes. The HLLC flux through those
    faces would let the differences between neighbouring longitudes grow there.
    """
    model = _model(
        solver="hydro-2d",
        frame="sidereal",
        lon_start=315 * u.deg,
        lon_stop=45 * u.deg,
        track_cmes=False,
    )
    model.solve(make_cmes()[:1])

    # Longitudes in order across the CME, 1.6 days after its launch
    order = np.argsort((model.lon.value + np.pi) % (2 * np.pi) - np.pi)
    v = model.v_grid.value[np.argmin(np.abs(model.time_out - 2 * u.day))][:, order]
    steps = []
    for j in range(model.nlon // 4, 3 * model.nlon // 4):
        front = np.flatnonzero(v[:, j] > 650)[-1]
        behind = slice(front - 10, front - 2)
        steps.append(v[behind, j - 1] - 2 * v[behind, j] + v[behind, j + 1])
    # Differences between neighbours of a few km/s, against tens of km/s of noise
    assert np.sqrt(np.mean(np.square(steps)) / 6) < 8


def _solve_plane_tracers(shape, tracers_2d):
    """Run the 2D solver with a tracer on each longitude, injected at the pulse's peak."""
    r, t_out, v_bc, rho_bc, T_bc, bc_times = _pulse_inputs(shape)
    group = ({"cme_0_leading": 1}, {"cme_0_leading": [86400.0]}, None, None)
    result = ss.CompressibleSolver2D(r, len(shape), cfl=0.7).solve(
        t_out,
        v_bc,
        rho_bc,
        T_bc,
        bc_times,
        tracers=[group] * len(shape),
        particle_step_times=bc_times,
        tracers_2d=tracers_2d,
    )
    tracks = [lon["groups"]["cme_0_leading"] for lon in result["particles"]]
    return result, tracks


def test_hydro_3d_tracers_move_as_those_of_the_2d_solver_on_a_thin_band():
    """A thin band about the equator carries its tracers as the plane does."""
    shape = np.zeros(12)
    shape[[4, 5, 6]] = [0.5, 1.0, 0.5]
    _, plane = _solve_plane_tracers(shape, tracers_2d=False)
    r, t_out, v_bc, rho_bc, T_bc, bc_times = _pulse_inputs(shape)
    group = ({"cme_0_leading": 1}, {"cme_0_leading": [86400.0]}, None, None)
    band = ss.CompressibleSolver3D(r, np.radians([-0.5, 0.5]), 12, cfl=0.7).solve(
        t_out,
        v_bc[:, None, :],
        rho_bc[:, None, :],
        T_bc[:, None, :],
        bc_times,
        tracers=[[group] * 12],
        particle_step_times=bc_times,
    )
    volume = [column["groups"]["cme_0_leading"] for column in band["particles"][0]]
    for j in range(12):
        assert np.isfinite(volume[j]["r"]).any()
        np.testing.assert_allclose(volume[j]["t"], plane[j]["t"])
        np.testing.assert_allclose(volume[j]["r"], plane[j]["r"], rtol=1e-3)


def test_hydro_2d_tracers_can_move_in_longitude_with_the_plasma():
    """Tracers moving through the plane are pushed away from a pulse, evenly."""
    shape = np.zeros(12)
    shape[[4, 5, 6]] = [0.5, 1.0, 0.5]
    fixed_run, fixed = _solve_plane_tracers(shape, tracers_2d=False)
    moving_run, moving = _solve_plane_tracers(shape, tracers_2d=True)

    # Tracers do not change the plasma, and by default they keep to their longitude
    for key in ("v", "rho", "T", "vt"):
        np.testing.assert_array_equal(moving_run[key], fixed_run[key])
    assert all("lon" not in track for track in fixed)

    home = np.deg2rad(30.0) * (np.arange(12) + 0.5)
    drift = np.array([track["lon"][0, -1] for track in moving]) - home
    assert abs(drift[5]) < 1e-9  # the middle of the pulse
    assert drift[6] > np.deg2rad(1.0)
    assert drift[7] > np.deg2rad(0.5)
    mirror = (10 - np.arange(12)) % 12  # reflection about longitude 5
    np.testing.assert_allclose(drift[mirror], -drift, atol=1e-9)


def test_hydro_2d_moving_tracers_match_fixed_ones_in_a_uniform_wind():
    """With no tangential flow, tracers stay on their longitude in either mode."""
    _, fixed = _solve_plane_tracers(np.ones(6), tracers_2d=False)
    _, moving = _solve_plane_tracers(np.ones(6), tracers_2d=True)
    home = np.deg2rad(60.0) * (np.arange(6) + 0.5)
    for j in range(6):
        np.testing.assert_allclose(moving[j]["r"], fixed[j]["r"], rtol=1e-12)
        np.testing.assert_allclose(moving[j]["lon"], home[j], rtol=0, atol=1e-12)


def test_tracers_2d_widen_the_cme_and_are_saved(tmp_path):
    """In a SURF run, moving tracers let the edges of a CME spread in longitude."""
    settings = {
        **HYDRO_2D,
        "nlon": 64,
        "v_boundary": V_BOUNDARY[::2],
        "b_boundary": B_BOUNDARY[::2],
    }
    fixed = _model(**settings)
    fixed.solve(make_cmes(), streak_carr=STREAK_CARR)
    moving = _model(tracers_2d=True, **settings)
    moving.solve(make_cmes(), streak_carr=STREAK_CARR)

    np.testing.assert_array_equal(moving.v_grid.value, fixed.v_grid.value)
    assert not hasattr(fixed, "cme_particles_lon")

    # Every tracer radius has a longitude
    for lon, radius in (
        (moving.cme_particles_lon, moving.cme_particles_r),
        (moving.hcs_particles_lon, moving.hcs_particles_r[:, :, 0, :]),
        (moving.streak_particles_lon, moving.streak_particles_r),
    ):
        np.testing.assert_array_equal(np.isnan(lon.value), np.isnan(radius.value))

    def front_width(model):
        coords = model.cmes[0].coords[np.argmin(np.abs(model.time_out - 1.5 * u.day))]
        return np.ptp(coords["lon"][coords["front_id"] == 1])

    assert front_width(moving) > front_width(fixed) + 1 * u.deg

    moving._data_dir_ = str(
        tmp_path
    )  # keep the test output out of the user data folder
    loaded, _ = s.load_SURF_run(moving.save(tag="tracers"))
    assert loaded.tracers_2d
    for name in ("cme_particles_lon", "hcs_particles_lon", "streak_particles_lon"):
        np.testing.assert_array_equal(
            getattr(loaded, name).value, getattr(moving, name).value
        )


def test_tracers_2d_needs_the_2d_solver_and_a_single_solve():
    with pytest.raises(ValueError, match="tracers_2d"):
        _model(solver="hydro", lon_out=0 * u.deg, tracers_2d=True)
    model = _model(tracers_2d=True, **HYDRO_2D)
    with pytest.raises(ValueError, match="tracers_2d"):
        s.solve_chunked(model, [], chunk_simtime=1 * u.day, verbose=False)


@pytest.mark.parametrize(
    "settings",
    [
        {"frame": "synodic"},
        {"lon_out": 0 * u.deg},
        {"latitude": 10 * u.deg},
    ],
    ids=["synodic-frame", "single-longitude", "off-equator"],
)
def test_hydro_2d_rejects_configurations_it_does_not_support(settings):
    with pytest.raises(ValueError, match="hydro-2d"):
        _model(**{**HYDRO_2D, **settings})


# ----------------------------------------------------------------------------
# Verification of the 3D (radius, longitude, latitude) hydro solver
# ----------------------------------------------------------------------------


def _solve_volume(shape, lat_edges, lon=None, dphi=None):
    """Run the 3D solver for a boundary pulse of the given shape in latitude and longitude."""
    shape = np.asarray(shape, dtype=float)
    r, t_out, *boundary, bc_times = _pulse_inputs(shape.ravel())
    boundary = [samples.reshape(-1, *shape.shape) for samples in boundary]
    solver = ss.CompressibleSolver3D(
        r, lat_edges, shape.shape[1], cfl=0.7, lon=lon, dphi=dphi
    )
    return solver.solve(t_out, *boundary, bc_times)


def test_hydro_3d_with_one_column_matches_the_1d_solver():
    """A single column has no neighbours, leaving the 1D solver's equations."""
    r, t_out, v_bc, rho_bc, T_bc, bc_times = _pulse_inputs([1.0])
    volume = _solve_volume([[1.0]], np.deg2rad([20.0, 30.0]))
    radial = ss.CompressibleSolver(r, cfl=0.7, time_integration="rk2").solve(
        t_out, v_bc[:, 0], rho_bc[:, 0], T_bc[:, 0], bc_times=bc_times
    )
    for key in ("v", "rho", "T"):
        np.testing.assert_allclose(volume[key][0, :, :, 0], radial[key], rtol=1e-9)
    assert not volume["vt"].any()
    assert not volume["vn"].any()


def test_hydro_3d_with_one_thin_latitude_matches_the_2d_solver():
    """A thin band of latitude on the equator leaves the 2D solver's equations."""
    shape = np.zeros(12)
    shape[[4, 5, 6]] = [0.5, 1.0, 0.5]
    volume = _solve_volume([shape], np.array([-1e-4, 1e-4]))
    plane = _solve_plane(shape)
    for key in ("v", "rho", "T"):
        np.testing.assert_allclose(volume[key][0], plane[key], rtol=1e-7)
    np.testing.assert_allclose(
        volume["vt"][0], plane["vt"], rtol=0, atol=1e-7 * np.abs(plane["vt"]).max()
    )
    assert not volume["vn"].any()


def test_hydro_3d_uniform_boundary_stays_radial():
    """With no structure in the boundary there is no flow between columns."""
    lat_edges = np.arcsin(np.linspace(-0.2, 0.7, 7))
    lon = 0.1 * np.arange(5)
    volume = _solve_volume(np.ones((6, 5)), lat_edges, lon=lon, dphi=0.1)
    assert not volume["vt"].any()
    assert not volume["vn"].any()
    for key in ("v", "rho", "T"):
        assert np.ptp(volume[key], axis=(0, 3)).max() == 0


def _step_volume(solver, rho, v, p, vt, vn, dt):
    """Take one Euler step of the 3D solver from the given state.

    Returns the conserved states before and after the step, and the radial fluxes.
    """
    r, gamma = solver.r, solver.gamma
    nlon, nlat, nr = rho.shape
    U = np.empty((nlon, nlat, nr, 5))
    U[..., 0] = rho
    U[..., 1] = rho * v
    U[..., 2] = p / (gamma - 1) + 0.5 * rho * (v**2 + vt**2 + vn**2)
    U[..., 3] = rho * r * solver.cos_lat[:, None] * vt
    U[..., 4] = rho * r * vn
    U_new = np.empty_like(U)
    q = np.empty_like(U)
    ss._primitives_3d(U, r, solver.cos_lat, gamma, q)
    flux_r = np.empty((nlon, nlat, nr + 1, 5))
    ss._step_euler_3d(
        U,
        U_new,
        q[:, :, 0, :3].copy(),
        r,
        solver.r_int,
        solver.A,
        solver.V,
        solver.dphi,
        solver.cos_lat,
        solver.cos_face,
        solver.dsin,
        solver.dlat,
        dt,
        gamma,
        True,
        solver.left,
        solver.right,
        solver.below,
        solver.above,
        q,
        np.zeros((nlon, nlat, nr), dtype=bool),
        flux_r,
        np.zeros((nlat, nr, 2 * nlon, 5)),
        np.zeros((nlon, nr, 2 * nlat, 5)),
    )
    return U, U_new, flux_r


def test_hydro_3d_step_conserves_mass_energy_and_angular_momentum():
    """These change only by what crosses the inner and outer radial boundaries."""
    rng = np.random.default_rng(2)
    r = np.arange(30.0, 70.1, 1.5) * 6.957e8
    nlon, nlat, nr = 8, 6, r.size
    solver = ss.CompressibleSolver3D(
        r, np.arcsin(np.linspace(-0.3, 0.6, nlat + 1)), nlon
    )

    def noisy(scale):
        return scale * rng.standard_normal((nlon, nlat, nr))

    rho = 5e-19 * (r[0] / r) ** 2 * (1 + noisy(0.1))
    v = 4e5 * (1 + noisy(0.1))
    p = rho * ss.K_B_SI * 1e6 * (1 + noisy(0.1)) / ss.M_P_SI
    vt = noisy(3e4)
    vn = noisy(3e4)
    # Nothing crosses an open side whose cells have no flow in latitude
    vn[:, [0, -1]] = 0
    dt = 50.0
    U, U_new, flux_r = _step_volume(solver, rho, v, p, vt, vn, dt)

    # Cell 0 holds the boundary state, so the budget is for the cells beyond it. A
    # cell's share of its shell is its width in the sine of latitude. Angular momentum
    # crosses a radial face with the lever arm of that face.
    share = solver.dsin[:, None]
    arm = solver.r_int * solver.cos_lat[:, None]
    for k, lever in ((0, 1.0), (2, 1.0), (3, arm)):
        through = solver.A * lever * share * flux_r[..., k]
        gained = (
            (U_new[:, :, 1:, k] - U[:, :, 1:, k]) * share * solver.V[1:]
        ).sum() / dt
        np.testing.assert_allclose(
            gained,
            (through[..., 1] - through[..., nr]).sum(),
            rtol=0,
            atol=1e-11 * nlon * nlat * np.abs(through).max(),
        )


def test_hydro_3d_rotation_about_another_axis_moves_in_straight_lines():
    """The geometric terms of the equations hold for a flow that has no special axis.

    Plasma at uniform pressure that rotates as a solid body has no forces on it. For an
    axis in the equatorial plane, this sets how all three of the momenta change.
    """
    r = np.arange(40.0, 60.1, 1.5) * 6.957e8
    n, width, omega = 8, 0.05, 1.4e-6
    lat_edges = np.arcsin(0.3 + (np.arange(n + 1) - n / 2) * width)
    lon = 0.5 + np.arange(n) * width
    solver = ss.CompressibleSolver3D(r, lat_edges, n, lon=lon, dphi=width)
    lat = 0.5 * (lat_edges[1:] + lat_edges[:-1])
    lon, lat, radius = np.meshgrid(lon, lat, r, indexing="ij")
    rho = np.full(radius.shape, 5e-20)
    p = rho * ss.K_B_SI * 1e6 / ss.M_P_SI
    # Rotation about the axis through longitude 0 on the equator
    vt = -omega * radius * np.sin(lat) * np.cos(lon)
    vn = omega * radius * np.sin(lon)
    U, U_new, _ = _step_volume(solver, rho, np.zeros_like(rho), p, vt, vn, dt=1.0)

    # With each parcel in a straight line, the velocity at a fixed place changes at
    # omega**2 times the distance from the axis, directed away from the axis
    rate = rho * omega**2 * radius
    expected = (
        (1, rate * (np.cos(lat) ** 2 * np.sin(lon) ** 2 + np.sin(lat) ** 2)),
        (3, rate * np.cos(lat) * np.sin(lon) * np.cos(lon) * radius * np.cos(lat)),
        (4, rate * np.sin(lat) * np.cos(lat) * np.cos(lon) ** 2 * radius),
    )
    inside = (slice(2, -2), slice(2, -2), slice(3, -2))  # away from the boundaries
    for k, change in expected:
        np.testing.assert_allclose(
            (U_new - U)[..., k][inside],
            change[inside],
            rtol=0,
            atol=1e-3 * np.abs(change).max(),
        )
    # The density and energy stay as they are
    for k, size in ((0, rho * omega), (2, rho * omega**3 * radius**2)):
        assert np.abs((U_new - U)[..., k][inside]).max() < 3e-3 * size.max()


def test_hydro_3d_pulse_spreads_alike_into_latitude_and_longitude():
    """A pulse on the equator drives flow away from itself in every direction."""
    # Cells of equal width in longitude and in the sine of latitude are alike near
    # the equator
    n, width = 9, 0.1
    lat_edges = np.arcsin((np.arange(n + 1) - n / 2) * width)
    lon = (np.arange(n) - 4) * width
    shape = np.zeros((n, n))
    shape[4, 4] = 1.0
    pulse = _solve_volume(shape, lat_edges, lon=lon, dphi=width)
    vt, vn = pulse["vt"], pulse["vn"]

    # Mirror symmetry about the equator and about the central longitude
    for key in ("v", "rho", "T"):
        np.testing.assert_allclose(pulse[key][::-1], pulse[key], rtol=1e-9)
        np.testing.assert_allclose(pulse[key][..., ::-1], pulse[key], rtol=1e-9)
    np.testing.assert_allclose(vn[::-1], -vn, atol=1e-9 * np.abs(vn).max())
    np.testing.assert_allclose(vt[..., ::-1], -vt, atol=1e-9 * np.abs(vt).max())

    # The columns beside the pulse have a quiet boundary, but plasma is pushed into them
    north, south = vn[5, :, :, 4], vn[3, :, :, 4]
    east, west = vt[4, :, :, 5], vt[4, :, :, 3]
    assert north.max() > 5e4
    assert south.min() < -5e4
    assert east.max() > 5e4
    assert west.min() < -5e4
    np.testing.assert_allclose(north, east, rtol=0, atol=0.02 * east.max())


def _surf3d(**kwargs):
    """Return a small SURF3d model of a wedge about Earth and the equator."""
    map_lat = np.linspace(-np.pi / 2, np.pi / 2, 19) * u.rad
    map_lon = np.linspace(0, 2 * np.pi, 37) * u.rad
    settings = {
        "v_map": np.full((map_lat.size, map_lon.size), 400.0) * (u.km / u.s),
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
        "track_cmes": False,
    }
    settings.update(kwargs)
    return s.SURF3d(**settings)


def _latitude_stack(model, name):
    """Return a grid of every latitude of a SURF3d model, as one array."""
    return np.stack([getattr(plane, name).value for plane in model.SURFlat])


def test_surf3d_hydro_3d_uniform_wind_matches_hydro():
    """With no structure in the boundary, every latitude is the 1D solution."""
    volume = _surf3d(solver="hydro-3d")
    volume.solve([])
    radial = _surf3d(solver="hydro")
    radial.solve([])

    assert volume.nlat > 5
    assert not _latitude_stack(volume, "vt_grid").any()
    assert not _latitude_stack(volume, "vn_grid").any()
    # The two solvers take different time steps, so they agree as far as the spin-up
    # has settled to the steady wind
    for name in ("v_grid", "rho_grid", "temp_grid"):
        np.testing.assert_allclose(
            _latitude_stack(volume, name), _latitude_stack(radial, name), rtol=1e-6
        )


def test_surf3d_hydro_3d_tracks_the_hcs_and_streaklines_as_hydro_does():
    """In a uniform wind, the tracers of each column move as those of the radial solver."""
    map_lon = np.linspace(0, 2 * np.pi, 37)
    b_map = np.ones((19, 1)) * np.sign(np.sin(4 * map_lon + 0.1))[None, :]
    streaks = np.radians([30.0, 200.0]) * u.rad
    volume = _surf3d(solver="hydro-3d", b_map=b_map)
    volume.solve([], streak_carr=streaks)
    radial = _surf3d(solver="hydro", b_map=b_map)
    radial.solve([], streak_carr=streaks)

    assert all(model.track_b and model.track_streak for model in volume.SURFlat)
    for name in ("hcs_particles_r", "streak_particles_r", "b_grid"):
        stacks = [
            np.stack([u.Quantity(getattr(m, name)).value for m in model.SURFlat])
            for model in (volume, radial)
        ]
        assert np.isfinite(stacks[1]).any()
        np.testing.assert_allclose(*stacks, rtol=1e-5)


def test_surf3d_meridional_hydro_2d_without_latitude_structure_matches_hydro():
    """The meridional plane is the radial solution at its longitude, with no structure
    in latitude, and spreads a CME in latitude."""
    map_lon = np.linspace(0, 2 * np.pi, 37)
    v_map = (400.0 + 100 * np.sin(map_lon)) * np.ones((19, 1)) * (u.km / u.s)
    cme = s.ConeCME(
        t_launch=0.1 * u.day,
        width=40 * u.deg,
        v=1000 * (u.km / u.s),
        thickness=5 * u.solRad,
    )
    settings = {"v_map": v_map, "lon_out": 10 * u.deg, "lon_start": np.nan * u.rad}
    plane = _surf3d(solver="hydro-2d", **settings)
    plane.solve([])
    settings.pop("v_map")
    radial = _model(
        v_boundary=v_map[9],
        solver="hydro",
        frame="sidereal",
        nlon=32,
        r_min=21.5 * u.solRad,
        r_max=100 * u.solRad,
        simtime=1 * u.day,
        dt_scale=8,
        track_cmes=False,
        **settings,
    )
    radial.solve([])
    assert plane.SURFlat[0].nlon == 1
    assert not _latitude_stack(plane, "vn_grid").any()
    for row in plane.SURFlat:
        np.testing.assert_allclose(row.v_grid.value, radial.v_grid.value, rtol=1e-2)
        np.testing.assert_allclose(row.rho_grid.value, radial.rho_grid.value, rtol=3e-2)

    plane.solve([cme])
    vn = _latitude_stack(plane, "vn_grid")
    assert vn[-1].max() > 20 and vn[0].min() < -20
    with pytest.raises(ValueError, match="lon_out"):
        _surf3d(solver="hydro-2d")


def test_surf3d_hydro_3d_spreads_a_cme_in_latitude(tmp_path):
    """A CME pushes plasma into latitudes that it does not reach at the boundary."""
    cme = s.ConeCME(
        t_launch=0.1 * u.day,
        longitude=0 * u.deg,
        latitude=0 * u.deg,
        width=30 * u.deg,
        v=1000 * (u.km / u.s),
        thickness=5 * u.solRad,
    )
    volume = _surf3d(solver="hydro-3d", track_cmes=True)
    volume.solve([cme])
    radial = _surf3d(solver="hydro")
    radial.solve([cme])
    quiet = _surf3d(solver="hydro")
    quiet.solve([])

    # The CME is added to the boundary, and tracked by tracers that move out along
    # the columns that it passes through, and only those
    assert volume.track_cmes
    assert len(volume.SURFlat[0].cmes) == 1
    tracers = _latitude_stack(volume, "cme_particles_r")
    assert tracers.shape[1] == 1
    edge = np.flatnonzero(volume.lat > 15 * u.deg)[0]
    assert np.isfinite(tracers[volume.nlat // 2]).any()
    assert not np.isfinite(tracers[edge]).any()
    np.testing.assert_allclose(tracers[::-1], tracers, rtol=1e-9)

    # The CME on the equator gives a solution that is mirrored about the equator
    v, vt, vn = (
        _latitude_stack(volume, name) for name in ("v_grid", "vt_grid", "vn_grid")
    )
    np.testing.assert_allclose(v[::-1], v, rtol=1e-9)
    np.testing.assert_allclose(vt[::-1], vt, atol=1e-9 * np.abs(vt).max())
    np.testing.assert_allclose(vn[::-1], -vn, atol=1e-9 * np.abs(vn).max())

    # Beyond the edge of the CME, the 1D solvers see no CME, but the 3D solver does
    outside = np.flatnonzero(volume.lat > 15 * u.deg)[0]
    v_radial = radial.SURFlat[outside].v_grid.value
    np.testing.assert_array_equal(v_radial, quiet.SURFlat[outside].v_grid.value)
    assert np.abs(v[outside] - v_radial).max() > 50
    assert vn[outside].max() > 30
    assert vn[volume.nlat - 1 - outside].min() < -30

    # One latitude of the run can be saved and loaded
    plane = volume.SURFlat[outside]
    plane._data_dir_ = str(tmp_path)  # keep the test output out of the user data folder
    loaded, _ = s.load_SURF_run(plane.save(tag="volume"))
    for name in ("v_grid", "rho_grid", "temp_grid", "vt_grid", "vn_grid"):
        np.testing.assert_array_equal(
            getattr(loaded, name).value, getattr(plane, name).value
        )


def test_hydro_3d_rejects_configurations_it_does_not_support():
    with pytest.raises(ValueError, match="hydro-3d"):
        _surf3d(solver="hydro-3d", frame="synodic")
    with pytest.raises(ValueError, match="poles"):
        _surf3d(solver="hydro-3d", latitude_max=90 * u.deg)
    # One latitude of the 3D solver cannot be solved by itself
    model = _model(solver="hydro-3d", frame="sidereal")
    with pytest.raises(ValueError, match="SURF3d"):
        model.solve([])


# ----------------------------------------------------------------------------
# Tests for specific fixes
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "solver, v, profile, warns",
    [
        ("hydro", 2500, "square", True),
        ("hydro", 2500, "sinusoidal", False),
        ("hydro", 1500, "square", False),
        ("huxt", 2500, "square", False),
    ],
)
def test_fast_square_cmes_warn_in_the_compressible_solvers(solver, v, profile, warns):
    model = _model(solver=solver, lon_out=0 * u.deg)
    cme = s.ConeCME(
        t_launch=0.5 * u.day,
        longitude=0 * u.deg,
        latitude=0 * u.deg,
        width=60 * u.deg,
        v=v * (u.km / u.s),
        thickness=5 * u.solRad,
        profile_type=profile,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._prepare_cmes([cme])
    assert any("near-vacuum" in str(w.message) for w in caught) == warns


@pytest.mark.parametrize("frame", ["synodic", "sidereal"])
def test_cme_arrival_accepts_single_values_and_any_angle_unit(frame):
    model = _model(lon_start=300 * u.deg, lon_stop=60 * u.deg, frame=frame)
    model.solve(make_cmes()[:1])
    cme = model.cmes[0]
    n_times = model.nt_out
    radius = 215 * u.solRad
    expected = cme.compute_arrival_at_location(
        np.full(n_times, np.deg2rad(10.0)) * u.rad,
        np.full(n_times, radius.value) * radius.unit,
    )
    assert expected["hit"]
    if frame == "synodic":
        assert u.isclose(expected["lon"], 10 * u.deg)

    for longitude in (
        10 * u.deg,
        np.deg2rad(10.0) * u.rad,
        np.full(n_times, 10.0) * u.deg,
    ):
        stats = cme.compute_arrival_at_location(longitude, radius)
        assert stats["hit"]
        assert u.isclose(stats["t_transit"], expected["t_transit"], rtol=1e-12)
        assert u.isclose(stats["lon"], expected["lon"], rtol=1e-12)

    with pytest.raises(ValueError):
        cme.compute_arrival_at_location(np.zeros(3) * u.rad, radius)


def test_zerototwopi_is_shared_and_handles_units():
    assert sin.zerototwopi is s.zerototwopi
    assert sa.zerototwopi is s.zerototwopi

    wrapped = s.zerototwopi(np.array([-90.0, 450.0]) * u.deg)
    assert wrapped.unit == u.rad
    np.testing.assert_allclose(wrapped.to_value(u.deg), [270.0, 90.0])

    plain = s.zerototwopi(np.array([-np.pi / 2, 5 * np.pi / 2]))
    assert not isinstance(plain, u.Quantity)
    np.testing.assert_allclose(plain, [3 * np.pi / 2, np.pi / 2])


def test_streaklines_are_the_same_in_degrees_and_radians():
    def run(streak_carr):
        model = _model(lon_start=300 * u.deg, lon_stop=60 * u.deg)
        model.solve([], streak_carr=streak_carr)
        return model.streak_particles_r.value

    np.testing.assert_allclose(
        run(np.array([30.0, 150.0]) * u.deg),
        run(np.deg2rad([30.0, 150.0]) * u.rad),
        rtol=1e-12,
    )


def test_solve_clears_all_restart_state():
    model = _model(lon_start=330 * u.deg, lon_stop=30 * u.deg)
    model.solve([])
    model.set_initial_state(model.get_final_state())
    # Stand-in HCS and streakline restart state, as this run tracks neither
    model._hcs_r_init, model._hcs_count_init, model._streak_r_init = {}, {}, {}
    assert model._v_init is not None

    model.solve([])
    for attr in (
        "_v_init",
        "_rho_init",
        "_temp_init",
        "_cme_r_init",
        "_cme_v_init",
        "_hcs_r_init",
        "_hcs_count_init",
        "_streak_r_init",
        "_mhd_init",
        "_vt_init",
    ):
        assert getattr(model, attr) is None, attr


def test_cone_cme_works_without_an_installed_package(monkeypatch):
    def not_installed(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    assert s.get_version() == "unknown"
    assert s.ConeCME().__version__ == "unknown"


def test_setup_dirs_does_not_need_optional_data_folders(monkeypatch):
    isdir = os.path.isdir
    monkeypatch.setattr(
        os.path,
        "isdir",
        lambda path: (
            False
            if os.fspath(path).endswith(("example_inputs", "insitu"))
            else isdir(path)
        ),
    )
    dirs = s._setup_dirs_()
    assert os.path.isfile(dirs["ephemeris"])
