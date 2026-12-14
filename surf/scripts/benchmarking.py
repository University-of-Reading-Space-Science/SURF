"""Time compiled SURF solves on one CPU: a 5-day run with one CME and no tracking.

Runs the huxt, hydro and mhd solvers in 1D (one longitude) and 2D (all 128
longitudes). Each case gets one warm-up solve, so Numba compilation is not
counted, and then NREP timed solves. Model construction is not timed.

Usage:
    python time_surf_solvers.py                 # uses the installed surf package
    python time_surf_solvers.py path/to/SURF    # uses the repo at that path
"""
import os

# Restrict everything to one thread. This must happen before numpy/numba load.
for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import sys
import time
import warnings

import numpy as np
import astropy.units as u

if len(sys.argv) > 1:
    sys.path.insert(0, os.path.abspath(sys.argv[1]))
import surf.surf as s

SOLVERS = ("huxt", "hydro", "mhd")
DIMS = ("1d", "2d")
NREP = 3

NLON = 128
_LONS = np.linspace(0, 2 * np.pi, NLON, endpoint=False)
V_BOUNDARY = (430 + 110 * np.sin(_LONS) + 40 * np.cos(3 * _LONS)) * (u.km / u.s)
MHD_BOUNDARY = {"br": 10 * u.nT, "bt": -20 * u.nT, "bn": 5 * u.nT}


def make_cmes():
    return [s.ConeCME(t_launch=0.5 * u.day, longitude=0 * u.deg, latitude=0 * u.deg,
                      width=60 * u.deg, v=1000 * (u.km / u.s), thickness=5 * u.solRad)]


def build(solver, dim):
    kwargs = dict(v_boundary=V_BOUNDARY, cr_num=2080, cr_lon_init=180 * u.deg,
                  simtime=5 * u.day, solver=solver, track_cmes=False, parallel=False)
    if dim == "1d":
        kwargs["lon_out"] = 0 * u.deg
    if solver == "mhd":
        kwargs["mhd_boundary"] = MHD_BOUNDARY
    return s.SURF(**kwargs)


def time_case(solver, dim):
    build(solver, dim).solve(make_cmes())  # warm-up: compiles and caches
    times = []
    for _ in range(NREP):
        model = build(solver, dim)
        t0 = time.perf_counter()
        model.solve(make_cmes())
        times.append(time.perf_counter() - t0)
    return np.min(times), np.median(times)


def main():
    warnings.simplefilter("ignore")
    print(f"{'solver':<8}{'dim':<5}{'best [s]':>10}{'median [s]':>12}")
    for dim in DIMS:
        for solver in SOLVERS:
            best, median = time_case(solver, dim)
            print(f"{solver:<8}{dim:<5}{best:>10.3f}{median:>12.3f}", flush=True)


if __name__ == "__main__":
    main()