#SURF changelog.

Unreleased

Changes

- Removed the `onnxruntime` dependency, which had no wheels for Intel Macs or macOS before 14. The in-situ CNN speed correction is now evaluated in numpy from weights in `CNN_model.npz`, giving the same results to within float32 rounding (< 0.001 km/s). The function is renamed `correct_inner_vlon_cnn`; `correct_inner_vlon_cnn_onnx` remains as an alias.
- The in-situ CNN speed correction now wraps around in longitude, rather than padding with zeros at 0/360 degrees. This removes an artefact, which can exceed 100 km/s when a fast stream lies near the edge, in the 5 cells nearest 0/360 degrees; the other cells are unchanged.
- The in-situ CNN speed correction no longer depends on Carrington longitude: its input and output scalings, fitted separately at each longitude in training, are now averaged over longitude. On backmapped OMNI profiles from 2018-2024 this changes the corrected speeds by 3.4 km/s RMS, with no mean bias.
- Added `cnn_legacy` (default False) to `omniSURF_forecast`, `omniSURF_reconstruction` and their STEREO-A versions, and `legacy` to `correct_inner_vlon_cnn`, to apply the CNN correction as in v1.1.0, with longitude-dependent scaling and zero padding.
- The radial `mhd` solver's default CFL number is now 0.5 rather than 0.35, so it runs about 1.3 times faster. With a 2500 km/s CME in a 500 nT radial field, the shock lies within one cell of its position at CFL 0.175, as at 0.35; at 0.7 it ran up to 7 cells ahead.
- The 2D hydro and MHD solvers now run in parallel, as the 3D solvers do, and the 3D hydro solver averages its RK2 stages in parallel; results are unchanged. On 4 threads the 2D solvers run about 3 times faster.
- The compressible solvers now warn when given a square-profile CME faster than 2000 km/s. When the inner boundary drops back to the ambient wind, such a CME leaves a near-vacuum behind it, in which the solvers give meaningless flow speeds (down to -2500 km/s for a 2500 km/s CME); `profile_type='sinusoidal'` avoids this. The `ConeCME` docstring notes this, and that the sinusoidal pulse carries 2/pi of the square pulse's excess mass and momentum.

V1.1.0

Breaking changes

- Python 3.14 or later is now required.
- Removed `model_time_grid()` and the unused `time` and `Nt` model attributes; use the model's unified time-grid handling instead.
- DONKI ICME processing no longer exposes the quality-flag option; shock removal can instead be limited to shocks associated with a CME (enabled by default).

Additions

- Added a fixed, reusable model time grid and a `spinup` option to run without spin-up; slow boundary speeds now issue a warning.
- Added regression and verification coverage for HUXt and hydro solvers, including CMEs, magnetic polarity, streaklines, time-dependent boundaries, chunked runs, persistence, and parallel execution. Test assets and scripts are included in the package.
- Improved SURFs_UP code generation so displayed code matches the executed run, and refined automatic forecast-date/model-start-date updates.
- Improved performance for CME particle tracking, polarity-grid and streakline setup, save/load, OMNI caching, observer lookup, and hydro time stepping.

Bug fixes

- Corrected a one-step time-grid offset and ensured chunked HUXt and hydro runs reproduce single-run results.
- Fixed CME particle tracking in chunked runs and made simultaneous CME boundary crossings consistently use the fastest CME's velocity, density, and temperature.
- Fixed CME arrival input handling, longitude wrapping and degree-unit handling; restored CME density, temperature, and profile type when loading saved runs; and cleared HCS/streakline restart state between solves.
- Strengthened validation and error reporting for boundary speeds, CME velocity units, invalid observer bodies, and plotting arguments.
- Made HDF5 input loading safer, deprecated pickle input files with a warning, and added network timeouts for remote data requests.
- Fixed ICME removal when no ICME is supplied, updated the default CME shape to square, allowed PredSci redirects, and replaced deprecated `np.fix` usage.