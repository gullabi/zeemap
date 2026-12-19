# Changelog

All user-visible changes to zeemap. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [semantic versioning](https://semver.org/) (before 1.0, a minor version can change configuration keys
or output formats).

## Unreleased

- New command `zeemap map <config> -o <dir> [--modes FILE [--mode ID]]` (CLI-5, V7l): the surface field of the
  configuration's parameter values or of a fit's mode, from the field model alone (no library or data is loaded):
  `map.dat` (|B|, B_r and the field on a 2-degree latitude-longitude grid, with n . p per phase), `map.json`, and,
  when matplotlib can be imported (optional extra: `pip install "zeemap[plot]"`), `map.png`: |B| in a Hammer
  projection with the magnetic equator and each phase's sub-observer point and limb, and the visible disc per phase
  in |B| and cos psi. `--mode` defaults to 1, the best mode.

- Faster likelihood on mu-grid libraries (#17): with unfactored records (float32, or float64 that `factor_records`
  refuses, as for most real libraries) and few rows per call, the node-weight likelihood multiplies the weights over
  the weighted nodes only (a numba loop) instead of the contiguous node range, which with mu outermost is mostly rows
  of zero weight. Results are the same sum in another order (1e-12 relative or better). On one core and a synthetic
  6-mu library (61 302 nodes x 3 208 columns) with the node weights of a 5 000- and an 80 000-patch harm4 disc at
  50-650 MG, one row costs 27-43 ms instead of 136-140 ms (rank 4 in mu: 30 ms instead of 67-97 ms; float32 records
  with rank 4: 27 ms instead of 151 ms, so float32 is no longer slower than float64 there). Above `NODE_LOOP_FACTOR`
  (rows x weighted nodes > 6 x node range, ~16 rows with rank 4) the range product is kept, which is faster there.
- Releases are tagged and published by CI when a new version reaches `main` (CONTRIBUTING.md, "Releasing").
- `fit --mcmc` no longer aborts when no walker can start near a mode (one the search polished too far outside the prior
  `[search.starts]`): that mode gets no MCMC, the reason goes to `intervals.json` (`no_mcmc`) and `report.txt`, and
  the other modes are sampled (#3). Modes the MCMC could start before are sampled as before.
- `fit --resume` / `--from` no longer refuses a run whose `$ZEEMAP_DATA` moved (another machine, a copied data root)
  when the files are the same: the guard and the checkpoint keys compare paths as written relative to `$ZEEMAP_DATA`
  (#2). Checkpoints written by earlier versions are not resumed by this one (the code version differs anyway).
- A resume no longer reuses a systematics refit of an alternative library whose files changed: the checkpoint key now
  reads the bytes of each `systematics.library_alternatives` entry resolved against `$ZEEMAP_DATA` (it looked in the
  current directory).
- `fit --mcmc-evals` with a budget shorter than the burn-in no longer stops the fit with an `IndexError`: the mode is
  reported "not converged" with every quantity flagged (#13). A budget that allows no step after placing the walkers
  gives that mode no MCMC and the reason (`no_mcmc`), and the fit goes on (it stopped with a `RuntimeError`).
- `report.txt` and the log print the autocorrelation time of a chain shorter than 50 tau as a lower estimate, not
  as a measured value (#9: a short chain underestimates tau; one much shorter than its correlation time reads about
  steps / 13 whatever the true tau, as on the dqo fits of #9).

- The forward model's setup holds the records once: library slices are read as memory maps and converted to float64
  a few rows at a time, and a record set that cannot be factored is refused from its Gram matrix without the SVD
  (#18). Results are unchanged to rounding (the blocked build changes unfactored records by ~1 ulp, ~1e-13
  relative after factoring); on the 3-mu synthetic library the record build's peak falls from 157 MB to 60 MB.
- New opt-in settings for large libraries (#18; defaults unchanged): `model.records_dtype = "float32"` stores the
  records in float32 and sums every product in float64 (half the memory); `model.mu_rank = k` keeps a rank-k basis
  in mu for a mu-grid library (memory and product cost x k / NMU) and writes its truncation error to
  `diagnostics.json` (`mu_rank_error`).

## 0.1.0 - 2026-11-08

The first public version.

- **Forward model:** Fibonacci surface grids; field models `dqo` (offset dipole + quadrupole + octupole)
  and `harm4` (centred spherical harmonics up to l = 4); library lookup with interpolation in B, psi and Teff; mu-grid
  libraries; instrumental broadening, wavelength shifts, limb darkening.
- **Likelihood:** plain chi2, or the full likelihood with a correlated-noise kernel fitted per object and a
  marginalised Legendre continuum on I.
- **Search:** many starts, local optimisation, restart rounds, modes grouped into families joined by low-cost paths;
  per-stage checkpoints with `zeemap fit --resume` and `--from DIR`.
- **Uncertainty:** profile likelihoods per family, MCMC inside each mode (`--mcmc`), run-time convergence checks,
  refits with changed assumptions (systematics) reported apart from the error bars.
- **Commands:** `fit`, `eval`, `inject`.
- **Tests:** more than 450 tier-1 checks on synthetic data, run on every push and pull request. Of the checks on real
  libraries (tiers 2 and 3) only the speed check V12 is built so far.
- Checkpoints are loaded with a restricted unpickler that accepts only zeemap's checkpoint classes and numpy arrays
  (SECURITY.md).
