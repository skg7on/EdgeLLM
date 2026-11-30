# Metallib negative control

- **Command:** run the installed `edgellm-mlx-smoke` with
  `prefix/lib/mlx.metallib` temporarily renamed, then restore it.
- **Expected:** nonzero exit with a metallib load error.
- **Observed:** exit `1`; stderr reported a metallib load failure.
- **Status:** `PASS` — a passing smoke therefore used the installed metallib,
  not an incidental fallback.
- **Reproduce:** this check is part of `T-M0-01.installed`; the configure,
  build, and test commands are recorded in `../environment.json` and
  `../README.md`.
