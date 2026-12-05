# Linux ARM64 evidence

**Status:** `NOT_RUN`

**Reason:** PR/Linux ARM64 CI deferred pending user authorization to push.

The portable suite has not been exercised on Linux ARM64 for M1.01. The
implementation branch has not been pushed, no pull request exists, and the
GitHub Actions `linux-arm64-ci.yml` workflow has not run for this work package.
This row is therefore `NOT_RUN`, not `PASS`.

## Local Mac

The nominated Apple M5 host runs macOS 27.2.1 (arm64) and has no Linux host, VM,
or container runtime. The Linux presets (`linux-arm64-debug`,
`linux-arm64-release`, `linux-arm64-asan`, `linux-arm64-tsan`) were not run
locally.

## When unblocked

After the controller pushes `feat/m1-01-model-spec` and opens the pull request,
the existing `.github/workflows/linux-arm64-ci.yml` workflow runs the portable
suite with `EDGELLM_MLX=OFF`. Record the run URL and per-preset results here
before changing this row to `PASS`.
