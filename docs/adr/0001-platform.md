# ADR 0001: Platform and reproducibility baseline for M0

- **Status:** Accepted
- **Date:** 2026-11-30
- **Work package:** M0.01
- **Owners:** Runtime (A)

## Context

M0.01 bootstraps the first reproducible native build and installed smoke test.
The nominated device is an Apple M5 Mac running macOS 27.2.1 with Apple Clang
21, CMake 4.2.3, Ninja, and Homebrew MLX 0.30.5. The Mac has the Command Line
Tools SDK but not `/Applications/Xcode.app`, and it has no Linux host or
container runtime.

The project is ARM64-first. MLX headers and libraries must stay private to the
MLX target, the portable core and CLI must build with MLX disabled on Linux
ARM64, and no Python library may be linked into the runtime. The tested MLX
artifacts, not a version range, define the comparison baseline.

## Decision

1. **ARM64 baseline.** M0.01 originally restricted configuration to ARM64.
   The macOS presets target `arm64` with deployment target 26.0,
   matching the minimum OS recorded by the tested `libmlx.dylib`.
2. **Explicit compiler selection.** The macOS presets use `/usr/bin/clang` and
   `/usr/bin/clang++` (Apple Clang 21) rather than resolving whichever `clang`
   happens to be first on `PATH`.
3. **Direct MLX detection.** The build does not use Homebrew's exported
   `MLXConfig.cmake`. That file hardcodes framework paths under
   `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/...`,
   which do not exist on the nominated Mac. `cmake/Dependencies.cmake` finds
   `mlx/mlx.h` and `libmlx` from `EDGELLM_MLX_ROOT` or the Homebrew prefix and
   links the system frameworks by name.
4. **Pinned external artifacts.** `cmake/dependencies.lock.json` records the
   MLX version, tag, commit, source checksum, library checksum, metallib
   checksum, and minimum macOS. Configure fails if the installed version or
   metallib checksum differs from the lock.
5. **MLX isolation.** Only the `edgellm_mlx` smoke target compiles against MLX.
   `edgellm_core`, `edgellm_mock`, and `edgellm_cli` remain MLX-free, as
   enforced by `T-M0-01.core_audit`.
6. **Self-contained install for the MLX smoke.** When `EDGELLM_BUNDLE_MLX` is
   on, the install copies `libmlx.dylib` and `mlx.metallib` into the prefix,
   rewrites the installed executable to load `@rpath/libmlx.dylib`, and re-signs
   it ad hoc. The installed smoke therefore proves that the tested Metal
   resources travel with the install and are not read from the build tree or
   the Homebrew prefix.
7. **No Python at runtime.** Python 3.14 remains an offline tooling input for
   later milestones. No target links or imports it; the installed smoke clears
   `PYTHONPATH`, `PYTHONHOME`, and `VIRTUAL_ENV` before running.
8. **Linux ARM64 evidence through CI.** The four Linux ARM64 presets are defined
   with MLX disabled. The nominated Mac cannot execute them, so
   `.github/workflows/linux-arm64-ci.yml` runs them on GitHub's
   `ubuntu-24.04-arm` runner. The run is a virtualized ARM64 VM, not physical
   hardware, and the raw logs stay in a 14-day Actions artifact rather than the
   repository.

## Amendment on 2026-12-14 — Ubuntu x86_64

Allow Linux x86_64 for portable development and testing. The
[Ubuntu presets](../building.md#ubuntu-x86_64) share the Linux ARM64 build
settings and keep MLX disabled. CMake checks the toolchain target against
the selected Linux preset so that an x86_64 build cannot stand in for ARM64
evidence. The original M0.01 qualification targets remain unchanged.

## Consequences

- A Homebrew MLX upgrade makes configure fail until the lock is deliberately
  refreshed with new evidence. That is the intended behavior.
- The bundled MLX smoke install adds roughly 145 MB (`libmlx.dylib` plus
  `mlx.metallib`) to a development prefix. Later packaging work (M7.05) owns
  archive size and relocation policy.
- MLX 0.30.5 is a Homebrew dependency on this host. A fresh machine must obtain
  the locked version; the lock records the upstream tag, commit, and tarball
  checksum for that purpose. Building MLX from source needs Xcode's Metal
  toolchain, which the nominated Mac does not install, so the verified path is
  the Homebrew binary.
- Linux ARM64 portability is exercised by the GitHub Actions ARM64 runner. That
  run is virtualized, so it does not replace qualification on physical ARM64
  Linux hardware.
- `T-M0-01.installed` deliberately installs into an empty prefix outside the
  build tree and clears loader and Python overrides, so a build-tree metallib
  or an ambient Python environment cannot make a broken install pass.

## Evidence

- `artifacts/M0/M0.01/environment.json` (results, environment, red evidence, reproduce commands)
- `artifacts/M0/M0.01/linkage/` (curated `otool -L`, rpath, codesign, hash, and negative-control excerpts)

- `artifacts/M0/M0.01/linux-arm64-ci.md` and GitHub Actions run 46414214472
- `cmake/dependencies.lock.json`
