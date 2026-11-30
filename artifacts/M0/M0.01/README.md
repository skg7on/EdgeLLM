# M0.01 evidence: installed native build

**Package status:** verified — macOS ARM64 `PASS` locally, Linux ARM64 `PASS` on GitHub Actions
**Implementation revision:** `4de4d5f10ca72d6f56dcb69b9e42dd4ddfaa24be`
**CI revision:** `261efc7828ecb64a231f182627e1feb838ed7659`
**Host:** Apple M5, 10 CPU cores, 10 GPU cores, 32 GiB, macOS 27.2.1 (Darwin
27.2.0), Apple Clang 21, CMake 4.2.3, Ninja 1.13.2, MacOSX 27.2 SDK,
deployment target 26.0
**MLX:** 0.30.5, tag `v0.30.5`, commit
`adcbb91a9e238e0ede1b41bf032dbbfe15788728` (Homebrew)

The machine-readable summary is [environment.json](environment.json). The
dependency lock is [cmake/dependencies.lock.json](../../../cmake/dependencies.lock.json).

## Result

| Check | Target | Status | Evidence |
| --- | --- | --- | --- |
| `T-M0-01.abi_c11` | macOS arm64 | `PASS` | [environment.json](environment.json) + reproduce command |
| `T-M0-01.installed` | macOS arm64 | `PASS` | [environment.json](environment.json), [linkage](linkage/) |
| `T-M0-01.core_audit` | macOS arm64 | `PASS` | [compile units](linkage/compile-units-macos-debug.txt), [MLX matches](linkage/core-compile-mlx-matches.txt) |
| `T-M0-01.format` | macOS arm64 | `PASS` | [environment.json](environment.json) + reproduce command |
| macOS debug, empty build tree | macOS arm64 | `PASS` | [environment.json](environment.json) + reproduce command |
| macOS debug, cached repeat | macOS arm64 | `PASS` | [environment.json](environment.json) + `ci/test-preset.sh` |
| macOS release, empty build tree | macOS arm64 | `PASS` | [environment.json](environment.json) + reproduce command |
| MLX disabled | macOS arm64 | `PASS` | [environment.json](environment.json), [CLI linkage](linkage/otool-installed-cli-mlx-off.txt), [installed files](linkage/installed-files-mlx-off.txt) |
| Bundled MLX resources | macOS arm64 | `PASS` | [linkage](linkage/), [negative control](linkage/metallib-negative-control.md) |
| No runtime Python dependency | macOS arm64 | `PASS` | [CLI empty env](linkage/installed-cli-empty-env.txt), [MLX empty env](linkage/installed-mlx-smoke-empty-env-summary.txt) |
| Linux ARM64 presets | Linux arm64 | `PASS` (CI) | [CI evidence](linux-arm64-ci.md) |

Test outcomes are recorded in [environment.json](environment.json). Raw
build/test logs are intentionally not committed; the reproduce commands below
regenerate them. Curated linkage, signature, and hash excerpts are retained
because they are stable and small.

The Linux ARM64 row is a virtualized GitHub-hosted ARM64 runner, not physical
hardware. The local Mac has no Linux environment, so it remains `NOT_RUN` for
Linux; the CI run supplies the execution evidence. The remaining open plan item
is the offline Python requirements lock, deferred to M0.03.

## Red to green

The failure was inspected before implementation, as the package requires. The
observed failure messages and reasons are recorded in
[environment.json](environment.json) under `red_evidence`.

1. `abi.h` was absent: the C11 test failed with
   `fatal error: 'edgellm/backend/abi.h' file not found`.
2. No install rules or CLI existed: the installed test failed with
   `installed CLI missing after install`.
3. After implementing the ABI, targets, and install rules, all four M0.01 tests
   passed in debug and release and with MLX disabled.

## Install isolation

The installed smoke starts from an empty temporary prefix outside the build
tree, changes to an unrelated working directory, clears `PYTHONPATH`,
`PYTHONHOME`, `VIRTUAL_ENV`, `DYLD_LIBRARY_PATH`, `DYLD_FRAMEWORK_PATH`,
`DYLD_FALLBACK_LIBRARY_PATH`, `DYLD_INSERT_LIBRARIES`, `LD_LIBRARY_PATH`, and
`CMAKE_PREFIX_PATH`, and runs the installed programs.
When MLX is enabled, the install bundles `libmlx.dylib` and `mlx.metallib`,
rewrites the smoke to `@rpath/libmlx.dylib`, adds
`@loader_path/../lib`, and re-signs ad hoc. The test checks:

- `otool -L` shows `@rpath/libmlx.dylib` and no build-tree path:
  [otool-installed-mlx-smoke.txt](linkage/otool-installed-mlx-smoke.txt).
- The executable has the expected rpath:
  [rpath-installed-mlx-smoke.txt](linkage/rpath-installed-mlx-smoke.txt).
- The executable is ad-hoc signed after the install-name edit:
  [codesign-installed-mlx-smoke.txt](linkage/codesign-installed-mlx-smoke.txt).
- With `DYLD_PRINT_LIBRARIES=1`, dyld loads the prefix copy:
  [installed-mlx-smoke-empty-env-summary.txt](linkage/installed-mlx-smoke-empty-env-summary.txt).
- Installed `libmlx.dylib` and `mlx.metallib` hashes equal the locked values:
  [installed-resource-sha256.txt](linkage/installed-resource-sha256.txt).
- A negative control removes the installed `mlx.metallib`, requires the smoke to
  fail with a metallib load error, then restores it:
  [metallib-negative-control.md](linkage/metallib-negative-control.md).
- The portable CLI links only `libc++` and `libSystem`:
  [otool-installed-cli.txt](linkage/otool-installed-cli.txt).

## Core include audit

`compile_commands.json` contains five translation units:
[compile-units-macos-debug.txt](linkage/compile-units-macos-debug.txt). The core,
mock, and CLI entries contain no MLX include:
[core-compile-mlx-matches.txt](linkage/core-compile-mlx-matches.txt) is `0`.
`spikes/mlx/smoke.cpp` is the only unit compiled against the locked MLX include
directory, which `T-M0-01.core_audit` enforces.

## Linux ARM64 CI

- Workflow: `.github/workflows/linux-arm64-ci.yml`
- Run: https://github.com/skg7on/EdgeLLM/actions/runs/46414214472
- Runner: `ubuntu-24.04-arm` — Ubuntu 24.04.2, aarch64 (virtualized Azure VM)
- Toolchain: GCC 13.3.0, CMake 3.31.6, Ninja 1.13.2, clang-format 20.1.8
- Result: `linux-arm64-{debug,release,asan,tsan}` each 4/4 tests; cached debug
  repeat 4/4 with `ninja: no work to do`
- Raw logs: Actions artifact `linux-arm64-m0.01-evidence`, retained 14 days

Details are in [linux-arm64-ci.md](linux-arm64-ci.md).

## Evidence retention

Retained here: `environment.json` (results, environment, red evidence, and
reproduction commands), curated linkage, rpath, codesign, and hash excerpts, the
metallib negative-control summary, the Linux CI summary, and this index.
Deliberately not committed: build/test logs, superseded intermediates, raw
`DYLD_PRINT_LIBRARIES` output, build trees, and installed prefixes. Linux CI
logs live in the 14-day Actions artifact. Logs are reproducible from the
recorded commands; committing them would duplicate output and store
machine-specific bulk.

## Reproduce

```sh
ci/test-preset.sh macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-01'

cmake --preset macos-arm64-release
cmake --build --preset macos-arm64-release
ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M0-01'

cmake --preset macos-arm64-debug -B build/m0-macos-core -DEDGELLM_MLX=OFF
cmake --build build/m0-macos-core
ctest --test-dir build/m0-macos-core --no-tests=error --output-on-failure -R '^T-M0-01'
```

The Linux ARM64 run, toolchain, and commands are in
[linux-arm64-ci.md](linux-arm64-ci.md).

## Deviations and limits

- **Linux ARM64:** the local Mac has no Linux host or container runtime.
  GitHub Actions `ubuntu-24.04-arm` passes all four presets and the cached
  repeat; the runner is a virtualized ARM64 VM, not physical hardware.
- **MLX acquisition:** the verified path is Homebrew's MLX 0.30.5 binary. The
  machine has Command Line Tools but no `/Applications/Xcode.app`, so Homebrew's
  exported `MLXConfig.cmake` (which hardcodes Xcode SDK framework paths) is not
  used. Building MLX 0.30.5 from source would require Xcode's Metal toolchain.
- **Install size:** bundling `libmlx.dylib` and `mlx.metallib` adds roughly
  145 MB to a development prefix. Final packaging and relocation policy are
  M7.05 work.
- **Scope:** no model loading, inference, scheduling, KV state, or frozen
  backend ABI. `M0.01` is the build bootstrap only.
- **Open plan item:** the offline Python requirements lock remains a separate
  M0.01/M0.03 item; no `tools/oracle/requirements.lock` exists yet.
