# M0.01 evidence: installed native build

**Package status:** in progress — macOS ARM64 `PASS`, Linux ARM64 `NOT_RUN`
**Implementation revision:** `4de4d5f10ca72d6f56dcb69b9e42dd4ddfaa24be`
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
| Linux ARM64 presets | Linux arm64 | `NOT_RUN` | [missing-host note](linux-arm64-not-run.md) |

Test outcomes are recorded in [environment.json](environment.json). Raw
build/test logs are intentionally not committed; the reproduce commands below
regenerate them. Curated linkage, signature, and hash excerpts are retained
because they are stable and small.

`NOT_RUN` is missing evidence, not a pass. A mandatory gate cannot qualify from
it.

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

## Evidence retention

Retained here: `environment.json` (results, environment, red evidence, and
reproduction commands), curated linkage, rpath, codesign, and hash excerpts, the
metallib negative-control summary, the Linux `NOT_RUN` disposition, and this
index. Deliberately not committed: build/test logs, superseded intermediates,
raw `DYLD_PRINT_LIBRARIES` output, build trees, and installed prefixes. Logs are
reproducible from the recorded commands; committing them would duplicate output
and store machine-specific bulk.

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

The Linux ARM64 commands are in
[linux-arm64-not-run.md](linux-arm64-not-run.md).

## Deviations and limits

- **Linux ARM64:** not run; no Linux host or container runtime on the nominated
  Mac. The presets exist and disable MLX.
- **MLX acquisition:** the verified path is Homebrew's MLX 0.30.5 binary. The
  machine has Command Line Tools but no `/Applications/Xcode.app`, so Homebrew's
  exported `MLXConfig.cmake` (which hardcodes Xcode SDK framework paths) is not
  used. Building MLX 0.30.5 from source would require Xcode's Metal toolchain.
- **Install size:** bundling `libmlx.dylib` and `mlx.metallib` adds roughly
  145 MB to a development prefix. Final packaging and relocation policy are
  M7.05 work.
- **Scope:** no model loading, inference, scheduling, KV state, or frozen
  backend ABI. `M0.01` is the build bootstrap only.
- **Open plan item:** the combined M0.01 step that includes the offline Python
  requirements lock remains unchecked; that lock is created in M0.03.
