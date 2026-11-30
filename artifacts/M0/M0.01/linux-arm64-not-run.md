# Linux ARM64 evidence: NOT_RUN

**Status:** `NOT_RUN` (not `PASS`, not `FAIL`)

The nominated M0.01 host is an Apple M5 running macOS 27.2.1. It has no Linux
host, virtual machine, container runtime (`docker` and `podman` are absent), or
Linux ARM64 toolchain/sysroot. The Linux ARM64 presets were therefore not
configured, built, or executed here.

This is missing environment evidence, not a passing result. Under the project
evidence convention a mandatory row cannot qualify from `NOT_RUN`.

## Presets defined

- `linux-arm64-debug`
- `linux-arm64-release`
- `linux-arm64-asan` (AddressSanitizer + UndefinedBehaviorSanitizer)
- `linux-arm64-tsan` (ThreadSanitizer)

All four set `EDGELLM_MLX=OFF` and `EDGELLM_BUNDLE_MLX=OFF`, so they exercise the
portable core, mock backend, CLI, C11 ABI check, core include audit, and format
check without MLX.

## Commands to run on a native ARM64 Linux host

```sh
cmake --preset linux-arm64-debug
cmake --build --preset linux-arm64-debug
ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-01'

cmake --preset linux-arm64-release
cmake --build --preset linux-arm64-release
ctest --preset linux-arm64-release --no-tests=error --output-on-failure -R '^T-M0-01'

cmake --preset linux-arm64-asan
cmake --build --preset linux-arm64-asan
ctest --preset linux-arm64-asan --no-tests=error --output-on-failure -R '^T-M0-01'

cmake --preset linux-arm64-tsan
cmake --build --preset linux-arm64-tsan
ctest --preset linux-arm64-tsan --no-tests=error --output-on-failure -R '^T-M0-01'
```

Record `uname -a`, compiler versions, CMake version, and `ldd` output for the
installed CLI in this directory. The expected observations are: all tests pass,
the CLI links no MLX or Python library, and no core translation unit includes
MLX headers.

## Effect on the package

The macOS ARM64 rows are `PASS`. The Linux ARM64 rows remain open, so M0.01 is
not fully verified and the issue checklist keeps the Linux requirement
unchecked.
