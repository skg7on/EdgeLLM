# Linux ARM64 evidence

**Status:** `PASS` on GitHub Actions (virtualized ARM64 Ubuntu); the local Mac
remains `NOT_RUN` for Linux.

## Remote run

| Field | Value |
| --- | --- |
| Workflow | `.github/workflows/linux-arm64-ci.yml` |
| Run | https://github.com/skg7on/EdgeLLM/actions/runs/46414214472 |
| Head commit | `261efc7828ecb64a231f182627e1feb838ed7659` |
| Result | `success` |
| Runner | `ubuntu-24.04-arm`: Ubuntu 24.04.2, kernel `7.0.0-1020-azure`, `aarch64` |
| Execution | Virtualized ARM64 Azure VM, not physical hardware |
| C/C++ | GCC 13.3.0 |
| CMake / Ninja | 3.31.6 / 1.13.2 |
| clang-format | 20.1.8 (the same version used on the Mac) |
| Raw logs | Actions artifact `linux-arm64-m0.01-evidence`, retained 14 days; not committed |

Each preset was configured from an empty build tree with
`EDGELLM_MLX=OFF` and `EDGELLM_BUNDLE_MLX=OFF`:

| Preset | Result |
| --- | --- |
| `linux-arm64-debug` | `PASS` — 4/4 tests |
| `linux-arm64-release` | `PASS` — 4/4 tests |
| `linux-arm64-asan` (ASan + UBSan) | `PASS` — 4/4 tests |
| `linux-arm64-tsan` (TSan) | `PASS` — 4/4 tests |
| `linux-arm64-debug`, cached repeat | `PASS` — 4/4 tests; `ninja: no work to do` |

The four tests are `T-M0-01.abi_c11`, `T-M0-01.installed`,
`T-M0-01.core_audit`, and `T-M0-01.format`. The installed test runs the portable
mock-backed CLI, and the core audit uses `ldd` to confirm the CLI links neither
MLX nor a Python runtime.

## Local Mac

The nominated M0.01 Mac is an Apple M5 running macOS 27.2.1. It has no Linux
host, VM, container runtime (`docker` and `podman` are absent), or Linux ARM64
toolchain/sysroot, so the Linux presets were not executed locally. The remote run
above supplies the Linux ARM64 execution evidence.

## Reproduce

The workflow runs the documented loop for every preset:

```sh
for preset in linux-arm64-debug linux-arm64-release linux-arm64-asan linux-arm64-tsan; do
  rm -rf "build/$preset"
  ci/test-preset.sh "$preset" -R '^T-M0-01'
done
ci/test-preset.sh linux-arm64-debug -R '^T-M0-01'   # cached repeat
```

On a physical ARM64 Linux host, use the same commands. Record `uname -a`, the
compiler versions, and `ldd` output for the installed CLI. Expected: all tests
pass, the CLI links no MLX or Python library, and no core translation unit
includes MLX headers.

## Effect on the package

The macOS ARM64 rows are `PASS` locally. The Linux ARM64 rows are `PASS` on the
virtualized GitHub runner. The M0.01 issue acceptance is complete. The offline
Python requirements lock remains a separate item deferred to M0.03.
