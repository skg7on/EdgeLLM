# M2.02 — Backend contract and registry

Issue [#19](https://github.com/skg7on/EdgeLLM/issues/19). Owner A/B (runtime/backend).
Evidence for Task 7 of the
[M2.02 implementation plan](../../../docs/superpowers/plans/2026-12-13-m2-02-backend-registry.md).

## Status

**`PASS`** — the round-2 review fixes are merged; the macOS rows and all four
final-head Linux ARM64 presets pass.

- **CI-tested tree (`revision`)** `f47ec4e76c5bc5c1823d4938dce3af6b1ff2b926`.
- **Production code (`code_revision`)** `978ffee8a1a7c4ea04e36e41984573294dc0462b`
  (round 3). Round 1 (`b0f48ed`) closed the seven original PR #89 defects;
  round 2 (`209de22`) retired transfers after a read (superseded below).
  Round 3 implements the round-2 review fixes: it bounds MLX telemetry output,
  ties transfer state to handle lifetime with release observers (reclaiming
  no-result errors and results closed without a read), bounds profile-row
  vocabulary for logits and tokens, and removes the 64-read horizon.
- **ABI note:** `ellm_profile_row` grew from 64 to 72 bytes at draft ABI 1.1
  for the trailing `vocab_size`/`reserved` pair. The vocabulary bound accepts
  logit offsets 1 and 259 and rejects 260/261, and accepts token 259 and
  rejects 260 for the 260-token model; a 70-event test covers the removed
  64-read horizon.
- **Evidence revision** `815ac829f75dcc7be74d8e6291ae45f2ca31c0e8` — the
  evidence commit whose tree contains the refreshed Mac logs and the final-head
  [CI logs](#linux-arm64-and-ci); this metadata commit pins it. Check out that
  revision to reproduce the logs.
- **Reproduction pair:** `revision` is the CI-tested tree, `code_revision` is
  the production code, and `evidence_revision` is the tree that produced the
  logs ([gate-inputs.json](gate-inputs.json)). `raw/reproduce-evidence.txt` is
  a metadata-commit file recorded in `metadata_files`, never in `raw[]`, so
  every `raw[]` hash matches `evidence_revision`.
- **Transfer state:** a terminal poll binds the raw result to its event until
  both handles are released; a result closed without a read and a no-result
  terminal error are reclaimed with their event. The 1024 live-record cap
  fails closed. The full cross-milestone transfer-record ownership horizon
  remains with M2.03/M3.
- **Mac host:** Apple M5, macOS 27.2.1 (26B131), arm64, Apple clang 21.0.0,
  CMake 4.2.3, Ninja 1.13.2, MLX 0.30.5. See [raw/environment.txt](raw/environment.txt).
- **Linux host:** Ubuntu 24.04 ARM64 GitHub runner, GCC 13.3.0, CMake 3.31.6,
  Ninja 1.13.2. See [raw/linux-arm64-environment.txt](raw/linux-arm64-environment.txt).
- **CMake flags:** macOS presets use `EDGELLM_MLX=ON`, `EDGELLM_TESTS=ON`,
  `EDGELLM_BUNDLE_MLX=ON`; the portable smoke build uses `EDGELLM_MLX=OFF`,
  `EDGELLM_TESTS=OFF`.
- **Inputs and digests:** [gate-inputs.json](gate-inputs.json)
- **Gate:** [`gate.json`](gate.json) — decision `PASS`.

## Test inventory

`ctest -N -R '^T-M2-02[.]'` lists nine cases on macOS; the first eight are
portable, the ninth is Apple-only.

| # | Case | Targets | Required |
|---|---|---|---|
| 1 | `T-M2-02.registry` | portable | yes |
| 2 | `T-M2-02.abi_c11` | portable | yes |
| 3 | `T-M2-02.handles` | portable | yes |
| 4 | `T-M2-02.profiles` | portable | yes |
| 5 | `T-M2-02.descriptors` | portable | yes |
| 6 | `T-M2-02.cpu_ref` | portable | yes |
| 7 | `T-M2-02.mock` | portable | yes |
| 8 | `T-M2-02.core_audit` | portable | yes |
| 9 | `T-M2-02.mlx_registration` | apple-m5 only | yes on Apple |

`T-M0-01.core_audit` remains registered and passes with its original checks
([raw/core-audit-m0.log](raw/core-audit-m0.log)).

## Commands and results

| Check | Command | Status | Evidence |
|---|---|---|---|
| Debug focused | `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-02[.]'` | `PASS` 9/9 | [raw/macos-arm64-debug-m2.02.log](raw/macos-arm64-debug-m2.02.log) |
| Debug full suite | `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure` | `PASS` 64/64 | [raw/macos-arm64-debug-full-suite.log](raw/macos-arm64-debug-full-suite.log) |
| Debug regression filter | `ctest … -R '^T-(M0-01[.]\|M0-06[.]\|M1-0[2346][.]\|M2-01[.])'` | `PASS` 25/25 | [raw/macos-arm64-debug-regression.log](raw/macos-arm64-debug-regression.log) |
| Debug inventory | `ctest --preset macos-arm64-debug -N -R '^T-M2-02[.]'` | 9 cases | [raw/macos-arm64-debug-inventory.log](raw/macos-arm64-debug-inventory.log) |
| Release focused | `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M2-02[.]'` | `PASS` 9/9 | [raw/macos-arm64-release-m2.02.log](raw/macos-arm64-release-m2.02.log) |
| Release inventory | `ctest --preset macos-arm64-release -N -R '^T-M2-02[.]'` | 9 cases | [raw/macos-arm64-release-inventory.log](raw/macos-arm64-release-inventory.log) |
| MLX registration | `ctest … -V -R '^T-M2-02[.]mlx_registration$'` | `PASS` | [raw/macos-arm64-debug-mlx-registration.log](raw/macos-arm64-debug-mlx-registration.log) |
| Portable build | `cmake -S . -B build/m202-portable -DEDGELLM_MLX=OFF -DEDGELLM_TESTS=OFF && cmake --build build/m202-portable` | `PASS` | [configure](raw/portable-mlx-off-tests-off-configure.log), [build](raw/portable-mlx-off-tests-off-build.log) |
| Debug configure/build | `cmake --preset macos-arm64-debug … && cmake --build --preset macos-arm64-debug` | `PASS` | [configure](raw/configure-debug.log), [build](raw/build-debug.log) |
| libstdc++ syntax | `g++-14 -std=c++20 -Iinclude -Ibackends -fsyntax-only tests/conformance/registry.cpp` | `PASS` exit 0 | [raw/gxx-syntax-registry.log](raw/gxx-syntax-registry.log) |
| Linux ARM64 CI (4 presets) | `ctest --preset linux-arm64-{debug,release,asan,tsan} -R '^T-M2-02[.]'` | `PASS` 8/8 each | [Linux section](#linux-arm64-and-ci), CI run 49086639771 |

### C11 compile invocation

`T-M2-02.abi_c11` compiles the shared `tests/conformance/abi_c11.c` as strict
C11 with the M2 table define, while `T-M0-01.abi_c11` keeps the original smoke:

```text
/usr/bin/clang -DEDGELLM_M2_ABI_TABLE=1 -I…/include -g -std=c11 -arch arm64 \
  -mmacosx-version-min=26.0 -Wall -Wextra -Wpedantic -Werror -c \
  tests/conformance/abi_c11.c
```

Full invocations are in [raw/c11-compile-command.txt](raw/c11-compile-command.txt).

## Negotiation matrix

The built-in portable composition is `mock` then `cpu_ref`; Apple appends `mlx`.
`NegotiatedProfile::select` intersects device and model rows pairwise, requires
equal categorical fields, ANDs feature bits and takes numeric minima. The matrix
below is asserted by `tests/conformance/capabilities.cpp`; the observed result is
the passing `T-M2-02.profiles` run.

| Device rows | Model rows | Request (batch/query/context) | Observed |
|---|---|---|---|
| dense 4/32/128, F16, dense+snapshot | dense 1/8/64, F16 | 1/8/64 | selected index 0, `1/8/64`, F16, features reduced to dense |
| same | same | 2/8/64 | `unsupported_capability` (model batch 1) |
| same | same | 1/9/64 | `unsupported_capability` (model query 8) |
| same | same | 1/8/65 | `unsupported_capability` (model context 64) |
| dense F16 + paged BF16/16 | same two rows | dense/BF16 | `unsupported_capability` (no single row carries both) |
| same | same | paged/BF16, page span 16 | selected paged row, span 16 |
| dense 4/32/128 | exact batch 2, query 8 | 1/8/64 | `unsupported_capability` |
| same | same | 2/7/64 | `unsupported_capability` |
| same | same | 2/8/64 | selected exact `2/8` |
| dense only | dense only | paged choice, then dense choice | selected index 1 with dense limits |
| any | any | zero batch, dense page span, or missing dense bit | `invalid_argument` |
| any | any | unsupported dtype/layout/mode/ragged/snapshot/sharing/device sampling | `unsupported_capability`, zero dispatches |

Built-in rows observed through `registry.open`:

| Backend | State/layout | Dtype | Batch | Query/context | Page span | Features |
|---|---|---|---|---|---|---|
| `mock` | dense/dense | F32 | 1 | 64/64 | 0 | dense |
| `cpu_ref` | dense/dense | F32 | 1 | 64/64 | 0 | dense |
| `mlx` device | dense/dense | F32, F16, BF16 | 1 | 16384/16384 | 0 | dense |
| `mlx` tiny model | dense/dense | F32 | exact 1 | 64/64 | 0 | dense |

`mlx` execution is rejected before allocation; registration, real device probe
and model-specific caps are the verified behavior (Task 6 ruling).

## Per-backend release counts

`tests/conformance/builtin_execution.cpp` drives cpu_ref and mock through the
same protocol and asserts at teardown that `live_sequences`,
`live_reservations`, `live_plans`, `live_events` and `live_results` are all zero,
with exactly one live model and device before the reverse release. The MLX
registration test asserts no live handles after releasing the model and device.
The passing `T-M2-02.cpu_ref`, `T-M2-02.mock` and `T-M2-02.mlx_registration`
runs are the evidence ([raw/macos-arm64-debug-verbose-cases.log](raw/macos-arm64-debug-verbose-cases.log)).

## Header and link audits

`T-M2-02.core_audit` extends the original `T-M0-01.core_audit` script without
removing any check:

- The four execution translation units (`src/execution/{registry,cpp_adapter,capabilities,descriptors}.cpp`)
  must appear in `compile_commands.json`; a missing entry is a failure.
- A standalone `tests/conformance/backend_headers.cpp` includes only
  `include/` (the portable/installed path), static-asserts ABI invariants and
  links no first-party library. The audit locates its compile command and
  requires the portable include path with no `src/` or `backends/` include.
  `otool -L` on the consumer shows only `libc++` and `libSystem`; `nm -u` has
  no MLX, Metal, Accelerate or Python symbol. `nm -u` of `libedgellm_core.a`
  is likewise clean.
- The portable CLI link is inspected with the same forbidden set (MLX, Metal,
  Accelerate, Python).
- The raw tool output is retained:
  [raw/dependency-audit-otool.txt](raw/dependency-audit-otool.txt) and
  [raw/dependency-audit-nm.txt](raw/dependency-audit-nm.txt).

Result: `PASS` over 115 compile units
([raw/core-audit.log](raw/core-audit.log), [raw/macos-arm64-release-core-audit.log](raw/macos-arm64-release-core-audit.log)).

### Negative controls (expected failure)

The audit failed closed before the clean case in six controls. The first three
drive the compile-command scanner; the last three drive the same
dependency/undefined-symbol scanners the clean case uses.

| Control | Synthetic input | Expected reason | Evidence |
|---|---|---|---|
| MLX include | core TU compiled with `-I/synthetic/mlx/include` | `core translation unit compiles against MLX` | [raw/audit-negative-mlx-include.log](raw/audit-negative-mlx-include.log) |
| MLX link | core TU compiled with `-lmlx` | `core translation unit links MLX` | [raw/audit-negative-mlx-link.log](raw/audit-negative-mlx-link.log) |
| Missing execution TU | `descriptors.cpp` omitted | `missing execution translation units` | [raw/audit-negative-missing-tu.log](raw/audit-negative-missing-tu.log) |
| libmlx dependency | otool/readelf text naming `libmlx.dylib` | `links MLX` | inline, [raw/core-audit.log](raw/core-audit.log) |
| Python dependency | otool/readelf text naming `libpython3.14.dylib` | `links a Python runtime` | inline, [raw/core-audit.log](raw/core-audit.log) |
| Accelerator symbol | `nm -u` text with `_cblas_sgemm`/`_vDSP_vadd` | `undefined accelerator symbol` | inline, [raw/core-audit.log](raw/core-audit.log) |

Each explicit run exits nonzero. The audit's inline self-test repeats all six
controls on every invocation and only then runs the clean case; the six
"rejected" lines are in the audit log.

## Linux ARM64 and CI

Final-head [CI run 49086639771](https://github.com/skg7on/EdgeLLM/actions/runs/49086639771)
concluded `success` at `f47ec4e`. The
[`.github/workflows/linux-arm64-ci.yml`](../../../.github/workflows/linux-arm64-ci.yml)
M2.02 step asserts the inventory is exactly eight cases and then runs the
portable filter. No MLX registration is added on Linux.

| Preset | Status | Evidence |
|---|---|---|
| `linux-arm64-debug` | `PASS` 8/8 | [log](raw/linux-arm64-debug-m2.02.log), [inventory](raw/linux-arm64-debug-m2.02-inventory.log) |
| `linux-arm64-release` | `PASS` 8/8 | [log](raw/linux-arm64-release-m2.02.log), [inventory](raw/linux-arm64-release-m2.02-inventory.log) |
| `linux-arm64-asan` | `PASS` 8/8 | [log](raw/linux-arm64-asan-m2.02.log), [inventory](raw/linux-arm64-asan-m2.02-inventory.log) |
| `linux-arm64-tsan` | `PASS` 8/8 | [log](raw/linux-arm64-tsan-m2.02.log), [inventory](raw/linux-arm64-tsan-m2.02-inventory.log) |

Environment: [raw/linux-arm64-environment.txt](raw/linux-arm64-environment.txt).
These rows close the gate: the package decision is `PASS`. MLX execution
remains `N/A` for M2.02 and belongs to M2.03.

## Deviations and notes

- The consumer is header-only. The audit verifies its compile command directly
  instead of relying on a linked library, so the binary dependency list is
  system-only; the portable CLI and `libedgellm_core.a` supply the real
  link-closure and undefined-symbol evidence.
- The M2.02 audit adds MLX/Metal/Accelerate/Python checks to the CLI inspection
  in addition to the original `libmlx`/Python checks; the original checks still
  run unchanged.
- Two separate MLX negative controls (include and link) replace the single
  "include/link" control named in the plan; both must fail.
- The final fix wave modified core execution and shared backend headers
  (exception-guarded release, device unwind on a failed open, size-gated
  optional dispatch slots, shared feature mask and short noexcept error
  contexts). The libstdc++ follow-up added `<cstdint>` to
  `backends/common/abi_guard.hpp` and shortened the remaining long `noexcept`
  error contexts in `BackendSession::poll`/`adopt_result`. No public ABI enum,
  descriptor layout or handle encoding changed.
- The PR #89 review fix wave at `b0f48ed` validates every versioned backend
  output before writing, swaps sessions on move assignment, pins the
  reservation and sequence as plan parents, binds polled results to their
  event, rejects profile rows that promise unprovided optional operations,
  enforces negotiated exact shapes in both validation paths and checks the
  requested emit policy. No public C ABI layout changed. The macOS rows were
  regenerated; the Linux rows must be re-earned by CI on this head.
- Follow-up `209de22` retired an event transfer record after a successful
  read, so sequential generation in one session did not accumulate to the
  1024-record cap.
- Round-2 review fixes (`978ffee8`): MLX telemetry now validates the caller's
  output header before any write; transfer state is a shared store reclaimed
  only when the event and result handles are released (including no-result
  terminal errors and results closed without a read); `ellm_profile_row` gains
  the trailing `vocab_size`/`reserved` fields (ABI 1.1 draft, major/minor
  unchanged) and result validation requires one full-vocabulary logits row or
  an in-range sampled token. The macOS rows were regenerated; the Linux rows
  must be re-earned by CI on this head.
