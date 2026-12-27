# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

M0 feasibility is recorded. The [M1 rollup](artifacts/M1/gate.json) now
includes the [native Qwen CLI controls](docs/implementation/detailed/M1-native-inference.md#native-cli-acceptance)
recorded at revision `52ffed7`; the earlier rollup is preserved under
`prior_rollup`. Preserve M1.08 GPU trace evidence. M1.09 qualifies Qwen2.5 text
and M1.10 qualifies native Qwen3-4B text; both installed controls are recorded
under `artifacts/M1/M1.09/` and `artifacts/M1/M1.10/`. Verify each through the
installed engine in M2.06 and after relocation in M7.05. See
[ADR 0007](docs/adr/0007-native-qwen-text.md).

- **Installed CLI** — [M1.06](artifacts/M1/M1.06/README.md) runs the locked
  `tiny-gqa` recipe on the CPU reference decoder. With MLX enabled on Apple,
  the same `edgellm generate` command also opens the verified Qwen2.5-1.5B
  and Qwen3-4B snapshots by content ([M1.09](artifacts/M1/M1.09/README.md),
  [M1.10](artifacts/M1/M1.10/README.md)); MLX-disabled builds reject them.
  Plain token IDs without `--text` or string stops bypass tokenizer I/O.
  Prompt, text and stop-string paths require the verified tokenizer and
  template. Test malformed byte sequences as well as split code points. The
  tiny CPU decoder can still emit invalid UTF-8; the Qwen streaming
  detokenizer holds at most 3 pending UTF-8 bytes and finalizes incomplete
  trailing bytes with U+FFFD.
- **Dense commit** — `commit_step` prepares the cursor and validates the
  append. `DenseAppend::publish` rejects stale write ranges and candidate
  shape/dtype mismatches, materializes replacement roots with
  `eval`/`synchronize` while the old roots and reservation are still held,
  then drops obsolete roots before releasing the transient charge. The native
  Qwen drivers use this path under the single-request ledger; retain the
  materialized embedding charge and prove rollback at `B`/`B-1`.
- **Native Qwen2.5** — [M1.09](artifacts/M1/M1.09/README.md) qualifies the
  installed Apple MLX CLI through `T-M1-09.{resolve,tokenizer,native,installed}`:
  content resolution of the unchanged read-only snapshot, FP16 KV, the pinned
  Qwen2.5 template/tokenizer with the bounded streaming detokenizer and the
  single-request ledger. Keep the reported modeled load/KV bounds, MLX
  allocator peak and process footprint separate. The driver admits full
  prefill, at most four chunks each of at least 32 tokens, or the prompt ≤8
  token diagnostic envelope; other splits fail closed as unsupported. The
  [standalone generator](artifacts/M1/M1.07/native-generate-dense-parity.md)
  remains for token-ID parity diagnostics.
- **Batch 1** — [M1.07](artifacts/M1/M1.07/README.md) reports ten warmed
  FP16 KV comparisons at 0.800/0.645 prefill/decode, below the 0.90 target.
  Preserve the shortfall for M5 and follow [ADR 0006](docs/adr/0006-benchmark.md).
- **Qwen3** — The synthetic fixture covers explicit head dimensions and
  per-head Q/K normalization before RoPE. [M1.10](artifacts/M1/M1.10/README.md)
  qualifies the real Qwen3-4B BF16 installed CLI through
  `T-M1-10.{bf16,tokenizer,native,installed}`, both thinking templates
  (default off), 904 tensor entries / 36 layers and its independent single
  request ledger. The M1.07 near-tie was a benchmark prefill chunk-boundary
  mismatch (16 vs 15+1), frozen in `artifacts/M1/M1.10/divergence.json`;
  matched chunk replay is exact at the tie margin `0.0`. Native Linux ARM64
  is `NOT_RUN` for M1.10 (no host); the MLX-disabled portable build passed all
  53 tests. Qwen3-8B remains unsupported.

## Goal

Build an ARM64-first, memory-budgeted C++20 autoregressive text inference runtime for edge devices:

- Start on Apple M5/M5 Pro via native MLX C++; MLX-LM is a compatibility oracle and benchmark, not a runtime dependency.
- Later integrate Linux ARM64 + vendor NPUs without changing scheduler semantics.
- Initial scope: single device, single dense decoder-only GQA model, batch 1–8, 4-bit affine weights, FP16/BF16 KV, 2K–16K contexts as capacity permits.
- Optimization target is local interactive generation, concurrent sessions, and agentic prefix reuse — not datacenter throughput.

This is a new inference runtime, not a tensor algebra library: reuse vendor primitives and optimized kernels.

## Core concept

The system is split into four planes with strict ownership:

| Plane | Owns | Must not own |
|---|---|---|
| Request/control | lifecycle, fairness, deadlines, cancellation | device arrays, kernels |
| State | logical pages, prefix identity, leases, eviction | physical layout, device pointers |
| Planning | immutable execution batch, model semantics | vendor graph handles |
| Backend/data | physical allocation, compiled plans, kernels, events | admission policy, client state |

Design rules that drive most decisions:

- Single mutable scheduler owner; one device-submission owner. No process-per-role, no RPC, no actor framework in the core.
- Unified memory on Apple is one physical resource. Track allocator reservations, scratch, OS headroom, and pressure without double-counting CPU RAM and GPU VRAM.
- Never silently fall back: no fused-quantized → full dequantization, no full attention → sliding window, no precision/context/semantic change without an explicit capability error or documented feature flag.
- A logical page is not evidence of physical paged attention. Advertise only capabilities a backend actually passes tests for.
- Every in-flight command retains its state leases until a real completion fence.

## Architecture

Portable core (no Python, no MLX headers) plus backends behind a versioned C ABI:

```text
apps (cli, server) → engine → scheduler / state / planner → backend ABI
                                              ├── backends/mlx    (Apple only; the only MLX-linked target)
                                              ├── backends/cpu_ref (tiny correctness backend, ARM64 Linux)
                                              ├── backends/mock   (deterministic costs, faults, trace replay)
                                              └── backends/vendor_template
```

Proposed package layout (`edgellm/` root, per architecture §2): `include/edgellm/`, `src/{runtime,scheduler,state,model,weights,tokenizer,execution,sampling,telemetry}/`, `backends/`, `apps/`, `tools/`, `tests/{unit,property,conformance,golden,integration,perf,fault}/`, `docs/{adr,design}/`, `fixtures/`, `configs/`, `spikes/`, `artifacts/`.

Key contracts (normative source: `docs/design/draft/02-detailed-architecture.md` §14; where earlier pseudocode differs, §14 governs):

- **Cursor semantics**: `Cursor{prompt_len, history_len, committed_kv, emitted}`. A sampled token is emitted but its KV is not committed until the next step processes it. History survives preemption; emitted output must never repeat. Prompt of 5 tokens: `C` advances 0→2→4→5, first token emits with `(H=6, emitted=1)`; decode commits `C=6` and emits the next token.
- **Execution transaction**: Reserve → Prepare → Submit → Completion → Commit/Abort. Submit acceptance is not computation success. Completion is valid only after a real fence; stale generations/epochs are rejected. A missing fence quarantines state rather than freeing it.
- **Immutable BatchIR**: flattened query tokens, positions, page IDs, write slots, per-item `{slot, generation, epoch, prior_kv, q_len, emit_policy}`. No backend arrays in the core. A plan owns its metadata buffer until completion.
- **Memory ledger**: `MemoryEstimate{extra_resident_bytes, extra_peak_temp_bytes, required_free_slots, confidence_margin}`. Admission checks checked arithmetic against a configured application limit. Shared arenas count once; logical occupancy is not charged as bytes again; retiring state stays charged until reclaim.
- **Capability negotiation**: device/SDK capabilities intersect with model-specific execution profiles. Dense, paged, opaque, ragged/mixed batch, snapshot, and device sampling are separate negotiated features. Unsupported required features fail closed.
- **Prefix cache**: page-aligned compressed radix trie keyed by model/weight digest, tokenizer/template semantics, RoPE/mask, KV format, layout/arena, and isolation domain. Hash accelerates lookup; exact tokens prove the match. Without a logits cache, the safe aligned hit is `floor((prompt_len-1)/P)*P`; replay the final prompt token rather than appending duplicate KV.
- **MLX lazy evaluation**: `async_eval` enqueue return is not a completion fence. Materialize logits and cache-state roots, and synchronize before releasing leases. Dense is the mandatory path; direct physical paging is conditional.

## Implementation approach

The embedded profile follows **M0 → M1 → M2 → batch-1 M5 → M7**. Dense local serving adds M3 and concurrent qualification. Paged serving adds M4 and paged qualification. M6 preview SDK and optional speculation use independent gates. The public backend ABI freeze uses M8 real-device feedback.

| Milestone | Outcome |
|---|---|
| M0 | Reproducible build, oracle and benchmark locks, MLX feasibility and draft ABI |
| M1 | Atomic dense KV commit, separate Qwen2.5 and Qwen3-4B native text gates and batch-1 evidence |
| M2 | Portable embedding API, engine-backed CLI, built-in conformance and bounded request and memory lifecycle |
| M3 | Compatible batching, chunked prefill, local SSE daemon and operating SLOs |
| M4 | Direct physical paged KV and exact isolated prefix reuse |
| M5 | Performance qualification and measured optimization for each profile |
| M6 | Independent backend SDK track and optional greedy speculation |
| M7 | Profile-specific support matrix, absolute limits, soak and packaging |

See [RFC §14.8](docs/design/draft/02-detailed-architecture.md#148-product-profiles-and-operating-envelope) for release profiles and [ADR 0006](docs/adr/0006-benchmark.md) for the benchmark contract.

Working discipline enforced by the docs:

- Work in vertical slices tied to a work package (`Mx.yy`); each is one epic with narrow PRs and an evidence directory under `artifacts/Mx/Mx.yy/`.
- Write the failing test or golden fixture first; a filter matching zero tests is an error.
- Evidence states are `PASS`, `FAIL`, `NOT_RUN`, `N/A`. Missing hardware is `NOT_RUN`, never `PASS`. Performance claims use matched checkpoints, token IDs, KV precision, sampling, warm/cold state, repetitions, and raw data.
- Optional/experimental capability is default-off and feature-gated. Architecture changes require an ADR and updates to the capability matrix and dependent plans.
- Retain summary evidence under `artifacts/Mx/Mx.yy/`: `gate.json`, `gate-inputs.json`, `README.md` and structured result files. Raw logs, traces, inventories and environment dumps are pruned once summarized; record the raw snapshot commit and reproduction commands so pruned files stay retrievable from git history.
- MLX headers and link dependencies stay private to the MLX target; the core and CPU/mock builds must work with MLX disabled on native ARM64 Linux.

## Commands

Use a Metal-capable session for MLX tests. The macOS debug suite includes the
relocated CLI, dense commit, synthetic Qwen3 checks and the portable Qwen
resolver/tokenizer vectors (`T-M1-09.resolve`, `T-M1-09.tokenizer`,
`T-M1-10.tokenizer`). Real-checkpoint Qwen cases require
`QWEN25_MODEL_ROOT`/`QWEN3_MODEL_ROOT` and separate evidence. Use the
repository root's `.venv/bin/python` for Python tests, oracle exports and
MLX-LM benchmarks on macOS. Follow the
[locked environment setup](docs/building.md#mlx-lm-tests-and-benchmarks)
before configuring either test preset.

```sh
cmake --preset macos-arm64-debug -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-0[567][.]'
```

`./ci/test-preset.sh <preset>` runs configure, build and test together.
Linux ARM64 CI runs the portable M1.06 tests with MLX disabled.

Verified presets: `macos-arm64-debug` and `macos-arm64-release` locally; `linux-arm64-{debug,release,asan,tsan}` in `.github/workflows/linux-arm64-ci.yml` on GitHub Actions. Build trees live under `build/<preset>`. Labels: `unit`, `property`, `conformance`, `golden`, `integration`, `mlx`, `perf`, `soak`. CMake options: `EDGELLM_MLX`, `EDGELLM_CPU_REF`, `EDGELLM_SERVER`, `EDGELLM_TESTS`, `EDGELLM_DYNAMIC_PLUGINS`, `EDGELLM_BUNDLE_MLX`, `EDGELLM_MLX_ROOT`.

Local environment (verified): Apple M5, macOS 27.2.1, arm64, CMake 4.2.3, Apple Clang 21, MLX installed via Homebrew, Python 3.14. Python is for offline tooling only; it must not enter the runtime.

## Document map and precedence

- `docs/design/draft/01-architecture-concept.md` — mission, design rules, backend plan.
- `docs/design/draft/02-detailed-architecture.md` — requirements, packages, §14 normative contracts, §15 traceability. **§14 overrides earlier sketches.**
- `docs/design/draft/03-implementation-roadmap.md` — milestones, gates, risks.
- `docs/design/draft/04-detailed-implementation-plan.md` — consolidated execution guide + M0–M7.
- `docs/implementation/detailed/` — per-milestone plans with files, ordered steps, acceptance tests. Start at `M0-feasibility.md`; `README.md` defines the loop and cross-milestone contracts.
- `docs/implementation/high-level/` — short milestone outlines.
- `docs/building.md` — build, test, install, offline setup and CLI examples.
- `docs/model-support.md` — checkpoint locks, reference coverage and native recipe evidence.
- `docs/adr/` — architecture decision records; start at `0001-platform.md`.

When implementing, read the relevant work package and its predecessors' ADRs and evidence first. Keep public interfaces documented and the capability matrix current.
