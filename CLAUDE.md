# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

EdgeLLM is currently **design-first with the M0 feasibility slice complete and M1.01 implemented**. `docs/` contains architecture RFC 0.2 and the M0–M7 implementation plans. M0 provides the reproducible native build skeleton (a portable C++20 core, a mock backend, an installed `edgellm` CLI, a strict C11 ABI conformance check, a conditional native MLX smoke), the pinned model and tokenizer locks, the measured operator/completion and memory evidence, and the frozen benchmark and contract drafts. M1.01 adds bounded model-recipe and tensor-inventory validation: `parse_model_spec` and `validate_inventory` reject malformed, unsupported or inconsistent configs and inventories before any weight allocation, and the C++ core reproduces the M0.03 config and inventory digests for the three locked manifests. Model execution, scheduling, KV state, and the frozen backend ABI do not exist yet. Every other code path, interface, and command in the docs is a proposed target unless an implementation and its evidence exist. Do not describe planned behavior as implemented.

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

The sequence is **M0 → M1 → M2 → M3 → M5 → M6 → M7**. M4 (physical paged KV + radix sharing) branches from M2/M3 and M0.05 and must never block dense qualification.

| Milestone | Outcome |
|---|---|
| M0 | Reproducible build, MLX API/API-fence/memory spikes, locked model/tokenizer/fixtures, frozen benchmark, paging route decision (A/B/C), draft ABI |
| M1 | Native single-request Qwen2.5 inference, dense KV cursor, tokenizer/sampling/CLI |
| M2 | Portable engine: request slots, bounded ingress, typed backend ABI, reservations, budget governor, mock + CPU-ref |
| M3 | Unified token scheduler, compatible dense batching, chunked prefill, cost model |
| M4 | Conditional physical paged KV, radix prefix reuse, direct Metal kernels |
| M5 | Profile-directed runtime/kernel optimization, bounded async overlap |
| M6 | Frozen v1 C ABI, external plugin loader, graph-only backend, conformance suite, optional greedy speculation |
| M7 | Release qualification: support matrix, 24h soak, benchmark report, packaging |

Release profiles: `dense-stable` (mandatory path), `paged-stable`/`paged-experimental` (only with M4 evidence), `spec-experimental` (opt-in, greedy only), `vendor-ready` (ABI conformance only — not real NPU qualification).

Working discipline enforced by the docs:

- Work in vertical slices tied to a work package (`Mx.yy`); each is one epic with narrow PRs and an evidence directory under `artifacts/Mx/Mx.yy/`.
- Write the failing test or golden fixture first; a filter matching zero tests is an error.
- Evidence states are `PASS`, `FAIL`, `NOT_RUN`, `N/A`. Missing hardware is `NOT_RUN`, never `PASS`. Performance claims use matched checkpoints, token IDs, KV precision, sampling, warm/cold state, repetitions, and raw data.
- Optional/experimental capability is default-off and feature-gated. Architecture changes require an ADR and updates to the capability matrix and dependent plans.
- MLX headers and link dependencies stay private to the MLX target; the core and CPU/mock builds must work with MLX disabled on native ARM64 Linux.

## Commands

M0.01 provides the build and test entry points for the bootstrap slice. They are verified on macOS ARM64 locally and on Linux ARM64 through GitHub Actions (`ubuntu-24.04-arm`). `ci/test-preset.sh <preset>` runs the configure, build, and test loop:

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-01'  # one test package
./ci/test-preset.sh macos-arm64-debug
```

Verified presets: `macos-arm64-debug` and `macos-arm64-release` locally; `linux-arm64-{debug,release,asan,tsan}` in `.github/workflows/linux-arm64-ci.yml` on GitHub Actions. Build trees live under `build/<preset>`. Labels: `unit`, `property`, `conformance`, `golden`, `integration`, `mlx`, `perf`, `soak`. CMake options: `EDGELLM_MLX`, `EDGELLM_CPU_REF`, `EDGELLM_SERVER`, `EDGELLM_TESTS`, `EDGELLM_DYNAMIC_PLUGINS`, `EDGELLM_BUNDLE_MLX`, `EDGELLM_MLX_ROOT`.

Local environment (verified): Apple M5, macOS 27.2.1, arm64, CMake 4.2.3, Apple Clang 21, MLX installed via Homebrew, Python 3.14. Python is for offline tooling only; it must not enter the runtime.

## Document map and precedence

- `docs/design/draft/01-architecture-concept.md` — mission, design rules, backend plan.
- `docs/design/draft/02-detailed-architecture.md` — requirements, packages, §14 normative contracts, §15 traceability. **§14 overrides earlier sketches.**
- `docs/design/draft/03-implementation-roadmap.md` — milestones, gates, risks.
- `docs/design/draft/04-detailed-implementation-plan.md` — consolidated execution guide + M0–M7.
- `docs/implementation/detailed/` — per-milestone plans with files, ordered steps, acceptance tests. Start at `M0-feasibility.md`; `README.md` defines the loop and cross-milestone contracts.
- `docs/implementation/high-level/` — short milestone outlines.
- `docs/building.md` — build, test, install, and offline/cached loop for the M0.01 bootstrap.
- `docs/adr/` — architecture decision records; start at `0001-platform.md`.

When implementing, read the relevant work package and its predecessors' ADRs and evidence first. Keep public interfaces documented and the capability matrix current.
