# EdgeLLM implementation execution guide

**Design revision 0.3 | 2026-12-06 | Companion to architecture RFC 0.3**

## How to use this plan

Each milestone has ordered work packages (WP). A WP is the unit of implementation and review; IDs also identify acceptance evidence. File paths are proposed repository targets, not existing source files. A package is done only when implementation, tests, failure behavior, documentation and evidence are merged. Tests named below are proposed test cases. No milestone is marked complete by this document. M0 locks dependency revisions and validates the proposed APIs; code examples are design pseudocode until compiled. Profile exit evidence determines delivery order.

| Milestone | Output | Release use |
|---|---|---|
| M0 | Feasibility, locks and regression reference | All stable profiles |
| M1 | Qwen2.5 and Qwen3-4B text and token IDs, atomic dense KV and installed CLI | Qwen2.5 required for stable Mac profiles, separate Qwen3 qualification |
| M2 | Embedding, lifecycle, budget, built-in conformance and engine-backed CLI | All stable profiles |
| M3 | Compatible batching, chunking, local daemon and service benchmarks | Serving profiles |
| M4 | Direct pages and exact prefix sharing | Paged stable |
| M5 | Matched benchmarks and profile-directed optimization | Run relevant cases per profile |
| M6 | SDK preview/conformance and optional speculation | Independent capabilities. Public ABI freeze follows M8 |
| M7 | Installed package and operating envelope | Run per candidate and profile |

The embedded sequence is M0 → M1 → M2 → batch-1 M5 → M7. The dense service adds M3 and concurrent M5/M7. The paged service adds M4 and paged M5/M7. Linux ARM64 qualifies the portable embedding path and reference backends. Real NPU qualification uses an actual device and SDK in M8.

## Issue format and evidence

Every work package becomes one epic with narrow PRs (typically schema/interface, implementation, unit tests, integration, performance). An agent implementing a WP must read the architecture and predecessor ADRs, identify exact files it will change, add failing tests or golden fixtures first, make the smallest implementation, run relevant tests, and attach a short evidence report. No fabricated output; unavailable hardware is `NOT_RUN`, not `PASS`. Separate new capability from performance claims. Review device lifetime changes with the backend owner.

```yaml
id: M3.04
status: planned # planned / ready / in_progress / blocked / verified
requires: [M3.01, M3.03]
owner: runtime
contracts: [BatchIR, Reservation, ExecutionResult]
acceptance: [T-M3-04]
evidence: artifacts/M3/M3.04/
feature_gate: dense_batch
```

## Common test and evidence convention

- `tests/unit`: no hardware, pure C++ invariants; `tests/property`: seeded randomized operations with replay; `tests/conformance`: same tests against each backend; `tests/golden`: exact input tokens and numeric reference; `tests/integration`: CLI/engine and real device; `tests/perf`: opt-in hardware; `tests/fault`: mock failure injection.
- Each golden fixture stores model revision, configuration digest, tokenizer revision, dtype, quantization mode/group, input IDs, selected layer tensors and reference logits, tolerance and top-1 margin. Use small synthetic weights checked in; larger checkpoints and fixtures fetched locally using hashes and license-aware manifest. No model weights in release archives.
- Proposed CMake presets: `macos-arm64-debug`, `macos-arm64-release`, `linux-arm64-debug`, `linux-arm64-release`, `linux-arm64-asan`, `linux-arm64-tsan`; ASan/UBSan and TSan separately, not conflated with GPU validation. CTest labels `unit`, `property`, `conformance`, `golden`, `mlx`, `perf`, `soak`. Actual presets delivered in M0/M2.
- Evidence directory `artifacts/Mx/` contains config lock, environment JSON, test summary, structured result summaries, profiler trace reference, deviations.md, gate.json. Keep only the most important summary evidence; prune raw logs, verbose traces, inventories and environment dumps once summarized, recording the raw snapshot commit and reproduction commands so they remain retrievable from git history. Gate states `PASS`, `FAIL`, `NOT_RUN`, `N/A` (only optional capability, explanation required). Record git commit, seed, commands and timestamp. A mandatory gate cannot pass on `NOT_RUN`.
- Store test budgets in `configs/test_profiles/*.json`; reject integer overflow/invalid context before allocation. Test small caps to reliably force pressure; avoid forcing OS-wide OOM. Never rely on swap to pass.

## Definition of Done (all milestones)

1. Builds on required targets with C++20; no Python runtime dependency, no MLX header in core.
2. Capability gating, error propagation, cancellation and buffer ownership tested for new paths.
3. No undocumented changes in dtype, context, prompt handling or sampling semantics.
4. Unit and integration tests pass, or report explicit unresolved mandatory failure; experimental capability default off.
5. Performance changes have matched baseline, summarized measurements (with the raw snapshot commit), thermal/precision/cache controls, and rollback switch.
6. Architecture changes reflected in ADR and architecture document; update public interface comments and capability matrix.

## Benchmark contract

Use identical checkpoint revision/quant format and input token IDs, fixed generated length (test mode ignores EOS consistently), same KV precision, sampling policy and warm/cold cache conditions. Preserve the M0 workload and reference-derived SLO locks. Freeze separate absolute product limits and a load sweep before tuning. If a harness changes, record the decision and rerun affected baselines. Use a warmup plus at least 10 independent measured runs for batch-1; for concurrency use at least five trace replays and sufficient requests/tokens for percentiles (report sample count and uncertainty; aim ≥1000 requests for P99 TTFT). Report median plus spread; increase repetitions for noisy results. Report cold load and compile separately. P99 not meaningful from a handful of samples. Record thermal state/power mode and randomized alternating A/B order when feasible.

TTFT = first emitted token timestamp minus admission API arrival (also report queue and prefill separately). ITL = interval between emitted tokens of a request; TPOT = (last−first)/(output_count−1) for ≥2 tokens. Goodput = count of requests meeting both frozen TTFT and per-request ITL/TPOT SLO per elapsed wall second; define which per-request latency statistic and SLO in profile. Include rejected/cancelled requests separately; no silent denominator changes. Record input/output lengths, seed, timestamp, max active sessions, token budget, cache hits, memory measurements and dropped trace records. For pure GPU timing distinguish submit, device execution when available, and completion observed; do not subtract asynchronous host intervals as if they were GPU timings.

## Release profiles

- `dense-stable` qualifies the native library and CLI with dense single-sequence execution and an installed embedding consumer.
- `serve-stable` adds compatible batching, chunked prefill, local streaming, readiness, metrics and service SLOs.
- `paged-stable` additionally requires M4 direct decode and exact isolated prefix sharing. Safe paging pending performance qualification can be `paged-experimental`.
- `spec-experimental` requires greedy rollback conformance and measured benefit.
- `vendor-ready` is the separately qualified backend SDK. M8 real-device contract evidence precedes the public ABI freeze.

See the [roadmap](../../design/draft/03-implementation-roadmap.md), [architecture](../../design/draft/02-detailed-architecture.md#148-product-profiles-and-operating-envelope), [benchmark ADR](../../adr/0006-benchmark.md) and [detailed plans](../detailed/README.md).
