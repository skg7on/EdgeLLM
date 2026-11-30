# EdgeLLM implementation execution guide

**Design revision 0.2 | 2026-11-29 | Companion to architecture RFC 0.2**

## How to use this plan

Each milestone has ordered work packages (WP). A WP is the unit of implementation and review; IDs also identify acceptance evidence. File paths are proposed repository targets, not existing source files. A package is done only when implementation, tests, failure behavior, documentation and evidence are merged. Tests named below are proposed test cases. No milestone is marked complete by this document. M0 locks dependency revisions and validates the proposed APIs; code examples are design pseudocode until compiled. The 16-week schedule is a planning envelope for 2–3 experienced engineers, not a delivery guarantee.

| Milestone | Weeks | Runtime workstream A | Backend workstream B | Validation workstream C | Release status |
|---|---|---|---|---|---|
| M0 | 1 | repo/ABI draft | MLX spikes | oracle and benchmark lock | required |
| M1 | 2–4 | loader/CLI/tokenizer | native decoder/dense KV | layer and generation parity | required |
| M2 | 5–6 | lifecycle/budget/registry | completion adapter | CPU/mock, fault injection | required |
| M3 | 7–8 | token scheduler | dense batched runner | trace replay/goodput | required |
| M4 | 9–11 | page pool/radix | direct page kernels | randomized parity and traces | optional physical paging gate |
| M5 | 12–13 | pipeline/policy | profile-directed tuning | matched A/B | required baseline qualification; advanced features optional |
| M6 | 14–15 | ABI/SDK | external mock/CPU | conformance/optional speculation | required ABI; speculation optional |
| M7 | 16 | packaging/service | target smoke/soak | release qualification | required |

Critical dependency chain: M0 → M1 → M2 → M3 → M5 → M6 → M7. M4 branches from M2 state contracts + M3 scheduler + M0 feasibility, joins M5 only if direct paging passes. Do not let experimental M4 block dense qualification. Do not begin production vendor NPU work before acquiring actual SDK/device (M8). Target ARM64 Linux portability means native core/CPU-ref/mock, not production NPU performance on Linux.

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
- Evidence directory `artifacts/Mx/` contains config lock, environment JSON, test summary, raw CSV/JSONL, profiler trace reference, deviations.md, gate.json. Gate states `PASS`, `FAIL`, `NOT_RUN`, `N/A` (only optional capability, explanation required). Record git commit, seed, commands and timestamp. A mandatory gate cannot pass on `NOT_RUN`.
- Store test budgets in `configs/test_profiles/*.json`; reject integer overflow/invalid context before allocation. Test small caps to reliably force pressure; avoid forcing OS-wide OOM. Never rely on swap to pass.

## Definition of Done (all milestones)

1. Builds on required targets with C++20; no Python runtime dependency, no MLX header in core.
2. Capability gating, error propagation, cancellation and buffer ownership tested for new paths.
3. No undocumented changes in dtype, context, prompt handling or sampling semantics.
4. Unit and integration tests pass, or report explicit unresolved mandatory failure; experimental capability default off.
5. Performance changes have matched baseline, raw evidence, thermal/precision/cache controls, and rollback switch.
6. Architecture changes reflected in ADR and architecture document; update public interface comments and capability matrix.

## Benchmark contract

Use identical checkpoint revision/quant format and input token IDs, fixed generated length (test mode ignores EOS consistently), same KV precision, sampling policy and warm/cold cache conditions. Freeze benchmark workloads and goodput SLOs at M0; if M3 reveals baseline harness mismatch, change with ADR before tuning, rerun baseline. Use a warmup plus at least 10 independent measured runs for batch-1; for concurrency use at least five trace replays and sufficient requests/tokens for percentiles (report sample count and uncertainty; aim ≥1000 requests for P99 TTFT). Report median plus spread; increase repetitions for noisy results. Report cold load and compile separately. P99 not meaningful from a handful of samples. Record thermal state/power mode and randomized alternating A/B order when feasible.

TTFT = first emitted token timestamp minus admission API arrival (also report queue and prefill separately). ITL = interval between emitted tokens of a request; TPOT = (last−first)/(output_count−1) for ≥2 tokens. Goodput = count of requests meeting both frozen TTFT and per-request ITL/TPOT SLO per elapsed wall second; define which per-request latency statistic and SLO in profile. Include rejected/cancelled requests separately; no silent denominator changes. Record input/output lengths, seed, timestamp, max active sessions, token budget, cache hits, memory measurements and dropped trace records. For pure GPU timing distinguish submit, device execution when available, and completion observed; do not subtract asynchronous host intervals as if they were GPU timings.

## Release profiles

- `dense-stable`: native MLX, dense cache, unified scheduling with supported compatible batching, budget governor, CLI, reference CPU/mock and ABI SDK. Mandatory correctness and resource gates.
- `paged-stable`: additionally passes M4 direct physical addressing, safety, parity and performance gates. Otherwise `paged-experimental` opt-in if safe, or `unsupported` if unsafe/unproven; no default use.
- `spec-experimental`: optional greedy speculation after M6 transaction correctness and benefit; no stochastic equivalence claim.
- `vendor-ready`: ABI conformance only; not a claim of real vendor NPU compatibility. Actual vendor qualification is M8.

## References to detailed plans

M0–M7 are in this directory. The original summary roadmap is retained and refined at `../03-implementation-roadmap.md`; the normative execution/ownership amendments are in `../02-detailed-architecture.md`, section 14.
