# M3 — Unified scheduling, dense batching and chunked prefill

**Weeks 7–8 | Required | Depends M2 | A scheduler, B batch lowering, C trace replay**

Goal: multiplex sessions with bounded latency and memory, using the same cursor model for prompt, decode and replay. Do not claim mixed/ragged execution unless backend implements it. Implement deterministic simple policy first; calibrate time model after correctness.

## M3.01 — Scheduler input/output and progress accounting (A)

**Targets:** `src/scheduler/{scheduler,request_view,policy}.cpp`, `src/execution/batch_ir.cpp`.

Request view contains C committed KV, H known history length, E emitted output count, phase and pending sample; demand H−C, q>0 unless terminal. History may include emitted token not yet computed. Replay after preemption computes known tokens without sampling or emission until last known input; if pending sample already emitted and replay processes it, next logits may sample new token only at the correct frontier. Store per-plan `emit_policy` (none/next-token/verify) and expected cursor interval. Select compatible model, state layout, mode, dtype, shape and backend profile. Stable tie-break by priority/age/arrival sequence/slot. Introduce max requests, max batched query tokens, chunk cap, predicted iteration duration and reserve memory. Build deterministic plan, reserve transactionally, never submit partial invalid batch. Keep scheduler pure with explicit resource snapshot and clock; no backend calls in policy ranking.

**T-M3-01:** example p=5, chunk=2 → commits 2,4,5 and emits first output once; decode commits sixth known token and emits next; preemption/replay no duplicate; max output/EOS; deterministic tie-break, token budget conservation and incompatible group rejection.

## M3.02 — Admission, fairness and memory pressure policy (A; M3.01)

**Targets:** `src/scheduler/{admission,fairness,preemption}.cpp`.

Decode-first reservation protects interactive work; limit total decode token budget and rotate eligible requests, use age/service credit and periodic prefill quota to avoid starvation. Admit prompt only if minimum feasible state+workspace and eventual context policy permit (distinguish current reservation from worst-case admission guarantees); enforce max queue and deadline. When predicted time exceeds target reduce prefill chunk, never split single decode token; report unavoidable target miss. If pressure prevents progress, select inactive prefix eviction (M4) then low-priority non-inflight preemptable session with replay history; avoid immediate re-admission thrash using hysteresis/credit. When no feasible request, wait for event rather than busy loop. Prefix score initially zero; extension point M4. Define fairness bound in controlled fixture where workload load/capacity feasible, no promise under overload.

**T-M3-02:** mixed long/short arrivals, starvation test, oversized request reject, deadline expiry, pressure with no candidate, preempt/resume order, low-priority aging, no infinite loop on full budget; trace explains admission and deferral reason.

## M3.03 — Dense compatible batched execution (B; M3.01)

**Targets:** `backends/mlx/model/batch_forward.cpp`, `backends/mlx/cache/batch_dense.cpp`, `src/execution/shape_policy.cpp`.

Start equal-length decode cohort to validate `[B,H,Q,D]` shape and per-row position. Next handle variable contexts with bounded padding/masks, explicit per-sequence lengths, mask invalid past/future/padded positions. Padded work and extra cache copies must be included in memory estimates and cost model; avoid repeatedly concatenating all histories if profiling shows cost (persistent dense batch slots/compatible buckets as candidate, capability restrict if needed). Do not compute logits for padding. Handle join/leave and remap stable request slots to temporary dense batch indices; return results with request generation and expected cursor. Different prefill chunks may be separate cohorts; mixed decode+prefill only after dedicated correctness path. Keep B=1 dense path available. Compare native MLX-LM batch cache implementation for masks and copy costs, not assume same internal API.

**T-M3-03:** B=1/2/4/8, equal and unequal histories, lengths near bucket boundary, reorder rows, join/leave, invalid padded rows; per-request logits and generation match individual execution within locked tolerance; memory estimate covers padding/staging; explicit fallback metrics. No out-of-bounds read from padded slot.

## M3.04 — Chunked prefill and selected logits (B/A; M3.01, M3.03)

**Targets:** `src/scheduler/chunk_policy.cpp`, `backends/mlx/model/prefill.cpp`.

Chunk candidates 128/256/512/1024 or smaller if budget limited. For chunk starting at C, absolute positions C…C+q−1; each query at j sees keys ≤C+j. Preserve past cache; only final prompt/replay frontier samples. No intermediate full-vocab host transfer. Interleave compatible decode and prefill iterations when mixed batching absent. Optimize chunk size based on ITL target and measured prefill cost; report time model uncertainty. Protect long prompt completion with quota even under steady decode load. If backend cannot do chunked prefill for specific model profile, reject feature configuration or explicit whole-prefill mode.

**T-M3-04:** full vs chunk prefill equivalence for q=1, uneven last chunk, multi-session and nonzero starting C; no intermediate token output; cancellation between chunks; peak workspace bounded by candidate, not full prompt; compare mixed trace with chunking disabled.

## M3.05 — Cost model and scheduler calibration (A/C; M3.03–04)

**Targets:** `src/scheduler/cost_model.cpp`, `tools/bench/calibrate.py`, `configs/cost_profiles/`.

Measure device/host iteration costs by mode, batch size, query tokens, context lengths, shape padding, dtype/layout and model identity. Start lookup table plus conservative interpolation; use context-dependent feature (sum query×attended length, weight read amortization, padding), separate prefill and decode; no extrapolation silently outside measured region. Estimate p90 or conservative margin for ITL target and update EWMA by profile after stable samples. Persist keyed to hardware/model/MLX revision; invalidate mismatched config. Record predicted vs actual critical time and residual; when unknown use conservative cap. Tune token/chunk budgets with fixed trace, not by changing SLO after results.

**T-M3-05:** held-out combinations, report median absolute percentage error and p90 underprediction; initial target ≤25% median relative error on nominated profile, otherwise conservative cap and document. Cost feedback deterministic for same trace. No claim of hard deadline guarantee.

## M3.06 — Trace-driven benchmark and optional loopback server (C/A; M3.01–05)

Implement reproducible arrival replay, client consumption rates, fixed output count, record scheduled vs real arrivals and queueing. Compare static/whole prefill, decode-first chunked policy and batch sizes 1/2/4/8; record padding work, batch utilization, rejected/recomputed tokens and peak footprint. Optional lightweight OpenAI-compatible subset server loopback with bounded SSE, explicit unsupported endpoints, auth/TLS external deployment not default; embedded API remains required. Test slow reader and disconnected client. No dependency on server for CLI or core.

**T-M3-06:** target P95 ITL improvement ≥20% on mixed trace vs own whole-prefill baseline, report TTFT tradeoff; batch-1 regression ≤5% vs M1 matched; all accepted requests terminal; fairness and no hidden OOM. Performance target is not fabricated if trace unsuitable—report miss and revise policy or gate.

### Gate M3

Required: unified cursor policy, compatible dynamic batching, chunked prefill with parity, deterministic replay, bounded memory and fairness in feasible controlled workload. Optional ragged/mixed and server advertise only when validated. Deliver cost profile, scheduler trace, performance A/B, policy configuration and M4 integration contract. Maintain dense fallback as independently tested stable path.
