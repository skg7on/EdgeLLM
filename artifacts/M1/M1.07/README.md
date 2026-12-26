# M1.07 — Qualify Qwen3 and measure batch-1 native throughput

> **Raw evidence pruned.** Raw test log `ctest.log` was pruned from this
> directory; summary evidence is retained and the raw snapshot remains in git
> history at `fde058c59e9353e711b284625bae0aff57c58aae`.

**Date:** 2026-12-12
**Work package:** M1.07 (issue #17)
**Branch:** `claude/qwen3-qualify-throughput-13e887`
**Contract:** `T-M1-07` (`tests/golden/qwen3_decoder.cpp`, `tests/perf/native_baseline.py`)
**Revision:** `8ffa840`

The Qwen3 recipe — split-half (non-interleaved) RoPE, nonidentity per-head Q/K
RMSNorm applied before RoPE, and an attention width that differs from the hidden
size — is qualified through the native MLX path against a deterministic oracle.
The real Qwen2.5-1.5B-Instruct checkpoint is run natively and compared stage by
stage to the matched MLX-LM reference: token IDs match exactly and the KV dtype
is FP16, while warm batch-1 prefill and decode throughput are measured with a
documented shortfall below the 0.90 target.
[Gate](gate.json) · [Comparison](comparison-qwen2.5-batch1.json)

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Qwen3 head dimensions (head_dim 16, Hq 8, Hkv 4) | **PASS** | `T-M1-07.qwen3` |
| Attention width 128 != hidden 64 (Qwen3 shape property) | **PASS** | `T-M1-07.qwen3` |
| Nonidentity per-head Q/K norm weights are bound | **PASS** | `T-M1-07.qwen3` |
| Logits and cache roots match the pre-RoPE oracle | **PASS** | `T-M1-07.qwen3` |
| Test catches a missing Q/K norm | **PASS** | disabled-norm run → 55 failures |
| Comparison helper: 0.89 fails, 0.91 meets the 0.90 threshold | **PASS** | `T-M1-07.baseline` |
| Comparison helper rejects mismatched KV dtype / cache / model | **PASS** | `T-M1-07.baseline` |
| Real Qwen2.5 token-ID parity vs MLX-LM | **PASS** | 257 tokens × 10 reps, exact match |
| Real Qwen2.5 KV dtype | **PASS** | float16, matched (read from the reference cache) |
| Warm batch-1 prefill ratio | **0.800** | below 0.90, shortfall preserved |
| Warm batch-1 decode ratio | **0.645** | below 0.90, shortfall preserved |
| Locked Qwen3-4B real-checkpoint parity | **FAIL** | bfloat16 binds but greedy diverges at a bfloat16 tie (precision mismatch) |

## Throughput results (warm batch-1, Qwen2.5-1.5B-Instruct)

2048-token prompt, 256 greedy decode tokens, FP16 KV, ten warmed repetitions
with matched stage boundaries (native prefill includes the first greedy token)
and matched warmup:

| Stage | Native tps (median) | Reference tps (median) | Ratio |
|---|---|---|---|
| Prefill | 3585.9 | 4484.2 | **0.800** |
| Decode | 69.8 | 108.2 | **0.645** |

Both ratios fall short of the 0.90 target. Raw per-run samples and cold costs
are in [comparison-qwen2.5-batch1.json](comparison-qwen2.5-batch1.json); the
earlier three-repetition numbers (0.827 prefill, 0.687 decode) were produced
with mismatched stage boundaries and warmup and are superseded.

The decode shortfall is dominated by the dense KV re-concatenation: `forward_dense`
rebuilds the full past-plus-current KV tensor on every decode step
(`concatenate({past_k, k})`), which is O(n) per step and O(n²) across a decode.
The prefill shortfall is smaller and sits in the single-pass prefill plus the
float32→float16 causal-mask cast. Both are handed to M5 as measured bottlenecks,
not silently widened or fallen back.

## What was produced

| Component | Files |
|---|---|
| Qwen3 synthetic fixture (source) | `fixtures/qwen3/{manifest.json,weights/,oracle/slices.json,tokenizer.json}` |
| Qwen3 single-shard safetensors fixture | `fixtures/qwen3-safetensors/{manifest.json,model.safetensors,model.safetensors.index.json}` |
| Fixture generator (Qwen3 recipe + split-half RoPE) | `tools/oracle/export_fixture.py` |
| Safetensors converter | `tools/convert/make_qwen3_safetensors.py` |
| Qwen3 golden decoder test | `tests/golden/qwen3_decoder.cpp` (`T-M1-07.qwen3`) |
| Native/reference comparison helper | `tools/bench/run_native.py` |
| Comparison contract test | `tests/perf/native_baseline.py` (`T-M1-07.baseline`) |
| Native batch-1 benchmark binary | `backends/mlx/bench/native_bench.cpp` |
| Matched MLX-LM reference runner | `tools/bench/reference_batch1.py` |
| FP16 mask + attention-bias fixes | `backends/mlx/model/{attention,qwen2}.cpp`, `decoder.hpp` |

## Real-checkpoint fixes this package required

The tiny-gqa fixture never exercised two Qwen2.5 features, so running the real
checkpoint surfaced and fixed them:

- **FP16 KV mask**: the causal mask was hardcoded float32; with FP16 scales the
  Q/K/V are FP16 and SDPA rejected the float32 mask. `gqa_attention` now casts
  the mask to the query dtype.
- **Attention biases**: Qwen2.5 declares `attention_bias: true` (Q/K/V projection
  biases). `bind_model` and `layer_forward` now bind and apply them.

## Not run and why

- **Locked Qwen3-4B (`FAIL`).** The bfloat16 path binds and runs (36 layers,
  bfloat16 KV, ~3.0 GB peak). The forward now computes in the scale dtype
  (bfloat16), so the prefill logits match MLX-LM exactly; decode is within
  ~1 bfloat16 ulp but diverges at a near-tie (MLX-LM margin 0.0). Bit-identical
  parity would need MLX-LM's exact kernel and accumulation order.
- **Qwen3-8B (`NOT_RUN`).** No lock or budget; the issue scopes it out.
- **Linux ARM64 (`NOT_RUN`).** MLX is Apple-only; the fixture generator and
  comparison contract are stdlib-only and portable.

## Environment

| Environment | State | Note |
|---|---|---|
| macOS ARM64 (local, M5) | PASS | 53/53 tests pass; native release build measured. |
| MLX-LM reference | 0.30.6 | installed in a local venv with mlx 0.30.5. |
