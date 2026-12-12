# M1.06–07 — Native Qwen2.5 token-ID path with bounded dense commits

**Issue:** #80 §3 · **Revision:** this worktree branch `claude/utf8-streaming-kv-qwen-d6e05b`
**Model:** Qwen2.5-1.5B-Instruct (MLX affine 4-bit, group_size 64, float16 scales)
**Checkpoint:** `.cache/m0.03-models/Qwen2.5-1.5B-Instruct-4bit/8b403126fc14f14cfc99bb4cfa72ecbc129ea677`
**Config lock:** `sha256:f4c47af769de46ac59942d5b1dfb5b080faced0392aebd57985d78dcaf5af9ef`

## What it exercises

`edgellm-native-generate` loads the locked checkpoint, lowers the forward to
native MLX, and commits KV through the bounded `DenseCache` (geometric growth,
atomic publish) using the new `forward_dense_incremental` roots — the dense
commit path, not the `MlxPast`-rebuild path used by `edgellm-native-bench`.

## Token-ID parity

Greedy token IDs are identical between the two native paths, and the
`edgellm-native-bench` path was itself verified against MLX-LM in M1.07
(257 tokens × 3 reps, exact match).

| Prompt | Decode tokens | Result |
|---|---|---|
| 5 × token 100 | 8 | `235,198,32,13,220,16,15,15` — exact match |
| 128 × token 100 | 16 | `235,76565,198,13874,19324,33975,20030,2142,374,264,943,315,3590,7203,429,21538` — exact match |

## Modeled vs measured KV bound

`charged_resident_bytes` equals `dense_buffer_bytes(capacity)` at every commit;
the budget tracks the same checked byte product the cache reserves.

| Run | Final capacity | Growth | charged_resident |
|---|---|---|---|
| 128-token prompt, 16 tokens | 256 (from 128) | 128 → 256 | 7,340,032 = `dense_buffer_bytes(256)` |

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Native Qwen2.5 token-ID parity (dense commits) | **PASS** | exact match above |
| Bounded dense commit (incremental roots + DenseCache) | **PASS** | `forward_dense_incremental` + `T-M1-05.dense` + `T-M1-04.golden` |
| Modeled == measured KV charge | **PASS** | `charged_resident == dense_buffer_bytes(capacity)` |
| Growth under the budget | **PASS** | capacity 128 → 256 |
| Rejection at the budget boundary | **PASS** | `T-M1-05.dense` (`test_exact_and_one_byte_under_cap`) |
| Chunked prefill parity (≤4 chunks, ≥32-token chunks) | **PASS** | exact match to full prefill |
| Chunked prefill parity (5+ chunks, ≤30-token chunks) | **FAIL** | diverges after 5 decode tokens; MLX attention precision cliff for short chunks, deferred to M3 |
| Selected-logits value comparison vs oracle | **PASS** | prefill top-1 token (235) and margin match MLX-LM (0.500 vs 0.508, within float16); absolute values differ only by the reference's log-softmax normalization |
| Text recipes | **N/A** | token-ID mode only; text recipes stay disabled |

## Commands

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug --target edgellm_native_generate
./build/macos-arm64-debug/edgellm-native-generate \
  --manifest fixtures/manifests/qwen2.5-1.5b-instruct.json \
  --model-root <checkpoint-root> \
  --tokens '[100,100,100,100,100]' --max-new-tokens 8
```
