# Real-model availability (M0.03)

**State: NOT_RUN for both nominated checkpoints.** This file records what was
checked, what could not be checked, and what must happen before the rows can
become `PASS`.

## Environment check (2026-12-02, nominated M5)

| Check | Result |
|---|---|
| Network to `huggingface.co` | **FAIL** — `curl` connection reset |
| HuggingFace cache `~/.cache/huggingface/hub` | absent |
| `~/Models`, `~/models` | absent |
| Local `*.safetensors` (bounded search) | none found |
| `mlx` | 0.30.5 installed |
| `mlx-lm` | **not installed** |
| `transformers` / `safetensors` / `tokenizers` / `torch` | not installed |
| NumPy | 2.4.6 installed |

The manifests were therefore written with `lock_model.py scaffold`. They pin
the repository names, licenses, expected configs and complete architecture-derived
tensor inventories, but every artifact-dependent field is null or `NOT_RUN`.

## Model rows

### Qwen2.5-1.5B-Instruct (first real model)

| Field | Value | State |
|---|---|---|
| Repository | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | name pinned |
| Requested revision | `main` | unresolved |
| Resolved commit | `null` | **NOT_RUN** |
| License | Apache-2.0 (model card claim) | not verified against a local license file |
| Config | hidden 1536, 28 layers, 12 heads, 2 KV heads, head dim 128, FFN 8960, vocab 151936 | architecture-derived |
| Quantization | affine 4-bit, group 64, BF16 scales/biases | expected MLX layout |
| Inventory | 732 entries, including Q/K/V biases and tied `lm_head.weight` | architecture-derived |
| Weight SHA-256 | `null` | **NOT_RUN** |
| Tokenizer SHA-256 | `null` | **NOT_RUN** |
| Real-model oracle | — | **NOT_RUN** |

### Qwen3-4B (optimization model)

| Field | Value | State |
|---|---|---|
| Repository | `mlx-community/Qwen3-4B-4bit` | name pinned |
| Requested revision | `main` | unresolved |
| Resolved commit | `null` | **NOT_RUN** |
| License | Apache-2.0 (model card claim) | not verified against a local license file |
| Config | hidden 2560, 36 layers, 32 heads, 8 KV heads, head dim 128, FFN 9728, vocab 151936 | architecture-derived |
| Quantization | affine 4-bit, group 64, BF16 scales/biases | expected MLX layout |
| Inventory | 904 entries, including per-head Q/K RMSNorm weights | architecture-derived |
| Weight SHA-256 | `null` | **NOT_RUN** |
| Tokenizer SHA-256 | `null` | **NOT_RUN** |
| Real-model oracle | — | **NOT_RUN** |

Note: Qwen3 decouples `head_dim` from `hidden_size / num_attention_heads`
(2560 / 32 = 80, but `head_dim` is 128). The validator enforces the declared
`head_dim` and `num_key_value_heads` divisibility, not the Qwen2 equality.

## What was verified without the weights

- The manifests pass `lock_model.py validate`: schema, config consistency,
  duplicate/missing/unexpected tensor checks, shape checks, quantized
  weight/scales/biases triples, tied aliases, and Qwen3 Q/K norm presence.
- Removing any Qwen3 `q_norm.weight` / `k_norm.weight` entry fails validation
  and names the missing tensors (covered by `T-M0-03.contract`).
- A synthetic safetensors root with an unexpected tensor is rejected by
  `lock_model.py lock`, naming both the unexpected and missing tensors.
- The tokenizer policy, special IDs and ChatML template are recorded.

## What remains unverified

- Resolved repository commits and per-file SHA-256 values.
- The actual shard inventory, tensor shapes, packed word dtype, scale/bias
  dtype and pack orientation.
- The tokenizer files, normalization behavior and exact template rendering
  (especially Qwen3 thinking/no-thinking).
- The pinned MLX-LM real-model oracle, per-tensor real-model tolerances and
  greedy top-1 margins.

## How to close the rows

```sh
# 1. Download one pinned revision locally. Keep weights out of git.
huggingface-cli download mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --revision <commit-or-tag> \
  --local-dir ~/Models/Qwen2.5-1.5B-Instruct-4bit

# 2. Lock the manifest. This validates the full inventory, computes per-file
#    SHA-256 and records the resolved commit.
python3 -I tools/convert/lock_model.py lock \
  --model-root ~/Models/Qwen2.5-1.5B-Instruct-4bit \
  --out fixtures/manifests/qwen2.5-1.5b-instruct.json \
  --id qwen2.5-1.5b-instruct-4bit \
  --repository mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --revision <commit-or-tag> --resolved-commit <sha> \
  --license-spdx Apache-2.0

# 3. In a pinned MLX-LM environment, export the real-model layer/logits/KV
#    fixtures and freeze their tolerances, then update this file and the
#    manifest verification rows.
```

Repeat for `mlx-community/Qwen3-4B-4bit`.

## Optional models

- Qwen3-8B: `NOT_RUN` — not nominated for M0.03.
- Llama 3.2 1B/3B: `NOT_RUN` — second architecture, out of scope until after
  Qwen parity.
