# Model and tokenizer support (M0.03)

Status: **initial lock, not a qualification claim.** The tiny synthetic fixture
is reproducible and checked in. The two real-model manifests are
**architecture-derived acquisition manifests**: no local checkpoint, no network
and no pinned MLX-LM environment were available when they were written, so their
revision commits, file hashes, tokenizer digests and numerical oracle rows are
`NOT_RUN`. Do not describe either real model as verified or parity-matched until
those rows are replaced with local evidence.

Evidence: `artifacts/M0/M0.03/`. Contract: `tests/golden/fixture_contract.py`
(`T-M0-03`). Manifests: `fixtures/manifests/`.

## Support status

| Model | Manifest | Architecture | Quantization | Availability | Oracle | Notes |
|---|---|---|---|---|---|---|
| Tiny synthetic GQA | `fixtures/manifests/tiny-gqa.json` | `tiny-gqa` | affine 4-bit, group 16, fp32 scales/biases | **PASS** (generated) | **PASS** | Checked in; deterministic seed `20251202`. |
| Qwen2.5-1.5B-Instruct | `fixtures/manifests/qwen2.5-1.5b-instruct.json` | `qwen2` | affine 4-bit, group 64, BF16 scales/biases | **NOT_RUN** | **NOT_RUN** | MLX community 4-bit checkpoint; weights stay local. |
| Qwen3-4B | `fixtures/manifests/qwen3-4b.json` | `qwen3` | affine 4-bit, group 64, BF16 scales/biases | **NOT_RUN** | **NOT_RUN** | Optimization model; per-head Q/K RMSNorm. |
| Qwen3-8B | — | `qwen3` | — | **NOT_RUN** | **NOT_RUN** | Optional; not nominated for M0.03. |
| Llama 3.2 1B/3B | — | `llama` | — | **NOT_RUN** | **NOT_RUN** | Second architecture; out of scope until after Qwen parity. |

`NOT_RUN` is not a pass. It means the required artifact or environment was not
present. The manifests deliberately record `null` weight/tokenizer digests and
`verification.real_model_files = NOT_RUN`; the validator rejects a manifest that
claims `PASS` without the corresponding file hashes.

## Locked model definitions

### Tiny synthetic GQA decoder

The fixture is a two-layer grouped-query decoder with the same operators as the
target models. It is small enough to commit and deterministic enough to
regenerate byte-for-byte.

| Field | Value |
|---|---|
| Vocabulary | 260 (byte IDs 0–255, `<|bos|>` 256, `<|eos|>` 257, `<|pad|>` 258, `<|user|>` 259) |
| Hidden / layers | 32 / 2 |
| Query heads / KV heads / head dim | 4 / 2 / 8 |
| Intermediate size | 64 |
| Attention | causal GQA, RoPE `theta = 10000`, per-head Q/K RMSNorm |
| MLP | SwiGLU (`silu(gate) * up`, down projection) |
| Norm | RMSNorm, `eps = 1e-5` |
| Output projection | tied to `model.embed_tokens.weight` |
| Max positions | 64 |
| Seeds | generator seed `20251202`; per-tensor SplitMix64 streams derived from `sha256(seed:name)` |

The checked-in weights are stored in `fixtures/tiny-gqa/weights/tensors.bin`
with a JSON index (`weights/index.json`). The canonical weight digest is over
sorted tensor names, dtype, shape and little-endian payload. Oracle slices are
in `fixtures/tiny-gqa/oracle/slices.json`; the tokenizer policy and exact token
IDs are in `fixtures/tiny-gqa/tokenizer.json`. The checked-in
`fixtures/tiny-gqa/manifest.json` is a slim manifest that points at
`oracle/slices.json`; the full lock (including inline oracle records) is
`fixtures/manifests/tiny-gqa.json`.

### Qwen2.5-1.5B-Instruct (nominated first real model)

| Field | Expected value | Status |
|---|---|---|
| Repository | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | Name pinned; commit **NOT_RUN** |
| License | Apache-2.0 | Recorded; verify against the model card when locking |
| Hidden / layers | 1536 / 28 | Architecture-derived; **NOT_RUN** against local files |
| Query heads / KV heads / head dim | 12 / 2 / 128 | Architecture-derived |
| Intermediate size / vocabulary | 8960 / 151936 | Architecture-derived |
| Attention bias | Q/K/V biases present | Architecture-derived |
| Q/K norm | absent | Architecture-derived |
| Tied embeddings | true | Architecture-derived |
| RoPE theta / max positions | 1000000 / 32768 | Architecture-derived |
| Quantization | affine 4-bit, group 64, BF16 scales/biases | Expected MLX layout |

Tensor inventory: 732 entries, including packed weight/scales/biases triples for
every quantized matrix, Q/K/V attention biases, both layer norms and the tied
`lm_head.weight -> model.embed_tokens.weight` alias.

### Qwen3-4B (nominated optimization model)

| Field | Expected value | Status |
|---|---|---|
| Repository | `mlx-community/Qwen3-4B-4bit` | Name pinned; commit **NOT_RUN** |
| License | Apache-2.0 | Recorded; verify against the model card when locking |
| Hidden / layers | 2560 / 36 | Architecture-derived; **NOT_RUN** against local files |
| Query heads / KV heads / head dim | 32 / 8 / 128 | Architecture-derived; `head_dim` is decoupled from `hidden_size / heads` |
| Intermediate size / vocabulary | 9728 / 151936 | Architecture-derived |
| Attention bias | absent | Architecture-derived |
| Q/K norm | per-head RMSNorm, weight shape `[head_dim]` | Architecture-derived; omission is a hard validation error |
| Tied embeddings | true | Architecture-derived |
| RoPE theta / max positions | 1000000 / 40960 | Architecture-derived |
| Quantization | affine 4-bit, group 64, BF16 scales/biases | Expected MLX layout |

Tensor inventory: 904 entries. The validator derives the expected inventory from
the config, so a Qwen3 checkpoint that omits any `q_norm.weight` or
`k_norm.weight` fails by name (`T-M0-03` covers this mutation).

## Quantization layout

All nominated checkpoints use MLX affine quantization:

```text
dequantized = q * scale + bias
q ∈ [0, 2^bits - 1] (unsigned)
scale, bias: one per (output row, group)
group_size: 16 for tiny-gqa, 64 for the Qwen profiles
```

- Packed words are `uint32`, row-major, `32 / bits` values per word.
- Tiny fixture pack order is `low-nibble-first`: the first value occupies the
  lowest `bits` of the word. The generator can emit `high-nibble-first` to prove
  that pack orientation is part of the digest.
- Scaled shapes are `[out_features, in_features / group_size]`.
- Scales and biases are `float32` in the tiny fixture and expected `bfloat16`
  in the Qwen MLX checkpoints. A lock records the dtype actually found; a
  mismatch in packed word dtype is a hard error.
- No silent dequantization fallback is permitted: unknown `mode`, `bits`,
  `group_size`, pack order or scale/bias dtype must fail closed.

The tiny fixture's quantization is intentionally *mathematically equivalent but
not byte-identical* to `mlx.core.quantize`: it uses the same affine semantics
and word layout so that M1's loader can be exercised without requiring MLX at
generation time.

## Tokenizer and template policy

### Tiny fixture

- Byte-level tokenizer: every UTF-8 byte is one token ID (0–255). This makes
  multilingual, whitespace and boundary IDs exact and dependency-free.
- Normalization is `none`. The generator can switch to `nfkc`/`nfd`/`nfc`/`nfkd`
  to prove that normalization is part of the tokenizer digest.
- `<|user|>` is an added token and is matched literally in user text. The
  special tokens `<|bos|>`, `<|eos|>` and `<|pad|>` are **not** parsed from user
  text; they are injected by the template.
- Template policy: `[bos, user] + byte-encode(text) + [eos]`. Exact IDs are
  exported in `fixtures/tiny-gqa/tokenizer.json`.
- Fixtures include empty, BOS-only, whitespace, multilingual, added-token,
  special-literal, NFKC probe, maximum-shape (64 bytes) and nonzero-position
  cases.

### Qwen profiles

- HF byte-level BPE tokenizer, no Unicode normalization, byte fallback.
- Special IDs recorded: `<|endoftext|>` 151643 (pad), `<|im_start|>` 151644,
  `<|im_end|>` 151645 (EOS for chat).
- ChatML template: `<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n`.
- Qwen3 adds an `enable_thinking` switch. The runtime must select one policy
  explicitly; it must not silently flip between thinking and non-thinking
  rendering. The exact template is **NOT_RUN** until verified against the local
  `tokenizer_config.json`.
- Token-ID input is mandatory even if a text adapter is delayed. M1 must accept
  and return token IDs with the locked tokenizer semantics.

## Oracle fixture contract

Each exported record carries token IDs, absolute positions, a selection
descriptor and per-stage values for `float32`, `float16` and `bfloat16`:

```text
embedding, attn_norm, q_rot, k_rot, v, attn_out, residual1,
ffn_norm, gate, up, ffn_out, residual2, final_norm, logits,
k_cache, v_cache
```

- Per-layer keys are `layers.{0,1}.<stage>`. The top-level per-layer stage keys
  are a convenience view of layer 0; consumers that need every layer must read
  the per-layer keys.
- Prefill records cover templated hello/empty, multilingual, whitespace,
  nonzero-position and maximum-shape prompts.
- Decode records cover the first three greedy steps for two prompts, with the
  token history and cache slices retained.
- Slices are flattened row-major in `position, head, dim` order. `-1` denotes
  the last position. Logits export the full vocabulary at the final position.
- Tolerances are frozen per dtype and stage as
  `atol + rtol * |reference|`, derived from a float64 reference and rounded up.
  `stage_scale` records the magnitude used to bound the relative term.
- Greedy top-1 margins are recorded for every exported step. A synthetic
  near-tie diagnostic (`[1.0, 1.0 + 1e-4]`) freezes the lowest-index-wins tie
  policy; it is not a model output.
- The reference oracle is offline Python. A separate MLX cross-check
  (`tests/golden/oracle_mlx_check.py`) re-runs the same fixture through
  `mlx.core` when MLX is installed. The registered check uses the CPU device:
  on the pinned MLX 0.30.5 build, small float32 GPU matmuls deviate from the
  reference (up to ~0.11% here), while CPU agrees to float32 roundoff. That
  device finding is recorded in `artifacts/M0/M0.03/gpu_precision.md`; do not
  silently widen the frozen tolerances for GPU comparisons. The real-model
  pinned MLX-LM oracle is **NOT_RUN** in this environment.

## Reproduce and verify

From the repository root:

```sh
# Regenerate the locked fixture into a clean directory and compare digests.
python3 -I tools/oracle/export_fixture.py verify \
  --manifest fixtures/manifests/tiny-gqa.json --out /tmp/tiny-gqa-verify

# Validate every manifest and its derived inventory.
python3 -I tools/convert/lock_model.py validate \
  --manifest fixtures/manifests/tiny-gqa.json
python3 -I tools/convert/lock_model.py validate \
  --manifest fixtures/manifests/qwen2.5-1.5b-instruct.json
python3 -I tools/convert/lock_model.py validate \
  --manifest fixtures/manifests/qwen3-4b.json

# Full contract (also registered as CTest T-M0-03).
python3 -I tests/golden/fixture_contract.py --repo-root .
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-03'
```

The contract proves, from an empty output directory:

1. the regenerated weight hash equals the lock;
2. token IDs are byte-exact;
3. every required tensor or declared tied alias is present;
4. one-field quantization or tokenizer mutations change the expected digest;
5. an incomplete inventory fails naming the offending tensor;
6. a missing lock fails naming the path;
7. a Qwen3 manifest without Q/K norm mappings fails naming both tensors.

## Offline acquisition (when a local copy exists)

Weights are never committed. To replace a `NOT_RUN` row:

```sh
# 1. Download one pinned revision into a local directory. Keep it out of git.
huggingface-cli download mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --revision <commit-or-tag> \
  --local-dir ~/Models/Qwen2.5-1.5B-Instruct-4bit

# 2. Verify the license and lock the manifest. This computes per-file SHA-256,
#    validates the full inventory, and records the resolved commit.
python3 -I tools/convert/lock_model.py lock \
  --model-root ~/Models/Qwen2.5-1.5B-Instruct-4bit \
  --out fixtures/manifests/qwen2.5-1.5b-instruct.json \
  --id qwen2.5-1.5b-instruct-4bit \
  --repository mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --revision <commit-or-tag> --resolved-commit <sha> \
  --license-spdx Apache-2.0

# 3. Re-run T-M0-03 and record the pinned real-model oracle separately.
```

The lock command fails closed on missing, unexpected, duplicate or shape-mismatched
tensors, on a tied alias that also appears as stored weights, and on a packed
weight whose dtype is not `uint32`. It reports each offending tensor by name.

## Failure policy

- Unsupported architecture, quantization mode/bits/group, pack order, tokenizer
  normalization or template is an explicit error, never a fallback.
- A manifest that claims `real_model_files = PASS` without file hashes is
  invalid.
- A manifest that removes Q/K norm entries from a Qwen3 inventory is invalid.
- A fixture whose regenerated weight, tokenizer, quantization, inventory or
  structural digests differ from the lock is invalid.
- Missing hardware, models or network access is `NOT_RUN`, never `PASS`.
