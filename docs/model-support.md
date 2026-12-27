# Model and tokenizer support (M0.03)

M0.03 locks the tiny synthetic fixture and the two nominated MLX Qwen checkpoints. The table describes reference oracle coverage. Native inference qualification belongs to M1.

Evidence is indexed in [M0.03](../artifacts/M0/M0.03/README.md). Verified snapshots live locally. The manifest, tokenizer and weight digests identify the inputs used by the M0.04 comparison workloads.

## Support status

| Model | Manifest | Reference | Weight/scales and KV | Context exercised |
|---|---|---|---|---|
| Tiny synthetic GQA | `tiny-gqa.json` | Deterministic Python oracle and MLX CPU cross-check | Synthetic uint32 affine weights, FP32 scales/biases, exported FP32/FP16/BF16 cases | 64 |
| Qwen2.5-1.5B-Instruct | `qwen2.5-1.5b-instruct.json` | MLX-LM Qwen2 recipe on Apple M5 | uint32 packed weights, FP16 scales/biases and FP16 KV | 2,048 |
| Qwen3-4B | `qwen3-4b.json` | MLX-LM Qwen3 recipe on Apple M5 | uint32 packed weights, BF16 scales/biases and BF16 KV | 2,048 |
| Qwen3-8B | — | **NOT_RUN**, optional profile outside M0.03 | — | — |
| Llama 3.2 1B/3B | — | **NOT_RUN**, later architecture | — | — |

Manifests are under `fixtures/manifests/`. The real acquisition locks bind the snapshot bytes and do not change when a new oracle run is recorded. See [real-model evidence](../artifacts/M0/M0.03/real_model_availability.md) for the numerical qualification results.

## Native recipe validation (M1.01)

`parse_model_spec` and `validate_inventory` validate the locked tiny-GQA,
Qwen2.5-1.5B and Qwen3-4B recipes before any weight allocation. The C++ core
reproduces the M0.03 `config_sha256` and `inventory_sha256` values exactly and
records an M1 semantic identity digest. The validated projection layouts and the
typed rejection matrix are in `artifacts/M1/M1.01/`.

## Native inference qualification (M1.07)

`T-M1-07.qwen3` qualifies the Qwen3 recipe through the native MLX path using a
committed synthetic fixture (`fixtures/qwen3/`, single-shard safetensors copy in
`fixtures/qwen3-safetensors/`): split-half RoPE, per-head Q/K RMSNorm with
nonidentity weights applied before RoPE, and an attention width (128) that
differs from the hidden size (64). The test fails when the Q/K norm is removed
or misplaced. Evidence: `artifacts/M1/M1.07/`.

The native Qwen2.5 benchmark matches the reference greedy IDs. The
[standalone generator](../artifacts/M1/M1.07/native-generate-dense-parity.md)
exercises bounded dense commits with token IDs. The installed `edgellm`
command accepts `tiny-gqa`, the measured Qwen2.5-1.5B-Instruct FP16 text
profile and the measured Qwen3-4B BF16 text profile; see
[M1.09 evidence](../artifacts/M1/M1.09/README.md) and
[M1.10 evidence](../artifacts/M1/M1.10/README.md).

### Native CLI support

| Locked snapshot | Native MLX evidence today | Native text | Required checks |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct, FP16 KV | Verified local resolution, token-ID control and direct FP16 native text ([M1.09](../artifacts/M1/M1.09/README.md)) | **PASS** | [M1.09](implementation/detailed/M1-native-inference.md#m109--native-qwen25-text-generation), `T-M2-06.qwen25`, `T-M7-05.qwen25` |
| Qwen3-4B, BF16 KV | Verified local resolution, both thinking templates, BF16 direct replay/text and independent load/growth budget ([M1.10](../artifacts/M1/M1.10/README.md)); the historical M1.07 near-tie was a benchmark prefill chunk-boundary mismatch, preserved in [divergence.json](../artifacts/M1/M1.10/divergence.json) | **PASS** | [M1.10](implementation/detailed/M1-native-inference.md#m110--native-qwen3-4b-inference-and-text-generation), `T-M2-06.qwen3`, `T-M7-05.qwen3` |

The [acceptance commands](implementation/detailed/M1-native-inference.md#native-cli-acceptance)
use the original checkpoint directories with no extra manifest. An installed
build must pass the model's own text and ID checks before advertising it.
Qwen3-8B has no lock or native support. M1.10 qualifies the locked Qwen3-4B
checkpoint with BF16 scales/biases and KV, per-head Q/K RMSNorm before
split-half RoPE, tied output, `enable_thinking=false` default and both explicit
template variants; see [M1.10 evidence](../artifacts/M1/M1.10/README.md).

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

### Qwen2.5-1.5B-Instruct and Qwen3-4B

| Field | Qwen2.5-1.5B-Instruct | Qwen3-4B |
|---|---|---|
| Resolved checkpoint commit | `8b403126fc14f14cfc99bb4cfa72ecbc129ea677` | `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25` |
| License | Apache-2.0 | Apache-2.0 |
| Hidden / layers | 1,536 / 28 | 2,560 / 36 |
| Query heads / KV heads / head dimension | 12 / 2 / 128 | 32 / 8 / 128 |
| Intermediate / vocabulary | 8,960 / 151,936 | 9,728 / 151,936 |
| Attention parameters | Q/K/V projection biases | Per-head Q/K RMSNorm, each with shape `[128]` |
| RoPE theta / configured positions | 1,000,000 / 32,768 | 1,000,000 / 40,960 |
| Physical tensor entries | 732 | 904 |
| Output projection | Tied to the input embedding | Tied to the input embedding |

The shard index agrees with each tensor header, including physical dtype, byte offsets and shape. The Qwen3 recipe uses its explicit head dimension, so its query projection has logical shape `[4096,2560]`. Both real layouts are affine 4-bit, group 64. The tokenizer files and pinned upstream licenses also have SHA-256 receipts. [Snapshot evidence](../artifacts/M0/M0.03/real_model_availability.md)

## Quantization layout

All nominated checkpoints use MLX affine quantization:

```text
dequantized = q * scale + bias
q ∈ [0, 2^bits - 1] (unsigned)
scale, bias: one per (output row, group)
group_size: 32 for tiny-gqa, 64 for the Qwen profiles
```

- Packed words are `uint32`, row-major, `32 / bits` values per word.
- Tiny fixture pack order is `low-nibble-first`: the first value occupies the
  lowest `bits` of the word. The generator can emit `high-nibble-first` to prove
  that pack orientation is part of the digest.
- Scaled shapes are `[out_features, in_features / group_size]`.
- Scales and biases are FP32 in the tiny fixture, FP16 in Qwen2.5 and BF16 in Qwen3.
- The GPU oracle checks low-nibble-first packing and group stride against MLX dequantization with fixed sentinel values.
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

- Both pinned tokenizers use byte-level BPE with NFC and with `byte_fallback: false`. The lock includes the pretokenizer, decoder, added-token options and a digest of the chat template.
- `<|endoftext|>` is 151643 (pad), `<|im_start|>` is 151644, and `<|im_end|>` is 151645 (effective EOS). Config BOS is 151643. The pinned tokenizer has no tokenizer BOS and the oracle encodes with `add_special_tokens=false`.
- The oracle records exact input and rendered UTF-8 bytes, token IDs and streaming detokenization. Qwen3 records both explicit `enable_thinking` values. The locked chat policy defaults to `false`.
- Both ID input and native text are required for each planned Qwen CLI profile. Plain IDs without text output or string stops bypass tokenizer I/O.

## Oracle fixture contract

### Tiny synthetic fixture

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
  silently widen the frozen tolerances for GPU comparisons.

### Pinned real-model fixture

The real exporter uses the upstream Qwen recipe with dense, batch-one KV on Metal. It captures embedding, selected layer boundaries and the final logits row. The selected layers are first, middle and last. The receipt records source shapes, observed dtype, absolute query positions, selected KV positions, token history and committed KV length. Stored arrays use little-endian FP32 so downstream tools can inspect FP16 and BF16 observations without MLX.

Each traced call checks its final logits row and all valid KV roots against a separate plain forward with the same inputs. A five-token prompt exercises full prefill and `2/2/1` prefill, followed by early decode from a nonzero cache offset. A teacher-forced case fixes the later inputs and an EOS case checks early termination. The 2,048-token probe exercises the admitted cap and rejects a request beyond it. See the [run evidence](../artifacts/M0/M0.03/real_model_availability.md) for observed FP16/BF16 tolerances and greedy top-1 margins.

## Reproduce and verify

From the repository root, [set up the locked MLX-LM environment and configure
CTest](building.md#mlx-lm-tests-and-benchmarks) on macOS. The portable fixture
checks also run with a standard Python interpreter on Linux.

```sh
# Regenerate the locked fixture into a clean directory and compare digests.
.venv/bin/python -I tools/oracle/export_fixture.py verify \
  --manifest fixtures/manifests/tiny-gqa.json --out /tmp/tiny-gqa-verify

# Validate every manifest and its derived inventory.
.venv/bin/python -I tools/convert/lock_model.py validate \
  --manifest fixtures/manifests/tiny-gqa.json
.venv/bin/python -I tools/convert/lock_model.py validate \
  --manifest fixtures/manifests/qwen2.5-1.5b-instruct.json
.venv/bin/python -I tools/convert/lock_model.py validate \
  --manifest fixtures/manifests/qwen3-4b.json

# Full contract (also registered as CTest T-M0-03).
.venv/bin/python -I tests/golden/fixture_contract.py --repo-root .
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

## Verify a local checkpoint and reproduce the oracle

Keep upstream snapshot files and raw oracle arrays in an ignored local store. Acquire the exact revision above and check the downloaded assets against the pinned Hub metadata. The locker requires that metadata and the pinned upstream license when creating a new lock. The checked-in manifest can verify another local copy directly.

```sh
MODEL_STORE=.cache/m0.03-models
profile=qwen3-4b
revision=4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25
model_root="$MODEL_STORE/Qwen3-4B-4bit/$revision"
.venv/bin/python -m tools.convert.lock_model verify \
  --lock "fixtures/manifests/$profile.json" --model-root "$model_root"
```

Use the same [root environment](building.md#mlx-lm-tests-and-benchmarks) for
the export and qualification steps. Start with a fresh output directory for
each set of runs.

```sh
mkdir -p .cache/oracle
RUN_ROOT=$(mktemp -d ".cache/oracle/$profile.XXXXXX") || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

for run in r01 r02 r03 r04 r05 r06; do
  case "$run" in
    r01|r02|r03) phase=calibration ;;
    *) phase=holdout ;;
  esac
  .venv/bin/python -m tools.oracle.export_mlx_lm \
    --lock "fixtures/manifests/$profile.json" --model-root "$model_root" \
    --cases fixtures/oracle-cases.json --out "$RUN_ROOT/$phase/$run" || exit 1
done

.venv/bin/python -m tools.oracle.qualify_fixtures freeze \
  --calibration "$RUN_ROOT/calibration" --holdout "$RUN_ROOT/holdout" \
  --out "$RUN_ROOT/tolerances.json"
.venv/bin/python -m tools.oracle.qualify_fixtures verify \
  --reference "$RUN_ROOT/calibration/r01" --candidate "$RUN_ROOT/holdout/r04" \
  --tolerances "$RUN_ROOT/tolerances.json" --out "$RUN_ROOT/verification.json"
```

Repeat with `profile=qwen2.5-1.5b-instruct` and its pinned model root for the required baseline. Reproduce each run in a fresh directory. The qualifier checks all required steps and layer boundaries before accepting a tolerance table. It uses the first run as the reference, freezes the envelopes from three calibration runs, and tests them against three independent holdouts.

## Failure policy

- Unsupported architecture, quantization mode/bits/group, pack order, tokenizer
  normalization or template is an explicit error, never a fallback.
- A manifest that claims `real_model_files = PASS` without file hashes is
  invalid.
- A manifest that removes Q/K norm entries from a Qwen3 inventory is invalid.
- A fixture whose regenerated weight, tokenizer, quantization, inventory or
  structural digests differ from the lock is invalid.
- Missing hardware, models or network access is `NOT_RUN`, never `PASS`.
