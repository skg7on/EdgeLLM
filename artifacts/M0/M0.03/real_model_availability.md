# M0.03 real-model verification

**Result** PASS for both nominated checkpoints on December 2, 2026. [Machine-readable results](real_model_results.json)

## Verified acquisition

| Profile | Resolved revision | Shard bytes | Published and locally verified shard SHA-256 | Physical tensors |
|---|---|---:|---|---:|
| Qwen2.5-1.5B-Instruct | `8b403126fc14f14cfc99bb4cfa72ecbc129ea677` | 868,628,559 | `0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717` | 732 |
| Qwen3-4B | `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25` | 2,263,022,529 | `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d` | 904 |

Each lock covers 11 original assets. Published Hugging Face LFS SHA-256 and Git blob IDs were checked during acquisition. Interrupted weight transfers were resumed by byte range and the assembled shards were checked against the official full-file SHA-256. The locker checked the shard indexes against actual headers, including dtype, shape, offsets and the absence of duplicate storage for the tied head. Recreating the two locks independently produced byte-identical manifests. A same-size tokenizer config mutation in each snapshot failed verification and named the changed asset. [Qwen2.5 lock](../../../fixtures/manifests/qwen2.5-1.5b-instruct.json) · [Qwen3 lock](../../../fixtures/manifests/qwen3-4b.json)

Both Hub cards declare Apache-2.0. The pinned upstream license files each contain 11,343 bytes and have SHA-256 `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e`. Both snapshots were publicly accessible. [Qwen2.5 upstream license](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/LICENSE) · [Qwen3 upstream license](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/LICENSE)

## Pinned oracle results

The runs used an Apple M5 with 32 GiB RAM on AC power, macOS 27.2.1, CPython 3.14.8, MLX 0.30.5 and MLX-LM 0.30.6. A fresh environment was installed from the hash-checked wheelhouse and passed `pip check`. Each capture started a fresh process with an empty Hub cache and networking denied by the macOS sandbox. [Wheel lock](../../../tools/oracle/requirements.lock)

| Profile | Dense KV and observed activation dtype | Text cases | Forward steps and arrays per run | Context tested | Stable prefill / early decode margin |
|---|---|---:|---|---:|---|
| Qwen2.5-1.5B-Instruct | FP16 | 8 | 19 steps, 798 arrays | 2,048 | 1.890625 / 0.390625 |
| Qwen3-4B | BF16 | 10 | 19 steps, 798 arrays | 2,048 | 0.75 / 0.75 |

Each model passed three calibration runs and three independent holdouts. The observed repeatability error across captured arrays was zero, so the frozen envelopes use the planned FP16 and BF16 floors. The 19 full logits rows in each model's matrix all had stable top-1 margins. The planned synthetic near-tie diagnostic remains in [the tiny fixture evidence](tolerance_table.json).

For the five-token capital prompt, full and `2/2/1` prefill agreed exactly on full logits rows and sampled K/V slices at the final prefill and two early decode frontiers. The exporter also checked each traced forward against an uninstrumented forward with an independent cache. The matrix covered teacher forcing, an explicit EOS control, a rejected over-cap request, and an affine group-stride and packing sentinel. Qwen3 text vectors include both explicit thinking settings. [Cases](../../../fixtures/oracle-cases.json) · [Qwen2.5 tolerances](tolerances/qwen2.5-1.5b-instruct.json) · [Qwen3 tolerances](tolerances/qwen3-4b.json)

The reported cap is 2,048 for this oracle matrix. The 4,096- and 8,192-token probes are `NOT_RUN`. Qwen3-8B and Llama 3.2 1B/3B remain `NOT_RUN` as later or optional profiles. The synthetic GPU FP32 precision finding remains recorded independently. [GPU precision evidence](gpu_precision.md)

## Reproduce

Use the exact snapshot and fresh-directory commands in [model support](../../../docs/model-support.md#verify-a-local-checkpoint-and-reproduce-the-oracle). Keep checkpoint files, raw arrays and full tokenizer receipts under an ignored local directory. The local closeout store is `.cache/m0.03-models/evidence-final/`. `real_model_results.json` records the digests of each run and tolerance table.

The macOS ARM64 debug suite passed 13 tests. A native-only build and install with MLX and Python discovery disabled passed four tests. The tiny fixture also regenerated in two independent empty directories and matched its locked digests. [macOS CTest](real_model_ctest.log) · [Portable closeout](portable_closeout.log)
