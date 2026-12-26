# M0.03 — model and tokenizer reference evidence

> **Raw evidence pruned.** Raw test logs (`*.log`) were pruned from this
> directory; summary evidence is retained and the raw snapshot remains in git
> history at `5983ba60d29c2110fa2d48d02de1e071168be1ee`.

**Date:** 2026-12-02
**Work package:** M0.03 — lock model and tokenizer revisions and generate oracle fixtures
**Branch:** `feat/m0.02-mlx-ops-memory-completion` (worktree)
**Contract:** `T-M0-03` (`tests/golden/fixture_contract.py`)

The synthetic fixture is reproducible. Both nominated Qwen snapshots now have verified acquisition locks and passing pinned MLX-LM captures on the Apple M5. [Real-model results](real_model_availability.md) · [Machine-readable evidence](real_model_results.json)

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Tiny GQA fixture regenerates from a clean directory | **PASS** | `fixture_digests.json` |
| Weight hash, tokenizer, quantization and inventory digests | **PASS** | `fixture_digests.json` |
| Byte-exact token IDs (empty, BOS, whitespace, multilingual, added/special, max shape) | **PASS** | `fixture_digests.json`, `tests/golden/fixture_contract.py` |
| One-field quantization mutation changes digests | **PASS** | `mutation_results.json` |
| One-field tokenizer mutation changes the tokenizer digest | **PASS** | `mutation_results.json` |
| Incomplete tensor inventory fails with the offending artifact | **PASS** | `mutation_results.json` (`drop_down_proj_l1`, exit 4) |
| Qwen3 manifest without Q/K norm mapping fails by name | **PASS** | `tests/golden/fixture_contract.py` |
| Oracle slices for prefill + 3 early decode steps | **PASS** | `fixture_digests.json`, `fixtures/tiny-gqa/oracle/slices.json` |
| Frozen per-dtype/per-stage tolerances and greedy margins | **PASS** | `tolerance_table.json` |
| Independent MLX numerical cross-check (CPU device) | **PASS** | `oracle_cpu.json` |
| Independent MLX numerical cross-check (GPU device) | **FAIL / precision finding** | `oracle_gpu.json`, `gpu_precision.md` |
| Qwen2.5-1.5B-Instruct local lock and oracle | **PASS** | `real_model_results.json`, `tolerances/qwen2.5-1.5b-instruct.json` |
| Qwen3-4B local lock and oracle | **PASS** | `real_model_results.json`, `tolerances/qwen3-4b.json` |
| Portable closeout and native macOS regression | **PASS** | `real_model_results.json` |

`environment.json` records the initial synthetic run. The real-model closeout environment and receipts are in `real_model_results.json`.

## What was produced

| Artifact | Purpose |
|---|---|
| `fixtures/manifests/tiny-gqa.json` | Seeded tiny decoder lock: config, quantization, inventory, digests, oracle. |
| `fixtures/manifests/qwen2.5-1.5b-instruct.json` | Verified 732-entry acquisition lock for the pinned Qwen2.5 checkpoint. |
| `fixtures/manifests/qwen3-4b.json` | Verified 904-entry acquisition lock for the pinned Qwen3 checkpoint, with Q/K norm entries. |
| `fixtures/tiny-gqa/weights/{tensors.bin,index.json}` | Packed affine 4-bit weights and float32 norms (27,520 B). |
| `fixtures/tiny-gqa/tokenizer.json` | Byte-level tokenizer policy and exact token fixtures. |
| `fixtures/tiny-gqa/oracle/slices.json` | Prefill and decode layer/logit/KV slices for fp32/fp16/bf16. |
| `fixtures/tiny-gqa/manifest.json` | Slim fixture manifest; the full lock is `fixtures/manifests/tiny-gqa.json`. |
| `tools/oracle/export_fixture.py` | Offline, stdlib-only generator, oracle and verify mode. |
| `tools/oracle/export_mlx_lm.py` | Local-only real-model exporter using the pinned Metal recipes. |
| `tools/oracle/qualify_fixtures.py` | Calibration, holdout checks and frozen tolerance tables. |
| `tools/convert/lock_model.py` | Safetensors-aware locker, scaffold and manifest validator. |
| `tests/golden/fixture_contract.py` | 15-test `T-M0-03` contract. |
| `tests/golden/oracle_mlx_check.py` | Independent MLX numerical cross-check (CPU reference; GPU calibration). |
| `docs/model-support.md` | Support matrix, layouts, tokenizer policy, acquisition instructions. |

## Acceptance mapping

1. **Reproduce fixture hashes and exact token IDs from a clean output directory;
   mutated layout/tokenizer settings produce different digests; incomplete
   inventories fail with the offending artifact.** `PASS` for the tiny fixture:
   `fixture_digests.json` records the regenerated fixture digests matching the lock;
   `mutation_results.json` covers group size, bits, pack order, tokenizer
   normalization and a dropped tensor; the contract test asserts byte-exact IDs.
2. **Capture checked tensor inventories, pack/group/scale/bias layouts, tied
   projection identity and tokenizer/template policy; export layer, logits and
   KV slices for prefill and early decode plus position/text boundary
   fixtures.** `PASS` for the tiny fixture, which exports all 16 stages per
   layer, six prefill prompts (including empty, whitespace, multilingual,
   added/special, max shape and nonzero position) and three decode steps for
   two prompts. The real-model locks and captures verify both physical inventories, tied projections, tokenizer policy and selected layer boundaries on prefill and early decode.
3. **Run the reference oracle on the nominated Mac and freeze per-tensor/dtype
   tolerances and greedy top-1 margins; record optional model availability.**
   The offline reference oracle ran on the nominated M5 and the tolerances and
   greedy margins are frozen (`tolerance_table.json`). The independent MLX CPU
   cross-check passes. The GPU float32 discrepancy is documented in `gpu_precision.md`. Both pinned MLX-LM matrices passed three calibration runs and three independent holdouts, with fixed per-boundary tolerances and measured greedy margins. [Real-model evidence](real_model_availability.md)

## Commands

```sh
# Regenerate and verify from an empty directory.
python3 -I tools/oracle/export_fixture.py verify \
  --manifest fixtures/manifests/tiny-gqa.json --out /tmp/m003-regenerate

# Validate all manifests.
python3 -I tools/convert/lock_model.py validate \
  --manifest fixtures/manifests/tiny-gqa.json

# Contract and independent MLX numerical check.
python3 -I tests/golden/fixture_contract.py --repo-root .
python3 -I tests/golden/oracle_mlx_check.py --repo-root . --device cpu
python3 -I tests/golden/oracle_mlx_check.py --repo-root . --device gpu

# Registered tests.
ctest --preset macos-arm64-debug --no-tests=error \
  --output-on-failure -R '^T-M0-03'
```

The registered result recorded `T-M0-03.contract` passing in 3.1 s and
`T-M0-03.oracle_mlx` passing in 0.1 s (4200 checks per dtype).

## Remaining coverage

- The 4,096- and 8,192-token real-model oracle probes and additional model profiles are `NOT_RUN`. The nominated profiles each exercised a 2,048-token cap.
- The synthetic GPU float32 check remains a precision finding for later M1 and M5 calibration. The registered synthetic check uses MLX CPU. [GPU precision evidence](gpu_precision.md)
