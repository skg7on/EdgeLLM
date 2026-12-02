# M0.03 — model and tokenizer reference evidence

**Date:** 2026-12-02
**Work package:** M0.03 — lock model and tokenizer revisions and generate oracle fixtures
**Branch:** `feat/m0.02-mlx-ops-memory-completion` (worktree)
**Contract:** `T-M0-03` (`tests/golden/fixture_contract.py`)

The work package has two halves. The **tiny synthetic fixture is complete and
reproducible**. The **real Qwen checkpoints are not present and there is no
network access**, so their lock digests, tokenizer digests and pinned MLX-LM
oracle rows are `NOT_RUN`. No real-model parity is claimed.

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Tiny GQA fixture regenerates from a clean directory | **PASS** | `regeneration.log`, `fixture_digests.json` |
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
| Qwen2.5-1.5B-Instruct local lock and oracle | **NOT_RUN** | `real_model_availability.md`, `environment.json` |
| Qwen3-4B local lock and oracle | **NOT_RUN** | `real_model_availability.md`, `environment.json` |
| Pinned MLX-LM real-model oracle | **NOT_RUN** | `real_model_availability.md` |

`NOT_RUN` is not a pass. The real manifests record `null` weight/tokenizer
digests and `verification.real_model_files = NOT_RUN`.

## What was produced

| Artifact | Purpose |
|---|---|
| `fixtures/manifests/tiny-gqa.json` | Seeded tiny decoder lock: config, quantization, inventory, digests, oracle. |
| `fixtures/manifests/qwen2.5-1.5b-instruct.json` | 732-entry architecture-derived acquisition manifest; availability `NOT_RUN`. |
| `fixtures/manifests/qwen3-4b.json` | 904-entry architecture-derived acquisition manifest with Q/K norm entries; availability `NOT_RUN`. |
| `fixtures/tiny-gqa/weights/{tensors.bin,index.json}` | Packed affine 4-bit weights and float32 norms (27,520 B). |
| `fixtures/tiny-gqa/tokenizer.json` | Byte-level tokenizer policy and exact token fixtures. |
| `fixtures/tiny-gqa/oracle/slices.json` | Prefill and decode layer/logit/KV slices for fp32/fp16/bf16. |
| `fixtures/tiny-gqa/manifest.json` | Slim fixture manifest; the full lock is `fixtures/manifests/tiny-gqa.json`. |
| `tools/oracle/export_fixture.py` | Offline, stdlib-only generator, oracle and verify mode. |
| `tools/convert/lock_model.py` | Safetensors-aware locker, scaffold and manifest validator. |
| `tests/golden/fixture_contract.py` | 15-test `T-M0-03` contract. |
| `tests/golden/oracle_mlx_check.py` | Independent MLX numerical cross-check (CPU reference; GPU calibration). |
| `docs/model-support.md` | Support matrix, layouts, tokenizer policy, acquisition instructions. |

## Acceptance mapping

1. **Reproduce fixture hashes and exact token IDs from a clean output directory;
   mutated layout/tokenizer settings produce different digests; incomplete
   inventories fail with the offending artifact.** `PASS` for the tiny fixture:
   `regeneration.log` regenerates into an empty directory and matches the lock;
   `mutation_results.json` covers group size, bits, pack order, tokenizer
   normalization and a dropped tensor; the contract test asserts byte-exact IDs.
2. **Capture checked tensor inventories, pack/group/scale/bias layouts, tied
   projection identity and tokenizer/template policy; export layer, logits and
   KV slices for prefill and early decode plus position/text boundary
   fixtures.** `PASS` for the tiny fixture, which exports all 16 stages per
   layer, six prefill prompts (including empty, whitespace, multilingual,
   added/special, max shape and nonzero position) and three decode steps for
   two prompts. For the real Qwen profiles the inventories are
   **architecture-derived and `NOT_RUN`** against local files; layouts, tied
   identity and tokenizer policy are recorded but unverified.
3. **Run the reference oracle on the nominated Mac and freeze per-tensor/dtype
   tolerances and greedy top-1 margins; record optional model availability.**
   The offline reference oracle ran on the nominated M5 and the tolerances and
   greedy margins are frozen (`tolerance_table.json`). The independent MLX CPU
   cross-check passes. The MLX **GPU float32** path deviates from the reference
   and is recorded as a precision finding, not hidden
   (`gpu_precision.md`). The pinned MLX-LM real-model oracle is `NOT_RUN`
   because `mlx-lm` is absent and there is no network.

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

`ctest.log` records the registered result: `T-M0-03.contract` passed in 3.1 s
and `T-M0-03.oracle_mlx` passed in 0.1 s (4200 checks per dtype).

## Known gaps and follow-ups

- **Real checkpoints absent.** Download pinned revisions, run
  `lock_model.py lock`, then run the pinned MLX-LM oracle and replace the
  `NOT_RUN` rows. The exact commands are in `docs/model-support.md`.
- **Real revision commits unresolved.** The manifests pin repository names and
  request `main`; they do not claim a resolved commit. Resolve it before M1.
- **Pinned MLX-LM oracle absent.** `mlx-lm` is not installed in this
  environment; the offline Python oracle is the reference and the MLX direct
  cross-check is the independent execution check.
- **GPU float32 precision.** The pinned MLX 0.30.5 GPU path is not a bitwise
  reference for small float32 matmuls. M1/M5 numerical comparisons on GPU need
  a device-calibrated envelope or the CPU oracle; do not silently widen the
  frozen reference tolerances. See `gpu_precision.md`.
- **Power mode.** `environment.json` records the `pmset -g batt` state. No
  deliberate low-power or high-power mode switch was made.
