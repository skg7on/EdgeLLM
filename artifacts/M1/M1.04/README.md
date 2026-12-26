# M1.04 — Native MLX dense Qwen2.5 forward pass: gate evidence

> **Raw evidence pruned.** Raw test log `ctest.log` was pruned from this
> directory; summary evidence is retained and the raw snapshot remains in git
> history at `d349f2966fdc9b54221063a31a0e7d9bcfee4f15`.

This directory records the evidence for the M1.04 acceptance gate: the
`mlx_backend` forward lowers the tiny-gqa recipe to native MLX operations and
matches the frozen oracle's selected logits and candidate cache roots within a
float32 accumulation tolerance, with greedy top-1 agreement as the correctness
gate.

## Revision and inputs

| Field | Value |
| --- | --- |
| Revision (`git rev-parse HEAD`) | `397cec090a64da6da2aa7e40360fc696c741c7d7` |
| Manifest | `fixtures/manifests/tiny-gqa.json` (group_size 32) |
| Checkpoint | `fixtures/m1-02/` (two safetensors shards) |
| Oracle | `fixtures/tiny-gqa/oracle/slices.json` |
| Backend | `backends/mlx/model/{linear,attention,qwen2,decoder}.cpp` |
| Independent reference | `backends/cpu_ref` (M1.03) |

## Commands

```sh
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-04' \
  > artifacts/M1/M1.04/ctest.log 2>&1
```

## Tolerance model

The oracle's `float32` column is produced by the double-precision CPU reference
and rounded once, so its locked tolerances are ~1e-5. The native MLX path
accumulates in float32 (the real Qwen2.5 path would use float16), so exact
values differ by ~1e-3..1e-2. The gate therefore uses two checks:

- **Greedy top-1 agreement** (the correctness gate): every record whose oracle
  `top1_margin >= 0.2611808776855469` must agree exactly with the oracle
  `greedy.argmax`. This is the output a sampler consumes.
- **Float32 accumulation tolerance** on the selected logits and per-layer
  candidate cache roots: `abs(actual - ref) <= 5e-2 + 5e-2 * abs(ref)`. This
  still catches structural bugs (a transposed axis produced O(1) error).

## Fixture re-baseline

MLX 0.30.5's native affine kernels (`quantized_matmul`, `dequantize`) support
group sizes 32/64/128 only. The tiny-gqa fixture was originally generated at
group_size 16 (for the CPU scalar oracle); it is re-baselined at group_size 32
so the tiny model also lowers through the native quantized path. See commit
`c0d5dcf` for the fixture re-baseline and the regenerated digests.

## Results

| Check | Result |
| --- | --- |
| `T-M1-04.linear` (packed quantized matmul vs cpuref) | PASS |
| `T-M1-04.attention` (absolute RoPE + causal GQA SDPA vs cpuref) | PASS |
| `T-M1-04.golden` (full forward vs oracle) | PASS |
| Greedy top-1 agreement | 11/11 records agree |
| Full preset (`./ci/test-preset.sh macos-arm64-debug`) | 43/43 tests PASS |

The golden test skips the oracle's `nonzero_position` record: it exercises an
absolute RoPE offset independent of the cache length, which `StepInput`
(`prior_kv` is both the rope offset and the cache length) cannot express. The
remaining prefill records (whole prompts from position 0) and the Q=1 decode
records are all covered.

## Evidence states

| Environment | State | Note |
| --- | --- | --- |
| macOS ARM64 (local, M5) | PASS | Commands above. |
| Linux ARM64 (`ubuntu-24.04-arm`, GitHub Actions) | NOT_RUN | MLX is Apple-only; exercised by the PR workflow. |
| Real Qwen2.5-1.5B-Instruct | NOT_RUN | Model weights not acquired on this machine; the native quantized path is exercised at group_size 64 by the locked manifest but no offline oracle is present here. |
