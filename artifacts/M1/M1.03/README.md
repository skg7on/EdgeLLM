# M1.03 — independent CPU numerical oracle: gate evidence

> **Raw evidence pruned.** Raw test log `ctest.log` was pruned from this
> directory; summary evidence is retained and the raw snapshot remains in git
> history at `738284abebd7c5c74d0f8acd4f63a3c672ff2a5a`.

This directory records the evidence for the M1.03 acceptance gate: the
independent `cpu_ref` decoder is compared against the locked tiny-GQA oracle in
`float32`, and the offline comparator `tools/oracle/compare.py` reproduces the
same per-stage summary.

## Revision and inputs

| Field | Value |
| --- | --- |
| Revision (`git rev-parse HEAD`) | `4a20f38894de3c3cf7f9fc35fe89014279cb79a5` (`4a20f38`) |
| Manifest | `fixtures/manifests/tiny-gqa.json` |
| `digests.config_sha256` | `sha256:853aa8f1ffb119aa6ae47a37ab297ff4d035a94eef83898141e46bf7d2d40bbb` |
| `digests.inventory_sha256` | `sha256:43e1a0e5c4a7426a4f1204a55603b94347b29cd0be3c51b9ca2ad3e29c0384a1` |
| Oracle | `fixtures/tiny-gqa/oracle/slices.json` |
| Reference | `backends/cpu_ref` (no MLX; builds on any ARM64 target) |

The revision is the parent of the commit that adds this evidence; the code under
test is that commit's working tree (`tests/golden/cpu_decoder.cpp`). Note that
`tools/oracle/compare.py` and the `--dump`/`--report` modes are not part of
`4a20f38`; they were committed in `738284a`, so checking out `4a20f38` alone
will not reproduce the compare commands below.

## Commands

```sh
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-03' \
  > artifacts/M1/M1.03/ctest.log 2>&1
./build/macos-arm64-debug/edgellm_m1_cpu_decoder \
  --dump build/macos-arm64-debug/m1.03-dump.json \
  --report artifacts/M1/M1.03/layer_report_cpp.json
python3 -I tools/oracle/compare.py \
  --dump build/macos-arm64-debug/m1.03-dump.json \
  --oracle fixtures/tiny-gqa/oracle/slices.json \
  --out artifacts/M1/M1.03/layer_report.json
python3 -I tools/oracle/compare.py --check
./ci/test-preset.sh macos-arm64-debug
```

## Tolerance model

The comparison uses the `float32` column with `abs(actual - ref) <= atol +
rtol * abs(ref)` for every element of every stage:

- `rtol = 1.1e-5` for all 42 stages.
- `atol` is per stage, taken from `tolerances.float32[<stage>]`; it ranges from
  `1.1e-5` on 21 of the 42 stages (embedding, the RMSNorm stages, and the
  `q_rot`/`k_rot`/`v`/`k_cache`/`v_cache` stages) to `7.9e-3` on
  `layers.1.residual2` (the post-FFN residual; the `layers.1.ffn_out` stage
  itself uses `7.6e-3`). The exact per-stage values are in `layer_report.json`.

No tolerance was widened for this gate.

## Results

| Check | Result |
| --- | --- |
| `T-M1-03.attention` | PASS |
| `T-M1-03.golden` | PASS |
| `compare.py --check` (self-test) | PASS |
| `./ci/test-preset.sh macos-arm64-debug` | 40/40 tests PASS (local observation) |
| `layer_report.json` status | PASS |
| Stages | 42/42 PASS |
| First divergence | none |
| Observed `max_abs` | `0` on every stage (reference matches the oracle exactly) |

The `T-M1-03` gate run (`-R '^T-M1-03'`, 2/2 tests) passed; the full
`./ci/test-preset.sh macos-arm64-debug` loop passing 40/40 was a local
observation and its log was pruned.

Greedy agreement across the 12 dumped records (6 prefill + 6 decode):

- `top1_agreement`: 12/12 records agree with the oracle `greedy.argmax`.
- `top5_overlap`: 5/5 on every record.
- Greedy `top1_margin_min` (oracle): `0.2611808776855469`; every shipped record
  clears the stable-margin gate, so greedy agreement is required rather than
  informational.

`layer_report.json` (produced by `compare.py`) and `layer_report_cpp.json`
(produced by the in-C++ `--report` mode) are semantically identical.

## Evidence states

| Environment | State | Note |
| --- | --- | --- |
| macOS ARM64 (local, M5) | PASS | Commands above. |
| Linux ARM64 (`ubuntu-24.04-arm`, GitHub Actions) | NOT_RUN | Exercised by the PR workflow; the CPU reference is MLX-free, so `T-M1-03.attention` and `T-M1-03.golden` are expected to pass there. Not run locally in this worktree. |
| Device / vendor NPU | N/A | No device evidence applies to the portable CPU reference. |
