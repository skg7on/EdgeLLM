# MLX GPU float32 precision finding (M0.03)

**State: FAIL for the frozen float32 envelope on the GPU device; PASS on the
CPU device.** This is a measured property of the pinned MLX 0.30.5 Apple build,
not a fixture defect. It is recorded, not hidden.

## Environment

- Apple M5, macOS 27.2.1 (Darwin 27.2.0), arm64.
- MLX 0.30.5 (Homebrew), Python 3.14.8, NumPy 2.4.6.
- Fixture: `fixtures/tiny-gqa`, seed `20251202`, affine 4-bit group 16.
- Tolerances: `artifacts/M0/M0.03/tolerance_table.json`.

## Direct matmul probe

Same float32 input vector and dequantized `v_proj` weight, executed three ways:

| Path | Max abs difference vs float64 | Max abs difference vs NumPy float32 |
|---|---|---|
| NumPy float32 | — | — |
| MLX CPU | 3.84e-06 | 7.63e-06 |
| MLX GPU | 2.596e-02 | 2.597e-02 |

The reference values are ~22.7 in magnitude, so the GPU deviation is about
0.11% — roughly a 10-bit mantissa. The CPU path agrees with NumPy to float32
roundoff. The GPU path is **not** a bitwise float32 reference for these small
matrix shapes.

## Oracle cross-check

`tests/golden/oracle_mlx_check.py` re-runs the fixture through `mlx.core` and
checks every exported prefill slice against the frozen per-stage tolerances
(4200 checks per dtype).

| Device | dtype | Max ratio (observed / bound) | State |
|---|---|---|---|
| CPU | float32 | 0.525 | **PASS** |
| CPU | float16 | 0.258 | **PASS** |
| CPU | bfloat16 | 0.208 | **PASS** |
| GPU | float32 | 1583.0 | **FAIL** |
| GPU | float16 | 0.244 | **PASS** |
| GPU | bfloat16 | 0.208 | **PASS** |

Worst GPU float32 case: `templated_empty`, `layers.0.attn_out[9]`, observed
`5.187141418457031`, expected `5.435337066650391`, bound
`1.567887e-04` (`atol + rtol * |ref|`).

Raw results: `oracle_cpu.json` and `oracle_gpu.json`.

## Interpretation

- The pure-Python oracle and the MLX CPU path agree tightly. The fixture, the
  packed layout, the dequantization and the graph semantics are consistent.
- The GPU small-matrix float32 matmul path carries a materially larger error
  than the CPU path on this pinned build. fp16 and bf16 GPU runs remain inside
  their (wider) frozen envelopes.
- This does not invalidate the M0.02 operator matrix, which recorded its own
  numerical errors per op/shape/dtype; it is a new shape-specific finding for
  the tiny fixture's projection shapes.
- The registered oracle test therefore runs on the CPU device. The GPU command
  is a calibration and evidence exercise.

## Consequence for M1/M5

1. Do not treat the GPU float32 output as a bitwise reference.
2. Before GPU numerical qualification, calibrate the envelope per device and
   shape, or compare against the CPU oracle. Do not silently widen the frozen
   `tolerances` table.
3. Re-run this probe after any MLX version or macOS update; the behavior is
   pinned-build evidence, not a permanent architectural assumption.

## Reproduce

```sh
python3 -I tests/golden/oracle_mlx_check.py --repo-root . --device cpu \
  --out artifacts/M0/M0.03/oracle_cpu.json
python3 -I tests/golden/oracle_mlx_check.py --repo-root . --device gpu \
  --out artifacts/M0/M0.03/oracle_gpu.json
```
