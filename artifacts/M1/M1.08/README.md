# M1.08 — Native MLX quantized path: Metal GPU trace evidence

This directory records the evidence for the M1.08 acceptance gate: a Metal GPU
trace of the M1.04 tiny-gqa dense forward attributes the packed projections to
the native affine quantized matvec kernel `affine_qmv_float_gs_32_b_4`, with no
full-model dequantization and no per-layer host readback. It closes M1.04's
remaining acceptance clause (issue #14), tracked in issue #70.

## Revision and inputs

| Field | Value |
| --- | --- |
| Revision (`git rev-parse HEAD`) | `de9628f00b49dcd95da8901743d9d07afaf5b236` |
| Manifest | `fixtures/m1-02/manifest.json` (group_size 32, 4-bit affine, float32 scales/biases) |
| Checkpoint | `fixtures/m1-02/` (two safetensors shards) |
| Oracle | `fixtures/tiny-gqa/oracle/slices.json` |
| Backend | `backends/mlx/model/{linear,attention,qwen2,decoder}.cpp` |
| Capture path | `MTL_CAPTURE_ENABLED=1` + `mlx::core::metal::start_capture` / `stop_capture` |

## Commands

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-08'
```

The test runs `edgellm-m1-mlx-decoder --trace <path>` with
`MTL_CAPTURE_ENABLED=1`. A missing or unavailable capture returns 77 so CTest
skips rather than passes.

## Result

| Check | Result |
| --- | --- |
| `T-M1-08.trace` (kernel attribution) | PASS |
| `affine_qmv_float_gs_32_b_4` found in the command stream | true |
| No full-model dequantization | PASS (see below) |
| No per-layer host readback | PASS (see below) |
| Full preset | 44/44 tests PASS |

The captured trace is 15 files, 130,650,274 bytes, under
`build/macos-arm64-debug/m1.08-trace.gputrace`; the ~128 MB embedded metallib is
never committed. The machine-readable reference is
[trace-reference.json](trace-reference.json).

## What the trace proves

A Metal capture embeds the whole MLX metallib (the largest file by far), which
lists every kernel MLX could dispatch; a match there does not prove the kernel
ran. The test therefore scans only the command-stream files (`capture`,
`unsorted-capture`), which record the kernels actually encoded. Those files
contain:

- `affine_qmv_float_gs_32_b_4_batch_0` — the fused affine quantized matvec
  dispatched for the packed projections (group_size 32, 4-bit, float32).
- `affine_qmv_quad_float_gs_32_b_4_d_64_batch_0` — the same kernel's D=64
  variant for the FFN projections (`intermediate_size` 64).
- `affine_dequantize_float_gs_32_b_4` — exactly the one-time embedding
  dequantization at model construction; no per-projection dequantization.

The presence of the fused `affine_qmv` kernels — rather than an
`affine_dequantize` + `steel_gemm` fallback — is the "no full-model
dequantization" evidence: every projection stays packed and is consumed by
`quantized_matmul`, exactly as M1.04 lowered it.

## No per-layer host readback

The capture window is `start_capture` → build graph → `submit` (`async_eval`) →
`synchronize` → `stop_capture`. The only host read — the test's completion
observation — happens after `stop_capture` (a single `read_floats` of the
selected logits). `layer_forward` and `forward_dense` contain no `.data<>()`
readback, and the causal mask is built once per step, never per layer.

## Evidence states

| Environment | State | Note |
| --- | --- | --- |
| macOS ARM64 (local, M5) | PASS | Commands above. |
| Linux ARM64 (`ubuntu-24.04-arm`, GitHub Actions) | NOT_RUN | MLX is Apple-only. |
| Real Qwen2.5-1.5B-Instruct | NOT_RUN | Model weights not acquired; the native quantized path is exercised at group_size 64 by the locked manifest but no offline oracle is present. |
| `xctrace` GPU trace | NOT_RUN | Requires full Xcode.app; this host has Command Line Tools only. |
