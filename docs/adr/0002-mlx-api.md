# ADR 0002: Native MLX 0.30.5 operator, completion and memory behavior

- **Status:** Accepted
- **Date:** 2026-11-30
- **Work package:** M0.02
- **Owners:** Runtime (A), Backend (B)
- **Consumes:** ADR 0001 (platform and pinned artifacts)

## Context

M0.01 proved that a portable C++20 core can link the pinned MLX 0.30.5 Metal
backend and run a trivial native GPU operation from an installed prefix. M0.02
must establish what the same pinned C++ SDK actually does for the operators,
completion semantics and allocator behavior that M1-M2 will rely on. The
result is a spike plus its acceptance tests, **not** the frozen backend ABI.

Host: Apple M5, 10 CPU cores, 10 GPU cores, 32 GiB, macOS 27.2.1
(Darwin 27.2.0), Metal 4, Apple Clang 21, CMake 4.2.3, Ninja 1.13.2, MacOSX
27.2 SDK, deployment target 26.0, Command Line Tools only (no
`/Applications/Xcode.app`). MLX is 0.30.5 at `/opt/homebrew/opt/mlx`, commit
`adcbb91a9e238e0ede1b41bf032dbbfe15788728`; `libmlx.dylib` sha256
`fbf4efd845f5a617c43edf278bb408e6ba90f89d18601bbf6a6cc5d426a120b4`, `mlx.metallib`
sha256 `0cc855473cb625fb1f300ac5aef196b6ffbd1d8e0b1b4fe1f777dd8a97470eee`.

All measured work set the default device to GPU 0 and used its default stream.
MLX public headers expose no per-operation kernel attribution, so every row
records `unknown (MLX internal dispatch)`. API success is not used to claim a
kernel.

## Decision

1. **Operator matrix and independent oracle.** The matrix at
   `artifacts/M0/mlx_api_matrix.json` has one row per operation, case, shape and
   dtype, with the pinned symbol, selected device/path, expected and observed
   values, maximum absolute error, tolerance, status, completion mechanism,
   kernel attribution and evidence. Expected values come from plain scalar C++
   loops in `spikes/mlx/reference.hpp`; they share no code with MLX. The
   offline Python oracle is deferred to M0.03 and is recorded as `N/A`.

2. **Packed affine matmul is advertised for 4-bit affine weights.** With
   `w[i] = i % 16`, `quantize(w, group_size=32, bits=4, mode="affine")` returns
   packed `uint32` of shape `[1,4]`, scales of shape `[1,1]`, and biases of
   shape `[1,1]`. Observed packed words are
   `0x89ABCDEF 0x01234567` (two words for the first 16 weights, two for the
   second 16); **do not depend on this nibble order**. Observed scales are
   `{-1}` and biases `{15}`, not the scale 1 / bias 0 arrangement assumed when
   the package was drafted. The dequantized row exactly recovers
   `[0..15, 0..15]`, so the path is lossless on the intended grid.
   `quantized_matmul(x, packed, scales, biases, transpose=true,
   group_size=32, bits=4, mode="affine")` matched the scalar expectation from
   the *intended* weights exactly for `x=ones` (240), the first-half indicator
   (120), a mixed row (705), `B=1/2`, `Q=1/3`, two output rows, an in-dim 64 /
   group-size 64 variant, and fp16/bf16 activations. The test never derives its
   expectation from the quantize/dequantize output.

3. **Dense float paths are advertised in float32, float16 and bfloat16.**
   `matmul`, `take` embedding lookup, `fast::rms_norm`, `fast::rope`,
   `fast::scaled_dot_product_attention` and final-row `slice`/`take` all
   accepted fp32, fp16 and bf16 on the tested shapes. Float matmul, embedding,
   RMSNorm, RoPE, offset GQA and final-row selection were exercised for all
   four `B=1/B>1` and `Q=1/Q>1` combinations. Embedding and final-row selection
   compare exactly.

4. **GQA SDPA uses the explicit additive mask for the causally offset case.**
   Queries are `[B, Hq, Q, D]`, keys/values are `[B, Hkv, S, D]`, and `Hq` must
   be a multiple of `Hkv`; query head `h` reads KV head `h / (Hq/Hkv)`. With
   `D=1`, `scale=1`, `K=Q=0`, cached `V=[2,4,8]` and a mask allowing
   `j <= i + 1`, the two query outputs are `3` and `14/3`; the second batch with
   `V=[4,8,16]` gives `6` and `28/3`; `Q=1` sees all three keys and gives
   `14/3`/`28/3`. These are asserted independently for `B=1` and `B=2`, `Q=1`
   and `Q=2`, in fp32, fp16 and bf16. MLX's `mask_mode="causal"`
   bottom-right-aligns when `Q < S`, so on this exact case it happened to match
   the offset; the adapter nevertheless passes the explicit additive mask,
   because that expresses the intended cached-prefix offset instead of relying
   on an undocumented alignment choice. Aligned causal (`Q == S`, offset 0)
   through `mask_mode="causal"` is also covered.

5. **RoPE convention is split-half (LLaMA/Qwen), not interleaved.**
   With `traditional=false`, `dims=8`, `base=10000`, `scale=1`, the scalar
   split-half reference matched to within `1e-6`; the interleaved reference was
   rejected by more than 10 absolute error. `offset` is an absolute position:
   `rope(x_new, offset=3)` equals the `offset=0` result sliced at positions
   `3..`, to exact float32 tolerance. Nonzero-offset RoPE is covered for the
   full `B=1/B>1` × `Q=1/Q>1` grid in fp32, fp16 and bf16.
   **MLX 0.30.5 defect:** the scalar-int offset overload returns incorrect
   values when `B>1` and `Q=1` (max absolute error `2.49696` fp32, `3.12586`
   fp16, `1.21936` bf16), while `B=1,Q=1` and all `Q>1` cases are correct. The
   array-offset overload with one offset per batch (`offset=array[B]={3,...}`)
   is correct at that shape and is the advertised decode path; the broken
   scalar-int path is recorded as `N/A` and is not advertised.

6. **Final-row selection is advertised through `slice` and `take`, with a
   mandatory contiguous materialization before host readback.** A slice is a
   non-row-contiguous view; reading `array::data<T>()` directly from it walks
   the base buffer and yields wrong values. The probes and tests call
   `mlx::core::contiguous(view)` (or `astype`) and evaluate before reading.
   This was found by the first test run and is now enforced in the shared
   readback helper.

7. **Completion semantics: enqueue is not completion.**
   `async_eval` returns after scheduling; the root status is `evaluated`, not
   `available`, and `is_available()` is normally false immediately afterwards.
   `synchronize()` with the default stream is whole-stream host completion;
   after it returns, every root is `available` and host readback is safe.
   `array::wait()` is a per-root availability signal. The worker adapter uses
   `synchronize()` unless a finer signal is proven; a sub-millisecond readback
   after a ~2 ms synchronize means the conservative path is cheap relative to
   the model step. `mlx::core::Fence` is a cross-stream ordering primitive, not
   a host completion notification, and if it were usable it would not replace
   `synchronize()` as the lease-release fence.

8. **`Fence` is not linkable from an external target in this pin.** Its
   constructor, `update` and `wait` exist only as local symbols in
   `libmlx.dylib`; a two-stream probe fails to link with undefined symbols. The
   matrix records the row as `NOT_RUN`, never `PASS`. Two separate streams with
   explicit `synchronize(Stream)` are exercised instead as the available
   ordering observation.

9. **`MLX_METAL_FAST_SYNCH=1` works but does not change the adapter.** A child
   process re-executes the completion test with the variable set before any MLX
   call; it passes. This is an optimization observation, not a completion
   primitive, and the conservative adapter remains `synchronize()`.

10. **A custom Metal primitive is exercised through `fast::metal_kernel`.**
    `out[v] = 2*x[v] + 1` for `x={1,2,3}` returns `{3,5,7}`. Output allocation
    is explicit through `output_shapes` and `output_dtypes`; the result is an
    MLX-owned array and is safe after completion. The memory probe samples the
    allocator around materialize → release → `clear_cache()`: the 3-element
    output materializes at 24 B active, release leaves 24 B active with 0 B
    cache, and `clear_cache()` leaves the same 24 B. That small retention is
    specific to the JIT `metal_kernel` path; a plain 3-element array releases
    to the cache and clears to zero, and the generic 64 MiB array path behaves
    the same way. The measured lifetime is recorded in `memory.json` under
    `custom_kernel_lifetime`; M1/M2 must not assume the JIT kernel path returns
    every byte to the cache. A full `Primitive` subclass with an installed
    metallib cannot be built on this host: it needs Xcode's Metal toolchain,
    and only Command Line Tools are installed. `metal_kernel` JIT-compiles at
    runtime and is the accepted route for this work package. The installed
    probe ships with the bundled `libmlx.dylib` and `mlx.metallib`; removing
    the metallib makes every advertised operation fail, which is the negative
    control.

11. **Memory accounting is allocator accounting, not OS RSS.** With a 64 MiB
    resident set (four 16 MiB float32 arrays), `get_active_memory()` and
    `get_peak_memory()` report about 64 MiB. Dropping the roots moves the bytes
    to the allocator cache (`get_cache_memory()` about 64 MiB) while
    `get_active_memory()` returns to zero. `clear_cache()` drops the cache to
    zero. `phys_footprint` rises to about 106 MiB and does not immediately fall
    when the cache is cleared. On Apple, CPU and GPU share one physical pool;
    allocator counters must never be added to the process footprint, and
    retained cache must remain charged until reclaimed.

12. **Tracing is through the Metal capture layer.** `metal::start_capture(path)`
    requires `MTL_CAPTURE_ENABLED=1` before process start, an absolute path,
    and a `.gputrace` suffix; without the suffix Metal rejects the file name.
    The capture directory embeds a ~128 MB copy of the MLX metallib and is
    never committed; only a small reference with sizes and a SHA-256 manifest
    is stored. `/usr/bin/xctrace` requires full Xcode and is `NOT_RUN`.

13. **No silent fallback.** The matrix records every case it ran and every
    rejected case with its error text. There is no fused-quantized to
    dequantized fallback, no precision substitution and no mask-mode
    substitution. Unsupported cases are not advertised.

## Numerical and completion evidence

| Case | Expected | Observed | Status |
| --- | --- | --- | --- |
| affine matmul, `x=ones(32)`, `w[i]=i%16` | 240 | 240 | PASS |
| affine matmul, first-half indicator | 120 | 120 | PASS |
| affine matmul, mixed row | 705 | 705 | PASS |
| GQA offset, `B=1,Q=2`, `V=[2,4,8]` | `3, 14/3` | `3, 14/3` | PASS |
| GQA offset, `B=2`, `V=[4,8,16]` | `6, 28/3` | `6, 28/3` | PASS |
| RoPE nonzero offset, split-half, all `B`/`Q` | scalar reference | within `1e-6` | PASS |
| RoPE `B>1,Q=1`, array-offset overload | scalar reference | within `1e-6` | PASS |
| RoPE `B>1,Q=1`, scalar-int offset overload | scalar reference | max error `2.49696` fp32, `3.12586` fp16, `1.21936` bf16 | `N/A` (not advertised) |
| RoPE shift equivalence, all `B`/`Q` | `offset=0` slice at 3.. | exact fp32 | PASS |
| final-row `slice`/`take`, all `B`/`Q` | last row | exact | PASS |
| custom kernel | `3, 5, 7` | `3, 5, 7` | PASS |
| cross-stream `Fence` | two streams | link fails | `NOT_RUN` |
| `xctrace` | device trace | needs Xcode | `NOT_RUN` |

Green run: `ctest --preset macos-arm64-debug --no-tests=error
--output-on-failure -R '^T-M0-02'` = 4/4 PASS (`golden`, `completion`,
`installed`, `trace`). The full suite is 8/8 PASS, and the MLX-disabled build
is 4/4 PASS.

Measured completion path (10 samples, 3 warmups, 1024x1024 matmul chain, CPU
microseconds): enqueue median 32.9 us, `synchronize()` median 2150.8 us
(~2.15 ms), readback median ~0.33 us. First-call kernel compilation
(milliseconds) is excluded from steady state.

## Consequences

- M0.05 consumes the completion conclusion: use `synchronize()` before
  releasing a lease; `async_eval` alone is not a fence; `array::wait()` is a
  per-root convenience, not a transaction fence.
- M2 consumes the lease result: logits and K/V roots stay charged until a real
  completion observation; allocator cache remains charged after release.
- M1/M2 may advertise 4-bit affine packed matmul, fp16/bf16 dense paths, GQA
  SDPA with explicit masks, split-half RoPE, RMSNorm, embedding lookup and
  final-row selection for the tested shapes.
- Batched `Q=1` decode must pass a per-batch offset **array** to `fast::rope`;
  the scalar-int offset overload is wrong for `B>1, Q=1` in MLX 0.30.5.
- Direct physical paging remains conditional and is not implied by this
  operator evidence.
- `Fence` must not be used in a public contract until MLX exports it, or until
  the project builds a supported completion path around `synchronize()`.
- A full `Primitive` subclass and installed metallib remain blocked on an Xcode
  Metal toolchain; `metal_kernel` is the accepted M0 route.
- The offline Python oracle comparison remains `N/A` until M0.03.

## Evidence

- `artifacts/M0/mlx_api_matrix.json` (100 rows; 95 `PASS`, 3 `N/A`, 2 `NOT_RUN`, 0 `FAIL`)
- `artifacts/M0/M0.02/environment.json`
- `artifacts/M0/M0.02/README.md`
- `artifacts/M0/M0.02/timing.json`, `memory.json`, `trace-reference.json`
- `artifacts/M0/M0.02/red-evidence.md`
- `artifacts/M0/M0.02/linkage/fence-link-error.txt`,
  `linkage/xctrace-not-run.txt`
- `spikes/mlx/`, `tests/golden/mlx_ops.cpp`,
  `tests/integration/mlx_completion.cpp`,
  `tests/integration/mlx_installed.cmake`
