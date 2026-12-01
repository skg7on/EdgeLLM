# M0.02 evidence: native MLX operators, memory and completion

**Package status:** verified with `NOT_RUN` and `N/A` items
**Implementation revision:** `0038dc882426f4c6aa940cd6a7dd1da8b2af95b1`
(fix round 1; original evidence revision `17682f2`)
**Host:** Apple M5, 10 CPU cores, 10 GPU cores, 32 GiB, macOS 27.2.1
(Darwin 27.2.0), Apple Clang 21, CMake 4.2.3, Ninja 1.13.2, MacOSX 27.2 SDK,
deployment target 26.0, Command Line Tools only
**MLX:** 0.30.5, commit `adcbb91a9e238e0ede1b41bf032dbbfe15788728`
(`libmlx.dylib` `fbf4efd8…`, `mlx.metallib` `0cc85547…`)
**ADR:** [docs/adr/0002-mlx-api.md](../../../docs/adr/0002-mlx-api.md)

The machine-readable summary is [environment.json](environment.json). The
operator matrix is [artifacts/M0/mlx_api_matrix.json](../mlx_api_matrix.json).

## Result

| Check | Target | Status | Evidence |
| --- | --- | --- | --- |
| `T-M0-02.golden` | macOS arm64 GPU | `PASS` | matrix, [environment.json](environment.json) |
| `T-M0-02.completion` | macOS arm64 GPU | `PASS` | [timing.json](timing.json), [memory.json](memory.json), environment.json |
| `T-M0-02.installed` | macOS arm64 GPU | `PASS` | environment.json, bundled-resource negative control |
| `T-M0-02.trace` | macOS arm64 GPU | `PASS` | [trace-reference.json](trace-reference.json) |
| `T-M0-01.*` regression | macOS arm64 | `PASS` | full suite 8/8 |
| MLX disabled | macOS arm64 | `PASS` | 4/4 T-M0-01 tests with `EDGELLM_MLX=OFF` |
| RoPE scalar-int offset, `B>1,Q=1` | macOS arm64 GPU | `N/A` (wrong result; array-offset path advertised) | matrix rows |
| `Fence` two-stream ordering | macOS arm64 GPU | `NOT_RUN` | [linkage/fence-link-error.txt](linkage/fence-link-error.txt) |
| `xctrace` GPU trace | macOS arm64 GPU | `NOT_RUN` | [linkage/xctrace-not-run.txt](linkage/xctrace-not-run.txt) |
| Offline Python oracle | — | `N/A` | deferred to M0.03 |

Commands:

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-02'
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
```

Full suite: 8/8 `PASS` (`T-M0-01.abi_c11`, `T-M0-01.installed`,
`T-M0-02.golden`, `T-M0-02.completion`, `T-M0-02.installed`, `T-M0-02.trace`,
`T-M0-01.core_audit`, `T-M0-01.format`).

## What the matrix proves

`artifacts/M0/mlx_api_matrix.json` has 100 rows: 95 `PASS`, 3 `N/A`, 2
`NOT_RUN`, 0 `FAIL`. It covers:

- float matmul (`B=1/2`, `Q=1/3`, fp32/fp16/bf16) against a scalar triple loop;
- 4-bit affine packed `quantized_matmul` (group 32 and 64, one and two output
  rows, fp32/fp16/bf16 activations) against scalars computed from the intended
  weights;
- embedding lookup through `take` (`B=1/2`, `Q=1/3`);
- `fast::rms_norm` (`B=1/2`, `Q=1/3`);
- nonzero-offset `fast::rope` and the offset-shift equivalence for the full
  `B=1/2` × `Q=1/3` grid;
- GQA `fast::scaled_dot_product_attention` with an explicit additive offset
  mask for `B=1/2`, `Q=1/2`, plus aligned `mask_mode="causal"`;
- final-row selection through `slice` and `take` for the full `B=1/2` ×
  `Q=1/3` grid;
- the custom `fast::metal_kernel` primitive.

Every row records the exact symbol/overload, `gpu` default-stream path,
expected and observed values, maximum absolute error, tolerance, completion
mechanism, kernel attribution `unknown (MLX internal dispatch)`, and evidence
reference. Unsupported or unexercised cases are `N/A`/`NOT_RUN`, never `PASS`.

### Key observations

- Packed affine matmul is lossless on the intended 4-bit grid. Observed packed
  words for `w[i]=i%16` are `0x89ABCDEF 0x01234567`; MLX chose scales `{-1}`
  and biases `{15}`, not scale 1 / bias 0. The expectation is independent of
  the packing order and scale sign.
- RoPE `traditional=false` is split-half (LLaMA/Qwen). The interleaved
  convention was rejected by more than 10 absolute error. `offset` is an
  absolute position.
- **MLX 0.30.5 RoPE defect:** the scalar-int offset overload returns wrong
  values for `B>1, Q=1` (max error 2.49696 fp32 / 3.12586 fp16 / 1.21936
  bf16). The array-offset overload with one offset per batch is correct there
  and is the advertised decode path; the scalar-int path is recorded as `N/A`.
- GQA SDPA with `V=[2,4,8]`, `Q=K=0`, `scale=1` and the offset mask gives `3`
  and `14/3`; the second batch `V=[4,8,16]` gives `6` and `28/3`. `Q=1` gives
  `14/3` and `28/3`; `B=1` cases are recorded separately.
- A slice is not row-contiguous; host readback materializes `contiguous()`
  first. Reading the raw pointer from a view walks the base buffer.

## Completion, lease and memory

`T-M0-02.completion` keeps `logits`, `K` and `V` as separate roots in an RAII
lease. It records `has_primitive()`/`is_available()` before enqueue, times
`async_eval` alone, observes that enqueue leaves the root `evaluated` (not
`available`), times `synchronize()`, asserts every root is `available`, times
the readback, then releases the lease. A dependent read after synchronization
is checked. `array::wait()` is tested as a per-root signal, and two streams are
ordered with explicit `synchronize(Stream)`.

`Fence` is `NOT_RUN`: its methods are local, non-exported symbols in the pinned
`libmlx.dylib`, and a two-stream probe fails to link. A fence is cross-stream
ordering, not host completion; the conservative adapter is `synchronize()`.

Measured median values over 10 samples after 3 warmups (1024x1024 matmul chain):
enqueue `32.9 us`, `synchronize()` `2150.8 us`, readback `0.33 us`. Raw samples
are in [timing.json](timing.json).

With a 64 MiB resident set, active and peak allocator counters report about
64 MiB; dropping the roots moves the bytes to the allocator cache; `clear_cache()`
drops the cache to zero. `phys_footprint` rises to about 106 MiB and does not
fall immediately. MLX counters are allocator statistics, not OS RSS, and Apple
unified memory is one physical pool. See [memory.json](memory.json).

`MLX_METAL_FAST_SYNCH=1` is exercised in a child process that sets the variable
before any MLX call and passes; it does not replace `synchronize()`.

## Installed resources and custom primitive

The installed probe runs from an empty temporary prefix outside the build tree,
from an unrelated working directory, with `PYTHONPATH`, `PYTHONHOME`,
`VIRTUAL_ENV`, `DYLD_*` and `LD_LIBRARY_PATH` cleared. It proves the custom
kernel returns `{3,5,7}` and that `libmlx.dylib` is loaded from the prefix.
Removing the installed `mlx.metallib` makes every advertised operation fail
(`Failed to load the default metallib`), which proves the installed metallib is
used. The memory probe records the kernel output lifetime in
[memory.json](memory.json) under `custom_kernel_lifetime`: 24 B active when
materialized, still 24 B active (0 B cache) after the root is released and
after `clear_cache()`. That small retention is specific to the JIT
`metal_kernel` path; plain arrays and the 64 MiB resident set release to the
allocator cache and clear to zero. M1/M2 must not assume the JIT kernel path
returns every byte to the cache. A full `Primitive` subclass with an installed
metallib needs Xcode's Metal toolchain; `fast::metal_kernel` JIT is the
accepted route on this host.

## Trace

`T-M0-02.trace` runs with `MTL_CAPTURE_ENABLED=1` and captures through
`mlx::core::metal::start_capture`/`stop_capture`. The payload is 22 files and
154,336,170 bytes under `build/macos-arm64-debug/m0.02-trace.gputrace`; it
embeds a ~128 MB metallib copy and is **not committed**. [trace-reference.json]
(trace-reference.json) records the path, size, per-file SHA-256 manifest,
environment and command. `xctrace` is `NOT_RUN` because it needs full Xcode.

## Red to green

The first run used an aligned causal mask instead of the causally offset mask
and treated enqueue acceptance as completion. The captured first differences
are in [red-evidence.md](red-evidence.md). The final tree contains the correct
adapter; the red adapters are not present.

## Not run / N/A

- `Fence`: `NOT_RUN`; not exported by the pinned library (link failure
  recorded).
- `xctrace`: `NOT_RUN`; requires full Xcode (recorded).
- Offline Python oracle comparison: `N/A`; owned by M0.03.
- RoPE scalar-int offset at `B>1,Q=1`: `N/A`; MLX returns wrong values, the
  array-offset overload is advertised instead.
