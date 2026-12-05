# M0.05 evidence: physical KV paging route

**Package status:** verified on the nominated Apple M5
**Decision:** route **B** — a backend-owned Metal arena with a bounded,
tested MLX bridge
**Implementation revision:** `e0d84aea55946d406215d3c394d009c6e4eac089`
**ADR:** [docs/adr/0003-physical-kv.md](../../../docs/adr/0003-physical-kv.md)
**Gate:** `python3 -I tools/gates/m0_05.py --package artifacts/M0/M0.05`

Dense remains the delivery cache and hardware paging stays default-off. Route
B makes M4.01–M4.02 physical paging eligible; it does not enable it for
release.

## Target and locks

Apple M5, 10 CPU cores, 10 GPU cores, 32 GiB unified memory, macOS 27.2.1
(26B131, Darwin 27.2.0), MacOSX 27.2 SDK, deployment target 26.0, Apple clang
21.0.0, CMake 4.2.3, Ninja 1.13.2, Command Line Tools only, AC power. MLX
0.30.5 at `adcbb91a9e238e0ede1b41bf032dbbfe15788728` (`libmlx.dylib`
`fbf4efd8…`, `mlx.metallib` `0cc85547…`). Per-source digests and the
dependency-lock digest are in [environment.json](environment.json).

## Result

| Route | Check | Status | Evidence |
| --- | --- | --- | --- |
| A | API and ownership | `FAIL` | [probe-A-direct.json](probe-A-direct.json), [route-a-child.txt](route-a-child.txt) |
| A | Direct parity, write isolation, fence/reuse, traffic, trace | `NOT_RUN` | no persistent route-A storage |
| B | API and ownership | `PASS` | [probe-B-direct.json](probe-B-direct.json) |
| B | Direct parity | `PASS` | [probe-B-direct.json](probe-B-direct.json) |
| B | Write isolation | `PASS` | [sentinels.json](sentinels.json) |
| B | Fence and reuse | `PASS` | [probe-B-lifetime.json](probe-B-lifetime.json) |
| B | Bounded traffic | `PASS` | [capacity-sweep.jsonl](capacity-sweep.jsonl) |
| B | Trace attribution | `PASS` | [trace-reference.json](trace-reference.json) |
| — | Metal-only control | `PASS` | [probe-metal-control-direct.json](probe-metal-control-direct.json) |

The machine-readable decision is [gate.json](gate.json); the candidate matrix
is [capability-matrix.json](capability-matrix.json).

## Fixture and parity

Eight physical pages, page span 16, one layer, one KV head, one query head,
head dimension 4, FP32 K/V. Each 512-byte payload has a 16-byte guard before
and after it, for a 544-byte stride. A is `[2,5,1]` with length 32 before the
append and 33 after; B is `[2,5,7]` with length 33. Position 32 maps to A's
private page 1 slot 0 and B's page 7 slot 0.

Direct reads return `V[0]=1` for A and `7` for B. The contiguous negative
control returns `2`; the test asserts that fault explicitly. The dense oracle
lane-0 anchors are `3.816321321` (old A), `3.973954525` (new A) and
`3.921428234` (B), each within `1e-8` of the FP64 reference; the device matches
within the `1e-5 + 1e-5|expected|` envelope.

The private append changes exactly eight FP32 words at page 1 slot 0. B's
tail, both shared pages, the rest of the private page, unused pages and every
guard are byte-identical. The reversed mapping (`A=[5,2,7]`, `B=[5,2,1]`)
repeats the check with swapped shared pages and distinct tails. `sentinels.json`
records the initial page, slot and K/V values.

## Route A: MLX custom kernel

`fast::metal_kernel` links and a control kernel returns `{3,5,7}`. A fresh
child process tries to write an input; the pinned generator declares inputs
read-only:

```text
mlx/backend/metal/kernels/utils.h:448:12: error: read-only variable is not assignable
      x[v] = 0.0f;
      ~~~~ ^
```

`metal_kernel` accepts output shapes and dtypes only; every output is allocated
by MLX's allocator. No documented parameter binds a caller-owned persistent
arena, so bounded private writes with retained ownership cannot be built on
route A. The output-allocation behavior is also recorded by M0.02.

## Route B: Metal arena with a bounded MLX bridge

The arena is a `MTL::Buffer` with shared, hazard-untracked storage. Producer
direction: MLX computes page-aligned GPU arrays (Q and new K/V); Metal wraps
them with `newBufferWithBytesNoCopy` and reads Q or scatters K/V into the
arena. Consumer direction: Metal writes attention output into page-aligned
staging owned by the probe; MLX wraps it with `allocator::make_buffer` and a
buffer-backed `array` with a deleter that runs `allocator::release`. A null
wrapper fails closed. The producer values are changed between comparisons so a
cached result cannot satisfy the second check.

Ordering is explicit: MLX `eval`/`synchronize` → Metal commit →
`waitUntilCompleted` with a checked status → MLX consumer materialization and
`synchronize` → release. The lifetime case rejects reuse while a lease is
pending, rejects an unfenced release, quarantines a page after a missing
fence, suppresses publication after an injected write failure, and recycles
each page 64 times per permutation with a new generation and a new sentinel.
The ordered events are in [ordering.jsonl](ordering.jsonl).

## Traffic

[capacity-sweep.jsonl](capacity-sweep.jsonl) holds ten measured append/read
transactions at 8, 512 and 8,192 resident pages for the control and route B,
after three warmups. The fixed transaction is a 32-byte private scatter and a
33-token direct attention. Route B performs 64 logical bridge bytes (16 Q, 32
K/V, 16 output) per transaction; the control performs zero. Host KV transfer,
dense gather and arena-sized copy are zero on the positive path. The deliberate
controls copy 1,056 bytes of gathered history, the full guarded arena, and 32
bytes to the host; each is accounted. Metadata and scratch stay constant across
capacities (`48/0` for route B, `96/16` for the control); the bridge wrapper is
a constant 16 KiB page allocation per transaction, distinct from an arena copy.
Every arena stays under the 32 MiB probe-allocation cap (the largest is
4,456,448 bytes). The arena device address is recorded before and after the
sweep; it is stable across the ten repetitions per capacity and across the 128
lifetime recycles. Process `phys_footprint` and the MLX peak counter are
recorded independently of allocator totals.

GPU capture uses `MTL::CaptureManager` with `MTL_CAPTURE_ENABLED=1`. The three
bundles are 21/52/53 files and 138,851,481 / 147,513,092 / 277,330,284 bytes.
They contain the `M0.05/control/` encoder labels and are **not committed**;
[trace-reference.json](trace-reference.json) records the paths, sizes, bundle
digests, capture commands and the attribution method. `xctrace` is `NOT_RUN`
because only Command Line Tools are installed.

## Reproduce

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-05'

./build/macos-arm64-debug/edgellm-paged-kv-probe \
  --route metal-control --case direct \
  --kernel-dir build/macos-arm64-debug/paged-kv-kernels \
  --out build/macos-arm64-debug/m0.05/control

MTL_CAPTURE_ENABLED=1 ./build/macos-arm64-debug/edgellm-paged-kv-probe \
  --route B --case scale \
  --kernel-dir build/macos-arm64-debug/paged-kv-kernels \
  --out build/macos-arm64-debug/m0.05/traffic-bridge \
  --trace "$PWD/build/macos-arm64-debug/m0.05/route-b.gputrace"

python3 -I tools/gates/m0_05.py --package artifacts/M0/M0.05
```

The portable slice also builds with `EDGELLM_MLX=OFF`:

```sh
cmake --preset macos-arm64-debug -B build/m0-05-core \
  -DEDGELLM_MLX=OFF -DEDGELLM_BUNDLE_MLX=OFF
cmake --build build/m0-05-core
ctest --test-dir build/m0-05-core --no-tests=error -R '^T-M0-05[.](fixture|contract)$'
```

## Round trip and limits

[red-evidence.md](red-evidence.md) records the first portable failure
(`expected 1, observed 2`) from the contiguous stub and the device
`--disable-write` failure (changed words 0 of 8; new-A attention observed
`3.74055`, expected `3.97395`). The fixture and device assertions detect the
fault.

Not measured here: model-shaped multi-layer attention, direct physical paging
through MLX, throughput, and cross-process sharing. `xctrace` requires full
Xcode and is `NOT_RUN`; the Metal capture bundle is the attribution source.
Bulk captures, build trees and installed prefixes are not committed. M4 may use
route B under mock paging immediately and may investigate physical paging with
the documented bridge; no release profile enables hardware paging by default.
