# M4 · Physical paged KV and radix sharing implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Reuse exact prompt prefixes across authorized sessions and execute decode directly against immutable shared KV pages.

M4 qualifies the `paged-stable` profile. The dense profiles use their own gates. After M1.07, run the M4.05 bridge measurement as an early preflight independently of the later M3 and M4 integration tasks. The installed dense path is its control.

**Architecture** The engine owner manages references, reservations and publication. The backend owner holds physical storage and signals true completion. The M0 interop decision determines whether this milestone reaches a real GPU or ends with a tested logical model.

**Tech stack** C++20, CMake/CTest, deterministic CPU/mock tests, pinned MLX C++, Metal and target device profiling.

**Spec** [Plan index](README.md) · [Milestone outline](../high-level/M4-paged-radix.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Roadmap](../../design/draft/03-implementation-roadmap.md)

## Global constraints

- Weeks 9–11 depend on M0.05, M2 ownership/ledger and M3 scheduling. The M3 → M5 dense release path can proceed independently. All files, commands and evidence below describe future implementation.
- Read the M0 decision in `docs/adr/0003-physical-kv.md`. A permits documented MLX extension storage. B permits backend-owned Metal storage with proven bridge ordering and lifetime. C enables only mock allocator/trie and bounded research. Unknown interop takes path C. Record physical rows without device evidence as `NOT_RUN`.
- Carry `RequestKey{slot,generation}`, plan epoch, owned immutable `BatchIR` and `EmitPolicy::{none,next_token,greedy_verify}` through M2 transactions. Use C++20 `Result<T>`, checked arithmetic and model-negotiated layouts. Accelerator handles stay behind the backend boundary. A sampled token enters a publishable page only after it has been processed, fenced and committed as part of a full page.
- Charge unique resident allocations, simultaneous temporary peaks, margin and free slots through `MemoryEstimate`. Retiring allocations remain charged. Device loss with unknown completion quarantines the arena until proven safe teardown. Telemetry omits token IDs and private namespace keys.
- Configure and build each applicable preset with `cmake --preset macos-arm64-debug` and `cmake --build --preset macos-arm64-debug` (substitute the named preset). Register every test in `tests/CMakeLists.txt`. Rebuild after each edit and before each CTest command. Portable suites also run on native `linux-arm64-debug`, `linux-arm64-asan` and `linux-arm64-tsan`. Hardware gates use the actual Mac and release build. Preset output lives in `build/<preset>`.

## Review focus

| Failure case | Owning regression |
|---|---|
| Cancel then recycle the same physical index before its last read completes | T-M4-01 checks leases and generation even after owner release |
| Full prompt exactly fills one page, leaving no fresh logits | T-M4-02 checks replay lengths for three adjacent frontier cases |
| A shared prefix from another isolation domain hashes to the same bucket | T-M4-02 checks exact namespace and token equality |
| Recycling a tail leaves stale positions in an all-masked split | T-M4-04 checks finite padded rows and perturbed guard values |
| Device error after page writes but before commit | T-M4-05 checks suppression of publication/emission and quarantine |

## File map

| Package | Responsibility and primary targets |
|---|---|
| M4.01 | Pool ownership in `src/state/page_pool.cpp`, `src/state/page_lease.cpp`, `src/state/page_table.cpp`, declarations in `src/state/page_pool.h` |
| M4.02 | Prefix matching and eviction in `src/state/radix_index.h`, `src/state/radix_index.cpp`, `src/state/prefix_key.cpp`, `src/state/eviction.cpp` |
| M4.03 | Physical layout, command ordering and scatter in `backends/mlx/cache/paged_arena.h`, `backends/mlx/cache/paged_arena.cpp`, `backends/mlx/runtime/interop.cpp`, `backends/mlx/kernels/page_write.metal` |
| M4.04 | Direct attention in `backends/mlx/kernels/paged_decode.metal`, `backends/mlx/cache/paged_attention.cpp`, with the CPU reference in `tests/golden/paged_attention_ref.cpp` |
| M4.05 | Model, binding and admission in `backends/mlx/model/paged_forward.cpp`, `src/execution/cache_binding.cpp`, `src/scheduler/prefix_score.cpp` |
| M4.06 | Opt-in capture and decision in `tests/perf/paged_profile.cpp`, `tools/bench/paged_report.py`, `docs/adr/m4-paging-gate.md` |

## Reservation and publication checks

| Boundary | Observable invariant |
|---|---|
| Reserve | `try_reserve(MemoryEstimate)` succeeds for both free slots and checked bytes. A failed multi-page request leaves the old table and every counter unchanged. |
| Prepare | Sealed metadata contains generation-checked page IDs and private write intervals for each layer. The reader holds a lease on every reachable page. |
| Submit | A proven rejection unwinds the reservation. Accepted work retains all resources. An ambiguous submission retains them in quarantine. |
| Commit | The M2 owner validates the entire result and its epoch before updating valid lengths, sequence bindings or radix publication. A published page has P verified tokens across all layers. |
| Evict | Dropping a radix edge decrements only its tree refs. Existing readers can finish from their own binding. A fully freed slot gets a fresh generation before allocation. |

### M4.01 — Page pool, generation and reference ownership

**Owners and prerequisites** A (runtime), with B reviewing fence semantics. Requires M2.04 and the M2 completion adapter. Use the M4.01 file-map targets and `tests/property/page_pool.cpp`.

**Interface** A `PageId{arena,model,slot,generation}` identifies one generation. `PagePool::reserve(RequestKey,uint64_t epoch,uint32_t prior_kv,uint32_t q) -> Result<PageReservation>` returns owned page IDs, private writable ranges and a rollback token. `commit(PageReservation&&,uint32_t processed) -> Result<void>` accepts a validated, fenced result. `acquire_lease(span<const PageId>,uint64_t epoch) -> Result<PageLease>` pins reads and writes until completion. Per-page metadata stores state, valid token count and separate sequence, radix and in-flight counts.

- [ ] Write a tiny-pool reference model. After each of 100,000 seeded reserve/commit/fork/release/cancel steps assert unique membership of free/reserved/committed/retiring states, valid length ≤ P, independent reference totals and zero shared writable ranges.
- [ ] Run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M4-01'` against an unimplemented adapter. Expect reservation failure on the first valid allocation. Inject failure after the second new page, stale generation after recycle, wrong arena/model, count overflow and exhausted generation.
- [ ] Fix P for the lifetime of each arena, starting with P=16. Include P in the layout ID so M4.04 can compare independently created arenas. Use bounded slabs and checked arithmetic for additional slots given existing private capacity and q. Charge already-resident pages only as occupancy. Commit only processed tokens. On rollback, restore the previous private tail and release unused pages after the fence, or mark state invalid if restoration is unproven.
- [ ] Retain each read/write lease before submit. Permit reuse only with zero sequence refs, zero radix refs, zero leases, no reservation and proven completion. Retire overflowing generations permanently. COW a shared partial snapshot before any write, or reject the extension atomically.
- [ ] Repeat the red command and sanitizer presets. Expect no partial allocation leak, an old handle rejected after reuse, and a cancelled in-flight page unavailable until its final fence. Save seed and failing-trace replay format in `artifacts/M4/M4.01/`.
- [ ] Future commit checkpoint — generation-safe reservations, ownership and conservation tests.

### M4.02 — Page-aligned radix index

**Owners and prerequisites** A after M4.01. Use the M4.02 file-map targets and `tests/property/radix_index.cpp`.

**Interface** `PrefixKey` comprises model/weight digest, tokenizer/template semantics, RoPE/mask semantics, KV layout/precision/quantization, arena identity and authorized isolation domain. `RadixIndex::lookup(const PrefixKey&,span<const TokenId>,uint64_t epoch) -> Result<PrefixHit>` returns exact matched token count, reusable full pages, replay start and lease. `publish(const PrefixKey&,span<const TokenId>,span<const PageId>) -> Result<void>` accepts immutable fully committed pages only. `evict(uint64_t metadata_target_bytes) -> Result<uint64_t>` reports released metadata bytes.

- [ ] With P=16, insert a committed 48-token prefix. For prompt lengths 16, 32 and 33, assert reused/replayed counts (0,16), (16,16) and (32,1). A difference at zero-based offset 20 gives ≤16 reusable tokens. Handle empty input using M1 recipe/BOS before computing p−1.
- [ ] Run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M4-02'`. Expect the 32-token query to fail against empty lookup. Add a forced hash collision, change each namespace dimension independently and expect zero foreign reuse.
- [ ] Compress edges in full-page units, compare exact IDs after hashing and split only on a page boundary. For p≥1 cap reused length by floor((p−1)/P)×P and by the full-page match. Report raw match, reused and replayed tokens separately. Transfer matched-page leases atomically into sequence references on acceptance.
- [ ] Retain each tree-owned page once, including during split/merge and duplicate publication. Evict cold inactive leaves by deterministic access tick with stable tie-breaks, prune empty parents and enforce the metadata cap on insert. Dropping cache refs preserves every live reader and its leases.
- [ ] Repeat the red command against a token-vector reference matcher on random inserts/lookups/deletes. Expect matching results and exact ref totals after shorter/longer queries, splits, duplicates and eviction under active readers. Save seeds, cap and counters in `artifacts/M4/M4.02/`.
- [ ] Future commit checkpoint — isolated prefix publication, replay boundary and eviction.

### M4.03 — Physical layout and GPU page-write

**Owners and prerequisites** B after M0.05 A/B and M4.01. Use the M4.03 file-map targets and `tests/integration/page_write.cpp`. Under C, record the reason and skip physical implementation.

**Interface** Backend-private `PagedLayout{id,dtype,P,layers,kv_heads,head_dim,max_pages,alignment,layer_offsets,strides,total_bytes}` maps logical pages to K and V. `PagedArena::encode_write(const PageReservation&,const LayerKV&,uint32_t layer,CommandContext&) -> Result<void>` consumes reserved slots and backend tensors. M2 submit/complete owns the event.

- [ ] Seed eight guarded pages, span 16, sequences [2,5,1] and [2,5,7]. Scatter across two heads/layers and offsets 0 and 15. Assert exact payload bytes, unchanged neighbors, read-only shared prefix and a later read on the same ordered stream.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M4-03'`. Expect changed-slot parity to fail with writes disabled. Fault invalid ranges, overlapping writers and stale leases before dispatch.
- [ ] Lock a measured layout (candidate K/V per layer [page,kv_head,token,dim]). Check stride, alignment, allocation bounds and maximum shader index before allocation. Allocate persistent page/slot tables, write changed metadata only, validate private ownership and order write → read → true fence across MLX/Metal.
- [ ] Repeat the red command. Capture on-device allocation and transfer traces through recycling, including guard checks and exact test-only dense export. Expect zero full-arena replacement and zero host KV bounce on production steps. Invalidate the affected arena on device error. Store capture, adapter decision and byte counts in `artifacts/M4/M4.03/`.
- [ ] Future commit checkpoint — bounded physical writes and validated interop on the selected path.

### M4.04 — Direct paged decode attention

**Owners and prerequisites** B after M4.03, C owns the oracle. Use the M4.04 file-map targets and `tests/golden/paged_attention.cpp`.

**Interface** Backend-private `paged_decode(const Query&,const PagedArena&,const DevicePageTable&,const ContextLengths&,const SplitConfig&) -> Result<AttentionOutput>` consumes Q=1 and returns one value vector per valid query head. `SplitConfig{parts,tile_tokens,scratch_bytes}` must fit a prior reservation.

- [ ] Compare against independent dense FP32 reference and M1 SDPA at contexts 1/15/16/17/127/128/129/2048/8192/16384 where admitted, B=1 and B>1, GQA ratio >1, permuted pages and extreme logits. Perturb masked/padded keys without changing valid output.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M4-04'`. Expect a physical permutation to disagree with an initially contiguous-only reader.
- [ ] Map query head h to floor(h/(Hq/Hkv)) after divisibility validation. Read logical position t through page_table[t/P], offset t%P. Mask by absolute position and valid length. Maintain FP32 (max,sum,weighted_sum) per tile. Rescale both sums to the merged maximum. Skip empty tiles and return finite zero for unused padded query rows.
- [ ] Add split-KV merge using the same recurrence. Bound scratch by B × Hq × parts × (head_dim+2) FP32 elements plus declared alignment. Cap parts. Probe P=8/16/32/64, threadgroup and split thresholds per supported device. Use aligned vector loads with guarded tails.
- [ ] Repeat the red command for single/multiple splits using frozen M0 dtype tolerances. Trace parameterized lengths and count direct KV reads separately from temporary copy bytes. Expect page-table addressing, zero dense history materialization, no full score buffer and scratch within estimate. Archive captures in `artifacts/M4/M4.04/`.
- [ ] Future commit checkpoint — direct paged attention and numerical/traffic evidence.

### M4.05 — Paged prefill and full-model integration

**Owners and prerequisites** B/A after M4.02–04. Use the M4.05 file-map targets, `tests/integration/paged_forward.cpp` and `tests/fault/paged_commit.cpp`.

**Interface** `bind_paged(const BatchIR&, std::vector<ItemPageBinding>&&) -> Result<CacheBinding>` accepts one binding per item. Each entry holds its key/epoch, optional prefix lease and move-only page reservation. Validate every key and range, then move the bindings and immutable page/slot metadata into the plan lease. Unwind the whole candidate if any entry fails. `paged_forward(const BatchIR&, CacheBinding&&) -> Result<PreparedPlan>` feeds M2 submit/complete. Negotiate `decode_direct`, `prefill_mode` (direct or bounded_bridge), layout ID and scratch limit per model.

- [ ] Run the M0.05 route B bridge through the pinned model's full layer count or a model-shaped stack replay with the same dependencies and launch boundaries. Trace waits and crossings per layer, bytes moved, capacities and scratch. Compare end-to-end decode at short and long context, B=1 and a supported concurrent shape, against dense. If the synchronization cost prevents the M4.06 targets, record the blocker or evaluate an in-stream primitive on the pinned MLX API before committing to the integration. [Route B ordering](../../adr/0003-physical-kv.md#2-route-b-ownership-and-synchronization-contract) · [vLLM Metal kernel design](https://github.com/vllm-project/vllm-metal/blob/main/vllm_metal/metal/README.md)
- [ ] Replay a common prefix followed by two divergent continuations with frozen tokens, both full-prompt and chunked. Compare each layer's selected KV slices, final logits and emitted token sequence to uncached dense M1/M3. Inject cancel after page-write, failure before publication, and a foreign isolation domain with the same prompt.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M4-05'`. Expect paged binding unsupported initially. Failed/cancelled epochs must publish zero pages and zero outputs.
- [ ] Reserve private writes and update table changes on reservation. For Q>1 use direct tiled prefill or advertise a prefill-only dense bridge with explicit historical gather bytes and old+new+scratch peak. Shrink q or reject if the bridge cannot fit. Decode always uses M4.04. Require peak-budgeted verified conversion or explicit replay for any layout migration.
- [ ] Validate key, epoch, committed cursor and actual fence before publishing newly full pages. Intermediate replay uses `EmitPolicy::none`, the pending fresh output uses `next_token` once. Suppress publication on abort, quarantine unresolved writes. Rank eligible requests using expected saved prefill time from the M3 measured prefill cost, age and load while preserving its cold-request fairness bound.
- [ ] Repeat the red command with pressure, delayed completion, cached/uncached, frontier and fork cases. Expect matching outputs, no duplicated event, no stale writes, private suffix separation and conservation after drain. Store memory peaks, trace and parity in `artifacts/M4/M4.05/`.
- [ ] Future commit checkpoint — paged model capability, bounded prefill and cursor-safe sharing.

### M4.06 — Profile and feature gate

**Owners and prerequisites** C/B/A after M4.01–05 for physical qualification. C can publish a dense-only decision after M0 path C. Use the M4.06 file-map targets and `tests/unit/paged_report.py`.

**Interface** `paged_report.py` consumes M0 frozen prefix/interactive profiles, dense controls, kernel captures, occupancy and package evidence. It emits per-context throughput ratios, cold/warm median TTFT reduction, unique/expected occupied pages and separate safety, memory and performance gate rows.

- [ ] With P=16, three sessions of committed lengths 49/50/63 sharing k=2 pages require 2+2+2+2=8 distinct pages before extra reserved tails. Count the union of reserved-only physical IDs separately. Test a wrong count of nine, a trace with context-sized decode gather and missing fence evidence.
- [ ] Run `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M4-06'`. Expect the initial report to fail classification of the synthetic unsafe run. Use unit fixtures only to test reporting.
- [ ] On target, capture the cold/warm ≥75% prefix fixture and isolated direct decode versus matched dense. On a fresh arena with exactly k shared pages and disjoint private suffixes, for session committed lengths Lᵢ expect k+Σceil((Lᵢ−kP)/P) occupied pages before reservations. In the workload trace also identify reserved-only pages and inactive trie-only pages by physical ID. Record metadata, unused capacity and simultaneous scratch bytes, total footprint, lookup/eviction and TTFT. Report any dense snapshots separately.
- [ ] Repeat the red command on target with recorded warmups, ≥10 batch-1 repetitions and ≥5 trace replays. Require warm TTFT reduction 1−warm/cold ≥0.30 and paged/dense batch-1 decode throughput ≥0.90 at each predeclared context. Report uncertainty, raw paired samples and cap. Demonstrate a net footprint or SLO-goodput gain over dense on the declared sharing workload, with matched arrivals, output, initial cache opportunity and ledger cap. Account for metadata, fragmentation and bridge peaks. Put results in `artifacts/M4/M4.06/`.
- [ ] Future commit checkpoint — link device evidence and publish the negotiated paging decision.

## Exit, evidence and handoff

In `artifacts/M4/gate.json` write rows with `id`, `required_for`, `status`, `evidence[]` and a reason for each failed, absent or excluded case. Attach config/environment/lock digests, commands, seeds, timestamps, structured traces (raw snapshot commit recorded), parity and decision ADR. Use `PASS`, `FAIL`, `NOT_RUN` or justified optional `N/A`.

Promote `paged-stable` only with physical addressing, no reconstruction, parity, isolation, lifetime, accounting and performance all verified. Physical paging with verified safety and parity that misses a performance target may be `paged-experimental` with explicit opt-in. Unsafe or unproved safety/parity means `unsupported`. Hand M5 the tested layout/profile, counters and switch, or the dense-only decision and blocker. Dense qualification continues in every branch.
