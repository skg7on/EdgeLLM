# M4 — Physical paged KV and radix prefix sharing

**Required for paged-stable | Depends M0.05 and M2/M3 | A cache, B Metal, C verification**

Goal: provide vLLM-like allocation and SGLang-like exact-prefix reuse, without full-history reconstruction on decode. If M0 did not validate safe native storage, implement and test logical allocator/trie with mock only, and timebox GPU research; stable release stays dense. Do not equate logical pages or dense snapshots with PagedAttention. Week 9 allocator/trie + page-write; week 10 direct kernel and model integration; week 11 sharing, profiling, gate.

## M4.01 — Page pool, generation and reference ownership (A; M2.04)

**Targets:** `src/state/{page_pool,page_lease,page_table}.cpp`, `tests/property/page_pool.cpp`.

Fixed logical span P, initially 16; physical backend layout maps each logical page to all layer state. Allocate pool once or bounded slabs, charge physical residency separately from occupancy. States Free→Reserved→Committed/Retiring→Free. Page metadata generation, valid token count, sequence refs, radix refs, in-flight lease count; all mutation single owner. Reject stale generation and wrong arena/model. Reserve needed pages and private tail extension before submit. A page shared by prefix or multiple sequence readers is immutable; partial tail is private, explicit COW if any snapshot shares it. Lease spans plan until actual fence; no reclaim on host cancellation. Retiring page cannot be reserved. Mark only processed prefix valid on successful commit. Handle generation overflow via retire slot/arena. Validate counts with checked increments; no device pointers in core.

**T-M4-01:** conservation over 100k randomized reserve/commit/fork/release/cancel operations; no writable shared page; ABA test; rollback with multiple allocations; pool exhaustion no partial leak; in-flight pages never recycled. Tiny pool makes bugs reproducible.

## M4.02 — Page-aligned radix index (A; M4.01)

**Targets:** `src/state/{radix_index,prefix_key,eviction}.cpp`.

Compressed tree edges exact tokens in units of full page span; namespace = model/weight digest, tokenizer/template semantics, RoPE/mask, layout/precision, backend arena identity and authorized isolation domain. Use hash only for lookup acceleration then exact token match. On insert, split edge at shared page boundary; retain each page once per owned tree reference and explicitly count active sequence refs. Lookup returns longest valid prefix at or below safe replay boundary and lease. For prompt length p and no logits cache use `floor((p−1)/P)*P` max aligned hit; replay from that position so final prompt token generates logits without writing shared page. For nonaligned hits replay partial page, private tail. Publication only after full page completed and verified; no tentative speculation. Evict cold unpinned leaves, remove dead parents; reclaim when all refs and fences clear; cache metadata cap. Protect active shared prefix from eviction semantics (may drop cache ref if no future benefit, not physical live state). LRU by deterministic tick; later size/cost-aware scoring. Prefix hit metric matched vs reused/replayed tokens separate.

**T-M4-02:** exact hit p=P, p=2P, p=2P+1, prefix divergence mid-page, shorter/longer query, split/merge, duplicate insert, forced hash collision, isolation/model/version mismatch, leaf eviction with active readers, metadata cap; independent reference string trie comparison; page refs consistent.

## M4.03 — Physical layout and GPU page-write (B; M0.05, M4.01)

**Targets:** `backends/mlx/cache/paged_arena.cpp`, `backends/mlx/kernels/page_write.metal`, `backends/mlx/runtime/interop.cpp`.

Implement chosen M0 path with documented MLX extension or native Metal arena and proven interoperability. Freeze layout ID, dtype, page span, per-layer offsets/strides, alignment, max pages and buffer size. Candidate separate layer K/V buffers `[page,kv_head,token,dim]`; choose measured coalescing. Allocate persistent device page table and slots buffers in bounded pool; metadata update per iteration O(batch/pages) accounted. Write Q-token K/V to reserved slots; use explicit validation of write ownership/limits before dispatch; no writes to shared full pages. If functional MLX primitive creates whole-arena copy each step, reject path or redesign; do not bypass ownership. Order write→attention read on validated command stream/dependencies, ensure GPU completion and lifetime across MLX/Metal. No host bounce. Support dense reference export only in test path.

**T-M4-03:** arbitrary page permutation, slot 0/P−1, partial tail, multiple layers/heads, guard regions, non-overlap, repeated recycling with fence; exact copy parity; trace shows no full-arena copy or host readback. Device errors invalidate affected arena explicitly.

## M4.04 — Direct paged decode attention (B; M4.03)

**Targets:** `backends/mlx/kernels/paged_decode.metal`, `backends/mlx/cache/paged_attention.cpp`, `tests/golden/paged_attention.cpp`.

Implement reference paged attention on CPU first; GPU workgroup maps request/query head, GQA mapping floor(hq/(Hq/Hkv)), iterate logical page table, load valid key/value tile, causal mask by absolute positions and context length. FP32 accumulation and stable online softmax: merge partial `(max,sum,weighted_sum)` with rescaling; all-masked tile skip and define unused padded query output. Use vector loads where alignment allows; no materialized full attention score/history. Initial Q=1 and supported dimensions, then split-KV for long context: partial accumulators and merge kernel, bounded scratch. Tune P=8/16/32/64, threadgroup size and split threshold by device profile. Handle partial last page, noncontiguous IDs and contexts around page boundary. Benchmark bytes read vs expected KV access and launch count; reading history is normal, copying history to dense temporary is not.

**T-M4-04:** compare dense independent reference and native SDPA for random Q/K/V, noncontiguous pages, GQA, large/small logits, lengths 1/15/16/17/127/128/129/2K/8K/16K admitted, multiple B and split count; no NaN on masked padding; stable numerical tolerance; profiler confirms page table addressing and bounded scratch.

## M4.05 — Paged prefill and full-model integration (B/A; M4.02–04)

**Targets:** `backends/mlx/model/paged_forward.cpp`, `src/execution/cache_binding.cpp`.

For Q>1, implement tiled paged prefill or a bounded dense-prefill bridge that explicitly accounts historical reconstruction and only occurs in prefill; never claim direct paged prefill if using bridge. For a cold prompt, native dense SDPA may compute chunk K/V then write new slots; for later chunks with historical pages, choose direct kernel or budgeted gather only if capability advertises it. If bridge cannot fit, reduce chunk or reject; avoid unbounded scratch. Measure route B cross-stream waits, traffic and peak scratch at model depth against dense before choosing the bridge or an in-stream primitive. Build model forward for layout ID with page writes per layer and direct attention decode. Update page table on reservation only; release after completion. No automatic dense↔paged migration; explicit replay transaction or verified conversion with peak estimate. Verify final logits and cache slices against M1/M3, cached and uncached. Integrate prefix-aware admission using saved estimated prefill time vs age and queue load; do not starve cold requests.

**T-M4-05:** real model full prefill/chunks + decode, shared prefix forks with divergent outputs; compare against uncached dense baseline; cancel during page-write/attention, failure before publish; no duplicate logits replay; budget/pressure and reclaim tests.

## M4.06 — Profile and feature gate (C/B/A; M4.01–05)

Run cold/warm prefix traces and isolated attention microbench, measure direct decode, metadata traffic, arena growth, scratch, unique shared pages, prefix lookup/eviction and TTFT. Expected page count for S equal-length sessions sharing k full pages = k + sum private ceil((length−kP)/P), plus explicit reserved tails; compare physical occupancy, not sum refs. Report dense snapshot separately if implemented. Target warm TTFT ≥30% lower than cold on frozen ≥75% prefix fixture; paged batch-1 decode ≥90% dense baseline at declared context sizes. Check memory benefit vs dense when sharing and fragmentation accounted. If direct safety/parity fails, disable feature entirely; if safe but performance gate fails, experimental opt-in only. Release can ship dense stable with explicit blocker.

### Gate M4

Feature stable only if direct physical addressing, no per-step O(context) reconstruction, correctness, isolation, lifetime and memory gates pass and target profiling qualifies. Evidence includes GPU traces, kernel source/test results, randomized allocator/trie seed logs, page-count report, A/B benchmark and decision ADR. Logical-only mock progress never counts as real GPU feature completion.
