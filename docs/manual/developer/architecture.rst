Architecture and repository map
===============================

Goal and scope
--------------

EdgeLLM is an ARM64-first, memory-budgeted C++20 autoregressive text
inference runtime for edge devices.

* Start on Apple M5/M5 Pro via native MLX C++. MLX-LM is an offline
  compatibility oracle and benchmark, never a runtime dependency.
* Later integrate Linux ARM64 and vendor NPUs without changing scheduler
  semantics.
* Initial scope: one device, one dense decoder-only GQA model, batch 1–8,
  4-bit affine weights, FP16/BF16 KV cache, and 2K–16K contexts as capacity
  permits.
* Optimize for local interactive generation, concurrent sessions, and reuse
  of shared prompt prefixes — not datacenter throughput.

This is a new inference runtime, not a tensor algebra library: reuse vendor
primitives and optimized kernels.

Four planes and strict ownership
--------------------------------

====================================  ============================================  =========================================
Plane                                 Owns                                          Must not own
====================================  ============================================  =========================================
Request/control                       lifecycle, fairness, deadlines, cancellation   device arrays, kernels
State                                 logical pages, prefix identity, leases,       physical layout, device pointers
                                      eviction
Planning                              immutable execution batch, model semantics    vendor graph handles
Backend/data                          physical allocation, compiled plans,          admission policy, client state
                                      kernels, events
====================================  ============================================  =========================================

Design rules that drive most decisions
--------------------------------------

* One mutable scheduler owner and one device-submission owner. No
  process-per-role, no RPC, and no actor framework in the core.
* Unified memory on Apple is one physical resource. Track allocator
  reservations, scratch, OS headroom, and pressure without double-counting CPU
  RAM and GPU VRAM.
* Never silently fall back: no fused-quantized to full dequantization, no full
  attention to sliding window, and no precision, context, or semantic change
  without an explicit capability error or documented feature flag.
* A logical page is not evidence of physical paged attention. Advertise only
  capabilities a backend passes tests for.
* Every in-flight command retains its state leases until a real completion
  fence.

Normative contracts
-------------------

The normative source is :repo:`docs/design/draft/02-detailed-architecture.md`
§14; where earlier pseudocode differs, §14 governs.

**Cursor semantics.**
``Cursor{prompt_len, history_len, committed_kv, emitted}`` is the only mutable
per-request progress record. A sampled token is emitted but its KV is not
committed until the next step processes it. History survives preemption;
emitted output must never repeat. For a five-token prompt, ``C`` advances
``0 -> 2 -> 4 -> 5``, the first token emits with ``(H=6, emitted=1)``, and
decode commits ``C=6`` and emits the next token.

**Execution transaction.**
Reserve → Prepare → Submit → Completion → Commit/Abort. Submit acceptance is
not computation success. Completion is valid only after a real fence; stale
generations and epochs are rejected. A missing fence quarantines state rather
than freeing it.

**Immutable BatchIR.**
Flattened query tokens, positions, page IDs, write slots, and per-item
``{slot, generation, epoch, prior_kv, q_len, emit_policy}``. No backend arrays
live in the core. A plan owns its metadata buffer until completion.

**Memory ledger.**
``MemoryEstimate{extra_resident_bytes, extra_peak_temp_bytes,
required_free_slots, confidence_margin}``. Admission checks checked arithmetic
against a configured application limit. Shared arenas count once; logical
occupancy is not charged as bytes again; retiring state stays charged until
reclaim. MLX allocator counters, native Metal allocations, and OS footprint
are separate observations, never summed as if disjoint.

**Capability negotiation.**
Device/SDK capabilities intersect with model-specific execution profiles.
Dense, paged, opaque, ragged/mixed batch, snapshot, and device sampling are
separate negotiated features. Unsupported required features fail closed.

**Prefix cache.**
A page-aligned compressed radix trie keyed by model/weight digest,
tokenizer/template semantics, RoPE/mask, KV format, layout/arena, and
isolation domain. Hash accelerates lookup; exact tokens prove the match.
Without a logits cache, the safe aligned hit is
``floor((prompt_len-1)/P)*P``; replay the final prompt token rather than
appending duplicate KV.

**MLX lazy evaluation.**
``async_eval`` enqueue return is not a completion fence. Materialize logits
and cache-state roots, and synchronize before releasing leases. Dense is the
mandatory path; direct physical paging is conditional.

Repository layout
-----------------

====================================  =====================================================================
Path                                  Purpose
====================================  =====================================================================
``apps/cli``                          Installed ``edgellm`` command, shared renderer, and Qwen driver entry
``include/edgellm``                   Public portable headers, types, sampling, and backend C ABI
``src/``                              Portable core: ``model``, ``weights``, ``tokenizer``, ``sampling``,
                                      ``state``, ``execution``, ``runtime``
``backends/mlx``                      Apple-only MLX backend: model ops, dense cache, runtime, apps, bench
``backends/cpu_ref``                  Tiny correctness reference backend
``backends/mock``                     Deterministic costs, faults, and trace replay
``backends/common``                   ABI guards shared by backend C entry points
``tests/``                            ``unit``, ``conformance``, ``golden``, ``integration``, ``perf``,
                                      ``fault`` suites
``cmake/``                            Build modules, dependency locks, target and test registration
``fixtures/``                         Checked-in tiny fixture, Qwen locks/manifests, synthetic cases
``configs/``                          Gate catalog, benchmark locks, test profiles
``tools/``                            Offline Python tooling: oracle export, lock/convert, gates, bench
``artifacts/``                        Summary evidence per ``Mx.yy`` package and milestone rollups
``docs/``                             Design drafts, implementation plans, ADRs, and this manual site
``third_party/``                      Vendored dependencies and Unicode NFC tables with provenance
====================================  =====================================================================

MLX headers and link dependencies stay private to the MLX target. The core,
CPU/mock backends, and an MLX-disabled CLI must build on native ARM64 Linux.

Current execution path
----------------------

The installed CLI has two execution routes behind one command:

* **Portable tiny path** — resolves ``fixtures/tiny-gqa`` from a
  ``manifest.json``, loads small CPU-reference weights, runs a scalar dense
  decoder, and renders raw token bytes with the byte-level tokenizer. This
  path works with MLX disabled.
* **Apple native Qwen path** — enabled by the MLX-linked CLI. It compiles the
  pinned Qwen locks into a read-only registry, resolves an unchanged snapshot
  by bounded ``config.json`` hashing, validates the tokenizer/template and
  every shard before device allocation, loads packed affine weights into MLX,
  and runs the native dense decoder with FP16 KV (Qwen2.5) or BF16 KV
  (Qwen3-4B). A single-request memory ledger charges staging, weights,
  materialized embedding table, cache growth, candidate roots, and scratch.

Both routes share the output renderer and stop-string logic. For each step the
Qwen driver reserves an append, forwards the dense decoder, materializes the
candidate roots through a real sync fence, samples at the frontier, and
commits the append and cursor together. The dense append rejects stale write
ranges and shape/dtype mismatches, materializes replacement roots while the
old roots and reservation are still held, and releases the transient charge
only after obsolete roots are dropped.

Current models and formats
--------------------------

* Affine 4-bit quantization, group 64 for Qwen (group 32 for the synthetic
  tiny fixture), low-nibble-first uint32 packed words.
* Qwen2.5-1.5B-Instruct: 28 layers, hidden 1536, 12 Q / 2 KV heads, head dim
  128, Q/K/V biases, FP16 scales/biases and KV, tied output.
* Qwen3-4B: 36 layers, hidden 2560, 32 Q / 8 KV heads, head dim 128, per-head
  Q/K RMSNorm before split-half RoPE, BF16 scales/biases and KV, tied output.
* Qualified CLI context for both Qwen profiles is 2,048 total positions.

Where to read deeper
--------------------

* :repo:`docs/design/draft/01-architecture-concept.md` — mission and design
  rules.
* :repo:`docs/design/draft/02-detailed-architecture.md` — requirements,
  packages, §14 contracts, §15 traceability.
* :repo:`docs/design/draft/03-implementation-roadmap.md` — milestones and
  gates.
* :repo:`docs/design/draft/04-detailed-implementation-plan.md` — consolidated
  execution guide and M0–M7 plans.
* :repo:`docs/adr/0001-platform.md` through
  :repo:`docs/adr/0007-native-qwen-text.md` — accepted decisions.
* :repo:`docs/model-support.md` — checkpoint locks, tokenizer policy, and
  oracle contract.
