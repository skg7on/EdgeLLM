Roadmap and release profiles
============================

Milestones
----------

The embedded release follows **M0 → M1 → M2 → batch-1 M5 → M7**. Dense local
serving adds M3 and concurrent qualification. Paged serving adds M4 and paged
qualification. M6 preview SDK and optional speculation use independent gates.
The public backend ABI freeze uses M8 real-device feedback.

=========  =====================================================================================
Milestone  Outcome
=========  =====================================================================================
M0         Reproducible build, oracle and benchmark locks, MLX feasibility and draft ABI
M1         Atomic dense KV commit, separate Qwen2.5 and Qwen3-4B native text gates and batch-1 evidence
M2         Portable embedding API, engine-backed CLI, built-in conformance and bounded request and memory lifecycle
M3         Compatible batching, chunked prefill, local SSE daemon and operating SLOs
M4         Direct physical paged KV and exact isolated prefix reuse
M5         Performance qualification and measured optimization for each profile
M6         Independent backend SDK track and optional greedy speculation
M7         Profile-specific support matrix, absolute limits, soak and packaging
=========  =====================================================================================

Current status
--------------

* **M0** feasibility, locks, oracle fixtures, and ADRs are recorded.
* **M1** package gates M1.01–M1.10 are recorded in
  :repo:`artifacts/M1/gate.json`. The rollup includes the native Qwen CLI
  controls at revision ``52ffed7``; the earlier rollup is preserved under
  ``prior_rollup``.
* **M1.09** qualifies the installed Apple MLX CLI for Qwen2.5-1.5B-Instruct
  with FP16 KV, the pinned template/tokenizer, a single-request ledger, and a
  relocated offline package. Evidence:
  :repo:`artifacts/M1/M1.09/README.md`.
* **M1.10** qualifies the installed Apple MLX CLI for Qwen3-4B with BF16 KV,
  both thinking templates (default off), 904 tensor entries / 36 layers, and
  an independent single-request ledger. The historical M1.07 near-tie was a
  benchmark prefill chunk-boundary mismatch (16 vs 15+1), frozen in
  :repo:`artifacts/M1/M1.10/divergence.json`; matched chunk replay is exact at
  the tie margin ``0.0``. Evidence:
  :repo:`artifacts/M1/M1.10/README.md`.
* **M1.07 batch-1 performance** reports ten warmed FP16 KV comparisons at
  **0.800 prefill** and **0.645 decode** ratios versus MLX-LM, below the 0.90
  target. The shortfall is preserved for M5 and follows
  :repo:`docs/adr/0006-benchmark.md`.
* **M1.08** GPU trace evidence is preserved unchanged.
* **M2** work packages (portable engine, request lifecycle, registry,
  completion protocol, budget ledger, mock backend, ARM64 portability) are
  in progress; the installed CLI routes through the engine in M2.06.
* **Unsupported today:** Qwen3-8B, Llama, other architectures, and physical
  paged KV. Dense is the mandatory cache path.

Release profiles
----------------

* ``dense-stable`` qualifies the native library and CLI with dense
  single-sequence execution and an installed embedding consumer.
* ``serve-stable`` adds compatible batching, chunked prefill, local streaming,
  readiness, metrics, and service SLOs.
* ``paged-stable`` additionally requires M4 direct decode and exact isolated
  prefix sharing.
* ``spec-experimental`` requires greedy rollback conformance and measured
  benefit.
* ``vendor-ready`` is the separately qualified backend SDK.

Plan and evidence locations
---------------------------

* :repo:`docs/implementation/detailed/README.md` — work packages and
  cross-milestone contracts.
* :repo:`docs/implementation/detailed/M1-native-inference.md` — native Qwen
  inference plan and acceptance commands.
* :repo:`docs/implementation/detailed/M2-engine-memory.md` — engine and
  memory lifecycle.
* :repo:`docs/design/draft/03-implementation-roadmap.md` — milestone
  dependencies and gates.
* :repo:`docs/design/draft/02-detailed-architecture.md` — product profiles and
  operating envelope (§14.8).
* :repo:`artifacts/M1/gate.json` and ``artifacts/Mx/Mx.yy/`` — evidence and
  package gates.
