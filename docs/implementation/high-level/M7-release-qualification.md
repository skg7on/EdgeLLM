# M7 — Release qualification and delivery

**Required per release profile | Depends on RFC §14.8 gates | A release, B target device, C validation**

Goal: ship a reproducible native runtime with an explicit support matrix, evidence and known limitations. Do not ship experimental paging as stable to satisfy schedule. Start soak as soon as candidate freezes; fix blockers and rerun affected gates.

## M7.01 — Freeze release candidate and capability matrix (A/B/C)

**Targets:** `VERSION`, `CHANGELOG.md`, `docs/support-matrix.md`, `configs/release/`, `artifacts/M7/gate_manifest.json`.

Freeze commits, dependency locks, model hashes, compiler/SDK and release profiles; make all optional flags explicit. Enumerate tested combinations of model family/revision, weight/KV format, context, batch, hardware/OS, dense/paged, tokenizer, speculation and server; unsupported combinations return typed error. Label `stable`, `experimental opt-in`, `unsupported` separately. Review previous gates and blockers; no mandatory NOT_RUN accepted. Validate the required gates for the selected profile. Freeze absolute service and footprint limits and record allowed comparative deviations without changing measured status. Confirm model licenses and redistribution boundaries.

**T-M7-01** requires a clean build from frozen inputs, agreement between the capability matrix and runtime probe, typed rejection of invalid configurations and evidence of the selected execution path. Freeze per-model M1 and M2.06 evidence in a versioned release catalog. Preserve historical M0 receipts. Reject missing Qwen2.5 evidence on stable Mac profiles and Qwen3 claims backed only by another model's results.

## M7.02 — Correctness, security and fault regression (C/A; M7.01)

Run unit/property/golden/integration/conformance and sanitizer suites from prior milestones; validate tiny CPU and real MLX parity across supported profiles, full/chunk/paged as applicable, cancellation and preemption. Test malformed checkpoints, path traversal, oversized tokens/config/metadata, invalid sampling, malicious local input, queue overflow, slow clients, plugin trust path and ABI rejection. Check default logs do not contain prompt/output text, token IDs or raw private prefix keys; debug opt-in only. For serving profiles verify loopback default, external auth/TLS deployment, disconnect and bounded streaming. Verify shutdown timeout returns safely, reload model does not retain stale pages or plans. Build SBOM/dependency and license inventory, review known critical issues at pinned revisions before release. No claim of security sandbox for native plugin.

**T-M7-02:** all mandatory tests pass, no unresolved critical correctness/security bug, sanitizer evidence on CPU/mock (not GPU sanitizer coverage), no unreviewed experimental defaults. Report unsupported cases explicitly.

## M7.03 — Real hardware stress, memory pressure and soak (B/C; M7.01)

**Targets:** `tools/bench/soak.py`, `configs/test_profiles/soak.json`, `artifacts/M7/soak.jsonl`.

24h on nominated M5 machine, use bounded churn with mixed short/long requests, join/leave, cancellation, deadlines, slow consumer, repeated model load/reload at controlled intervals and artificial internal memory cap pressure. Record sequence/event counts, peak and periodic process footprint, MLX active/cache/reserved and native Metal separate counters, pressure/swap, thermal, error/reject count and live handle/page counts. Establish post-warmup steady envelope before test; use identical quiescent snapshots after drain to distinguish retained allocator cache vs leak; require live handles/refs back to baseline and no monotonic unexplained growth. Do not induce OS-wide OOM intentionally. Real device lost only if safe controlled method; mock fault suite covers it otherwise. Inject process shutdown/restart and verify clean initialization, no stale state. If crash/deadlock/corruption, fix and rerun 24h on new candidate; no extrapolation from short smoke.

**T-M7-03:** 24h target soak zero crash/corruption/deadlock, all requests terminal or explicitly rejected, no stale page/event use, budget admission honors hard ledger, measured footprint stays within declared policy or triggers documented pressure action. Attach raw periodic data and quiescent comparison; no hardware run means NOT_RUN.

## M7.04 — Final benchmark and resource qualification (C/B; M7.01)

Run matched MLX-LM and same-host vLLM Metal comparisons where the profiles overlap. Keep M0 regression traces and apply the separate absolute SLO and offered-load sweep on the installed candidate. Report startup, p50/p95/p99 TTFT/ITL, goodput through drain, rejection, recovery, peak footprint, and versioned evidence. Cap simulations supplement physical RAM tier data.

**T-M7-04:** run data reproducible and schema valid (raw snapshot commit recorded), matched baseline and results with limitations, no unexplained regression vs candidate stable path. Report SLO definition and denominator. Independent reviewer reruns representative profile.

## M7.05 — Packaging, SDK integration and deployment docs (A/B, M2.06 and M7.02)

**Targets:** `cmake/Install.cmake`, `packaging/`, `examples/`, `README.md`, `docs/operations.md`.

Install library, headers, CMake config, CLI and optional server, MLX/Metal resources as required, license notices, dependency manifest, checksums; do not bundle unlicensed model weights. Test clean macOS ARM64 environment with no Python runtime and non-build working directory; verify dylib/metallib lookup and offline execution after model download. Linux ARM64 package/core-only build and CPU-ref demo. Require the plugin example only for the external SDK profile. Verify package bytes, startup, idle/ready/peak and post-unload footprint on the lowest supported physical RAM tier. Provide model acquisition/checksum instructions, sample budget config, capability probe command, CLI token input/text example, embedding example, profiler/benchmark commands, troubleshooting unsupported dtype/shape/pressure. Document config and compatibility, how to disable experimental features and rollback previous release.

**T-M7-05** requires clean installation, downstream consumers, package checksums, portable paths, Python-free execution and reproducible CLI goldens. Verify trusted plugin loading for the external SDK. Run documented commands on their applicable platforms. Run `T-M7-05.qwen25` for the dense Mac profile and its descendants, and `T-M7-05.qwen3` for Qwen3 releases. Require both for a combined claim. Repeat prompt and token-ID parity on a relocated, offline installation with external read-only snapshots.

## M7.06 — Release decision and follow-up (A/B/C; M7.01–05)

Review gate JSON by required/optional status, test evidence, performance deviations, known issues, support matrix and risk. Release decision: PASS required gates + approved documented performance exceptions; HOLD on any correctness, ownership, memory safety, ABI mandatory, hardware soak or reproducibility failure. Create tagged source release v0.1 only after approval; publish changelog, package checksums, artifacts index and benchmark report. Add M8 intake checklist for real vendor NPU (SDK/API, device memory/compute, quant support, static/dynamic graph, stream and DMA semantics, model import, conformance, performance); M9 CPU optimization, M10 hybrid/MoE state, M11 distributed edge remain future work. No estimate for unknown vendor SDK. Record all deferred optional features and reason.

### Gate M7

Require passing profile-specific gates, installed consumer, soak, approved support matrix, absolute latency and footprint limits, and reproducible evidence. Hold any profile with missing mandatory evidence. Report independent SDK and experimental capabilities only where qualified.
