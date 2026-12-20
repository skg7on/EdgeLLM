# M6 · Backend SDK and optional greedy speculation implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Exercise the backend SDK with an independent consumer on both native ARM64 targets before freezing the public ABI.

**Architecture** Evolve the M2 typed C interface using independent examples and real second-backend feedback. Adapt backend objects inside their defining module. Loaders validate explicit factories, and the scheduler plans against negotiated model capabilities. Optional greedy verification uses M2 transactions and a private state suffix.

**Tech stack** C11 SDK, C++20 host/adapters, CMake package exports, CTest, POSIX dynamic loading, MLX/Metal on Apple, CPU-ref and deterministic mock.

**Spec** Independent SDK and speculation track. M6 preview conformance can proceed with mock/CPU. M8 may integrate a real backend through the preview contract. Public v1 freeze and `vendor-ready` qualification require the M8 contract evidence. Stable embedded and serving profiles use built-in conformance from M2. [Milestone outline](../high-level/M6-backend-sdk.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Plan index](README.md)

## Global constraints

- Start from M2 lifecycle and ledger tests and the qualified M5 dense configuration. Plans, API spellings below the registration symbol and evidence paths are proposed targets for future execution. Reconcile M2 names at freeze and publish one authoritative header.
- One engine owner mutates logical state, one execution owner operates a device. Every plan owns immutable BatchIR metadata through its fence. Every per-item result identifies RequestKey{slot,generation} and epoch.
- Use fixed-width C fields, native alignment, checked lengths and typed status. Production runtime has no Python dependency or MLX headers in core. Use native ARM64 macOS and Linux. Linux exercises portable backends.
- Use the same configure/build/test preset name per target. Before a check, run `cmake --preset "$P"` and `cmake --build --preset "$P"` in the producer checkout. Register the named tests first. On this page `check N` means the following shell function with N as two digits.

```sh
check() {
  ctest --preset "$P" --no-tests=error --output-on-failure -R "^T-M6-${1}([.]|$)"
}
```

Use `P=linux-arm64-debug` for the first contract failures, then `P=macos-arm64-debug` for target coverage and for MLX-only checks. Record native platform, commit, command, seed, timestamp and dependency lock with each report.

## Review focus

| Failure mode | Observable behavior | Work package |
|---|---|---|
| New caller sends a longer record or truncated mandatory prefix | Preserve tail canaries and reject incomplete mandatory fields before reading | M6.01 |
| Unload races a callback or a fenced event still owns a result | Report busy until all handles and callback invocations drain | M6.02 |
| Fixed-shape padding contaminates cache, or one arena is billed twice | Preserve unpadded parity and charge slots independently of bytes | M6.03 |
| A shutdown deadline expires with a live event, followed by a stale result | Retain leases through a real fence or verified teardown and commit zero stale results | M6.04 |
| EOS or cap occurs inside an accepted draft | End at the serial greedy frontier and reclaim private suffix after the fence | M6.05 |

## File map

| Proposed files | Responsibility |
|---|---|
| `include/edgellm/backend/abi.h`, `include/edgellm/backend/cpp_adapter.hpp`, `sdk/EdgeLLMBackendSDKConfig.cmake.in` | C contract, exception-safe RAII, downstream CMake export |
| `src/execution/plugin_loader.cpp`, `backends/vendor_template/CMakeLists.txt` | Module lifetime and standalone plugin build |
| `backends/vendor_template/graph_only.cpp`, `backends/vendor_template/capabilities.cpp`, `backends/cpu_ref/registration.cpp` | Fixed-profile graph simulator and portable correctness example |
| `sdk/conformance/CMakeLists.txt`, `sdk/conformance/report.schema.json` | Independently buildable conformance driver and evidence contract |
| `src/scheduler/speculative.cpp`, `src/state/tentative.cpp`, `backends/mlx/model/verify.cpp` | Proposal policy, state lease, target row verification |

### M6.01 — Exercise the SDK contract and freeze v1 after M8 evidence

**Owner and dependencies** — A (ABI) with B reviewing device lifetime. Consume M2.02 registry and M2.03 result/lease semantics.

**Files** — ABI, adapter and config in the map, `sdk/examples/probe.c`, `sdk/examples/probe.cpp`, `docs/backend-sdk.md`, `tests/conformance/abi_v1.cpp`, `tests/conformance/abi_v1_layout.json`.

**Interface** — Export `ellm_status ellm_register_backend_v1(const ellm_host_v1 *host)`. Host registration callback accepts immutable backend ID and typed function table, copied through the available prefix. Translate the M2 model caps, memory estimate, batch ranges, item results and completion records field-for-field as specified in §14.4. Freeze widths, offsets, required field ends, enum values and v1 major/minor encoding in the installed header and layout fixture.

- [ ] Register T-M6-01 with an older descriptor, an extended descriptor with tail sentinel 0xA5, a header one byte short of the mandatory prefix, a null required function and a differing major. Assert compatible inputs succeed without reading/writing beyond declared size and invalid inputs fail before callbacks run.
- [ ] Use these ABI probes in both downstream compilers. Record the public v1 offsets in the fixture before comparing the rest of the table.

```c
/* Use _Static_assert in C11 and static_assert in C++20. */
ELLM_STATIC_ASSERT(sizeof(ellm_handle) == 8, "handle width");
ELLM_STATIC_ASSERT(sizeof(ellm_header) == 8, "header width");
ELLM_STATIC_ASSERT(offsetof(ellm_header, struct_size) == 4, "size offset");
ELLM_STATIC_ASSERT(sizeof(ellm_request_key) == 8, "request identity");
```

  Define the assertion macro in the consumer test. Compile with only the installed C header and standard C headers, then compile the C++ adapter independently.

- [ ] Run `check 01` against the pre-freeze adapter. Expect missing snapshot, unhandled compatibility case or downstream compile failure attributable to the SDK contract.
- [ ] Snapshot the preview table signatures for probe/open/load/caps, estimate/reserve, prepare/submit/poll, typed result read, release, telemetry and drain. Include optional cancel/copy/snapshot/rollback/sampling gated by size, non-null function and negotiated capability. Record per-call thread, borrow/copy boundaries, error-detail lifetime and allocating-side release. Guard offset+length overflow, null+nonzero count, type alignment, layout and reserved fields.
- [ ] Carry the M2.03 transaction extension into the preview snapshot. `ELLM_FEATURE_TRANSACTION` (`1u << 9`) adds no slot; it extends `submit` with `ellm_tx_submit_desc` (LP64 size 48: `ELLM_TX_SUBMIT`, an empty `candidate`, an `outcome_out` defaulting to `ELLM_TX_UNPROVEN`) and `drain` with `ellm_tx_teardown_desc` (LP64 size 40: `ELLM_TX_TEARDOWN`, a `destroyed_out`). Snapshots must pin the base-at-offset-zero layout, the tags/outcomes and the rule that an unextended submit never writes the live source. Optional for v1 backends; a profile that omits the feature must never reach an extended call.
- [ ] Specify poll-call status separately from pending/completed and operation status. A rejected submit has no outstanding work, while an accepted or indeterminate submit retains its event or quarantine. Each result item returns key, epoch, processed count, tagged selection and state disposition. Size-gate optional verification and test that a capable backend can return multiple selected rows in query order for one item. M6.05 can then trim a verified prefix on the host using this negotiated table. Define device → model → state/plan → event/result ownership, generation checks and child-before-parent release.
- [ ] Export `EdgeLLM::BackendSDK` through `find_package(EdgeLLMBackendSDK CONFIG REQUIRED)`. The independent host program links M2's installed `EdgeLLM::core`. In examples, catch all C++ exceptions before returning C status and use move-only wrappers. Document SDK version/license/platform/compiler matrix, host callback context and optional alloc/free pair, callback threads and prohibition on reentrant scheduler mutation.
- [ ] Rebuild and run `check 01` on both native targets. Expect C11 and C++20 standalone consumers and sizeof/offsetof snapshot to pass, including bad lengths, wrong owner/kind, stale generation and throwing callback adapter. Build core with only public ABI includes.
- [ ] Save the preview ABI snapshot, exported table and compile logs. Use this preview for M6.02–04 and M8. Before the public freeze, require M8 production-shaped estimates, completion/drain, opaque state and rollback or explicit rejection on the real device. Apply contract changes, freeze v1, then rerun snapshots and M6.02–04 downstream suites against the installed v1 artifact.

### M6.02 — Self-registering dynamic plugin loader

**Owner and dependencies** — A/B. Requires M6.01 and the M2 registry.

**Files** — Loader and standalone CMake project in the map, `backends/vendor_template/registration.cpp`, `tests/conformance/plugin_loader.cpp`, `tests/integration/external_plugin.cmake`, `docs/backend-sdk.md`.

**Interface** — `load_plugin(absolute_path, registry) -> Result<ModuleLease>` adapts the v1 entry point. `try_unload(module) -> Status` closes admission and succeeds after registry detachment, all dependent handles, backend threads and callbacks drain. Static registration invokes the same validator.

- [ ] Register T-M6-02 with tiny external module and deterministic delayed event. Request unload before polling and assert busy. Once complete, retain an independently owned result and release the event. Assert unload stays busy. Release the result and remaining handles, drain the callback and require successful unload.
- [ ] Run `check 02`. Expect the external registration or unload-lifetime assertion to fail before loader implementation.
- [ ] Implement trusted explicit absolute path, platform module open, single-symbol lookup and descriptor validation before atomic registration. Roll back partial registration on callback/open failure. Close the factory entry to new callers while draining under synchronization. Never drop the last code reference while a return path can still execute inside the module. Keep failed-close module unavailable and report error.
- [ ] Install producer into a temporary prefix, copy only the sample SDK consumer to a fresh project outside the checkout and configure it using the installed config. Build a hidden-symbol plugin exporting the entry point. Run tiny generation via ordinary engine selection by ID. Generate an equivalent static registrar. Document loader search paths for dependencies, architecture and applicable signing.
- [ ] Rebuild and run `check 02` on macOS dylib and Linux so. Expect dynamic/static equivalent tokens, busy until drain, no callbacks after unload, duplicate/missing symbol, wrong architecture/ABI, failed open, registration failure and injected close error handled. Assert external consumer uses no source-tree or private includes. Archive link line and exported symbol list.
- [ ] Store native build/load logs and registry rollback trace in `artifacts/M6/M6.02/`. Future commit checkpoint `feat(loader): register and drain independent backend modules`.

### M6.03 — Graph-only and optional CPU backend examples

**Owner and dependencies** — B/C. Requires M6.01–02 and M2 ledger.

**Files** — Graph simulator, capabilities and CPU registration in the map, `tests/conformance/graph_profiles.cpp`, `docs/vendor-porting-checklist.md`.

**Interface** — Publish model caps for prefill widths 128/512, decode batch 1/2 and opaque per-session state in a bounded arena. Mark snapshots, sharing and rollback unsupported. `ellm_estimate(model, batch, out)` returns the RFC MemoryEstimate fields projected into v1. Poll transitions from pending to terminal only at simulated fence.

- [ ] Register T-M6-03. Feed 129 prompt tokens into width 512 with padding masks. Compare the selected logits/next token and 129 committed positions to an unpadded reference. Request mixed mode, paging or rollback and require an explicit unsupported status and zero prefix lookups.
- [ ] Run `check 03`. Expect the valid 129-token case to fail with an unsupported profile or mismatched cache cursor before graph adapter work.
- [ ] Map the owned batch ranges to a supported profile. Mask padded queries/keys and isolate writes to valid positions. Reject oversize requests or unverified padding. Return device errors and reset with a new context generation.
- [ ] Add a ledger fixture in bytes with charged=96, existing pending=12, new resident=8, temporary=10, margin=2 and cap=128. Require acceptance at 128, rejection at 127, and independent rejection when free slots are insufficient. The resident arena already includes its pages. Cancel after submit and require scratch/arena leases and retiring charges through delayed completion.
- [ ] Run the independent graph adapter and CPU-ref tiny through the same scheduler. Document graph import/quantization, activation/KV layout, scratch, DMA coherence, streams, graph profiles, packaging and oracle needs. If testing a CPU kernel, record runtime ISA detection and a portable fallback. Retain CPU-ref as the oracle.
- [ ] Rebuild and run `check 03` on both natives. Expect bounded ledger, parity, correct unsupported statuses and identical scheduling rules through capabilities. Save limits, cursor and charge traces in `artifacts/M6/M6.03/`.
- [ ] Future commit checkpoint `feat(examples): exercise opaque fixed-profile backend through SDK`.

### M6.04 — Common backend conformance suite

**Owner and dependencies** — C with B validating device-specific evidence. Requires M6.01–03.

**Files** — SDK conformance files in the map, `tests/conformance/{device,model,state,plan,event,memory,errors}.cpp`, `tests/integration/sdk_conformance.cmake`.

**Interface** — The installed runner consumes backend ID/path, model manifest and native target. Emit gate rows with `id,required_for,status,reason,evidence[]` plus target, backend, model digest, device caps and model caps. Give each advertised optional operation its own row. Actual second-vendor hardware gets a separate `NOT_RUN` row.

- [ ] Register T-M6-04 with a deliberately faulty backend advertising snapshots but rejecting snapshot creation. Assert that its optional capability *fails*, and that the same request against an honestly opaque backend gets N/A with reason. Make the runner test fail initially if either becomes a silent skip.
- [ ] Run `check 04`. Expect missing runner/report or a misclassified negative-control row.
- [ ] Parameterize mandatory lifecycle from probe through drain including reserve, accepted/rejected submit, pending/operation-error disambiguation, telemetry and release. Enumerate supported optional dense batch/chunk/page/snapshot/rollback/device sampling against the loaded model.
- [ ] Script mock failures for malformed/wrong layout, stale owner, over-budget/prepare/submit rejection, cancelled in-flight request without device cancel, delayed/duplicate completion, wrong epoch, device loss and shutdown timeout. Assert one terminal, no early reuse, quarantine until proven teardown and zero leaked handles after safe drain. Exercise documented invalid requests on hardware and record fault-injection coverage by backend.
- [ ] Build runner in an independent installed-SDK consumer. Run `check 04` on native ARM64 macOS (MLX, mock, CPU-ref, external plugin) and Linux (mock, CPU-ref, external plugin). Expect all required checks to pass and all advertised options to execute. The *runner regression test* passes when it classifies the faulty backend as failed.
- [ ] Save matrix, reproducing commands and leak counts under `artifacts/M6/M6.04/`. Future commit checkpoint `test(sdk): qualify negotiated capabilities in external consumer`.

### M6.05 — Optional greedy n-gram speculation

**Owner and dependencies** — A/B/C. Requires M2.03–04, a qualified M5 baseline and validated rollback for the selected layout. M4 is needed only for a paged implementation.

**Files** — Speculation files in the map, `tests/property/greedy_verify.cpp`, `tests/perf/greedy_verify.cpp`, `configs/test_profiles/speculation.json`.

**Interface** — Given a nonterminal decode cursor with C=committed_kv, H=history_len=C+1, consume owned BatchIR with EmitPolicy::greedy_verify, pending input p and k history-derived candidates. Verify rows for [p,d1,…,dk]. Row 0 predicts d1. Output ordered emitted IDs, committed processed-input prefix length and terminal disposition. Reuse serial EOS handling and tie rules.

| Fixture starting with pending p and draft [a,b,c] | Emitted tokens | Increase in C |
|---|---|---|
| First, middle or last mismatch, correction x | [x], [a,x] or [a,b,x] respectively | 1, 2 or 3 |
| All accepted, bonus x | [a,b,c,x] | 4 |
| b is accepted EOS or output budget ends at b | [a,b], terminal | 2 (p and a processed). Discard KV of b and c |
| Correction or bonus x is EOS | Same emission through x, terminal | Only inputs through the row predicting x |
| Already terminal or zero remaining output | [] | 0 (no submission) |

- [ ] Register T-M6-05 using the table and serial generation as independent oracle. Assert emitted count, history length and committed_kv separately, no duplicate terminal, no published tentative prefix and zero writes beyond reserved slots.
- [ ] Run `check 05` on the mock. Expect an off-by-one, missing verifier or unsupported tentative state before implementation.
- [ ] Find the longest suffix of this request's known history that occurred earlier, breaking ties by most recent earlier occurrence. Copy its known continuation up to the configured draft cap. For history `[4,7,9,4,7]` with a one-token cap the proposal is `[9]`. An empty match takes the ordinary one-token path. Bound search work, proposal storage, remaining context/output and the private KV reservation.
- [ ] Reserve output credits for the largest block the request may emit, shortening the proposal if needed. With no credit apply the M2 slow-consumer policy and preserve the terminal slot. Apply serial greedy tie and stop rules in order. At the first mismatch emit the correction. At full acceptance emit the bonus only if another output is due. Stop at EOS, a stop condition or the output cap.
- [ ] Check the backend's processed count against the submitted rows, then derive the smaller committed input count from the accepted frontier. In the table one processed input is committed per emitted token. The final emitted token stays pending even when termination occurs. Test a two-credit mailbox with a longer draft and require exact serial output and bounded publication.
- [ ] Put all speculative KV into private storage. Validate key/generation, epoch and real fence before atomically updating cursor, published roots and output. On OOM before submit restore reservation. After accepted submit retain charges until completion or quarantine. On cancellation discard all tentative positions and suppress that step's output. Invalidate rejected suffix before reuse. Retain old dense root until proven safe. Disable for opaque state without rollback.
- [ ] Rebuild and run `check 05` on mock then MLX where supported. Expect serial-exact table and seeded random cursor parity including cancellation, OOM and delayed fence. Benchmark matched high/low acceptance at B=1/4. Record proposed, accepted and committed positions, temporary peak, verify time, latency, throughput and queue pressure. Enable opt-in only with repeatable benefit and safe rollback. Otherwise record off and reason.
- [ ] Save oracle/benchmark evidence under `artifacts/M6/M6.05/`. Future commit checkpoint `feat(speculation): verify bounded greedy drafts transactionally`.

## Gate and handoff

- Assemble `artifacts/M6/gate.json` with rows containing `id,required_for,status,evidence[],reason`. Require T-M6-01 through T-M6-04 plus the M8 contract evidence for the public SDK profile. A required NOT_RUN or FAIL holds that profile. Report preview conformance separately from a public ABI guarantee.
- Hand M7 the installed CMake package and header snapshot, external project, native loader/conformance reports, limits, ledger/fence evidence, porting checklist and optional speculation decision. Record vendor hardware as NOT_RUN while M8 evidence is unavailable. Release the external SDK only after the public freeze gate.
- Keep speculative capability off by default. Report N/A with reason for omitted optional work, FAIL for an executed failing capability, and NOT_RUN for an unavailable target. No measurements or release approvals are produced by this plan.
