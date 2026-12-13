# M2.02 built-in backend registry and typed execution profiles implementation plan

> **For agentic workers** Use `superpowers:executing-plans` or `superpowers:subagent-driven-development` to implement this plan task by task. Track progress with the checkboxes.

**Goal** Resolve an explicit backend ID and a requested model profile to a validated execution session, or return a typed error before dispatch.

**Architecture** A generated list registers immutable built-in factories at the application boundary. The portable registry validates each table, probes a device, loads the model and selects one compatible profile. Move-only C++ owners use the originating table for every operation and release.

**Tech stack** C++20, strict C11, CMake 3.25+, CTest, native ARM64 Linux and macOS, Apple-only MLX.

**Spec** [Issue #19](https://github.com/skg7on/EdgeLLM/issues/19) · [M2.02](../../implementation/detailed/M2-engine-memory.md#m202--backend-contract-and-registry) · [Outline](../../implementation/high-level/M2-engine-memory.md) · [RFC §14.4](../../design/draft/02-detailed-architecture.md#144-backend-capability-and-typed-abi-refinements) · [Execution guide](../../implementation/high-level/00-execution-guide.md)

## Global constraints

- RFC §14 takes precedence. Preserve [ADR 0004](../../adr/0004-execution-ownership.md) ownership, draft ABI 1.1 values and layouts, and [ADR 0005](../../adr/0005-memory-and-capabilities.md) capability rules. Document additions alongside the draft. M6 owns the SDK and public freeze after M8 feedback.
- Use the existing `Result<T>`, `Error`, `StatusCode` and `to_status_code`. Use private constructors and checked factories, compose fallible operations with `and_then` and `map`. Keep C++ objects, exceptions, vendor pointers and compiler packing out of the C interface.
- Keep a single submission owner. Never hold an ingress lock across a backend call. Preserve immutable metadata and physical leases through proven completion. No implicit backend, precision, attention, layout, context or quantization changes.
- Work in an isolated implementation worktree. Follow the [repository rules](../../../.claude/rules/) for license headers, code style and narrow commits. Keep MLX private to Apple targets and Python confined to offline tooling.
- All new interfaces and cases below are proposed. Record implementation evidence under `artifacts/M2/M2.02/` only when run.

## Review focus

1. A registrar's temporary ID or table goes out of scope. Lookup and later release still use the original factory (Tasks 1–2).
2. Two devices or models have identical local slot numbers. Cross-owner, stale and wrong-kind calls never reach execution (Task 3).
3. Two independently supported options form an unsupported combination. No synthetic layout or shape is selected (Task 4).
4. A large range wraps, or a backend writes more rows than offered. Reject before slicing or publishing anything (Task 5).
5. A terminal result repeats after a pending poll or after an owner moves. No lease is released early or twice (Tasks 3, 5–6).

---

## Starting point and scope

At `b6bb877` on 2026-12-13, 18/18 selected macOS ARM64 debug tests passed using the regression filter below. CTest listed **zero** T-M2-02 cases. This establishes the predecessor baseline only.

| Input | Consequence |
|---|---|
| [M0.06](../../../artifacts/M0/M0.06/README.md) | Reuse the header, handle encoding, operation descriptors, typed statuses and scripted event rules. The function table remains to be defined. |
| [Gate catalog](../../../configs/gates/v0.1.json) | M2.02 lists M0.06 and [M1.02](../../../artifacts/M1/M1.02/gate.json), all release profiles, targets `apple-m5` and `linux-arm64`. Exercise checked loading and failure cleanup. |
| [Issue #19](https://github.com/skg7on/EdgeLLM/issues/19) | Also names [M1.04](../../../artifacts/M1/M1.04/README.md). Run its Mac regressions and use the locked tiny model. Preserve both sets of prerequisites without changing the catalog. The [M1.04 gate](../../../artifacts/M1/M1.04/gate.json) reports PASS overall but marks required real Qwen2.5 as NOT_RUN. Carry that limitation forward. Tiny evidence supports no real-checkpoint claim. |
| [M2.01](../../../artifacts/M2/M2.01/README.md) | Retain the scripted owner tests. Leave engine completion, quarantine recovery and MLX fencing to M2.03, admission accounting to M2.04, extensive mock faults to M2.05 and installed engine routing to M2.06. |

**Build map.** Use `cmake/PortableTargets.cmake` for portable libraries, `cmake/MlxTargets.cmake` for Apple code, and `cmake/tests/{Portable,Mlx}.cmake` for test registration. The earlier package sketch predates this split. CPU reference already builds unconditionally for the CLI. Do not gate registration on the currently inert `EDGELLM_CPU_REF` option.

### Test loop

Configure on each native host from its worktree. On Mac set `repo` to the primary checkout with the locked environment from [building.md](../../building.md). Run the Linux branch on a Linux ARM64 host.

```sh
case "$(uname -s)" in
  Darwin)
    preset=macos-arm64-debug
    repo=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
    cmake --preset "$preset" -DPython3_EXECUTABLE="$repo/.venv/bin/python" ;;
  Linux)
    preset=linux-arm64-debug
    cmake --preset "$preset" -DEDGELLM_MLX=OFF ;;
esac
run_m202() {
  cmake --build --preset "$preset" &&
    ctest --preset "$preset" --no-tests=error --output-on-failure -R "$1"
}
run_m202 '^T-(M0-01[.](core_audit|installed)|M0-06[.]|M1-0[234][.]|M2-01[.])'
```

Run each named check before and after its change. Use compiling seams and release-active assertions. Save the actual failure and green rerun. A build error, empty filter or skipped required backend gives no red or green evidence. Stage only the files named in each task and run `git diff --cached --check` before each commit.

### Task 1 — Reject ambiguous registration

**Files** Modify `include/edgellm/backend/registry.hpp`, `backends/mock/registration.cpp`, `apps/cli/main.cpp` and the two portable CMake modules. Create `src/execution/registry.cpp` and `tests/conformance/registry.cpp`.

- [ ] Register `T-M2-02.registry`. Start with the existing API. Add a separate case for an invalid descriptor with an empty ID, then call `register_mock` twice and assert `registry.all().size() == 1`. Run `run_m202 '^T-M2-02[.]registry$'`. Expect the empty ID to be accepted and two mock entries in the independent duplicate case today. Save both failures.
- [ ] Replace the append-only vector of borrowed names with owned, case-sensitive IDs and device labels. Define `BackendRegistry::add(BackendDescriptor) -> Result<void>`, `find(std::string_view) const -> Result<BackendDescriptor>` and `register_mock(BackendRegistry&) -> Result<void>`. Return a stable value from lookup. Reject empty, embedded-NUL and duplicate IDs with `invalid_argument`, preserve the first entry, and return `unsupported_capability` for an unknown nonempty ID. Never try the first backend on a miss.
- [ ] Update the test to check the typed errors, `find("MOCK")` failure, temporary-string lifetime and unchanged entry count. Check registration in CLI `self_test()` and preserve the installed output `backend=mock device=cpu`.
- [ ] Run `run_m202 '^T-(M2-02[.]registry|M0-01[.]installed)$'`. Require both green. Commit `feat: [M2.02] validate explicit backend registration`.

### Task 2 — Complete the draft C dispatch table

**Files** Extend `include/edgellm/backend/abi.h`, registry header/source, mock registration, `tests/conformance/registry.cpp`, the existing `tests/conformance/abi_c11.c` and `cmake/tests/Portable.cmake`. Add `backends/common/abi_guard.hpp` and update [ADR 0004](../../adr/0004-execution-ownership.md).

- [ ] Add `T-M2-02.abi_c11` via `edgellm_add_c11_test` with a target-specific define to exercise the new table while preserving the M0 smoke. Use C11 `_Static_assert` for header offsets and widths, assign typed C callbacks and call them. In `.registry`, null each required slot independently. Run `run_m202 '^T-M2-02[.](abi_c11|registry)$'`. First show the unchecked registry accepts an incomplete table.
- [ ] Define header-first `ellm_backend_api`. Bind an owned copy of its known prefix to each descriptor. Each entry returns `ellm_status` and takes a pointer to a const, header-first operation descriptor with typed output pointers. Retain existing `estimate`, `prepare`, `submit`, `poll` and `release` descriptor types. Add these required entries using `ellm_<operation>_desc` names.

| Operation | Inputs → caller-provided outputs |
|---|---|
| `open_device`, `probe` | Device ordinal → device handle. Device → bounded array of device profiles and count |
| `load_model`, `model_caps` | Device and sized model/fixture references → model. Model → bounded array of model profiles and count |
| `create_sequence`, `reserve` | Model and chosen profile → sequence. Model, validated batch and estimate → reservation |
| `read_result`, `read_selection` | Result → existing `ellm_result_desc`. Result, selection tag and element range → caller's float logits or signed token buffer with capacity and written count |
| `telemetry`, `drain` | Device → live counts and byte observations. Device and timeout in ns → drain status |

- [ ] Define a header-first `ellm_profile_row` with an `ellm_model_caps` payload and optional exact batch and query dimensions (zero means unrestricted within the ceiling). Use fixed-width counts, `ellm_model_caps` rows, explicit dtype/layout constants and typed optional extension slots for snapshot/share, copy, rollback and device sampling. Omit unsupported extensions. Reject advertised operations without matching slots. Check `ellm_check_header` before reading any table or descriptor tail. Wrong major, short prefix or missing mandatory slot → `abi_mismatch`. Null argument → `invalid_argument`. Accept a larger compatible minor, leave canary tails untouched and copy no unknown bytes.
- [ ] Guard every C thunk. Map injected `std::bad_alloc` to `resource_exhausted`, other exceptions and unknown status values to `internal_invariant`. Publish handles only on success. Check a table against its declared byte size before inspecting optional slots. Test table lifetime after source mutation, version/size and exception cases. Keep incomplete implementation seams explicitly unsupported until wired.
- [ ] Run `run_m202 '^T-(M0-0[16][.]abi_.*|M2-02[.](abi_c11|registry))$'`. Require all green. Commit `feat: [M2.02] define and validate the typed backend table`.

### Task 3 — Scope handles and release them on the allocating side

**Files** Create `include/edgellm/backend/cpp_adapter.hpp`, `src/execution/cpp_adapter.cpp`, `backends/common/handle_table.hpp` and `tests/conformance/backend_handles.cpp`. Wire both portable CMake modules.

- [ ] Register `T-M2-02.handles`. Open A and B with a counting test backend. Submit A's sequence as B's plan, then isolate each defect with A's sequence on A and A's valid plan on B. Require `invalid_argument` and `dispatches == 0` in all three cases. Run `run_m202 '^T-M2-02[.]handles$'` against unchecked forwarding.
- [ ] Define move-only `OwnedHandle<Kind>` with checked adoption, `get() const noexcept -> ellm_handle` and `close() -> Result<void>`. Alias Device, Model, Sequence, Reservation, Plan, Event and ResultHandle. Keep the originating dispatch table and parent lifetimes alive. Move construction empties the source. Move assignment releases the previous ownership once. Never throw from cleanup.
- [ ] Validate kind and owner before forwarding and validate the full live record at each backend boundary, including release. Use ADR 0004's 4/8/20/32 fields. Allocate distinct live device owner IDs across built-ins, track model and parent identity per record, check bounds and generation before access. Preserve generation history on owner reuse. Retire exhausted slots and fail closed with `resource_exhausted` if no safe ID remains.
- [ ] Test zero, forged index, stale generation, wrap, sibling models, cross-backend collisions and double release through raw C calls. Assert noncopyability, moved-from safety and reverse destruction of result, event, plan, reservation, sequence, model and device. Use per-factory counters to prove allocating-side cleanup on every partial construction failure. A pending event pins its parents even if the client owner disappears. Refuse early destruction and retain unresolved leases for drain.
- [ ] Rerun `run_m202 '^T-M2-02[.]handles$'`. Require zero premature releases and zero live objects after proven drain. Commit `feat: [M2.02] scope typed handles to their allocating backend`.

### Task 4 — Select a complete execution profile

**Files** Create `src/execution/capabilities.{hpp,cpp}` and `tests/conformance/capabilities.cpp`. Extend the registry, adapter, portable CMake modules and [ADR 0005](../../adr/0005-memory-and-capabilities.md).

- [ ] Register `T-M2-02.profiles` using a counting factory. Run `run_m202 '^T-M2-02[.]profiles$'`. Show a device-only matcher accepts a device-supported shape forbidden by the loaded model.
- [ ] Define `ProfileRequest` with exact state mode, layout, page span, KV dtype, batch, query, context and required bits. Define `NegotiatedProfile::select(std::span<const ellm_model_caps> device, std::span<const ellm_model_caps> model, std::span<const ProfileRequest> choices) -> Result<NegotiatedProfile>`. Return the choice index, actual row and effective limits. Bind it to the opened device/model in a move-only `BackendSession`.
- [ ] Add `BackendRegistry::open(std::string_view id, const ModelSource&, std::span<const ProfileRequest>) const -> Result<BackendSession>`. Let `ModelSource` own the manifest and fixture paths used by the sized C views. Enforce lookup → open → probe → load → model caps → selection. Unwind on error. Revalidate actual batches against the chosen profile before estimate, reservation and prepare. Use the backend's resident delta, temporary peak, slots and margin.
- [ ] Match compatible rows pairwise. Require equal categorical fields, AND feature bits and take minima of numeric ceilings, including device memory. Represent fixed shapes with explicit exact-shape constraints alongside the caps row. Reject zero dimensions, inconsistent rows and unrepresentable sizes. Preserve feature independence and validate quantization and attention against the loaded recipe.
- [ ] Try the primary choice first. Only an unsupported profile may advance to a caller-supplied ordered alternative on the same backend and model, before creating state. Report the actual selection. Never clamp, mix rows, recover an I/O or device failure by fallback, or exchange live dense, paged and opaque state.

| Test input | Expected observation |
|---|---|
| Device maxima 4/32/128 and model 1/8/64 for batch/query/context | 1/8/64 succeeds. Changing one field to 2, 9 or 65 fails before reserve |
| Device offers layout A/FP16 and B/BF16 | A/BF16 fails even when both individual values appear |
| Exact query 8, request 7 | Reject despite a sufficient maximum |
| Unsupported dtype, layout, page span, mode, ragged, snapshot, sharing or device sampling | Each independently returns `unsupported_capability` with zero dispatches |
| Paged requested with only dense available | Reject by default. Explicit second dense choice returns index 1 and dense limits |
| Unknown ID, bad model, probe failure or repeated negotiation after sequence creation | No cross-backend retry, leaked handles or mutation of live state |

- [ ] Rerun `run_m202 '^T-M2-02[.](profiles|registry|handles)$'`. Save the expected/actual matrix. Commit `feat: [M2.02] negotiate device and model profiles before dispatch`.

### Task 5 — Validate batch, completion and selected output

**Files** Create `src/execution/descriptors.{hpp,cpp}` and `tests/conformance/backend_descriptors.cpp`. Extend the adapter and both portable CMake modules.

- [ ] Register `T-M2-02.descriptors`. Run `run_m202 '^T-M2-02[.]descriptors$'`. Show a naive end-offset check accepts `{UINT64_MAX, 2}` against an eight-element buffer.
- [ ] Add `CheckedBatch::from(const BackendSession&, const ellm_batch_desc&) -> Result<CheckedBatch>`. Validate nested headers, model and sequence ownership, mode/layout, counts, pointers, reserved fields, item identity, emit policy and vocabulary. Check all four element ranges with `offset <= count && length <= count - offset`. Bound element products and narrowing before creating spans. Enforce token/position length equal to query count, contiguous positions and `query_count <= max_context - prior_kv` after checking prior KV. Require empty page and slot arrays for the proposed dense layout.
- [ ] Exercise null/nonzero counts, oversized byte products, one-past-end nonempty ranges, valid empty tails, stale sequence, invalid emission and overflowing cursor. Validate outputs before writing. Copy batch arrays into plan-owned storage on prepare and test that overwriting the caller's vectors leaves execution unchanged.
- [ ] Implement `poll(Event&, uint64_t timeout_ns) -> Result<ellm_completion>` and `read_result(const ResultHandle&, const CheckedBatch&) -> Result<ExecutionResult>` on the adapter. Separate failed calls and timeouts from successful polls reporting pending, completed OK or completed error. Only inspect operation status on terminal completion. A failed call leaves outputs unread. A pending poll grants no result or release. Treat the raw result as borrowed from the event until a single checked transfer to ResultHandle. Keep that owner alive through the read. Repeated terminal polls must never create a second owner.
- [ ] Make `ExecutionResult` own validated rows and copied selections. Check output capacity and count, unique matching slot/generation/epoch, processed count equal to the requested count on success and bounded on failure, plus preserved/replaced/invalid disposition. Disallow invalid state on success. Accept NONE for no emission, one vocabulary row for logits or one in-range token for negotiated sampling. Validate selection owner, tag, element range and count before copying. Treat malformed responses as `internal_invariant`. Preserve operation errors and disposition without emitting.
- [ ] Inject bad headers, excess rows, duplicate keys, wrong epochs, partial success, invalid tags and undersized output buffers with canaries. Verify repeated terminal polls, pending → error and pending → OK using `MockEventStream`. Rerun `run_m202 '^T-(M2-02[.](descriptors|handles)|M0-06[.]mock_events)$'`. Commit `feat: [M2.02] validate execution descriptors and typed results`.

### Task 6 — Register built-ins and execute through one adapter

**Files** Modify `backends/mock/registration.cpp`. Create `backends/{cpu_ref,mlx}/registration.cpp`, `backends/common/builtins.cpp.in`, `tests/conformance/builtin_execution.cpp` and `tests/conformance/mlx_registration.cpp`. Update `cmake/{PortableTargets,MlxTargets,tests/Portable,tests/Mlx}.cmake`.

- [ ] Register `T-M2-02.cpu_ref`, `T-M2-02.mock` and Apple-only `T-M2-02.mlx_registration`. Run `run_m202 '^T-M2-02[.](cpu_ref|mock|mlx_registration)$'`. Expect missing CPU registration and the unimplemented mock execution path to fail.
- [ ] Generate explicit `register_builtins(BackendRegistry&) -> Result<void>` calls with CMake `configure_file` for a portable composition target and an Apple composition target. Link factories outside `edgellm_core`. Require exactly `mock` and `cpu_ref` in portable builds, plus `mlx` on Apple with `EDGELLM_MLX=ON`. Use no static constructors or dynamic loader. Keep CLI self-test portable. Build registration libraries even with tests disabled.
- [ ] Implement all required CPU and mock entries. Share the same test driver for open → negotiate → create sequence → estimate → reserve → prepare → submit → poll → read → release → drain. Return real estimates and live counts. Inject failures after load, reserve and prepare. Verify zero leaked allocations, no partial outputs and unchanged input state on proven rejection.
- [ ] Restrict CPU to the locked [tiny-gqa manifest](../../../fixtures/manifests/tiny-gqa.json), group 32, dense reference FP32 KV, batch 1 and context 64. Use existing model validation, `cpuref::load_tiny_weights`, `fresh_past`, `reference_forward` and `extend_past`. Declare the reference weight conversion explicitly. Read [oracle](../../../fixtures/tiny-gqa/oracle/slices.json) `templated_hello` prefill and first decode. Require 260 logits, processed counts 8 then 1 and greedy IDs 173 then 93. Keep the first step's KV in the backend sequence for the next call.
- [ ] Give mock the same dense input and a deterministic logits row with its maximum at `(last_input_id + 1) % 260`. Expect 258 for the first fixture step. Exercise no-emission, pending, terminal error and stable repeated terminal polls. Compare protocol and ownership across backends. Only CPU supplies numerical evidence.
- [ ] On Mac register a complete table backed by the native MLX context. Test real device probing, model-specific capability reporting, unsupported profile rejection and cleanup. Keep execution unavailable until a fenced path exists. Return `unsupported_capability` before reservation for unimplemented work and advertise no executable row for it. Require an actual Mac registration run. Preserve M1.04 separately.
- [ ] Run `run_m202 '^T-M2-02[.]'` and check the expected test inventory on each host. Commit `feat: [M2.02] register built-ins and execute tiny CPU and mock batches`.

### Task 7 — Prove portability and record the package decision

**Files** Extend `tests/integration/core_include_audit.cmake`, `cmake/tests/Portable.cmake` and `.github/workflows/linux-arm64-ci.yml`. Create `tests/conformance/backend_headers.cpp`. Update `docs/implementation/detailed/M2-engine-memory.md` and add `artifacts/M2/M2.02/` evidence.

- [ ] Register `T-M2-02.core_audit`. Compile a standalone consumer of the installed backend headers with only the installed include path. Check compile commands, portable link interfaces, core undefined symbols and consumer dependencies using `nm` plus `otool -L` or `readelf -d`. Require no MLX, Metal, Accelerate or Python dependency in the portable consumer or core. Check the audit detects a synthetic forbidden MLX include/link entry and missing execution translation units before enabling the clean case. Preserve `T-M0-01.core_audit` and the relocated CLI checks.
- [ ] Run the following after rebuilding on both native debug hosts. Require the eight portable cases (registry, abi_c11, handles, profiles, descriptors, cpu_ref, mock, core_audit) and the ninth MLX registration case on Mac. Fail CI if any required case is absent or skipped. Also run the portable filter on Linux ARM64 release, ASan/UBSan and TSan using separate existing presets.

```sh
run_m202 '^T-M2-02[.]'
run_m202 '^T-(M0-01[.]|M0-06[.]|M1-0[2346][.]|M2-01[.])'
ctest --preset "$preset" -N -R '^T-M2-02[.]'
cmake -S . -B build/m202-portable -DEDGELLM_MLX=OFF -DEDGELLM_TESTS=OFF
cmake --build build/m202-portable
```

- [ ] Capture red and green logs, C11 compiler invocation, negotiation matrix, per-backend release counts, header/link audits and Linux CI run URL in `raw/` and `README.md`. Save source SHA, target, OS, compiler, SDK, CMake flags, timestamps, commands, fixture and lock digests and raw hashes in `gate-inputs.json`. Pin `cmake/dependencies.lock.json`, catalog, tiny manifest, index, weight blob and oracle. Keep raw prompts out of routine traces.
- [ ] Write `gate.json` with separate case, target, backend and profile rows, required flags, evidence paths and reasons. Use `PASS` for verified checks, `FAIL` for violations, `NOT_RUN` for unavailable required evidence and `N/A` for excluded optional capabilities with a reason. Missing required rows block qualification. Review against [the evidence guide](../../implementation/detailed/README.md#recording-results). Update package checkboxes only for observed results and link the actual matrix. Commit `docs: [M2.02] record built-in conformance and platform evidence`.
