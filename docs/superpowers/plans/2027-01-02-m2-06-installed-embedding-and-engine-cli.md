# M2.06 Installed embedding API and engine-backed CLI implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track each step with its checkbox.

**Goal** Qualify [issue #23](https://github.com/skg7on/EdgeLLM/issues/23) by running a relocated C++ consumer on native Linux ARM64 and reproducing both installed M1 Qwen controls through the engine on Apple silicon.

**Architecture** Bind one verified model to the existing owner, device worker and ledger. Export the portable CPU/mock composition through `EdgeLLM::core`. The Apple CLI selects the Apple composition, keeps tokenization and rendering on the client side and obtains execution evidence from fenced work.

**Tech stack** C++20, draft backend ABI 1.1, CMake 3.25+, CTest, Linux ARM64, macOS ARM64 with MLX C++, locked MLX-LM for offline comparisons.

**Spec** [M2.06 and exit evidence](/docs/implementation/detailed/M2-engine-memory.md#m206--arm64-portability-and-embedding-api) · [Native CLI acceptance](/docs/implementation/detailed/M1-native-inference.md#native-cli-acceptance) · [RFC §14](/docs/design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Execution guide](/docs/implementation/high-level/00-execution-guide.md) · [ADR 0004](/docs/adr/0004-execution-ownership.md) · [ADR 0005](/docs/adr/0005-memory-and-capabilities.md) · [ADR 0007](/docs/adr/0007-native-qwen-text.md)

## Global constraints

- Resolve all repository paths from the EdgeLLM project root, the directory containing `CMakeLists.txt` and `CMakePresets.json`. Repository links start with `/`. Task paths and shell commands use that same root.
- Follow [repository rules](/.claude/rules/) for C++ factories, typed `Result<T>`, ownership, license headers and branch names. Keep tests active in Release.
- Preserve one mutable scheduler owner, one device owner and one outstanding command. Keep the bounded ingress, separate terminal cell, immutable plan, request generation, epoch, physical leases and checked ledger from M2.01–05.
- Dense batch 1 only. No new server, plugin SDK, paging, speculative execution, asynchronous overlap or performance claim. Preserve [M1.07](/artifacts/M1/M1.07/README.md) and the M1.08 trace. M5 and M7 remain separate gates.
- No Python, network, test executable or checkout in the runtime. Keep MLX headers and linkage out of the portable export. Never retry a rejected tuple on a different backend, model, precision or context.
- Use unchanged read-only checkpoints. No copied manifest or weight conversion. Bare ID input without text or string stops skips tokenizer I/O. Omit prompts, token IDs, paths to private snapshots and namespace keys from ordinary diagnostics.
- Gate states are `PASS`, `FAIL`, `NOT_RUN` and `N/A`. Required hardware without evidence is `NOT_RUN`. A skipped or absent required case cannot qualify. Preserve each intended red result and its revision before fixing it.

## Review focus

| What could give a false pass | Test that exposes it |
|---|---|
| A second install or a stale package registry satisfies the consumer | Task 1 moves the only prefix, checks imported locations and removes the package in a negative control. |
| A shutdown timeout releases an accepted command while a reader sees its terminal | Task 3 holds the physical fence across two timeouts and checks live identities on each side. |
| Stop matching trails the owner by one token or loses to length on the last token | Task 4 pauses the reader and checks dispatch count, stop precedence and EOS policy. |
| A device advertises BF16 while the model writes FP32, or the old KV charge disappears during growth | Task 6 inspects every materialized root and rejects a one-byte shortfall without publication. |
| An M1 direct binary or the other model's receipt satisfies a named Mac check | Tasks 7–8 require engine execution evidence and reject swapped or incomplete receipts. |

---

## Baseline and file map

At `26d6364`, [M2.01](/artifacts/M2/M2.01/gate.json), [M2.02](/artifacts/M2/M2.02/gate.json), [M2.03](/artifacts/M2/M2.03/gate.json), [M2.04](/artifacts/M2/M2.04/gate.json) and [M2.05](/artifacts/M2/M2.05/gate.json) record technical passes at their respective revisions. Preserve reviewer caveats and rerun affected paths at the candidate head. The [v0.1 catalog](/configs/gates/v0.1.json) predates the native additions. Apply the extra M1.07, M1.09 and conditional M1.10 requirements in the M2 rollup without rewriting the historical catalog or its receipts.

| Area | Current behavior | Change owner |
|---|---|---|
| [Install rules](/cmake/InstallRules.cmake), [portable targets](/cmake/PortableTargets.cmake) | Raw archives and the whole include tree. A prefix-only downstream configure fails to find `EdgeLLMConfig.cmake`. | Tasks 1–2, runtime and validation |
| [Engine](/include/edgellm/engine.hpp), [startup and drain](/src/runtime/engine.cpp) | Public submit/poll/cancel/shutdown, private construction. `EngineAccess::start_backend` already quotes, reserves, loads and starts the owner. | Tasks 2–3, runtime |
| [CLI](/apps/cli/main.cpp), [commit decision](/src/state/sequence_state.cpp) | Direct tiny and Qwen loops. The engine suppresses EOS IDs. M1 Qwen exposes the ID once and hides its text. | Task 4, runtime |
| [MLX registration](/backends/mlx/registration.cpp), [executor](/backends/mlx/runtime/executor.cpp) | Manifest-path loading, tiny-only transaction checks, four-byte KV accounting and F32 validation. | Tasks 5–6, backend |
| [Apple composition](/cmake/MlxTargets.cmake), [install tests](/cmake/tests/Installation.cmake) | CLI links the direct driver. The install helper always appends `.installed`. | Task 7, backend and validation |
| [Linux workflow](/.github/workflows/linux-arm64-ci.yml), [M2 evidence](/artifacts/M2/) | Separate predecessor checks. The milestone rollup is missing. | Tasks 8–9, validation |

## Test loop

Start each shell in the EdgeLLM project root at the revision under test. Use `.venv/bin/python` for Mac tooling. Run the relocated consumer and CLI from an isolated directory as required by the installation tests. Their install prefixes and external model inputs are supplied separately. Prepare the two model roots and case directories **before** configuring the MLX build, since the install tests capture their environment at configure time. Recover or reproduce the references using [M1.09 inputs](/artifacts/M1/M1.09/gate-inputs.json) and [M1.10 inputs](/artifacts/M1/M1.10/gate-inputs.json). Validate their recorded digests before comparing. Keep the controls read-only.

```sh
project_root="$(pwd -P)"

# Native Linux
preset=linux-arm64-debug
cmake --preset "$preset" -DEDGELLM_MLX=OFF

# Native Mac in a separate shell, with QWEN25_MODEL_ROOT, QWEN25_CASES,
# QWEN3_MODEL_ROOT and QWEN3_CASES exported as absolute paths
preset=macos-arm64-debug
cmake --preset "$preset" -DEDGELLM_MLX=ON -DEDGELLM_BUNDLE_MLX=ON \
  -DPython3_EXECUTABLE="$project_root/.venv/bin/python"

# In either shell, rerun after every change. Arguments are exact suffix patterns.
check_m206() {
  cmake --build --preset "$preset" &&
    ctest --preset "$preset" --no-tests=error --output-on-failure \
      -R "^T-M2-06[.]($1)$"
}
```

Register each named case before running it. Verify every requested suffix ran, including when using an alternation. Use `CHECK` in C++ tests. Check the specified failure, then rerun the same command for green. Use isolated test directories, event barriers and bounded waits. Before each commit stage only that task's files and run `git diff --cached --check`.

### Task 1 — Export a relocatable portable package

**Files** Modify `cmake/{PortableTargets,InstallRules}.cmake` and `cmake/tests/Installation.cmake`. Create `cmake/EdgeLLMConfig.cmake.in`, `tests/integration/install_consumer.cmake` and `tests/fixtures/consumer/{CMakeLists.txt,main.cpp}`.

**Interfaces** Consume `edgellm_core`, `edgellm_builtins_portable` and `Threads::Threads`. Deliver one supported link target, `EdgeLLM::core`, and `T-M2-06.installed`.

- [ ] Register with `edgellm_add_install_test(T-M2-06 install_consumer.cmake integration "-DEDGELLM_SOURCE_DIR=${PROJECT_SOURCE_DIR}")`. Copy `tests/fixtures/consumer/` and `fixtures/tiny-gqa/` into a temporary directory outside the project. Install to A, rename A to B with a space in the path, then configure from a clean directory using only B. For the consumer, disable user and system package registries and check the resolved `EdgeLLM_DIR` is inside B. Start by invoking `edgellm::version_string()` and requiring a nonempty result.

```cmake
cmake_minimum_required(VERSION 3.25)
project(embedded_consumer LANGUAGES CXX)
find_package(EdgeLLM CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE EdgeLLM::core)
```

- [ ] Run `check_m206 installed`. Require the downstream missing-config error. A producer compile error or an empty test inventory is the wrong failure.
- [ ] Set `EXPORT_NAME core` on `edgellm_core`. Install a single export set with the core, portable builtins, mock, CPU registration and CPU decoder archives. Give supporting targets internal export names. Add the portable composition to the installed core's link interface only. Keep every member of this static dependency cycle static so CMake can rescan the component. Test the final link on both native linkers. Keep the installed portable target independent of the MLX-enabled CLI even on a Mac.
- [ ] Generate config and same-major version files with `CMakePackageConfigHelpers`, `@PACKAGE_INIT@`, `include(CMakeFindDependencyMacro)`, `find_dependency(Threads)` and a relative include of `EdgeLLMTargets.cmake` under `${CMAKE_INSTALL_LIBDIR}/cmake/EdgeLLM`. Use GNU install dirs and `cxx_std_20`. Install `include/edgellm/{engine.hpp,sampling.hpp,types.hpp,version.hpp}` and the required `include/edgellm/backend/abi.h`. Keep generated locks compiled in, retain licenses and exclude internal headers.
- [ ] Run `check_m206 installed` with package registries disabled, ambient `EdgeLLM_DIR` cleared and `CMAKE_PREFIX_PATH=B`. Require every imported archive and include path under B. Reject A, producer build/source paths, Homebrew, MLX or Python in the portable metadata. Hide B's config and require a fresh configure to fail. Restore it before exit.
- [ ] Commit `build: [M2.06] export a relocatable portable core (#23)`.

### Task 2 — Load one model and run the external example

**Files** Modify `include/edgellm/engine.hpp`, `src/runtime/{engine.cpp,engine_internal.hpp}`, `cmake/{PortableTargets,MlxTargets,tests/Portable}.cmake` and the Task 1 consumer and script. Create `src/runtime/embedding.cpp`, `examples/embedded/{main.cpp,CMakeLists.txt}`, `tests/integration/engine_parity.cpp` and `docs/embedding.md`.

**Interfaces** Add these public factories and methods in `edgellm`. Use private constructors, owned strings and read-only accessors. `ModelHandle` describes the single engine-owned binding. It carries no device handle or release obligation.

| Type | Public declaration inside the class |
|---|---|
| `EngineConfig` | `static Result<EngineConfig> from(std::string backend_id, std::uint64_t application_bytes)` |
| `ModelConfig` | `static Result<ModelConfig> from(std::string root, KvPrecision kv)` with `enum class KvPrecision { fp32, fp16, bf16 }` |
| `Engine` | `static Result<std::unique_ptr<Engine>> create(EngineConfig config)` and `Result<ModelHandle> load_model(ModelConfig config)` |
| `ModelHandle` | Read-only `backend_id()` and `lock_id()` returning `std::string_view`, `kv()` returning `KvPrecision`, and `max_context()`, `max_query()`, `max_batch()` returning `std::uint32_t` |

- [ ] Add `T-M2-06.api`. Extend the independent binary to use the public header only, submit a moved `RequestSpec::from({1,2,3}, 2, SamplingOptions::greedy(), 0, Deadline::max())` value and poll until one terminal. In `test_tiny_public_engine` check the same transcript.

```cpp
CHECK((ids == std::vector<TokenId>{153, 237}));
CHECK((positions == std::vector<std::uint32_t>{3, 4}));
CHECK(terminal_count == 1 && reason == EndReason::max_tokens);
CHECK(binding.backend_id() == "cpu_ref" && binding.max_context() == 64);
CHECK(binding.kv() == KvPrecision::fp32 && binding.max_batch() == 1);
```

- [ ] Run `check_m206 'api|installed'`. Expect missing public constructors or linkage. Add cases for zero budget, empty root, submit before load, failed load then valid retry, second load, out-of-range IDs, unknown backend, wrong dtype and shutdown before load.
- [ ] Compile `src/runtime/embedding.cpp` into each builtins composition alongside its generated registration unit. This puts the public factory and its registration dependency in the same archive and keeps existing core-only tests linkable. Validate configuration and call `register_builtins` once. Link the API test to `edgellm_builtins_portable`. For one model use `unloaded → loaded → closing → drained`. Serialize setup on the caller before sharing the loaded engine. Reject invalid order with `invalid_argument`, absent tuples with `unsupported_capability` and insufficient grants with `resource_exhausted`.
- [ ] Resolve the model directory via `resolve_local_recipe`. Start with tiny CPU and explicit mock. Build `EngineLimits` from the verified vocabulary and context with one slot, one ingress entry, prompt and ingress byte limits of `context × sizeof(TokenId)`, output and mailbox token limits equal to context and a separate terminal cell. Use `ModelSource::from_paths(model_root + "/manifest.json", model_root)` for tiny. Use `BackendConfig::make` with dense, transaction and memory-report requirements, bound EOS and the existing `SteadyClock`. Refactor `EngineAccess::start_backend` to share the single startup path. Transfer the owning pointer only after success, keeping the worker and owner addresses stable. Publish the negotiated profile from the worker. Preserve failure cleanup and parking on unproven release.
- [ ] Make the example a standalone project using the same package. Show normal polling, distinguishing timeout from terminal, cancellation by request ID and checked drain. Build and run both copied projects from the relocated prefix. Check token output against the fixed M1 values and exercise the example's cancel mode with a bounded deadline. Cover deterministic in-flight cancellation in Task 3.
- [ ] Run `check_m206 'api|installed'` on both hosts. Require successful C++20 linking with no manual include or library flags. Document the loaded engine's threading contract, one consumer per handle, typed errors, limits and complete example commands.
- [ ] Commit `feat: [M2.06] bind the public engine to a verified model (#23)`.

### Task 3 — Prove safe retry and 100 complete lifetimes

**Files** Create `tests/integration/shutdown.cpp` and `configs/test_profiles/embedding.json`. Modify `cmake/tests/Portable.cmake`, `src/runtime/{engine.cpp,engine_internal.hpp}`, `docs/embedding.md` and `docs/adr/0004-execution-ownership.md`.

**Interfaces** Keep `Engine::shutdown(std::chrono::milliseconds) -> Result<void>`. Consume `EngineAccess::residency`, `EngineAccess::ledger_snapshot`, `EngineAccess::final_backend_telemetry` and the mock poll barrier pattern in `tests/integration/engine_transaction.cpp`. Keep injection internal.

- [ ] Register `T-M2-06.shutdown` and `T-M2-06.cycles`. In `test_timeout_then_retry` hold an accepted command at poll, start a blocked reader and take an identity snapshot of the device, model, source, destination, plan, event and grant. Reject premature release even if counts later balance.

```cpp
CHECK(engine.shutdown(0ms).error().code() == StatusCode::timeout);
CHECK(engine.shutdown(1ms).error().code() == StatusCode::timeout);
CHECK(admission_closed && live_before == live_during_timeout);
CHECK(terminal_count == 1 && tokens_after_terminal == 0);
// Release the held fence and drop the consumed request handle first.
CHECK(engine.shutdown(5s).has_value());
CHECK(engine.shutdown(0ms).has_value());
CHECK(live_after == 0 && outstanding_leases == 0 && pending_bytes == 0);
```

- [ ] Run `check_m206 'shutdown|cycles'`. For a red control inject an early release in a copy of the observed timeline. Require detection before the fence. Keep an independent positive control with the same final counts.
- [ ] Verify shutdown closes admission immediately, cancels queued work, wakes readers and retains the engine, worker and charges through timeout. Test cancellation winning before shutdown and shutdown alone. Confirm repeated calls join once and release model before device. Reuse existing drain logic and fix only observed lifecycle gaps. A lost fence must quarantine work until verified context destruction. A no-op drain provides no such proof.
- [ ] Run 100 fresh public create/load/submit/poll/drain/destroy cycles with the explicit mock. Set seed 2306, 64 MiB application limit, 64-token context, prompt `[1,2,3]` and output cap 2 in the test profile. Alternate normal and cancelled work, waiting for the mock poll barrier before cancelling. Check each cycle independently for exactly one terminal, zero live backend handles after drain, balanced grants and no growth in baseline storage after destruction. Record attempted/completed cycles, drain durations, maxima and failures. Keep real Mac cycle counts separate.
- [ ] Document timeout ownership and retry. Retain all objects while a retry is possible. If neither drain nor verified destruction is achievable, stop service and terminate the process under supervision without unwinding live backend resources. No detach, forced free or transparent replay.
- [ ] Run `check_m206 'shutdown|cycles'` and the `^T-M2-03[.](engine|quarantine)$` filter. Require the negative witness to be detected and all 100 valid lifetimes to drain.
- [ ] Commit `test: [M2.06] qualify retryable shutdown and mock lifetimes (#23)`.

### Task 4 — Preserve streaming and terminal semantics through the engine

**Files** Modify `apps/cli/{main.cpp,generation.cpp,generation.hpp}`, `src/runtime/{engine.cpp,engine_internal.hpp}`, `src/state/sequence_state.{hpp,cpp}`, `include/edgellm/engine.hpp`, `cmake/{PortableTargets,MlxTargets,tests/Portable,tests/Installation}.cmake` and `tests/integration/engine_parity.cpp`. Create `apps/cli/engine_generation.cpp` and `tests/integration/engine_cli.cmake`.

**Interfaces** Add `cli::run_engine_generation(Engine&, RequestSpec, OutputRenderer&, const std::function<bool()>&) -> Result<GenerationRun>`. Keep the public submit/poll/cancel API. For CLI stop strings only, add internal `EngineAccess::submit_stream(Engine&, RequestSpec) -> Result<RequestHandle>` and `EngineAccess::acknowledge(Engine&, RequestHandle&, std::uint64_t epoch, bool stop) -> Result<void>`. This is a proposed bounded handoff to let the renderer decide a stop before another forward.

- [ ] Register `T-M2-06.stream` and `T-M2-06.tiny_cli`. Extract `edgellm_add_named_install_test(name script labels)` from the existing installation helper and preserve its original wrapper for legacy names. Run `check_m206 'stream|tiny_cli'`. Require a red result when the direct CPU route produces matching output without an engine dispatch. Use an opt-in, bounded execution summary on stderr, enabled by `EDGELLM_EXECUTION_RECEIPT=1`, separate from existing stats, with counters collected at owner commit and worker fence.
- [ ] In `test_reader_stop_at_cap` hold the acknowledgment across owner turns. Cover a repeated token at two positions, stale epoch, duplicate acknowledgment, split stop, prefix at EOF, finalization-only stop, cancelled reader and failed stdout. Drive a forced preemption/replay through the existing low-priority mock seam. Require positions to remain unique through replay.

```cpp
CHECK(dispatches_while_unacknowledged == 0);
CHECK(terminal_count == 1 && reason == EndReason::stop);
CHECK(forward_calls == 5 && emitted == 5 && next_position == prompt_size + 5);
CHECK(!duplicate_ack && !stale_ack && !post_terminal_token);
```

- [ ] Park only the relevant request after each fenced token while waiting for a stop decision. Use one preallocated cell keyed by request, generation and epoch. Defer the output-cap terminal until the matching acknowledgment. At the cap, include `OutputRenderer::finish()` in that decision. A completed stop beats length. Consume the cell on the owner, wake on cancel, deadline, detach or shutdown and never wait inside the owner or under a mailbox lock. Leave ordinary clients' M2.03 behavior unchanged.
- [ ] Preserve the existing tiny EOS exclusion. For verified Qwen bindings, use an explicit retain-EOS policy in `SequenceState`. Publish the sampled ID once via the token-then-terminal path, retain it in history, omit its text with `emit_hidden_text` and prohibit another forward. For stop-enabled streams finalize pending bytes before settling EOS. Keep `test_eos_terminal_does_not_emit` green under its original policy. Assert zero output has zero forwards and exactly one `max_tokens` terminal.
- [ ] Select the portable builtins on Linux and the Apple builtins in MLX builds, never both. Route tiny through `Engine::create`, `load_model`, moved request, poll and checked drain. Keep CLI-owned sampling flags and seed, bounded signal polling and one renderer. Signal handlers only set a flag. Cancel on interruption or output error, suppress further output, consume the terminal and drain on every exit. Keep the current stats format and exit mappings. Route the old tiny loop to its M1 tests only.
- [ ] Run `check_m206 'stream|tiny_cli|api'` plus `ctest --preset "$preset" --no-tests=error --output-on-failure -R '^T-(M1-06[.]|M2-03[.]commit$)'`. Require `[1,2,3] → 153,237`, `--prompt ok --temperature 1000 --seed 4 --max-new-tokens 1 --text` → `D`, missing tokenizer bypass only for bare IDs and the established tiny byte semantics.
- [ ] Commit `feat: [M2.06] stream tiny generation through the owner (#23)`.

### Task 5 — Bind verified snapshots and report effective capabilities

**Files** Modify `apps/cli/main.cpp`, `src/runtime/embedding.cpp`, `src/execution/device_worker.{hpp,cpp}`, `backends/mlx/{registration.cpp,app/qwen_generation.cpp}`, `cmake/{PortableTargets,MlxTargets}.cmake` and `cmake/tests/{Installation,Mlx}.cmake`. Create `backends/mlx/model/qwen_profile.{hpp,cpp}`, `tests/integration/probe.cmake` and `tests/integration/engine_qwen.cpp`.

**Interfaces** Provide `edgellm probe [--backend ID] [--model ROOT] [--kv-dtype fp32|fp16|bf16]`. Return JSON with separate built-in IDs, probed device rows and verified model details. Share the same selection logic with `generate`, including explicit backend and precision overrides. Add backend-private `resolve_qwen_source(const ellm_model_source&) -> Result<LocalRecipe>` for quote and load.

- [ ] Register `T-M2-06.probe` everywhere and `T-M2-06.mlx_load` on MLX builds. Reuse the exact-name registration for `tiny_cli` from Task 4 for installation cases other than `.installed`. Run `check_m206 probe` for the missing command, then `check_m206 mlx_load` on Mac for the current manifest-path assumption. Verify the model root remains byte-identical after every run.
- [ ] Preserve `ModelSource::from_paths` and the ABI layout. For the tiny fixture, pass `fixtures/tiny-gqa/manifest.json` and `fixtures/tiny-gqa/`, or their staged equivalents. For native MLX snapshots, pass `<model_root>/config.json` and the same external model directory. Treat the latter as a request for embedded-lock resolution, never as a trusted manifest. Preserve existing external manifest fixtures. Resolve by content with `resolve_local_recipe` at preflight and revalidate the selected lock at the worker boundary. Reject inconsistent quote/load identities and changed bytes before publishing a handle. Do not re-encode a prompt on the worker.
- [ ] Extract the direct driver's profile and bound-weight checks into the shared MLX-only module. Validate config, index, consumed shard bytes, inventory, tied embedding, 4-bit affine group 64, packing, scale and bias types. Keep Qwen2.5's attention biases and Qwen3's explicit head dimension and per-head Q/K normalization before RoPE. Reject an unknown lock, Qwen3-8B, swapped index and conflicting local manifest.
- [ ] Extend both load quote and actual model allocation facts to include packed weights, metadata, staging peak and retained materialized embedding. Use checked `vocab_size × hidden_size × element_bytes`. Approve on the owner before payload materialization. Evaluate and synchronize embedding under that grant. Preserve one authoritative M2 ledger and constrain any loader-local budget to approved bytes. Do not rely on the registration's fixed 8 GiB local budget as admission.
- [ ] Enumerate `BackendRegistry::all()` and obtain actual device rows on the device owner. A device-only probe performs no checkpoint load. For a model, intersect the validated model row with the device via `NegotiatedProfile::select`. Report backend, model lock, batch/query/context ceilings, KV, transaction availability and tokenizer/template verification separately. A failed text check blocks text and stops while valid bare IDs remain usable. Keep Qwen transaction capability off until Task 6 proves its execution path. Test load-only negotiation in `mlx_load` using dense plus memory reporting without requesting transactions. Production generation must still require all three feature bits.
- [ ] Run `check_m206 probe` on Linux. Expect `mock` and `cpu_ref`, tiny CPU FP32 batch 1 context 64, no MLX. Force `mlx`, unknown backend, unsupported precision or Qwen on CPU/mock and require `unsupported_capability`, exit 4, empty generation stdout and zero dispatch. On Mac run `check_m206 'probe|mlx_load'`. Check that the device ceiling of 16384 never becomes a Qwen context claim. Assert failed quote/load cleanup and a fresh successful load.
- [ ] Commit `feat: [M2.06] resolve pinned models and probe negotiated limits (#23)`.

### Task 6 — Qualify physical MLX transactions and growth

**Files** Modify `backends/mlx/registration.cpp`, `backends/mlx/runtime/{executor,events,memory}.{hpp,cpp}`, `backends/mlx/cache/dense_cache.{hpp,cpp}`, `cmake/{MlxTargets,tests/Mlx}.cmake`, `tests/integration/engine_qwen.cpp` and `configs/test_profiles/embedding.json`. Update `docs/adr/0005-memory-and-capabilities.md`.

**Interfaces** Keep `prepare_dense(const MlxModel&, const MlxPast&, const StepInput&) -> Result<MlxStep>` for tiny F32. Add `prepare_qwen_dense(const MlxModel&, const MlxPast&, const StepInput&, const DenseConfig&, std::uint32_t capacity) -> Result<MlxStep>` using the verified model and grant-backed destination capacity. Use one checked capacity and byte calculation for estimate, allocation report and physical release. Feed bounded observations through the worker's existing reply path.

| Verified recipe | Layers × KV heads × head dim | Physical KV | Bytes per slot | Context |
|---|---|---|---:|---:|
| tiny-GQA | 2 × 2 × 8 | FP32 | 256 | 64 |
| Qwen2.5-1.5B-Instruct | 28 × 2 × 128 | FP16 | 28,672 | 2048 |
| Qwen3-4B | 36 × 8 × 128 | BF16 | 147,456 | 2048 |

- [ ] Register `T-M2-06.mlx_dense`. Run `check_m206 mlx_dense` with each real model. Expect rejection by the tiny-only transaction checks. Add negative controls for missing last V, incorrect dtype in one layer and omitted synchronization. No control may publish a token or prove a fence.
- [ ] Require verified model identity across `model_row`, batch validation and submit. Only enable transaction support for the three qualified rows. Keep full prefill for the acceptance CLI, then one query per decode. Retain M1's supported split rules for diagnostic tests. Do not change a submitted schedule to make parity pass.
- [ ] Reuse M1's incremental forward and dense growth logic to build private replacement roots. Keep the previous prefix immutable until the owner accepts the candidate. Move shared dense cache code from `edgellm_mlx_driver` into `edgellm_mlx_registration` and remove duplicate compilation. Share capacity helpers without introducing a second cursor or publishing M1's mutable cache into the source. Materialize the selected logits and all K/V buffers on the same stream, synchronize, check shape, availability and actual K/V dtype per layer, then convert only selected logits to F32 for host sampling. Report a real fence and the observed layer counts. Uncertain submission or completion retains the lease and charge.
- [ ] Replace both hardcoded `sizeof(float)` KV products with checked `2 × layers × KV heads × head_dim × capacity × physical element bytes`. Include source, candidate, growth transient, scratch, logits/readback, host baseline and margin exactly once. Charge actual capacity through physical release. For a 128-token prefill plus decode verify growth to 256 slots. Qwen2.5 grows from 3,670,016 to 7,340,032 bytes and Qwen3 from 18,874,368 to 37,748,736.
- [ ] In `test_budget_at_each_boundary` derive each threshold `B` independently from the actual engine baseline, prior live charges and that phase's full quote. Use fresh load, prefill and growth fixtures. Where earlier startup needs more bytes, clamp the test grant at the target phase through a test-only ledger seam. Record that distinction.

```cpp
CHECK(at_B.accepted && at_B.modeled_peak <= B);
CHECK(below_B.status == StatusCode::resource_exhausted);
CHECK(below_B.before == below_B.after);  // cursor, RNG, capacity, KV digests, published IDs
CHECK(!below_B.published && below_B.unresolved_grants == 0);
CHECK(fenced_layers == expected_layers && dtype_mismatches == 0);
```

- [ ] Cancel once after accepted prefill and once during decode with completion held. Check one cancelled terminal, no later token, old and candidate identities charged until fence, no candidate publication and zero live handles after retry. Record real cycle counts, modeled ledger peaks, MLX active/cache/peak and OS footprint separately per model.
- [ ] Run `check_m206 'mlx_load|mlx_dense|probe'` and `ctest --preset "$preset" --no-tests=error --output-on-failure -R '^T-M2-(02[.]mlx_registration|03[.]mlx_fence|04[.]footprint)$'`. Require the real model rows and all three predecessor controls.
- [ ] Commit `feat: [M2.06] fence and account for native Qwen KV growth (#23)`.

### Task 7 — Switch the installed Qwen CLI and prove both routes independently

**Files** Modify `apps/cli/{main.cpp,engine_generation.cpp,generation.cpp,generation.hpp}`, `cmake/{PortableTargets,MlxTargets,tests/Installation,tests/Mlx}.cmake` and `tests/integration/{installed_qwen,installed_qwen3}.cmake`. Create `tests/integration/installed_engine_qwen.cmake`. Update `docs/{building,model-support}.md` and `docs/adr/0007-native-qwen-text.md`.

**Interfaces** Reuse Tasks 2, 4 and 6. Register exact names `T-M2-06.qwen25` and `T-M2-06.qwen3` on Apple with MLX. Keep one stage directory and result file per model, preset and run. Each test must be runnable with only its own checkpoint and oracle inputs.

| Case | Frozen M1 control | Oracle directory | Prompt / generated IDs / text bytes | Terminal |
|---|---|---|---|---|
| `qwen25` | [M1.09](/artifacts/M1/M1.09/parity.json) · [#92](https://github.com/skg7on/EdgeLLM/issues/92) | `$QWEN25_CASES/acceptance` | 34 / 256 / 1162 | `max_tokens` |
| `qwen3` | [M1.10](/artifacts/M1/M1.10/parity.json) · [#93](https://github.com/skg7on/EdgeLLM/issues/93) | `$QWEN3_CASES/false` | 17 / 256 / 1266 | `max_tokens` |

- [ ] Run `check_m206 qwen25` and `check_m206 qwen3` separately **before** changing Apple routing. Stage and move the install. Invoke these commands from an unrelated directory, substituting the relocated absolute executable. Require each current direct run to fail the engine witness even if every byte matches.

```sh
edgellm generate --model "$QWEN25_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text
edgellm generate --model "$QWEN3_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text
```

- [ ] Link `edgellm_cli` to exactly one generated composition, `edgellm_builtins_apple` on MLX or `edgellm_builtins_portable` otherwise. Move the direct driver and CPU loop behind `EDGELLM_TESTS`. Split render-only code from direct generation, preserving M1 control targets. Check the link map for absence of `run_qwen_generation` and direct `run_generation` in the installed executable. Remove reliance on the helper even when tests are enabled.
- [ ] Use the verified recipe, pinned template and native tokenizer once per prompt. Qwen3 defaults to thinking off. Exercise the 13-ID thinking-on vector via exact IDs without inventing a new CLI flag. Preserve the [near-tie diagnostic](/artifacts/M1/M1.10/divergence.json) as a matched `15+1` M1 replay separate from installed full prefill. Submit owned IDs once and render polled events. Require the same stop, cancellation, error and shutdown behavior as Task 4.
- [ ] Run once with normal diagnostics, then repeat with `EDGELLM_EXECUTION_RECEIPT=1` and require byte-identical output. For qualification only, capture a structured stderr record from the running engine. Bind actual loaded lock, negotiated backend, per-layer K/V dtype counts, successful materializations, fenced and committed epochs, prompt/generated LE-u32 digests, terminal reason/count and final live handles to that run. Check it against worker observations. Never infer execution from requested flags, device rows, linked libraries or a hardcoded backend label. Corrupt backend, dtype, layer count and fence count separately and require rejection.
- [ ] Compare the ordinary invocation, explicit `--greedy`, prompt without `--text` and exact `--tokens` with and without `--text`. Validate `cli.json` and `prompt-ids.json` in the corresponding external oracle directory from the table against pinned receipts before use. Require equal prompt IDs, generated IDs, stdout bytes and exactly one reason against **both** controls. Normalize only oracle `length` to `max_tokens`. Check raw bytes including whitespace, split UTF-8, incomplete U+FFFD finalization and suppression of EOS text. Observe a flushed chunk before exit with an external reader. The child must run independently with empty `PATH`, cleared Python and loader variables, no network and no checkout.
- [ ] For each lock run zero output, EOS, length, mid-stream and last-token stops, missing text assets, renamed read-only root, wrong precision, forced CPU/mock and unsupported model. Check `(prompt, new) = (2048,0), (2048,1), (2048,2), (2049,0)` yield success, success, rejection, rejection. With five input IDs of 100 on Qwen2.5, a space stop at cap 5 and cap 8 must retain `235,198,32,13,220` with five forwards. Cross-link that model's in-flight cancel, growth and budget results from Task 6. Record unavailable inputs separately for each model. Run the matching Task 6 harness with a model selector in each named test so missing Qwen3 assets cannot prevent Qwen2.5 qualification.
- [ ] Run each named check again in Debug and Release, then `ctest --preset "$preset" --no-tests=error --output-on-failure -R '^T-M1-(09|10)[.]'` with both sets of inputs. Require the four M1 cases for each model. Repeat the relocated commands against a fresh Release producer with `-DEDGELLM_TESTS=OFF`. Verify bundled `@rpath/libmlx.dylib` and `mlx.metallib` hashes and actual load location. Replace the stale tiny-only instructions in `docs/building.md` with tested scope and limits.
- [ ] Commit `feat: [M2.06] run installed Qwen generation through the engine (#23)`.

### Task 8 — Enforce native coverage and validate the gate

**Files** Modify `.github/workflows/linux-arm64-ci.yml`, `cmake/tests/Python.cmake` and `tests/integration/install_consumer.cmake`. Create `ci/check-m206.py`, `tools/gates/m2.py` and `tests/integration/m206_evidence.py`.

**Interfaces** Add `T-M2-06.evidence` using `edgellm_add_python_test` for offline checker mutation tests. Make `ci/check-m206.py --preset NAME --results DIR` validate CTest JSON inventory, JUnit, native host facts, dependency scan and execution records. Make `tools/gates/m2.py --inputs FILE --out FILE` deterministically validate and roll up the six packages. Preserve the existing M0 tooling.

- [ ] Create synthetic receipts and mutate one field at a time. Run `check_m206 evidence` for the missing validator, then require these outcomes in `test_m2_gate_controls`.

```python
assert valid["two_model_status"] == "PASS"
assert missing_mac["two_model_status"] == "NOT_RUN"
assert wrong_qwen3["two_model_status"] == "FAIL"
assert wrong_qwen3["qwen25_status"] == "PASS"
assert skipped_linux["decision"] != "PASS"
assert substituted_mock["decision"] == "FAIL"
```

- [ ] Reject wrong native architecture, cross builds, Apple MLX-off as Linux evidence, duplicate/missing suffixes, skipped tests, wrong head, stale lock, reused receipt, missing terminal, lingering lease, 99 cycles, absent dependency closure, less than 100,000 eligible replay operations or combined sanitizer evidence. Distinguish execution failures from unavailable hardware. A failed required row dominates missing results. Optional `N/A` needs an explicit reason.
- [ ] Require the exact portable suffix set `api, cycles, evidence, installed, probe, shutdown, stream, tiny_cli`. Add `mlx_load, mlx_dense, qwen25, qwen3` only on MLX builds. Run the two real checkpoint tests serially to isolate peaks. Compare executed names against registration, require nonempty JUnit per case and fail on sanitizer diagnostics. Keep predecessor CI inventories and timeouts intact.
- [ ] On native Linux record `uname -m`, compiler target, CMake host/target, MLX off and actual external consumer exit status. Inspect `readelf -d`, `ldd` and `nm -u` for the consumer, example, CLI and applicable archives. Reject missing libraries, source/build RPATH, Python, MLX, accelerator, server or network runtime dependencies. Compare to an explicit toolchain/system allowlist including the active sanitizer runtime. On Mac use `otool -L`, `otool -l` and `nm`. Audit the portable consumer independently from the MLX CLI.
- [ ] Extend native Linux CI across debug, release, ASan/UBSan and separate TSan. Pass matching compiler and sanitizer build/link flags to the external CMake build when consuming instrumented static archives. Keep sanitizer flags out of installed target metadata. Upload per-preset results even on test failure. Confirm the run's tested commit matches the code revision.
- [ ] Build each rollup row with `id`, `target`, `required_for`, `status`, `evidence[]` and `reason` for missing or optional coverage. Resolve previous package decisions by their technical rows and actual revision fields. Preserve M1.07 optional performance failures and M2.05 pending nightly history. Reject missing files, mismatched digests or conflicting device identities. Keep separate decisions for Qwen2.5 and the combined claim. Qwen3 failure blocks Qwen3 and the combined claim.
- [ ] Run `check_m206 evidence` and `ctest --preset "$preset" --no-tests=error --output-on-failure -R '^T-M0-06[.](catalog|contract)$'` before freezing the candidate for Task 9. Require every negative control to fail for its intended reason.
- [ ] Commit `ci: [M2.06] verify native installs and M2 gate inputs (#23)`.

### Task 9 — Capture the candidate and publish the M2 decision

**Files** Create `artifacts/M2/M2.06/{README.md,gate.json,gate-inputs.json,embedding.json,shutdown.json,closure.json,qwen25.json,qwen3.json}` and `artifacts/M2/gate.json`. Update `docs/implementation/detailed/M2-engine-memory.md`, `docs/embedding.md`, `docs/model-support.md` and `CLAUDE.md` to match verified results.

**Interfaces** Consume the Task 8 validators and write the package summary plus milestone decision at a single candidate code revision. Earlier receipts retain their own pins. Evidence-only commits must identify the tested code separately.

- [ ] Freeze the code SHA. Run the checker against a deliberately incomplete result directory and confirm it cannot report `PASS`. Reconfigure after any code fix and recapture affected evidence at the new SHA.
- [ ] On each native host repeat the test-loop configure step for each applicable preset. Capture the configure/build output, command, timestamps, tool versions, dependency locks, platform, seed, red controls and fixed-head run URLs. On Mac use a Metal-capable session. Return to the project root and use a fresh results directory for each preset. Run the checks independently and retain failed JUnit files if a required suite fails.

```sh
cd "$project_root" || exit 1
results="$project_root/build/$preset/m206"
mkdir -p "$results"
export EDGELLM_M206_RESULTS="$results"
cmake --build --preset "$preset"
ctest --preset "$preset" --show-only=json-v1 -R '^T-M2-06[.]' > "$results/inventory.json"
ctest --preset "$preset" --no-tests=error --output-on-failure \
  -R '^T-M2-06[.]' --output-junit "$results/m206.xml"
ctest --preset "$preset" --no-tests=error --output-on-failure \
  -R '^T-(M0-01[.](installed|core_audit)$|M1-06[.]|M2-0[1-5][.])' \
  --output-junit "$results/regressions.xml"
```

| Target | Required runs | Additional evidence |
|---|---|---|
| Native Linux ARM64 | `linux-arm64-debug`, `linux-arm64-release`, `linux-arm64-asan`, `linux-arm64-tsan`, all MLX off | Relocated external CPU consumer, example, dependency closure, 100 mock cycles, replay and concurrent stress. Repeat external install with tests disabled in Release. |
| Native Apple silicon | `macos-arm64-debug` and `macos-arm64-release`, MLX and bundling on | Both M1 control suites, independent installed Qwen rows, real fence and footprint, per-model lifecycle counts, tests-disabled Release. |
| Portable Mac development check | Separate `EDGELLM_MLX=OFF` build | Tiny and mock regression signal only. |

- [ ] Have the test harness write per-case structured outputs to `EDGELLM_M206_RESULTS` beside JUnit under `build/<preset>/m206/` using a per-test subdirectory. Run `python3 -I ci/check-m206.py --preset "$preset" --results "$results"` on Linux and use `"$project_root/.venv/bin/python"` on Mac. Include the observed probe rows, closure, drain timings, per-model lock/tokenizer/template digests, actual backend, KV, numeric and byte comparisons, cancellation and per-phase budget outcomes. Preserve the first mismatch on failure.
- [ ] Write `artifacts/M2/M2.06/gate.json` from the per-host checks with one row for every applicable case, explicit missing-target rows and separate per-model decisions. Build `artifacts/M2/M2.06/gate-inputs.json` with a path, SHA-256, tested SHA, target, command and status for every input. Map M2.01 to bounded lifecycle and concurrency, M2.02 to built-in conformance, M2.03 to fault/quarantine and Mac fence, M2.04 to ledger, pressure and footprint, M2.05 to replay, stress and distinct sanitizer runs, M2.06 to native embedding, shutdown, closure and both Mac engine receipts. Include current-head regressions and the M1 dependencies. Record concrete reasons for every gap.
- [ ] Commit sanitized raw logs, inventories, environment records and test results under `artifacts/M2/M2.06/raw/` as `docs: [M2.06] capture native qualification evidence (#23)`. Exclude weights, private input data, secrets and local caches. Record the raw SHA, retrieval commands and digests in the summary. Confirm a sample can be retrieved with `git show "$raw_sha:artifacts/M2/M2.06/raw/$relative_file"` before pruning the tracked raw directory in the next commit.
- [ ] Run `python3 -I tools/gates/m2.py --inputs artifacts/M2/M2.06/gate-inputs.json --out artifacts/M2/gate.json` with the appropriate host interpreter. Regenerate into a temporary file and require byte equality after pruning. Verify every evidence link resolves to a retained summary or pinned Git object. Publish the actual decision even when hardware is missing. A missing required row leaves the claim open.
- [ ] Summarize the API, limits, deviations and reproduction steps. Update the milestone checklist only for verified rows. Keep M3 scheduling, M5 throughput and M7 relocation/soak claims separate. Commit `docs: [M2.06] record installed embedding and M2 gate results (#23)`.

## Review and handoff

Review Tasks 1–3 as the portable API and lifetime change, Tasks 4–6 as the streaming and backend change, and Tasks 7–9 as the installed cutover and evidence. Keep the direct M1 controls available to tests throughout. If parity or safe drain fails, hold the affected capability and preserve the failing receipt. Never ship an automatic direct-driver fallback.
