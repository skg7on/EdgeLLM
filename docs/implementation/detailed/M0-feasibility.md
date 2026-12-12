# M0 · Feasibility and reference lock implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Produce a reproducible native MLX run, a numerical oracle and a matched MLX-LM baseline. Decide whether physical paging has a viable storage and synchronization contract.

**Architecture** Keep the portable C++ target buildable with MLX disabled. Use small native probes to establish what the pinned SDK actually does. Use offline reference programs to freeze the data and comparisons that M1–M7 will consume.

**Tech stack** C++20, C11 header checks, CMake/CTest, MLX C++, Metal, offline Python and MLX-LM. Week 1, with A on builds/contracts, B on MLX and C on fixtures/benchmarks.

**Spec** [Plan index](README.md) · [Milestone outline](../high-level/M0-feasibility.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design)

## Global constraints

- Run device cases on the nominated M5/M5 Pro Mac. Record its GPU cores, RAM, OS, SDK and power mode. Record native versus emulated execution for Linux ARM64.
- Keep MLX headers and link dependencies private to the MLX target and probes. Python belongs in the offline reference environment. Build and run the installed native smoke with that environment absent.
- Lock MLX tag and resolved commit, MLX-LM commit, model/tokenizer revisions and file checksums before claiming parity. Derive the deployment target, supported dtypes and actual call signatures from the tested checkout.
- Start with single-device dense inference, MLX affine 4-bit weights and FP16/BF16 KV where verified. Use internal caps in pressure tests. An unavailable device produces a `NOT_RUN` evidence row.

## Review focus

| Failure to catch | Owning test |
|---|---|
| A build-tree metallib or an ambient Python environment makes a broken install pass | T-M0-01 installed smoke |
| Lazy evaluation produces logits while retained K/V writes still need a fence | T-M0-02 delayed observation and teardown |
| A different tokenizer or group layout produces plausible-looking but incomparable goldens | T-M0-03 lock mutation |
| Early EOS, warm prefix state or dropped requests improve an apparent throughput ratio | T-M0-04 baseline validation |
| Updating a private tail mutates a shared page or copies the whole arena | T-M0-05 sentinel and copy trace |

## File map

| Proposed files | Responsibility |
|---|---|
| `CMakeLists.txt`, `CMakePresets.json`, `cmake/{Dependencies,Platform}.cmake`, `cmake/dependencies.lock.json`, `ci/test-preset.sh` | Native targets, offline dependency resolution and build matrix |
| `spikes/mlx/{ops,async,memory}.cpp`, `spikes/mlx/extension/`, `spikes/paged_kv/` | Isolated probes of operations, completion, allocator behavior and persistent storage |
| `tools/convert/lock_model.py`, `tools/oracle/{requirements.lock,export_fixture.py}`, `fixtures/manifests/`, `fixtures/tiny-gqa/` | Licensed local model acquisition, deterministic weights and golden slices |
| `tools/bench/{run_reference.py,schema.json}`, `configs/bench/{interactive,mixed,prefix,pressure}.json` | Timed reference workloads, comparable records and frozen SLOs |
| `include/edgellm/backend/abi.h`, `include/edgellm/types.hpp`, `docs/adr/`, `tools/gates/validate.py` | Initial typed contracts, decisions and gate validation |

### M0.01 — Build the smallest installed native program

**Owner and entry** A. Start with a C++20 compiler, C11 compiler, CMake, the target SDK and a local dependency cache. This package bootstraps the test harness.

**Files and interface** Create the build files above, `src/runtime/version.cpp`, `apps/cli/main.cpp`, `backends/mock/registration.cpp`, `spikes/mlx/smoke.cpp`, `tests/conformance/abi_c11.c`, `tests/integration/installed_smoke.cmake` and `docs/adr/0001-platform.md`. Produce targets `edgellm_core`, `edgellm_cli` (installed as `edgellm`), `edgellm_mock` and conditional `edgellm_mlx`. The smoke consumes an installation prefix and reports backend, device and a materialized scalar.

- [x] Register `T-M0-01.installed` in a minimal preset project. Compile the ABI header as C11. Make the smoke install to a temporary prefix, change to an unrelated working directory, clear build-tree search overrides and request a known result, e.g. `2 + 3 == 5`.
- [x] Configure, build and run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-01'`. Before the targets/resources are installed, the header compile or installed invocation must fail. Inspect the reason.
- [x] Add the six configure/build/test presets from the index, warnings, format checks and separate CPU sanitizer settings. Use target-scoped `cxx_std_20` and disable compiler extensions. Gate MLX, CPU-ref, tests, server and dynamic plugins using the RFC's `EDGELLM_*` options. Install the CLI, required libraries and the tested Metal resources.
- [x] Resolve dependencies to verified revisions and record compiler/CMake versions, SDK/deployment target, exact MLX tag/commit, build options and local-cache instructions. Have native ARM64 jobs configure from an empty build tree, then repeat using only cached inputs.
- [x] Keep offline Python pins in their own lock. M0.03 records the hash-checked macOS ARM64 wheel set in `tools/oracle/requirements.lock`.
- [ ] Rerun the CTest command. Repeat with `cmake --preset macos-arm64-debug -B build/m0-macos-core -DEDGELLM_MLX=OFF`, `cmake --build build/m0-macos-core` and `ctest --test-dir build/m0-macos-core --no-tests=error -R '^T-M0-01'`. Run the portable equivalents on Linux ARM64. Inspect headers/compile commands and transitive linkage using `otool -L` or `ldd`. Expect successful native execution, no MLX includes in core and no Python library dependency. — **macOS PASS**; **Linux ARM64 PASS** via GitHub Actions run 46414214472 on `ubuntu-24.04-arm` (a virtualized ARM64 VM, not physical hardware).
- [x] If the workspace still lacks Git metadata at execution time, initialize source control before the first checkpoint and exclude build trees, local model weights and private fixture inputs. Commit the build, lock and installed smoke together. Record the results, environment, watched-failure evidence and exact reproduce commands in `environment.json`; keep curated linkage/signature/hash excerpts, the Linux CI disposition and the evidence index under `artifacts/M0/M0.01/`. Do not commit build/test logs, redundant intermediates, raw `DYLD_PRINT_LIBRARIES` output, build trees, installed prefixes or private fixture inputs; logs are reproducible from the recorded commands, and Linux CI logs are retained as the `linux-arm64-m0.01-evidence` Actions artifact.

### M0.02 — Establish native operator, memory and completion behavior

**Owner and entry** B after M0.01. Use the pinned headers and native GPU build.

**Files and interface** Create the `spikes/mlx/` probes, `tests/golden/mlx_ops.cpp`, `tests/integration/mlx_completion.cpp` and `docs/adr/0002-mlx-api.md`. Emit `artifacts/M0/mlx_api_matrix.json` with one row per operation, shape, dtype, pinned symbol, selected device/path, numerical error, supported completion mechanism and evidence reference.

- [x] Add independent scalar expectations for packed affine matmul and causally offset GQA. For zero Q and K, one past value 2 and new values 4 and 8, assert that the two causal query outputs are 3 and 14/3 within tolerance. Capture logits and K/V as separate roots. The test holds an execution lease until the completion observation. — **PASS**. `artifacts/M0/mlx_api_matrix.json` has 100 rows (95 `PASS`, 3 `N/A`, 2 `NOT_RUN`, 0 `FAIL`): affine `ones=240`, `first-half=120`, `mixed=705`; offset GQA `[3, 14/3]` and `[6, 28/3]`. Logits and K/V are separate roots in an RAII lease released only after `synchronize()` and readback.
- [x] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-02'`. The initial adapter must fail the numerical or completion assertion. Preserve the first difference. — **PASS**. Red run preserved in `artifacts/M0/M0.02/red-evidence.md`: observed `[2, 3, …]` vs expected `[3, 14/3, …]`, plus a premature-availability completion failure.
- [x] For B=1 and B>1, Q=1 and Q>1, exercise float matmul, affine quantized matmul, embedding lookup, RMSNorm, nonzero-offset RoPE, GQA SDPA and final-row selection. Inspect pinned `ops.h`, `fast.h`, `transforms.h` and `memory.h`. Record the exact overloads, supported layouts, errors and actual device dispatch. Compare to scalar and offline oracle outputs. — **PASS** for the full B=1/2 × Q=1/>1 grid in fp32/fp16/bf16 where supported, with pinned overloads and `unknown (MLX internal dispatch)` attribution. The pinned MLX 0.30.5 scalar-int `fast::rope` offset is wrong at B>1,Q=1 (max error 2.49696 fp32 / 3.12586 fp16 / 1.21936 bf16); the array-offset overload is advertised and the broken path is `N/A`. Offline Python oracle comparison is `N/A`, deferred to M0.03.
- [x] Build a minimal custom primitive with explicit output allocation and test its installed metallib. Record the actual output/storage lifetime. The MLX extension guide describes where an implementation allocates outputs. [MLX custom extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html) — **PASS**. `fast::metal_kernel` `2*x+1` returns `{3,5,7}`; `T-M0-02.installed` runs it from an empty prefix with the bundled `libmlx.dylib`/`mlx.metallib` and a metallib-removal negative control. A full `Primitive`/installed metallib is blocked on Xcode's Metal toolchain; the JIT path is the accepted route and the 24 B observed retention is recorded in `memory.json`.
- [x] On one device owner, materialize all result and cache roots. Time enqueue, synchronization and readback separately. Check a dependent read after synchronization, drain before destruction, and measure warmup → active allocations → release → retained allocator cache against process footprint. Select a worker with supported stream synchronization if a finer completion signal cannot be proven. — **PASS**. Enqueue median 32.9 us, `synchronize()` 2150.8 us, readback 0.33 us (3 warmups, 10 samples). `async_eval` is enqueue-only; `synchronize()` is the conservative lease-release fence and `array::wait()` the per-root signal. `Fence` is `NOT_RUN` (non-exported symbols). Dependent read, drain and the 64 MiB active→cache→clear vs ~106 MiB `phys_footprint` stages are recorded.
- [x] Rerun T-M0-02 and capture a device trace. Each advertised op/shape/dtype must meet its oracle and each released root must have an observed completion. Record unsupported cases and any unknown kernel attribution in the matrix. — **PASS**. `T-M0-02.trace` captures a 154,336,170-byte Metal trace with `MTL_CAPTURE_ENABLED=1`; the payload is not committed (reference only). `xctrace` is `NOT_RUN` (requires full Xcode), and every row records `unknown (MLX internal dispatch)` rather than a fabricated kernel.
- [x] Commit the probes and completion ADR. Store raw timing, memory samples and trace references in `artifacts/M0/M0.02/`. — **PASS**. Probes, ADR 0002, the matrix, timing/memory/trace-reference/red-evidence and the Fence/xctrace notes are committed under `artifacts/M0/`; raw build/test logs, installed prefixes and trace bulk are excluded.

### M0.03 — Lock models and produce numerical and tokenizer fixtures

**Owners and entry** C/B after M0.01. Obtain locally accessible, license-checked MLX affine 4-bit checkpoints for Qwen2.5-1.5B-Instruct and the nominated Qwen3-4B profile.

**Files and interface** Create `fixtures/manifests/{tiny-gqa,qwen2.5-1.5b-instruct,qwen3-4b}.json`, `fixtures/tiny-gqa/`, `tools/convert/lock_model.py`, `tools/oracle/export_fixture.py`, `tests/golden/fixture_contract.py` and `docs/model-support.md`. The lock takes a model root and revision. The exporter takes a lock, token fixture, seed and output directory and emits arrays plus a digest-indexed manifest.

- [x] Register an offline fixture test. Assert `regenerate(seed).weight_sha256 == lock.weight_sha256`, byte-exact token IDs, one entry per required tensor or declared tied alias, and distinct quantization/tokenizer digests after a one-field mutation. — **PASS** `T-M0-03.contract` (15 tests).
- [x] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-03'`. A missing lock, missing Q/K norm mapping for Qwen3 or mismatched digest must identify the offending artifact. — **PASS.** Includes the portable lock, export and qualifier checks and the MLX CPU cross-check. See `artifacts/M0/M0.03/real_model_ctest.log`.
- [x] Record repository revision, per-file SHA-256, license, shard index/offsets, tensor dtype/shape, pack orientation, bits/group, scale/bias layout, tied aliases, model config, RoPE, tokenizer/template and special IDs. Retain the original real weights locally and commit only the license-aware acquisition manifest and small synthetic fixture. — **PASS.** Verified both pinned snapshots and upstream licenses. The real manifests record published and local file digests, tensor offsets and tokenizer policy.
- [x] Generate a seeded tiny decoder with multiple query heads per KV head and pack groups large enough for the nominated quantizer. Export embeddings, norm, rotated Q/K, attention, residual/FFN, final logits and KV slices at prefill and the first 2–3 decode steps. Store tensor paths, layer, axes, absolute positions, reference dtype, selection indices and stable token history. — **PASS**; six prefill prompts and three decode steps for two prompts.
- [x] Export boundary, multilingual, whitespace, added/special-token, empty/BOS, nonzero-position and maximum-admitted-shape cases. Measure reference repeatability and freeze per-tensor/dtype tolerances and top-1 margins. Record stable-margin cases for exact greedy comparisons and near-tie cases for numeric diagnostics. — **PASS**; `tolerance_table.json` and `fixture_digests.json`.
- [x] Rerun T-M0-03 from a second empty output directory and run the pinned real-model oracle on the Mac. Expect matching deterministic input hashes, numerical slices inside their frozen envelopes and complete inventory. Record unavailable optional models individually. — **PASS.** Two clean synthetic regenerations and both six-run Metal matrices passed. See [real-model verification](../../../artifacts/M0/M0.03/real_model_availability.md) for the frozen envelopes and optional coverage.
- [x] Commit the exporter, tiny fixture and manifests. Save the regeneration log, real-model receipt and tolerance table in `artifacts/M0/M0.03/`.

### M0.04 — Freeze the comparison protocol and two reference workloads

**Owner and entry** C after M0.03. Use the same model and tokenizer digests for the single-request baseline and the batched/serving baseline.

**Files and interface** The four profiles, `tools/bench/{run_reference.py,schema.json}`, and `tests/perf/bench_contract.py` define the reference contract. The compact locks record each workload digest and frozen SLO. Recreate the exact workloads from the checked-in profile recipes, token pool, and model lock. The local captures record checkpoint, input and replay digests, output count, EOS policy, sampling, cache initial state, KV precision, and repetitions. [Benchmark locks](../../../configs/bench/locks/)

- [x] Verify the four-second fixture has two qualifying completions, one SLO miss, and one rejection. `T-M0-04.contract` confirms 0.5 qualifying requests per second and four arrivals, and rejects input, output, cache, and timing mismatches.
- [x] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-04'`. The initial run failed at the missing benchmark contract. The test passed after implementation.
- [x] Lock 512/128 and 2,048/256 interactive pairs, admitted 4,096- and 8,192-token total contexts, mixed arrivals, a 75% shared prefix with distinct suffixes, and capped and uncapped pressure traces. B=1/2/4 are covered. B=8 remains a later qualification cohort. [Workload locks](../../../configs/bench/locks/)
- [x] Record arrival, admission, every emission, and terminal reason. Derive TTFT, TPOT, and nearest-rank P95 ITL. Freeze per-cohort SLOs from full-length completions and account for all terminal dispositions.
- [x] Capture ten independent warmed runs per batch-1 cohort and five warmed replays per concurrent cohort using the pinned MLX-LM `BatchGenerator` on Apple M5. Record cold execution separately with timing, device, memory, and run identities. All 12 declared cohorts qualified.
- [x] Verify each summary from raw JSONL and independently recompute goodput for a mixed run and a capped pressure run. Report P99 sample counts and label cohorts below 1,000 observations as descriptive.
- [x] Commit the frozen workload digests, shared token pool, and complete SLO locks. Use ignored local output directories for per-run journals and generated reports. [Benchmark locks](../../../configs/bench/locks/)

Use the [root MLX-LM environment](../../building.md#mlx-lm-tests-and-benchmarks)
and [verified Qwen2.5 snapshot](../../building.md#qwen25-reference-benchmark).
Run the preflight in a fresh directory before capturing the full profile.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python tools/bench/run_reference.py --mode preflight \
  --profile configs/bench/interactive.json --cohort p512-o128 --out .cache/bench/venv-check-$(date +%s)
.venv/bin/python tools/bench/run_reference.py --profile configs/bench/interactive.json --out .cache/bench/interactive
cohort=.cache/bench/interactive/p512-o128
.venv/bin/python tools/bench/run_reference.py --mode freeze-slo --raw "$cohort" --out "$cohort"
.venv/bin/python tools/bench/run_reference.py --mode summarize --raw "$cohort" --slo-lock "$cohort/slo.json" --out "$cohort"
.venv/bin/python tools/bench/run_reference.py --mode verify --raw "$cohort"
```

### M0.05 — Decide whether direct physical paging is feasible

**Owner and entry** B after M0.02. Use the recorded completion primitive and the documented storage paths supported by the pinned backend.

**Files and interface** Create `spikes/paged_kv/{arena.cpp,page_write.metal,direct_read.metal}`, `tests/integration/paged_spike.cpp` and `docs/adr/0003-physical-kv.md`. Consume an 8-page arena, page span 16 and logical tables A=`[2,5,1]`, B=`[2,5,7]`. Produce a route decision with parity, synchronization and copy evidence.

- [x] Seed each physical page with a distinct sentinel. Position 32 maps to page 1 slot 0 for A and page 7 slot 0 for B. Assert that appending to A preserves B, both shared pages and guard regions. Retain an older read until its fence and compare direct attention to an independently gathered dense oracle. — **PASS** `T-M0-05.fixture`, `metal_control`, `metal_bridge`. Direct reads return `V[0]=1`/`7`; the append changes exactly eight FP32 words; guards, the sibling tail and both shared pages are byte-identical. The oracle lane-0 anchors are `3.816321321`, `3.973954525` and `3.921428234` within `1e-8`; the device matches within `1e-5 + 1e-5|expected|`. The reversed permutation `[5,2,7]`/`[5,2,1]` repeats the check. See [sentinels.json](../../../artifacts/M0/M0.05/sentinels.json) and [red-evidence.md](../../../artifacts/M0/M0.05/red-evidence.md).
- [x] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-05'`. A contiguous-index stub must read a different sentinel. Missing target hardware leaves the device test `NOT_RUN`. — **PASS** 9/9 on the nominated Apple M5: fixture, control direct/lifetime, route A direct/lifetime, route B direct/lifetime, control traffic and bridge traffic. The contiguous stub reads page 2 (`V[0]=2`) and is preserved as the first portable failure. The `EDGELLM_MLX=OFF` build registers only the portable fixture and contract.
- [x] Prove write → direct attention → completion ordering and actual storage lifetime. Recycle pages behind fences and vary table permutations. Compare allocations, bytes copied, host transfers and traces as the arena grows while the private append stays one token. Permit a gather only on the comparison side of the test. — **PASS**. Pending reuse, unfenced release, quarantine, injected write failure and 64 recycle cycles per permutation are recorded in [ordering.jsonl](../../../artifacts/M0/M0.05/ordering.jsonl). The capacity sweep covers 8/512/8,192 pages with a 32-byte scatter, zero host KV transfer, zero dense gather and zero arena copy; route B performs 64 logical bridge bytes per append. Deliberate gather (1,056 B), clone (the full guarded arena) and host-read (32 B) controls are accounted. See [capacity-sweep.jsonl](../../../artifacts/M0/M0.05/capacity-sweep.jsonl).
- [x] Choose **A** for a documented MLX extension with bounded writes and safe persistence, or **B** for a backend-owned Metal arena with a documented, tested ordering and lifetime bridge. If neither qualifies, choose **C** and disable the hardware paging path. An alias, private pointer or successful numerical result alone supplies insufficient ownership evidence. — **B selected.** Route A fails the API/ownership preflight: `fast::metal_kernel` declares inputs read-only (`read-only variable is not assignable`) and allocates every output from MLX's allocator; no caller-owned persistent arena path exists ([route-a-child.txt](../../../artifacts/M0/M0.05/route-a-child.txt)). Route B passes both directions with documented APIs: Metal bytes-no-copy over page-aligned MLX producer arrays, and `allocator::make_buffer` plus a buffer-backed array for the consumer, with a fail-closed null wrapper. The decision is recorded in [gate.json](../../../artifacts/M0/M0.05/gate.json) and [ADR 0003](../../adr/0003-physical-kv.md).
- [x] Rerun T-M0-05, save the trace interval and explain each allocation. For A/B expect numerical parity, no host bounce or arena-sized per-token copy, and safe reuse. For C, preserve the failed or missing measurements and verify that the candidate capability matrix selects dense. — **PASS for B.** Three `MTL::CaptureManager` bundles (138,851,481 / 147,513,092 / 277,330,284 bytes) contain the `M0.05/control/` encoder labels; bulk payload stays under the ignored build tree. `xctrace` is `NOT_RUN` because only Command Line Tools are installed. The candidate matrix records `paging_route=B`, `selected_cache=dense`, `hardware_paging_enabled=false`, `m4_physical_eligible=true` and `mock_paging_allowed=true` ([capability-matrix.json](../../../artifacts/M0/M0.05/capability-matrix.json), [trace-reference.json](../../../artifacts/M0/M0.05/trace-reference.json)).
- [x] Commit the spike and route ADR. Put the trace, sentinel comparison and decision in `artifacts/M0/M0.05/`. M4.01–02 may proceed on mock under C. — **PASS.** The spike, portable fixture, validator, contract, ADR 0003 and compact evidence are committed; `python3 -I tools/gates/m0_05.py --package artifacts/M0/M0.05` exits 0.

### M0.06 — Lock the contracts and declare the first gate

**Owners and entry** A/B/C after M0.01–05 have results or an explicit paging disposition. Use the measured operator/fixture contracts and the RFC §14 ownership rules.

**Files and interface** Extend `include/edgellm/backend/abi.h`, define the C++20 `Result<T>` contract in `include/edgellm/types.hpp`, and add `docs/adr/{0004-execution-ownership,0005-memory-and-capabilities,0006-benchmark}.md`, `configs/gates/v0.1.json`, `tools/gates/validate.py` and `tests/conformance/gate_contract.py`. The catalog maps each WP to prerequisites, owner, acceptance ID, evidence directory and applicable release profiles.

- [x] Compile a typed C11 descriptor prefix and smoke-test a C++ `Result<void>` failure. Add a dry-run catalog test with a missing required hardware receipt, a duplicate acceptance ID and a dense candidate with a documented C paging decision. Assert that only the last case can qualify once all its mandatory receipts pass. — **PASS**. `T-M0-06.abi_c11`, `T-M0-06.abi_cpp`, `T-M0-06.catalog` and `T-M0-06.contract` pass; see [abi-c11.log](../../../artifacts/M0/M0.06/abi-c11.log), [abi-cpp.log](../../../artifacts/M0/M0.06/abi-cpp.log), [catalog.log](../../../artifacts/M0/M0.06/catalog.log) and [gate-contract.log](../../../artifacts/M0/M0.06/gate-contract.log).
- [x] Run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-06'`. An incomplete catalog or validator that treats an unexecuted required test as passing must fail. — **PASS**. Canonical Linux ARM64 CI run [47504034792](https://github.com/skg7on/EdgeLLM/actions/runs/47504034792) (`pull_request`) and the pre-PR `workflow_dispatch` run [47503536162](https://github.com/skg7on/EdgeLLM/actions/runs/47503536162) both report 5/5 tests passed on the virtualized `ubuntu-24.04-arm` runner; see [linux-arm64-ci.md](../../../artifacts/M0/M0.06/linux-arm64-ci.md).
- [x] Specify internal fixed-width status values, version/size headers, handle owner/kind and tentative typed descriptors for estimate, prepare, submit, poll, result and release. Define a mock event script for pending → completed success/error. Record which changes M2 owns and which public fields M6 freezes. — **PASS**. ADR 0004 records the handle, descriptor and transaction rules plus the M2/M6 split; `T-M0-06.mock_events` passes; see [mock-events.log](../../../artifacts/M0/M0.06/mock-events.log).
- [x] Document cursor/frontier examples, lease ownership across submit/reject/fence/loss, charged resident versus incremental peak/slots and per-device plus per-model negotiation. Link the MLX strategy, trust boundaries and benchmark policy to their measured M0 evidence. — **PASS**. ADRs [0004](../../adr/0004-execution-ownership.md), [0005](../../adr/0005-memory-and-capabilities.md) and [0006](../../adr/0006-benchmark.md) record the cursor, ledger, negotiation and benchmark contracts.
- [x] Validate all 48 work-package definitions and predecessor edges in the catalog. For M0 qualification, evaluate only the M0 evidence rows. Rerun T-M0-06, build its C/C++ consumers on both OSs and regenerate `artifacts/M0/gate.json` from per-package rows. Each required row must resolve to an actual log on the declared target. — **PASS**. The catalog validates 48 packages; the rollup reports `decision: PASS` with 38 rows in [artifacts/M0/gate.json](../../../artifacts/M0/gate.json); see [fixtures.log](../../../artifacts/M0/M0.06/fixtures.log) and [catalog.log](../../../artifacts/M0/M0.06/catalog.log).
- [x] Commit the draft contracts, ADRs and catalog. Save the validator report and gate inputs under `artifacts/M0/M0.06/`. — **PASS**. The validator report and gate inputs are in [validator-report.txt](../../../artifacts/M0/M0.06/validator-report.txt) and [gate-inputs.json](../../../artifacts/M0/M0.06/gate-inputs.json).

## Gate and handoff

M1 receives the native build, operator/fence matrix, model and tokenizer locks, tiny fixture, real oracle slices, fixed tolerances and benchmark digests. M2 also receives the internal ABI and execution/ledger contracts. M4 receives the A/B/C decision. M0 can qualify with route C when its required build, model, native smoke and benchmark evidence pass. If the Mac run is missing, keep those rows `NOT_RUN` and continue eligible portable work. [M1 plan](M1-native-inference.md) · [M2 plan](M2-engine-memory.md) · [M4 plan](M4-paged-radix.md)
