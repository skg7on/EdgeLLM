# M7 · Release qualification and delivery implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Qualify a reproducible native v0.1 candidate and present a release decision backed by evidence for each supported profile.

**Architecture** Bind each qualification run to the candidate, hardware, installed package and frozen benchmark inputs. Keep measured results immutable and record approval decisions separately. Run stress and benchmarks in distinct device windows so one cannot distort the other.

**Tech stack** C++20 runtime, native ARM64 macOS MLX/Metal, ARM64 Linux CPU-ref/mock, CMake/CTest, offline validation scripts, JSON/JSONL and artifact digests.

**Spec** Per-candidate and per-profile qualification. [Milestone outline](../high-level/M7-release-qualification.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Plan index](README.md)

## Global constraints

- Start profile qualification with the required upstream evidence in RFC §14.8. The embedded profile needs M1/M2 and batch-1 M5. Serving adds M3 and concurrent M5. Paged serving adds M4 and paged M5. External SDK and speculation each use their own capability gates. Preserve precision, context, isolation, cache policy and output semantics.
- Use the same configure/build/test preset name within each target, producing `build/<preset>`. Configure with `cmake --preset "$P"`, build with `cmake --build --preset "$P"`. The command `check N` below means this shell function using a two-digit suffix.

```sh
check() {
  ctest --preset "$P" --no-tests=error --output-on-failure -R "^T-M7-${1}([.]|$)"
}
```

- Default first test to `P=linux-arm64-debug`. Repeat target gates on the explicit presets below. Register each named test before its first run. Host-side qualification tools may use Python. Installed runtime and consumer tests must work without it.
- Store evidence under `artifacts/M7/M7.yy/` for each WP. Record actual commit/locks, target, timestamps, seed, command, raw inputs, observed results and hashes. Required tests need PASS. Unavailable hardware is NOT_RUN. N/A requires an optional capability and reason.
- Preserve M2 owner, ledger and fence invariants, including cancellation, late completion, epochs and RequestKey{slot,generation}. Protect prompt contents and token IDs in ordinary traces. Restrict golden fixture inputs to license-reviewed test data.

## Review focus

| Failure mode | Observable behavior | Work package |
|---|---|---|
| Probe reports support for an unqualified model/layout pair | Reject the requested combination and expose selected path | M7.01 |
| Slow consumer or reload leaks private history or stale state | Emit a single terminal and isolate the next model generation | M7.02 |
| Process restarts hide a short run or delayed-fence leak | Require 24 hours, accounted restarts and comparable quiescent snapshots | M7.03 |
| P99 or goodput is computed from cherry-picked requests | Publish sample counts, request disposition and frozen SLO arithmetic | M7.04 |
| Toolchain or old install masks missing resources/plugins | Verify isolated consumer with relocated install and SDK-only build | M7.05 |

## File map

| Proposed files | Responsibility |
|---|---|
| `VERSION`, `CHANGELOG.md`, `configs/release/candidate.json`, `docs/support-matrix.md` | Candidate identity, support combinations and known limitations |
| `tools/release/{freeze,regression,decide}.py` | Join manifests with actual probe, aggregate regressions and evaluate release policy |
| `tools/bench/{soak,qualify}.py`, `configs/test_profiles/soak.json` | Time-bounded device qualification, frozen replay and reporting |
| `cmake/Install.cmake`, `packaging/verify_install.cmake`, `docs/operations.md` | Relocatable deployment, offline acceptance and operating instructions |
| `tests/release/{freeze,regression,soak,benchmark,decision}_test.py`, `tests/integration/package_consumer.cmake` | Candidate gate regression fixtures and isolated downstream smoke |

### M7.01 — Freeze release candidate and capability matrix

**Owners and dependencies** — A/B/C. Define limits before optimization and freeze the final candidate after its profile-specific predecessor gates.

**Files** — Candidate identity files in the map, `tools/release/freeze.py`, `tests/release/freeze_test.py`, `artifacts/M7/gate_manifest.json`.

**Interface** — Manifest contains candidate source hash, tree/lock digest, compiler/SDK/OS, model+tokenizer hashes and license decisions, compatible model/KV/weight formats, context, batch, backend/layout, tokenizer, server/spec flags, expected trace path and support level per row. Every gate row carries `id,required_for,status,evidence[],reason`.

- [ ] Register T-M7-01 with one dense-only model, a requested paged profile and an M4 manifest lacking a direct-addressing pass. Assert paged-stable is rejected, dense remains eligible, and a probe advertising paging as stable for this profile fails reconciliation.
- [ ] In the new versioned catalog include M1.08 trace attribution, M1.09 → `T-M1-09`, M1.10 → `T-M1-10` and the matching M2.06 and M7.05 rows below. Keep the historical 48-package M0 catalog and receipts immutable. Extend the candidate validator to enforce the new model rows. Test that dropping the Qwen2.5 row blocks a dense Mac candidate. Reject a two-model claim with missing or failing Qwen3 evidence. Verify that Qwen2.5 evidence cannot satisfy Qwen3 or vice versa.
- [ ] Give T-M7-01 a required absolute limit missing from `configs/release/limits.json`, then a mismatched limits digest. Reject both before qualification. A dense-only profile with valid interactive limits can omit service-rate and overload fields.
- [ ] Run `check 01`. Expect a missing validator or acceptance of the mismatched row.
- [ ] Freeze source, the selected versioned release gate catalog, `cmake/dependencies.lock.json`, model manifests under `fixtures/manifests/`, feature settings, M0 workload/SLO identity and separate product limits from ADR 0006. Freeze required versus optional evidence rows per profile. Add the new profile definitions in a versioned gate catalog while preserving historical M0 catalog receipts. Record candidate blockers, package/weight redistribution rules and ownership of performance deviations. Support levels are stable, experimental opt-in and unsupported. Pin defaults and test both explicit requests and defaults.
- [ ] Build in two clean checkouts per target using release presets. Compare frozen config, dependency digests, capabilities and golden outputs. Compare package hashes where claiming byte-reproducibility. Execute supported fixture combinations and capture actual selected path. Require typed rejection with reason for unsupported tuples.
- [ ] Run `check 01` with `P=macos-arm64-release` and `P=linux-arm64-release`. Expect clean builds, matching runtime/probe matrix and diagnosable rejection. Save matrix, clean build logs and lock inventory in `artifacts/M7/M7.01/`.
- [ ] Future commit checkpoint `test(release): freeze reproducible candidate and support matrix`. Record the digests of tested binaries, resources and defaults. Evidence-only changes may point to this candidate. A fix that changes its runtime payload creates a new candidate and must receive fresh affected qualification, including the full soak for a changed executable runtime.

### M7.02 — Correctness, security and fault regression

**Owners and dependencies** — C/A after M7.01 and access to the installed candidates or candidate builds.

**Files** — `tools/release/regression.py`, `tests/release/regression_test.py`, `tests/integration/release_privacy.cpp`, `configs/release/regression.json`.

**Interface** — Consume the frozen rows and prior acceptance IDs, produce a per-target suite report keyed by candidate hash, profile, suite, command, test count, failed IDs and evidence. Append SBOM/license inventory and reviewed findings with severity and disposition.

- [ ] Register T-M7-02 with a log capture using synthetic prompt text and known token sequence/private prefix key. Force slow-consumer cancel, late completion and model reload. Assert one terminal, new-model generation independent, no retained old plan/page leases after drain and no sensitive payload in default structured logs.
- [ ] Run `check 02`. Expect missing regression aggregation or failure to reject a seeded log containing the private value. Keep synthetic redaction sentinels in the test harness.
- [ ] Run existing unit/property/golden/integration/conformance suites via explicit labels. Require a nonempty result for every required label. Include dense/chunk/paged as advertised, greedy parity on tiny CPU and target MLX, cancellation, preemption/replay, safe shutdown timeout, sanitizer CPU/mock lifecycle and installed built-in conformance. Run external ABI conformance for the SDK profile.
- [ ] Exercise defensive rejection using fixture manifests for invalid model paths, oversized metadata/token counts, invalid sampling, queue overflow, invalid plugin path/table and slow streaming. Assert typed errors, budget/terminal invariants and no partial published state. For serving profiles, rerun M3.06 client conformance against the installed daemon and its qualified text recipe. Verify loopback, bounded streaming and disconnect. Document auth/TLS for external deployments.
- [ ] Generate dependency/SBOM and license inventory for pinned revisions, review known critical findings, record severity, affected config, owner and resolution. Verify experimental defaults off and debug logging explicit. Link failures to reproducing fixtures.
- [ ] Rebuild and run `check 02` on native macOS and Linux debug plus `linux-arm64-asan` (ASan/UBSan) and `linux-arm64-tsan` separately. Expect all mandatory suites for each target to pass, no unresolved critical correctness/security defect and explicit sanitizer scope. Save reports under `artifacts/M7/M7.02/`.
- [ ] Future commit checkpoint `test(release): enforce correctness privacy and fault regression gates`.

### M7.03 — Real hardware stress, memory pressure and soak

**Owners and dependencies** — B/C after M7.01, nominated M5 device and a frozen steady-state policy. Begin at candidate freeze.

**Files** — `tools/bench/soak.py`, `configs/test_profiles/soak.json`, `tests/release/soak_test.py`, `artifacts/M7/M7.03/soak.jsonl`.

**Interface** — JSONL samples include monotonic elapsed_ns, process generation, seq, phase, accepted/rejected/terminal counts, live requests/handles/pages/events, charged plus reserved incremental peak, budget cap, MLX active/cache/reserved or availability, separate native Metal bytes, process footprint, pressure, swap, thermal, errors and dropped records. Reference cap, warmup, snapshot cadence, tolerances and planned restart schedule by config digest.

- [ ] Register T-M7-03.validator using a synthetic 23h59m timeline, a crash followed by restart and an unfenced cancellation with live leases. Require each invalid timeline to fail. Include missing device ⇒ NOT_RUN. Never use validator fixture data to satisfy the hardware gate.
- [ ] Run `check 03` with validator only enabled in the debug test profile. Expect incomplete run accepted or missing validator. The target suite must register a separate hardware case in its release profile.
- [ ] Establish baseline after warmup and drain at the same loaded model and allocator/cache policy. Freeze post-warmup quiescent footprint envelope and growth tolerance in config before starting. Record comparison intervals, allowable documented pressure actions, hard ledger cap and live-count baseline.
- [ ] Run supervised churn on real M5 with bounded short/long traffic, joins/leaves, cancels, deadlines, stalled consumers, controlled model reload, internal-cap pressure and scheduled orderly process restart. Keep supervisor clock and accounting across generations. Assert readiness drops on drain/reload and unavailable execution, recovers only after verified load and safe initialization, and that reload counts both old and new working sets during coexistence. Test unresolved fences on mock with supervisor recovery. Sample every configured interval and after drains. Verify each accepted request terminal exactly once and account for rejections separately.
- [ ] Compare charge plus reserved peak against hard cap at every recorded ledger mutation. Track overdue leases across fences and quiescent live counts against baseline. Compare separate allocator/footprint samples across equivalent snapshots. Explain retained cache. Use mock fault evidence for device loss unless a supported controlled target method exists.
- [ ] Run `P=macos-arm64-release; check 03` with registered target case and CTest timeout above 24h plus setup/drain. Require **at least 86,400 measured seconds of workload** excluding warmup and restart downtime on one frozen candidate under supervision, with bounded scheduled restarts, zero crash/corruption/deadlock, no unexplained growth, honored budgets/pressure policy and complete accounting. A short run supplies diagnostic evidence only.
- [ ] Mark interrupted/failed soak with reason. For crash, corruption or deadlock fix the cause, freeze the new candidate and restart the full 24h. Rerun affected gates. Unavailable M5 gives NOT_RUN and HOLD. Save summary samples, supervisor events, quiescent comparison and run summary in `artifacts/M7/M7.03/`. Prune raw samples and the raw stream once summarized, recording the raw snapshot commit and reproduction commands so the raw data remains retrievable from git history.
- [ ] Future commit checkpoint `test(soak): qualify full-duration M5 resource and lifecycle behavior`.

### M7.04 — Final benchmark and resource qualification

**Owners and dependencies** — C/B after M7.01 and M5 for the selected profile. For serving, consume the M3.06 frozen product limits and client-event scorer. Run with exclusive device access.

**Files** — `tools/bench/qualify.py`, `tests/release/benchmark_test.py`, `configs/release/benchmark-matrix.json`, `artifacts/M7/M7.04/report.md`.

**Interface** — Per-run data joins baseline/candidate, workload hash, seed, accepted/rejected/cancelled counts, arrival/emission times, cache state, model/quant/KV identity, hardware/thermal conditions and wall interval. Output paired observations, comparison eligibility, sample count, median/spread, uncertainty, and metric-specific status.

- [ ] Register T-M7-04 with a synthetic 2 s multi-token workload. One completed request meets both SLOs, one misses the ITL threshold, one is rejected. Assert goodput=0.5 requests/s and dispositions=1 compliant, 1 missed, 1 rejected. Change the baseline KV dtype and require an ineligible comparison. Then supply valid timings from the previous native candidate and require rejection even when all model, workload and device fields match.
- [ ] Run `check 04`. M5's comparator can calculate the ratio, but the new release case must fail until it verifies the native candidate identity and required independent reviewer run.
- [ ] Run frozen model revisions/weights, KV dtype, token IDs, sampling, fixed output length and cache conditions against pinned MLX-LM on the same M5. Report available physical RAM tiers. Label cap simulations separately. Exercise B=1/2/4/8, 2K–16K as admitted, cold/warm conditions, stable dense and qualified paging. Record unavailable cells and causes. Any optional llama.cpp result gets its own format/quality disclosure.
- [ ] Measure cold load/compile separately. After warmup collect ≥10 independent measured B=1 runs, ≥5 concurrent trace replays and aim for ≥1,000 requests for P99 TTFT. Record actual counts and uncertainty. Flag undersampled tails. Alternate randomized A/B order where feasible. Link hardware trace to plan epoch, tracing overhead and dropped records.
- [ ] Compute TTFT from API arrival, ITLs from successive emitted tokens and TPOT for ≥2 outputs. Frozen goodput counts completed multi-token requests meeting TTFT and per-request nearest-rank P95 ITL thresholds divided by elapsed trace wall seconds. Account for rejects/cancels separately. Report prefill/decode throughput, tails, queue time, scheduler+metadata critical-path share, peak footprint, cache reuse and thermal state. Energy requires reliable measurement, otherwise N/A with reason.
- [ ] Run `P=macos-arm64-release; check 04` for full qualification. An independent reviewer reruns a representative profile. Expect schema-valid structured run summaries tied to this candidate, matched conditions and explained regressions. Separately score B=1 decode ≥1.00× MLX-LM and scheduler+metadata <10% on nominated configurations. Score the ≥1.15× shared-prefix ratio where the paged profile and matching reference apply. For serving run the absolute limits at the locked offered load and after overload, with eligibility, attainment and all dispositions reported. Publish matched vLLM Metal client results on the same Mac using the same scorer. Record unmatched comparisons as NOT_RUN with a reason. Record actual statuses and limits.
- [ ] Save structured CSV/JSONL summaries, uncertainty calculation, reviewer rerun and deviations in `artifacts/M7/M7.04/`; prune raw logs and record the raw snapshot commit. Future commit checkpoint `test(perf): verify frozen release benchmark evidence`.

### M7.05 — Packaging, SDK integration and deployment docs

**Owners and dependencies** — A/B after M2.06 and M7.02. Include the external plugin example when qualifying the public SDK profile.

**Files** — `cmake/Install.cmake`, `packaging/verify_install.cmake`, `tests/integration/package_consumer.cmake`, `examples/embedded/CMakeLists.txt`, `README.md`, `docs/operations.md`.

**Interface** — Per-platform archive and checksum manifest of install-relative paths, installed runtime, CLI, headers, CMake exports, required Apple resources, SBOM and notices. Serving profiles include the daemon. The external SDK profile includes the plugin example. Consumers use installed package config. Runtime uses offline, separately acquired hashed models.

- [ ] Register T-M7-05 with relocated archive and fresh consumer. Omit a required Apple library/metallib (or the installed Linux core archive) from a negative fixture. Require the smoke to fail even when the producer checkout exists on the machine.
- [ ] Run `check 05`. Expect missing package/config or unresolved runtime resource. A negative fixture accepted by the verifier must fail the test.
- [ ] Install from each release preset, stage allowed redistributable files, create package digests and verify every entry against the manifest. Scan binaries, RPATH/install names, CMake configs and metadata for producer absolute paths. Include notices. Keep checkpoint weights external.
- [ ] On clean native ARM64 systems install archive at a different prefix, remove access to producer tree, build directory, package registries and old installation. In a new consumer project build the embedding example against installed exports only. Build the M6 plugin in the external SDK profile. Run from an unrelated directory, offline after verified model acquisition, with Python absent from the runtime environment.
- [ ] Run `edgellm probe`, the pinned tiny token-ID and text goldens, the CPU-ref Linux demo, MLX macOS smoke and embedding consumer. Check that Linux rejects MLX-only profiles without fallback. Exercise trusted absolute-path plugin registration when shipping the external SDK. Execute the documented acquisition, checksum, budget, rollback and profiling examples.
- [ ] Repeat the [native CLI cases](M1-native-inference.md#native-cli-acceptance) as `T-M7-05.qwen25` and `T-M7-05.qwen3` using the relocated Mac package and unmodified external snapshots. Verify tokenizer and template identity, bundled MLX and Metal resources, selected engine path, IDs, rendered bytes and finish reason against the corresponding M1 and M2.06 records. Reject an altered tokenizer, wrong model lock or missing resource without reading the producer tree. A helper, smoke binary or tiny fixture cannot substitute.
- [ ] Require the Qwen2.5 row for every stable Mac profile. Require the Qwen3 row for Qwen3 and dual-model delivery. If Qwen3 is excluded, test its explicit rejection and publish the reason. Keep existing parity failures visible. A skipped required installation test holds release.
- [ ] Measure installed runtime package bytes without weights, cold and warm startup, idle/ready/peak footprint, and post-unload footprint and time to convergence using the frozen budgets. Include repeated load/unload cycles and measure on the lowest supported physical RAM tier. Gate the claimed capacity matrix on the same installed payload.
- [ ] Run `check 05` on `macos-arm64-release` and `linux-arm64-release`. Expect clean consumer lifecycle, golden output and no accidental dependency. Save package digests, compiler/link logs, dependency inventory and docs command transcript in `artifacts/M7/M7.05/`.
- [ ] Future commit checkpoint `build(release): verify relocatable offline runtime and SDK packages`.

### M7.06 — Release decision and follow-up

**Owners and dependencies** — A (release owner), B (target), C (validation) after M7.01–05 and upstream gate evidence.

**Files** — `tools/release/decide.py`, `tests/release/decision_test.py`, `docs/release/v0.1.md`, `docs/release/follow-up.md`, `artifacts/M7/gate.json`.

**Interface** — Decision record includes candidate/manifest digests, profile, PASS/HOLD decision, gate rows, approved measured performance deviations (metric ID, observed value, impact, rationale, named approver, date and corrective backlog), optional-feature dispositions and evidence index. Retain original measured statuses.

- [ ] Register T-M7-06 with the decision table below. Assert immutable input statuses and exact release eligibility.

| Fixture | Expected decision |
|---|---|
| Required correctness/ABI/memory/fence/soak/reproducibility or evidence integrity gate FAIL or NOT_RUN | HOLD even with performance approval |
| A comparison designated mandatory in the frozen profile is NOT_RUN | HOLD for that profile until the required evidence exists |
| Required gates pass and a measured target miss lacks owner approval | HOLD |
| Required gates pass and the owner approves a miss on a comparative target that permits exceptions | Eligible with documented deviation and original measured miss |
| Required absolute latency, capacity, recovery or footprint limit is unset, FAIL or NOT_RUN | HOLD for that profile |
| Optional paging lacks safety proof | Unsupported, dense eligible only if its required gates pass |

- [ ] Run `check 06`. Expect missing adjudicator or mistaken PASS when a required gate is unavailable.
- [ ] Validate the assembled rows against the versioned release catalog frozen in M7.01. Keep the M0 validator and catalog for historical reproduction. Verify raw artifacts, commands, build/profile identities and support dispositions. Compare the installed package's runtime payload digests to those used in the soak and benchmarks. A stale candidate or missing required benchmark evidence blocks release. When the equivalent concurrent baseline is unavailable, preserve `NOT_RUN` for its ratio. Apply the frozen profile's required/optional designation, report the limitation and withhold any claim of meeting the target.
- [ ] Record known limitations, rollback controls and owners of deferred work. Link M8 real-vendor SDK/device intake (quant, graph, memory, DMA, streams, import, conformance and measurements), M9 CPU optimization, M10 hybrid/MoE state and M11 distributed edge as follow-ups only.
- [ ] Run `check 06` on fixtures and the candidate manifest. Expect policy tests to pass and actual decision to reflect the evidence. Reviewers sign the release record. Tag v0.1 and publish packages/checksums, changelog, evidence index and benchmarks only on subsequent explicit release authorization.
- [ ] Save policy result, signed decision or HOLD reasons in `artifacts/M7/M7.06/`. Future commit checkpoint `docs(release): record candidate decision and follow-up ownership`.

## Gate and handoff

Deliver candidate identity, native build/package checksums, applicable platform and model matrix, independent downstream report, full soak, benchmark summary evidence, exception decisions and known limitations through `artifacts/M7/gate.json`. A passing validator on synthetic data proves only the validator. Actual device runs, release sign-off and publication are future execution steps.
