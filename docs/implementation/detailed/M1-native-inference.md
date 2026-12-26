# M1 · Native single-request inference implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Generate from text and token IDs on Apple M5 using the pinned 4-bit Qwen2.5-1.5B-Instruct and Qwen3-4B checkpoints. Qualify each model independently against its oracle, dense KV budget and installed command.

**Architecture** A portable model recipe and checked manifest feed an independent tiny CPU decoder and a native MLX decoder. The MLX path returns owned candidate cache roots and selected logits. A single-request driver commits a completed step and streams the sampled token. M2 reuses these components behind the engine.

**Tech stack** C++20, the M0-locked JSON/tokenizer dependencies, safetensors, CMake/CTest, native MLX C++ and offline MLX-LM fixtures. Weeks 2–4, with A on loader/API, B on MLX and C on parity.

**Spec** [Plan index](README.md) · [Milestone outline](../high-level/M1-native-inference.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design)

## Global constraints

- M0.01–04 supply the pinned build, actual operator/completion matrix, model and tokenizer locks, dtype tolerances, top-1 margins and comparison profiles. Use the M0.06 ownership contract as it becomes available.
- Keep the model recipe, loader validation, sampling policy and token cursor independent of MLX. MLX owns its arrays, stream, cache roots and synchronization. The CPU reference uses small bounded tensors.
- Count model load staging, old and new arrays during growth, scratch and retained roots against the local application cap. Record measured process footprint separately. Support FP16/BF16 KV only for combinations verified in M0.
- Start with B=1, single device/model and full causal attention. Return a typed error for unsupported architecture, position semantics, quantization or tokenizer. Admit 2K–16K contexts only within the selected model and measured budget.

## Review focus

| Failure to catch | Owning test |
|---|---|
| An explicit head dimension or tied output projection is inferred incorrectly | T-M1-01 projection shapes, T-M1-07 real Qwen2.5 and separate Qwen3 fixtures |
| A late shard error leaves model storage charged or exposes partially loaded weights | T-M1-02 failure and 20 load/unload cycles |
| One shared bug in GQA head mapping or the causal offset survives end-to-end token checks | T-M1-03 analytic rows, T-M1-04 layer comparison |
| Failed cache growth or replay commits an unprocessed token or emits twice | T-M1-05 boundary cursor and rollback |
| Invalid completion mutates the dense cache before cursor validation fails | T-M1-05 dense regression before wiring in M1.06 |
| A stop string or multibyte character crosses token boundaries, or seeded outputs depend on scheduling order | T-M1-06 streaming and sampler fixtures |

## File map

| Proposed paths | Boundary |
|---|---|
| `include/edgellm/types.hpp`, `src/model/{spec,registry}.cpp`, `src/weights/{manifest,safetensors,loader,weight_manifest}.cpp` | Portable types, recipe, tensor inventory, validated shard ranges |
| `backends/cpu_ref/{tensor,ops,decoder}.cpp`, `tools/oracle/compare.py` | Independent scalar reference and layer-by-layer comparison |
| `backends/mlx/model/{weights,qwen2,qwen3,linear,attention,decoder}.cpp`, `backends/mlx/runtime/context.cpp` | Packed weight binding, recipe-specific operations, evaluated roots |
| `backends/mlx/cache/dense_cache.cpp`, `src/state/sequence_cursor.cpp` | Physical cache storage and portable committed/output progress |
| `src/tokenizer/{adapter,stream_decoder}.cpp`, `src/sampling/reference.cpp`, `apps/cli/main.cpp` | Token/text input, exact sampling policy, renderer and native CLI |

### M1.01 — Validate the recipe before allocating weights

**Owner and entry** A after M0.01/03. Read the locked config and tensor inventories for the tiny fixture, Qwen2.5 and Qwen3.

**Files and interface** Extend `include/edgellm/types.hpp`. Create `src/model/{spec.hpp,spec.cpp,registry.cpp}`, `src/weights/{manifest.hpp,manifest.cpp}` and `tests/unit/model_spec.cpp`. Produce `Result<ModelSpec> parse_model_spec(std::string_view config, const Limits&)` and `Result<WeightManifest> validate_inventory(const ModelSpec&, const TensorIndex&)`. The error includes status and field/tensor name.

- [x] Add a schema-only fixture with `hidden=64, Hq=6, Hkv=2, D=16`. Assert logical Q/K/O projection shapes of `[96,64]`, `[32,64]`, `[64,96]`. Test a declared tied lm-head, an untied missing head, duplicate names, `Hq % Hkv != 0`, unknown RoPE scaling, unsupported sliding attention, extreme dimensions and an invalid context. — **PASS** `T-M1-01.model_spec` asserts the logical and packed layouts (`q_proj_logical [96,64]`, `k/v_proj_logical [32,64]`, `o_proj_logical [64,96]`, packed `q_proj_physical [96,8]`, `o_proj_physical [64,12]`) and the tied-output identity recorded in `artifacts/M1/M1.01/layouts.json`.
- [x] Run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-01'`. A parser that derives D unconditionally, ignores an unknown variant or multiplies before checking bounds must fail a named case. — **PASS** All five `T-M1-01` cases (types, json, digest, model_spec, dependency) pass on `macos-arm64-debug`; see `artifacts/M1/M1.01/README.md` and `artifacts/M1/M1.01/gate.json`. The PR-triggered Linux ARM64 workflow passes all four presets; see `artifacts/M1/M1.01/linux-arm64-ci.md`.
- [x] Implement fixed-width `TokenId`/IDs, the M0 `Result<T>` and checked shape/byte arithmetic. Limit config bytes, lengths and nesting before constructing large containers. Resolve the explicit model type, head dimension, GQA division, norm epsilon, rotary parameters, biases, tie semantics, special IDs, dtype and model context limit. — **PASS** Bounded parsing and checked arithmetic are covered by `T-M1-01.json` (depth, string and byte limits) and the typed cases in `artifacts/M1/M1.01/rejection_matrix.json`.
- [x] Derive required and optional named tensors for each recipe. Validate packed storage shape, scale/bias shape/dtype and quantization group against the M0 manifest independently of logical projection shapes. A tied language-model head refers to the verified embedding identity. Canonically digest the semantic manifest, independent of JSON field order. — **PASS** The C++ core reproduces the M0.03 `config_sha256` and `inventory_sha256` for the three locked manifests `fixtures/manifests/{tiny-gqa,qwen2.5-1.5b-instruct,qwen3-4b}.json`; digest parity is recorded in `artifacts/M1/M1.01/digests.json`.
- [x] Rebuild and rerun T-M1-01. Expect the schema contract used by both backends to preserve identity under key-order permutations and produce a new digest for position or quantization changes. M1.03–04 verify its actual consumption by each decoder. — **PASS** Re-running `T-M1-01` preserves the digest under key-order permutation and changes it for position or quantization mutations, as recorded in `artifacts/M1/M1.01/digests.json`.
- [x] Commit schema, tests and mapping decisions. Save the digest and rejection matrix under `artifacts/M1/M1.01/`. — **PASS** The schema, tests and mapping decisions are committed; layouts, digest parity, the rejection matrix and the gate roll-up are in `artifacts/M1/M1.01/`.

### M1.02 — Validate shards and load packed weights transactionally

**Owners and entry** A/B after M1.01. Use M0's verified shard hashes, pack layout, materialization overhead and license-aware acquisition instructions.

**Files and interface** Create `src/weights/{safetensors,loader,weight_manifest}.cpp`, `src/state/local_budget.hpp`, `backends/mlx/model/weights.cpp`, `tests/unit/safetensors.cpp` and `tests/integration/weight_load.cpp`. Produce `Result<ValidatedCheckpoint> open_checkpoint(const ModelRoot&, const WeightManifest&, const ReaderLimits&)` and backend-local `Result<MlxWeights> load_weights(const ValidatedCheckpoint&, LocalBudget&)`. The single-request byte budget remains available for dense KV growth. A validated range contains shard identity, data-relative offset, length, shape and dtype.

- [ ] Test a tiny two-shard manifest with a tied output. Require one physical charge for the alias, exact packed codes/scales/biases, and `live_models == 0` after an injected failure while materializing shard two. Include truncated/header-over-cap input, out-of-range or overlapping spans, duplicate names, inconsistent byte size, bad hash, unknown group layout and a model-root escape.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-02'`. The red test must identify the rejected shard/range or the leaked first-shard charge.
- [ ] Read the 8-byte little-endian header length with checked range arithmetic. Bound the JSON header before reading it, verify tensor extents against the data section and check intervals in offset order irrespective of JSON key order. Validate the shard index against the manifest. Resolve paths beneath the model root and use the verified open file for subsequent reads. Represent a tied tensor in the model mapping. [Safetensors format](https://github.com/huggingface/safetensors#format)
- [ ] Verify the locked hashes at install/load per the declared policy. Stage one shard at a time, reserve for live weights plus staging and MLX materialization, and bind the original packed tensors. Keep model publication atomic. On error, drain outstanding work, release owned arrays, and report a typed error with the current stage.
- [ ] Rerun T-M1-02 and the portable parser cases on Linux. Expect malformed input to reject before publication and the selected unpacked scalar and native quantized matmul to match M0. Repeat load/unload 20 times and record charged live bytes, peak, allocator cache and footprint after drain.
- [ ] Commit the loader, guards and fault fixture. Save the tensor mapping and peak/cycle data under `artifacts/M1/M1.02/`.

### M1.03 — Build an independent tiny numerical reference

**Owner and entry** C after M1.01. This package can proceed alongside the real-weight loader using M0's small fixture.

**Files and interface** Create the CPU reference files in the map, `tests/golden/cpu_decoder.cpp`, `tests/unit/attention_reference.cpp` and `tools/oracle/compare.py`. Produce `Result<RefStep> reference_forward(const ModelSpec&, const TinyWeights&, const RefPast&, std::span<const TokenId>)`. `RefStep` owns per-layer K/V and requested diagnostic rows with explicit axes.

- [ ] With four query heads, two KV heads, two causal keys and zero attention scores, give the KV heads value sequences `[1,3]` and `[10,14]`. Assert that the final query has outputs `[2,2,12,12]`. At the first query assert `[1,1,10,10]`. Test nonzero absolute RoPE positions, padded query rows and an affine packed scalar with nonzero bias.
- [ ] Run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-03'`. The first incorrect intermediate must name layer, boundary, head and position.
- [ ] Implement bounded FP32 embedding, linear/scalar affine unpack, RMSNorm, recipe-selected Q/K norm, rotary Q/K, attention with stable softmax, residual projections, SwiGLU and final logits. Map query head to `hq / (Hq/Hkv)`. Use only valid keys through the absolute query position. Return finite zero for an unused all-masked padding row and discard it.
- [ ] Compare selected tensors against the independent pinned MLX-LM exports. For each element evaluate `abs(actual-ref) <= atol + rtol*abs(ref)` using the locked tensor/dtype tolerances, and record maximum absolute/relative error, RMS and top-k agreement. Classify exact greedy cases using the predeclared top-1 margin. Diagnose near ties from the logits.
- [ ] Rerun T-M1-03 on CPU from cold prefill through the first decoded steps. Expect stable-margin tokens, slices and cache lengths to agree, with a first-divergence report on a deliberately perturbed reference.
- [ ] Commit the independent operators and comparator. Save the layer report and manifest digests under `artifacts/M1/M1.03/`.

### M1.04 — Lower the dense Qwen2.5 forward pass to MLX

**Owner and entry** B after M1.01–02. Bring up against M0 goldens and use M1.03 as an independent diagnostic when available.

**Files and interface** Create `backends/mlx/model/{qwen2,linear,attention,decoder}.cpp`, `backends/mlx/runtime/context.cpp` and `tests/golden/mlx_decoder.cpp`. Produce backend-local `Result<MlxStep> forward_dense(const MlxModel&, const MlxPast&, const StepInput&)`. `StepInput` owns the input IDs, prior KV length and selected row indices. `MlxStep` retains candidate K/V roots plus selected logits. A test-owned past can feed a second call before M1.05 supplies the growth policy.

- [x] Run a tiny full prompt, a split prompt and Q=1 with prior keys. Require the last unpadded logits row, embedding, rotated Q/K, residual and cache slices to match the frozen fixtures. An intermediate step with no selected rows must still produce valid K/V.
- [x] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-04'`. Diagnose the first differing boundary, including logical weight orientation, head mapping and absolute position.
- [x] Bind validated weights to the Qwen2.5 recipe. Lower embedding → pre-norm → Q/K/V projections → recipe-selected Q/K norms → absolute-position RoPE → causal GQA → output projection/residual → pre-norm/SwiGLU/down projection/residual → final norm/head. Use native quantized matmul on packed weights wherever the manifest declares it.
- [x] At the attention boundary use Q `[B,Hq,Q,D]`, K/V `[B,Hkv,K,D]` and mask query j to keys at positions ≤ `prior_kv+j`. Keep padded capacity outside the mask. Form only requested vocabulary rows and retain all candidate cache roots. Materialize roots together on the M0 device owner, then use its validated completion mechanism.
- [x] Rerun T-M1-04 for the tiny model and locked real Qwen2.5. Split suitable prompts after 1, 17 and 128 tokens. Expect split/full logits and cache slices to match the locked tolerances and unsupported dtypes to reject. Inspect a trace for per-layer host reads or full-model dequantization.
- [x] Commit the native forward path and parity tests. Place real-model layers, selected device paths and trace reference in `artifacts/M1/M1.04/`.

### M1.05 — Append dense KV and commit the token cursor

**Owners and entry** B/A after M1.04. Consume the evaluated candidate roots, verified completion boundary, context limit and application cap.

**Files and interface** Create `backends/mlx/cache/dense_cache.cpp`, `src/state/sequence_cursor.cpp` and `tests/integration/dense_cache.cpp`. Produce `Result<DenseAppend> reserve_append(DenseCache&, uint32_t prior_kv, uint32_t query_count, LocalBudget&)` and `Result<void> commit_step(Sequence&, DenseAppend&&, const CompletedStep&)`. A reservation holds old/candidate storage and a private write range. Only the owner publishes a completed step.

- [ ] Feed a five-token prompt as 2/2/1. Assert the successive `(committed_kv,history_len,emitted)` values `(2,5,0), (4,5,0), (5,6,1)`. The next decode consumes position 5 and yields `(6,7,2)`. Inject a failed growth and delayed completion. Previously visible tokens must appear once and old roots must remain live through the fence.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-05'`. An eager cursor advance or early release must fail before comparing final tokens.
- [ ] Separate allocated capacity, reserved write extent and committed prefix. Select a bounded growth step based on M0 copy measurements, clamp to max context and reserve simultaneous old/new arrays plus copy scratch before allocation. Use subtraction/checked products for `prior_kv + query_count` and byte limits. Record bytes moved for every resize.
- [ ] Keep immutable history, committed KV and emitted count distinct. Commit processed inputs only after synchronization and validation. Sample on the final prompt/replay frontier or decode step. Preserve old state on rejected append when verified intact, otherwise mark KV invalid and replay known history without emitting previous tokens. Suppress further model calls after EOS or max output.
- [ ] Rerun T-M1-05 at lengths 0/1/15/16/17/127/128/129, one-token and uneven chunks. Exercise exact-cap and one-byte-under-cap growth, forced failure and partial last capacity. Expect masked logits parity, bounded reservations and no extra step for terminal requests.
- [ ] Commit storage policy and cursor tests. Save cursor traces, peak charges and copy measurements under `artifacts/M1/M1.05/`. M2.03–04 replace the single-request reservation owner with the engine-wide transaction and ledger.

### M1.06 — Expose token-ID generation, sampling and streaming

**Owners and entry** A/C after M1.01/05. Start with the mandatory token-ID path. Enable a tokenizer/template only after it passes the M0 fixtures.

**Files and interface** Extend `backends/mlx/cache/dense_cache.{hpp,cpp}`, `src/state/sequence_cursor.{hpp,cpp}` and `tests/integration/dense_cache.cpp` for atomic commit. Create the tokenizer/sampling files in the map, `tests/unit/sampler.cpp`, `tests/golden/tokenizer.cpp` and `tests/integration/cli.cpp`. Extend `apps/cli/main.cpp`. Produce `Result<TokenId> sample(std::span<const float>, const SamplingOptions&, RequestRng&)` and `edgellm generate --model <local-dir> --tokens '[1,2,3]' --max-new-tokens 2 --greedy`. The CLI writes token events or rendered text to stdout and stats/errors to stderr.

- [x] Extend `T-M1-05.dense` before adding its first real caller. Reject mismatched prior cursor, query count versus reserved range, and invalid candidate shapes or KV dtypes. After each rejection compare live roots, committed count, sequence cursor and budget to the initial state. Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-05[.]dense$'` and capture the failure.
- [x] Give `DenseConfig` explicit FP16/BF16 identity and validate dimensions and initial/context capacity before allocation. At `commit_step`, prevalidate both sides of the transaction and publish cache and cursor only after the fence and validation. Rerun the dense gate and cover both failure rollback and successful publication. Preserve the M1.05 evidence as historical. [Deferred findings](../../../artifacts/M1/M1.05/README.md#deferred-findings-for-m106)
- [x] For logits `[2,2,1]` assert greedy token 0. Interleave two seeded requests and assert each matches its solo sequence. Split both a UTF-8 character and a stop string across tokens. With max-new=0 assert zero forward calls, zero emitted tokens and a successful terminal status.
- [x] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06'`. The test should expose the missing token-ID entry point, unstable tie or premature text flush.
- [x] Validate input bytes, array length, token IDs, prompt context and output caps before loading request state. Apply explicit model BOS policy to an empty prompt, otherwise reject. For n>0 outputs, a prompt of p tokens needs at most p+n−1 processed positions. Test p=16 at a 16-position model cap with n=1 (legal) and n=2 (reject under the proposed upfront context policy). Keep this semantic check separate from physical memory admission.
- [x] Implement `--prompt` for the verified tiny byte tokenizer and template. Reject unrecognized text configurations. Plain `--tokens` bypasses the tokenizer. [M1.06 evidence](../../../artifacts/M1/M1.06/README.md) leaves real BPE support to M1.09 and M1.10.
- [x] Specify greedy ties by lowest ID. For stochastic sampling validate finite positive temperature, top-k bounds and `0 < top_p <= 1`. Implement temperature → stable top-k → normalized probabilities → smallest prefix reaching top-p → renormalize → request-local RNG draw. Define NaN/+infinity and all-masked rows as errors and allow masked negative infinity alongside finite logits. Publish the chosen RNG/seed mapping with reproducible test vectors. Transfer only the selected row for this reference sampler.
- [x] Retain incomplete UTF-8 and the longest suffix that could begin a stop string until it is resolved. The proposed policy preserves the entire terminal token in history and the token-ID stream. Text ends immediately before the matched stop string and suppresses EOS special text. Lock the tokenizer's end-of-stream handling for incomplete bytes to its reference fixture. Test overlapping stops, cancellation and typed error exit codes.
- [x] Rerun T-M1-06. Require exact token/text fixture parity for each advertised tokenizer, bounded output, expected EOS/length, deterministic sampling per seed and top-p frequency sanity on synthetic logits. Smoke-test the token-ID CLI from the install prefix with Python absent.
- [x] Commit the entry point, policy and golden cases. Save CLI transcripts, sampler vectors and tokenizer support rows under `artifacts/M1/M1.06/`.

### M1.07 — Qualify real-model Qwen2.5 and measure the batch-1 gap

**Owners and entry** B/C after M1.04–06. Use the locked workload, weights, sampling policy and thermal protocol from M0.04. Before tuning, capture the nominated SKU/RAM and freeze the embedded product limits with the release owner under ADR 0006.

**Files and interface** Add `tests/perf/native_baseline.py` and `tools/bench/run_native.py`. Extend `docs/model-support.md`. The native runner consumes the same profiles as `run_reference.py` and emits the same per-run schema plus actual kernel path and measured peak.

- [ ] Run the installed Qwen2.5-1.5B CLI against the pinned real checkpoint and compare full and chunked prefill, selected logits, first decode steps and output streams to the locked oracle. Exercise token-ID and supported rendered text paths. Give the comparison helper synthetic ratios 0.89 and 0.91 and assert that only 0.91 meets the 0.90 threshold. Require a different KV dtype or cache regime to reject the pair.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-07'`. Expect a failed real-checkpoint parity assertion or rejected/missing benchmark pair before the corresponding integration is in place.
- [ ] Configure/build `macos-arm64-release`. Capture the [MLX-LM reference](../../building.md#qwen25-reference-benchmark) and native samples on the same device under matched M0 conditions. Compare the two JSON files with `.venv/bin/python tools/bench/run_native.py --native "$native" --reference "$reference"`. Separate cold load, first compile, warm prefill and steady decode. Record medians, spread, memory, native kernel selection and host waits.
- [ ] Rerun T-M1-07. Divide native prefill throughput by reference prefill throughput and repeat for decode. Each ratio has a proposed target of ≥0.90 on each nominated configuration. Preserve shortfalls, name the limiting stage and pass corrective work to M5. Model correctness and memory rows have their own evidence.
- [ ] Commit the verified recipe, support rows and runner. Store raw runs, first-divergence reports, sample counts, ratios and exceptions under `artifacts/M1/M1.07/`.

The real Qwen3 case moves to M1.10. Keep the M1.07 synthetic result and the [real BF16 decode failure](../../../artifacts/M1/M1.07/README.md) as distinct regression inputs.

### M1.08 — Native MLX GPU trace

[Issue #70](https://github.com/skg7on/EdgeLLM/issues/70) and [T-M1-08.trace](../../../artifacts/M1/M1.08/README.md) cover packed projection kernel attribution on the tiny model. Preserve this ID and its existing evidence.

### M1.09 — Native Qwen2.5 text generation

**Owners** A/B/C. [Issue #92](https://github.com/skg7on/EdgeLLM/issues/92) depends on M0.03, M1.02, M1.06 and M1.07. Apply [ADR 0007](../../adr/0007-native-qwen-text.md) to the locked Qwen2.5-1.5B-Instruct affine 4-bit checkpoint with FP16 scales, biases and KV. See the [implementation steps](../../superpowers/plans/2026-12-13-native-qwen-cli.md).

- [ ] Register `T-M1-09.resolve`, `T-M1-09.tokenizer`, `T-M1-09.native` and `T-M1-09.installed`. Capture today's failure on the unmodified snapshot and the unsupported architecture with a staged manifest. Both must disappear without changing the snapshot.
- [ ] Resolve the lock by verified content, including under a renamed directory with a trailing slash. Reject unknown, ambiguous or mismatched recipes and corrupt shards before generation. Preserve the tiny layout and token-only bypass.
- [ ] Compare the C++ chat template, NFC, pretokenization, BPE, added tokens and incremental rendering with the [M0.03 oracle](../../model-support.md#qwen-profiles). Cover empty and multilingual input, whitespace, special literals, split UTF-8, overlapping stops and final flush.
- [ ] Bind the native decoder to the installed CLI. Validate Q/K/V biases, selected logits, dense roots and generated IDs for full and each supported split prefill, then decode. Verify the shared acceptance cases below. Save the direct control and `gate.json` under `artifacts/M1/M1.09/`.

### M1.10 — Native Qwen3-4B inference and text generation

**Owners** A/B/C. [Issue #93](https://github.com/skg7on/EdgeLLM/issues/93) depends on M0.03, M1.07 and M1.09. Reproduce the numerical failure in parallel with M1.09. Reuse its verified resolver and CLI contract with the **Qwen3** lock and independent capacity measurements. Qwen3-8B remains unsupported.

- [ ] Register `T-M1-10.tokenizer`, `T-M1-10.bf16`, `T-M1-10.native` and `T-M1-10.installed`. Reproduce the first divergent decode step with the real 4-bit checkpoint. Record the input digest, position, prior KV, top candidates, margin and reference version. A passing synthetic fixture cannot close this case.
- [ ] Verify 36 layers, 32 query and 8 KV heads, explicit head dimension 128, tied output and per-head Q/K RMSNorm before split-half RoPE. Keep scales, affine biases and KV in BF16. Use fixed reference inputs at each decode step to locate the first numerical difference, then rerun free greedy decoding including the near-tie. Require exact generated IDs and unchanged M0.03 tolerances for logits and KV. Keep the row `FAIL` while divergence persists.
- [ ] Match the Qwen3 template with thinking off by default and both explicit template variants in the oracle tests. Verify special IDs and the shared acceptance cases. Save the independent capacity row, divergence report, direct control and `gate.json` under `artifacts/M1/M1.10/`.

### Native CLI acceptance

These are **planned acceptance commands**. Point each variable at the corresponding [locked snapshot](../../model-support.md#qwen25-15b-instruct-and-qwen3-4b). Use a clean installation on Apple silicon, an unrelated working directory, read-only snapshots and no checkout, network, Python or helper executable. Use the same inputs in M2.06 and M7.05.

```sh
edgellm generate --model "$QWEN25_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text
edgellm generate --model "$QWEN3_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text
```

- [ ] Require exit zero, streamed UTF-8 on stdout and diagnostics only on stderr. Verify the default matches explicit `--greedy` and compare against the pinned oracle through EOS or 256 emitted IDs. Run the same prompt without `--text` and replay the exact templated input IDs via `--tokens`. Compare IDs, bytes and finish reason. Verify the selected MLX model and each layer's committed KV dtype from actual roots. Reject a CPU or mock substitution.
- [ ] Check zero output, EOS, stop strings, cancellation and the `p+n−1` context boundary. Exercise a dense growth step and reject one byte below the combined load or growth reservation without partial publication. Separate modeled bytes, MLX peaks and process footprint.
- [ ] Run each registered suite with `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-09[.]'` and the corresponding `^T-M1-10[.]` filter. Repeat installation on Release. Record each case, revision, target, locks, invocation and comparison digest. Missing hardware or checkpoint evidence is `NOT_RUN`. Keep raw prompts and tokens out of ordinary logs.

## Gate and handoff

The [existing M1 rollup](../../../artifacts/M1/gate.json) covers M1.01–08. Preserve its history. For the next candidate require T-M1-09 for Qwen2.5 and T-M1-10 for Qwen3-4B. Report each model separately. The two-model scope requires both. Use the installed binary for real-model evidence. Include a `gate.json` per package and the model-specific checks in the next `artifacts/M1/gate.json`. Retain measured throughput misses for M5. [M2.06](M2-engine-memory.md#m206--arm64-portability-and-embedding-api) consumes the verified direct controls and fence contract. M3 and M5 retain the original batch-1 comparison cohort.
