# M1.09 — Native Qwen2.5 text generation implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track each step with its checkbox.

**Goal** Run the [#92](https://github.com/skg7on/EdgeLLM/issues/92) command from a relocated installation against the unchanged Qwen2.5-1.5B-Instruct 4-bit snapshot. Deliver a reproducible FP16 direct result for engine parity.

**Architecture** The CLI resolves a local recipe and prepares owned IDs. A private Apple driver commits dense steps and returns IDs to the CLI renderer. The portable tiny fixture keeps its CPU path. M1.10 can reuse the resolver, text adapter, driver and install harness without inheriting this model's qualification.

**Tech stack** C++20, CMake/CTest, Apple silicon, MLX 0.30.5, offline MLX-LM 0.30.6. Linux ARM64 runs portable regressions.

**Spec** [Shared plan, Tasks 1–3](2026-12-13-native-qwen-cli.md) · [M1.09 and acceptance](../../implementation/detailed/M1-native-inference.md#m109--native-qwen25-text-generation) · [ADR 0007](../../adr/0007-native-qwen-text.md) · [Qwen2.5 lock](../../../fixtures/manifests/qwen2.5-1.5b-instruct.json)

## Global constraints

- Start from M0.03, M1.02, M1.06 and M1.07 in an isolated worktree. Runtime owns Tasks 2–3, backend owns Tasks 4–5 and validation owns Tasks 1 and 6–7. Commit tests with each change. Keep all checkboxes open until their evidence exists.
- One device, model and sequence. Preserve packed affine uint32 weights, 4 bits, groups of 64, FP16 scales, affine biases and KV. Follow [execution ownership](../../adr/0004-execution-ownership.md) and [memory accounting](../../adr/0005-memory-and-capabilities.md). No engine routing, paging, public ABI changes or Qwen3 enablement here.
- Use only project-authored fixtures. Keep checkpoints, raw captures and any private input outside Git. The installed process gets the package and the original read-only model directory. It must work offline without Python, a separately supplied manifest, a source tree or any helper process.

## Review focus

| Failure to expose | Required observation | Task |
|---|---|---|
| Renaming a valid snapshot or adding a conflicting manifest changes routing | Identity survives renaming. Conflict fails before forward. | 1–2 |
| A modified template still works with `--tokens --text` | Reject all text-dependent modes. Plain ID input/output opens no tokenizer files. | 3 |
| A terminal token contains a split stop or EOS | Retain its ID exactly once and hide the stop and EOS bytes. | 3–4 |
| Loading weights and growing KV each get the full budget | Reject the combined peak minus one byte and preserve the previous state. | 5 |
| Only a tests-enabled build can decode | Run the moved Release binary with tests disabled. | 6 |

---

## Setup and verification loop

Use the [locked Python environment](../../building.md#mlx-lm-tests-and-benchmarks) only for build and reference preparation. Set `QWEN25_MODEL_ROOT` to the absolute directory ending in revision `8b403126fc14f14cfc99bb4cfa72ecbc129ea677` before any rename test. Run from the implementation worktree root. Keep this shell for later commands.

```sh
export PYTHON_FOR_ORACLE="${PYTHON_FOR_ORACLE:-$PWD/.venv/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export QWEN25_LOCK="$PWD/fixtures/manifests/qwen2.5-1.5b-instruct.json"
export QWEN25_CASES="$(mktemp -d)"
"$PYTHON_FOR_ORACLE" -B -m tools.convert.lock_model verify \
  --lock "$QWEN25_LOCK" --model-root "$QWEN25_MODEL_ROOT"
cmake --preset macos-arm64-debug -DPython3_EXECUTABLE="$PYTHON_FOR_ORACLE"
check_qwen25() {
  cmake --build --preset macos-arm64-debug &&
    ctest --preset macos-arm64-debug -N -R "^T-M1-09[.]($1)$" &&
    ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
      -R "^T-M1-09[.]($1)$"
}
```

Register each named test before running it. First assert the intended behavior on the old path and record the failing assertion. Repeat the same filter after each change. A missing test, skipped model, unavailable GPU or missing reference cannot pass a gate. Keep routine CI independent of external downloads.

For the standard M0.03 cases, point `QWEN25_EVIDENCE` at the retained `qwen2.5-1.5b-instruct` evidence directory. Verify the calibration anchor against a holdout before comparing the native traces. Expect 19 full logits rows and a passing receipt. Keep the original anchor when exporting new scenarios.

```sh
"$PYTHON_FOR_ORACLE" -B -m tools.oracle.qualify_fixtures verify \
  --reference "$QWEN25_EVIDENCE/calibration/r01" --candidate "$QWEN25_EVIDENCE/holdout/r04" \
  --tolerances artifacts/M0/M0.03/tolerances/qwen2.5-1.5b-instruct.json \
  --out "$QWEN25_CASES/oracle-check.json"
```

### Task 1 — Freeze both failure modes and a positive reference

**Files** Create `tests/integration/installed_qwen.cmake` and register `T-M1-09.installed` with `edgellm_add_install_test(T-M1-09 installed_qwen.cmake "integration;mlx" ...)` in `cmake/tests/Installation.cmake`. Add `tools/oracle/export_qwen_cli.py` and extend `tests/golden/oracle_export_contract.py`.

- [ ] Install the current build into the test's temporary prefix. Run the Task 6 command with the original directory plus a trailing slash. Expect exit 5, empty stdout and a missing `manifest.json` from `load_spec`. In a separate empty scratch directory place only the tracked Qwen2.5 lock as `manifest.json`. Expect exit 4 and `model: unverified architecture` from `verify_recipe`. Preserve the diagnostics as baseline evidence. Never add files to the actual snapshot.
- [ ] Run `check_qwen25 installed` with the success expectation enabled. Verify that the failure is the manifest lookup. Keep the manifest-only directory as an invalid-root test after the fix.
- [ ] Test the offline exporter on a fake forward with zero tokens, EOS first, a two-token cap and a token completing a stop. Assert exact history, output bytes, counts and terminal cause. Reject a changed lock, missing ID, extra decode step or altered byte. Run `"$PYTHON_FOR_ORACLE" -B -I tests/golden/oracle_export_contract.py` before and after implementing the exporter.
- [ ] Reuse `verify_checkpoint`, version checks, `tokenize_cases` and `run_case` from `tools/oracle/export_mlx_lm.py`. Add a small CLI-specific receipt alongside the unchanged M0.03 fixtures. Use fresh batch-one dense caches, raw final logits and greedy selection. Stream reference pieces through the locked detokenizer and finalize. Keep heavy layer slices in the short cases only.
- [ ] Write `cli.json` with model revision, lock and tool hashes, template arguments, rendered UTF-8 hex, input IDs, generated IDs including terminal ID, decoded UTF-8 hex, output count, finish reason and per-field hashes. Write the exact JSON input array to `prompt-ids.json` for replay. Normalize reference `length` to CLI `max_tokens` explicitly. Reject stale or partial receipts and require deterministic repeat exports.

```sh
"$PYTHON_FOR_ORACLE" -B -m tools.oracle.export_mlx_lm \
  --lock "$QWEN25_LOCK" --model-root "$QWEN25_MODEL_ROOT" \
  --cases fixtures/oracle-cases.json --out "$QWEN25_CASES/short"
"$PYTHON_FOR_ORACLE" -B -m tools.oracle.export_qwen_cli \
  --lock "$QWEN25_LOCK" --model-root "$QWEN25_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 \
  --out "$QWEN25_CASES/acceptance"
```

- [ ] Freeze the input and output hashes before changing generation. The second command is the proposed exporter interface. Commit the reference tooling and contract tests. Keep the failing install check active in the worktree until Task 6.

### Task 2 — Resolve local content and admit a verified checkpoint

**Files** Add `src/model/local_recipe.{hpp,cpp}`, `cmake/GenerateQwenLocks.cmake` and `tests/unit/local_recipe.cpp`. Update `cmake/PortableTargets.cmake`, `cmake/tests/Portable.cmake`, `src/weights/loader.{hpp,cpp}` and `apps/cli/main.cpp`.

- [ ] Register `T-M1-09.resolve`. Exercise `fixtures/tiny-gqa`, an unchanged real root, a renamed read-only view ending in `/` and injected duplicate registry entries. Run `check_qwen25 resolve`. Reproduce the unconditional manifest read on the original root.
- [ ] Pass the external `QWEN25_MODEL_ROOT` and `QWEN25_CASES` paths only to the test harness. Use small injected roots and frozen text vectors for the portable tests. On Linux report the real-model subcases separately as `NOT_RUN`. On the qualification host require the actual snapshot and receipts.
- [ ] Generate immutable C++ data in the build directory from both checked-in Qwen locks. Declare both input files and the generator as dependencies. Build twice, then change a test copy of one lock and prove regeneration. Store no build paths. The Qwen2.5 `files` entry for `config.json` has SHA-256 `636d3e2a15e8914b8cf82b05cc2288a811f9bd93c3bf1afc00cab701a70b47c0`. The semantic `digests.config_sha256` serves a separate validation step.
- [ ] Implement `resolve_local_recipe(const ModelRoot&, const Limits&) -> Result<LocalRecipe>`. Return a validated `ModelSpec`, `WeightManifest`, lock identity and expected text digests. Keep the existing tiny manifest and digest check. For Qwen bound and hash config bytes, require one registry match, parse the embedded lock with `parse_model_spec` and `parse_tensor_index`, then call `validate_inventory`. Reject a contradictory local manifest. Never select by basename, architecture string or a checkpoint-supplied program.
- [ ] Use `open_checkpoint` for the index, shards and 732 physical entries. Check declared lengths, checked offsets, shapes, dtypes, tied aliases and hashes before device allocation. Replace unbounded whole-shard reads with bounded hashing or a charged read window. Verify the bytes the loader consumes and reject a changed file between resolution and loading. Leave all text files unopened.
- [ ] Test missing, extra and truncated shards, one altered byte, swapped config, wrong index, escaping path, wrong tensor shape, conflicting manifest, oversized input and ambiguous match. Use isolated mutations or injected readers. Assert typed failure, no forward, no published model and no outstanding charge. Assert the root's file set and digests are unchanged.
- [ ] Rerun `check_qwen25 resolve` plus `T-M1-01.model_spec` and `T-M1-02.safetensors`. Commit the resolver and negative cases. A verified Qwen3 identity still returns unsupported at execution time.

### Task 3 — Encode the pinned chat and stream complete text

**Files** Add `src/tokenizer/qwen.{hpp,cpp}` and `tests/golden/qwen_tokenizer.cpp`. Extend `src/tokenizer/{adapter,stream_decoder}.{hpp,cpp}`, `apps/cli/main.cpp` and the portable target and test lists. Record any new Unicode dependency in `cmake/dependencies.lock.json` with its license, source digest and offline build checks.

- [ ] Register `T-M1-09.tokenizer`. Run `check_qwen25 tokenizer`. The tiny byte tokenizer must fail the first chat vector. Check these independently computed input anchors against the locked offline receipt before relying on it.

| Sample prompt, one user message | Expected |
|---|---|
| Rendered UTF-8 SHA-256 | `3042bc959a51c4334e531de5927fd2209ac20bac0af6ac4e42f77f5c5663cbb5` |
| Prompt IDs | 34 IDs, SHA-256 `b49d40b9af0b289f8fc84532e0869e02dc5d0555807aec0eda1589598e2560cc` over concatenated little-endian uint32 values |

- [ ] Implement `load_qwen_tokenizer(const ModelRoot&, const LocalRecipe&) -> Result<QwenTokenizer>`. Require the six locked tokenizer files, template and component digests for `--prompt`, `--text` or any `--stop`. Use explicit size and node limits derived from the lock for large vocabulary/merge tables. The 2 MiB manifest limit is too small for the tokenizer. Keep the manifest parser's limits unchanged.
- [ ] Implement `encode_user(std::string_view, bool thinking)` returning `Result<std::vector<TokenId>>`. Validate UTF-8, render the pinned Qwen2.5 system policy, one user message and assistant prefix with no automatic BOS. Match added tokens according to their normalization and spacing flags, apply NFC, the locked isolated split, byte mapping and ranked BPE merges. Preserve merge boundaries. Disable byte fallback and arbitrary template evaluation.
- [ ] Compare raw and templated cases for empty input, composed and decomposed é, CJK, emoji, Arabic, digits, contractions, CRLF, tabs, trailing spaces and adjacent special literals. Check 151643 (pad), 151644 (message start) and 151645 (message end and effective EOS). Reject malformed input, invalid IDs and corrupted vocab/merge/template files before forward.
- [ ] Implement `decode_piece(TokenId) -> Result<std::string>` for whole byte sequences. Feed `StreamDecoder` in order. Split an emoji across tokens, split a stop across three pieces and complete a stop mid-piece. Compare overlapping stops, partial prefixes at EOF, incomplete UTF-8 and a final flush against reference bytes. Bound pending bytes by the maximum stop prefix and one incomplete character.
- [ ] Remove tokenizer access in a test view. Plain `--tokens '[100,100]'` must still reach model admission with zero text opens. The same input with `--text` or `--stop` and every `--prompt` invocation must fail before forward. Rerun `check_qwen25 tokenizer` and `T-M1-06.tokenizer`. Commit the adapter and vectors.

### Task 4 — Extract the direct Apple driver and publish each ID once

**Files** Add `apps/cli/qwen_generation.hpp` and `backends/mlx/app/qwen_generation.cpp`. Refactor `apps/cli/{main.cpp,generation.hpp,generation.cpp}` and `backends/mlx/app/native_generate.cpp`. Update `cmake/{PortableTargets,MlxTargets}.cmake` and `cmake/tests/Mlx.cmake`. Add `tests/integration/qwen_generation.cpp`.

- [ ] Register `T-M1-09.native`. Run `check_qwen25 native` against the CLI route. Assert one native load, one selected model and real forward calls. Require failure if the test substitutes the tiny CPU path, a mock or a helper executable. Preserve an injectable observer for the input IDs, model identity, committed lengths, dtype and terminal event in the test process only.
- [ ] Introduce a private entry point returning `Result<GenerationRun>` for a verified recipe/root, prompt span, `GenerationOptions`, output sink and cancellation predicate. Keep MLX types out of its header. Own prompt data for the duration of all submitted work. Share stop handling and rendering with the CLI. Leave `run_generation`'s tiny weight path intact.
- [ ] Build the Apple driver and `backends/mlx/cache/dense_cache.cpp` outside `if(EDGELLM_TESTS)`. Reuse the decoder sources already built by `edgellm_mlx_registration` without duplicate definitions. Make the helper a test-only caller. Select the direct route only on Apple with MLX enabled. Return `unsupported_capability` for unavailable profiles.
- [ ] Bind 28 layers, hidden 1536, 12 query heads, two KV heads and dimension 128. Check Q/K/V biases and tied embedding output, projection shapes, packed words and FP16 tensors. Inspect materialized cache arrays at each commit. Both upstream configs say `bfloat16`, so configuration alone cannot prove cache dtype.
- [ ] Validate IDs and admit `p <= cap` and `n == 0 || n - 1 <= cap - p` before loading weights. Start at the 2,048-position qualification cap within the 32,768 configured maximum. For `n = 0` return zero calls and no IDs. For `n > 0` the final prefill chunk produces the first output token. Decode only the previous emitted ID, up to `n - 1` further calls.
- [ ] For each chunk reserve with `reserve_append`, run `forward_dense_incremental` over the committed prefix, attach candidate K/V, materialize and fence, then `commit_step`. Request logits only at a sampling frontier. Feed the selected row to the existing sampler. Honor cancellation before submit and before publication. Never publish twice or retire roots while work is outstanding.
- [ ] In the Qwen path record the terminal ID before handling EOS or a completed stop. The current tiny loop checks EOS before appending. Exercise the difference explicitly. Emit IDs as one decimal value per line, or flush only safe UTF-8 bytes. Send statistics and errors to stderr. Test stop on the last allowed token, output write failure and cancellation with pending bytes.
- [ ] Compare the five-token `capital-full` and `capital-split` (`2/2/1`) cases against their own M0.03 traces. Compare embedding, selected layer slices, final raw logits and committed K/V using the [frozen bounds](../../../artifacts/M0/M0.03/tolerances/qwen2.5-1.5b-instruct.json). Require exact greedy IDs. Compare full and supported splits on the same histories, including a 128-token prompt split into four 32-token chunks.
- [ ] Reproduce the [short-chunk discrepancy](../../../artifacts/M1/M1.07/native-generate-dense-parity.md) beyond five decode steps. Record every failing schedule. Fix failures in advertised schedules or reject those schedules explicitly. Do not switch an attempted split to full prefill silently. Rerun `check_qwen25 native` and commit the driver and parity cases.

### Task 5 — Bound the full request and prove rollback

**Files** Extend `tests/integration/{qwen_generation,dense_cache,weight_load}.cpp`. Review `src/state/local_budget.hpp`, `backends/mlx/model/weights.cpp`, `backends/mlx/cache/dense_cache.cpp` and the Task 4 driver.

- [ ] Run `check_qwen25 native` with a cap that fits weights and cache separately but fails their combined peak. Catch the helper's independent load and generation budgets. Give the request one `LocalBudget` that outlives all charges. Include staging, resident weights, old and replacement roots, incremental candidates, scratch and retained copies. Count shared storage once.
- [ ] For FP16, K and V cost `2 × 28 × 2 × 128 × 2 = 28,672` bytes per slot. Start at 128 slots, force a growth to 256 and verify `dense_buffer_bytes` goes from 3,670,016 to 7,340,032 bytes. Keep the old allocation charged until its fence retires. These are payload sizes only.
- [ ] For load and growth independently measure the combined required peak `B`. Repeat from fresh state at `B` and `B - 1`. Expect success then `resource_exhausted`. Compare prior cursor, root digests, published ID count and resident charges after each rejection. Abort a candidate after submission and verify release after completion without publication. Repeat load/unload to check for leaks.
- [ ] Exercise `(p,n) = (2048,0), (2048,1), (2048,2), (2049,0)`. Expect success, success, rejection and rejection. Cancel before prefill and after one ID. Record one terminal result and no later output. Separately record ledger peak, MLX allocator peak and process footprint with units and sampling points.
- [ ] Rerun `check_qwen25 native`, `T-M1-02.budget`, `T-M1-02.cycles` and `T-M1-05.dense`. Commit the budget and fault tests.

### Task 6 — Prove the installed command runs independently

**Files** Finish `tests/integration/installed_qwen.cmake`. Adjust `cmake/{InstallRules,BundleMlx}.cmake`, `cmake/tests/{Installation,Portable}.cmake` and `tests/integration/{installed_smoke,core_include_audit}.cmake`.

- [ ] Run `check_qwen25 installed` before packaging. Verify that the current smoke and both core audits reject a CLI linked with MLX. For an MLX-enabled Apple executable only, require the expected library and relocated rpath. Include `edgellm` in the existing install-name rewrite and signing step. Preserve the strict checks for the core archive, headers, consumer and MLX-off CLI, including negative audit controls.
- [ ] Install into a fresh prefix, rename it and run from an empty directory on an offline host. Supply no Python, helper, build products, checkout, loader overrides or home-directory caches to the child. Check the loaded library, bundled metallib and native tokenizer resources. Withhold a required resource in a disposable prefix and require failure. Restore it and rerun.
- [ ] Run the following acceptance command with only the moved `bin` directory on `PATH`. Capture stdout bytes separately from stderr. Verify exit zero, 34 prompt IDs, delivery before process exit on a multi-token stream, exact reference bytes through EOS or 256 emitted IDs and matching terminal stats.

```sh
edgellm generate --model "$QWEN25_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text
```

- [ ] Repeat with explicit `--greedy` and without `--text`. Have the harness pass `prompt-ids.json` as the value of `--tokens` in place of `--prompt`, with and without `--text`. Compare the resulting IDs, bytes, counts and finish reason to `cli.json` and the in-process direct result. Fail on stray stdout, a helper dependency or a changed root. Never print the full arrays to ordinary logs.
- [ ] Run Debug, Release and a separate tests-disabled Release install. Use the same harness assertions on the last prefix. The shell below shows the independent launch. The harness must also enforce the offline environment and replay matrix.

```sh
check_qwen25 'resolve|tokenizer|native|installed'
cmake --preset macos-arm64-release -DPython3_EXECUTABLE="$PYTHON_FOR_ORACLE"
cmake --build --preset macos-arm64-release
ctest --preset macos-arm64-release --no-tests=error --output-on-failure \
  -R '^T-M1-09[.]installed$'
scratch="$(mktemp -d)"
cmake --preset macos-arm64-release -B "$scratch/build" -DEDGELLM_TESTS=OFF
cmake --build "$scratch/build"
cmake --install "$scratch/build" --prefix "$scratch/stage"
mv "$scratch/stage" "$scratch/moved"
mkdir "$scratch/empty"
(cd "$scratch/empty" && env -i PATH="$scratch/moved/bin" HOME="$scratch/empty" \
  edgellm generate --model "$QWEN25_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text)
```

- [ ] Commit installation, relocation and audit changes once all three builds agree.

### Task 7 — Publish the model-specific control

**Files** Add `artifacts/M1/M1.09/{README.md,gate.json,parity.json,memory.json}` and redacted transcripts. Update only the measured Qwen2.5 status in `docs/model-support.md`.

- [ ] Confirm exactly four M1.09 cases in the Debug inventory, all executed. Run the Mac regressions below. On a native Linux ARM64 runner use the second block and check that both the tiny CLI and portability audits still execute.

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-(M0-01[.](core_audit|installed)|M1-(0[1-7]|09)[.]|M2-02[.]core_audit)'
```

```sh
cmake --preset linux-arm64-debug
cmake --build --preset linux-arm64-debug
ctest --preset linux-arm64-debug --no-tests=error --output-on-failure
```

- [ ] Record the tested commit, platform, build flags, lock and reference hashes, commands, actual backend, per-case status, first mismatch, comparison digests and memory samples. Use `NOT_RUN` for missing target or fixture evidence and `FAIL` for an observed mismatch. Preserve the historical M1 rollup and M1.08 trace.
- [ ] Commit the evidence separately. Hand [M1.10](https://github.com/skg7on/EdgeLLM/issues/93) the shared interfaces and [#23](https://github.com/skg7on/EdgeLLM/issues/23) the frozen direct control for `T-M2-06.qwen25`. Keep the same command and digests for [#51](https://github.com/skg7on/EdgeLLM/issues/51) and `T-M7-05.qwen25`. Only a measured model row can be marked supported.
