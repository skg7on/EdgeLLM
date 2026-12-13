# M1.10 — Native Qwen3-4B inference and text generation implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track each step with its checkbox.

**Goal** Reproduce and resolve the real Qwen3-4B BF16 greedy divergence. Qualify the [#93](https://github.com/skg7on/EdgeLLM/issues/93) command on its own locked checkpoint, tokenizer, memory budget and installed Apple binary.

**Architecture** Compare the original native path, a teacher-forced trace and free greedy decoding against the same offline reference. Reuse the [M1.09](2026-12-13-m1-09-native-qwen25-text-generation.md) resolver, renderer, dense driver and install harness. Select Qwen3 only after its BF16 regression passes.

**Tech stack** C++20, CMake/CTest, Apple silicon, MLX 0.30.5, offline MLX-LM 0.30.6, Linux ARM64 portable regressions.

**Spec** [Shared plan, Tasks 2 and 4](2026-12-13-native-qwen-cli.md) · [M1.10 and acceptance](../../implementation/detailed/M1-native-inference.md#m110--native-qwen3-4b-inference-and-text-generation) · [ADR 0007](../../adr/0007-native-qwen-text.md) · [Qwen3-4B lock](../../../fixtures/manifests/qwen3-4b.json)

## Global constraints

- Validation and backend owners can start Tasks 1–3 from M0.03 and M1.07 in an isolated worktree. Complete M1.09 before integrating Tasks 4–6. The runtime owner reuses its interfaces. Test and commit each change separately. M2.06 owns engine routing.
- Keep batch 1, one Metal device, dense BF16 KV and packed affine 4-bit group-64 weights. Follow [ADR 0004](../../adr/0004-execution-ownership.md) and [ADR 0005](../../adr/0005-memory-and-capabilities.md). No alternate precision, backend, model, widened tolerance, token override or special handling of the failing prompt. Exclude Qwen3-8B.
- Preserve the [M1.07 failure](../../../artifacts/M1/M1.07/README.md) and the [frozen Qwen3 thresholds](../../../artifacts/M0/M0.03/tolerances/qwen3-4b.json). Mark an unavailable run `NOT_RUN`. The known divergence remains `FAIL` until the same locked case passes. Keep raw captures outside Git and ordinary logs.

## Review focus

| False positive | Required countercheck | Task |
|---|---|---|
| A new prompt passes while the historical tie is missing | Require the original input identity, schedule, first mismatch and full free replay. | 1–3 |
| A hidden-size-derived head width or misplaced norm survives synthetic tests | Validate the real tensors and perturb norm order at nonzero positions. | 2 |
| Teacher forcing hides a different greedy decision | Save each candidate before forcing. Run a second pass without forcing. | 3 |
| Thinking off is treated as omission of the template argument | Compare both rendered prefixes and ID arrays. | 4 |
| Qwen2.5 output or memory figures are reused | Observe the selected model, all 36 cache layers and independent budget boundaries. | 5–6 |

---

## Setup and verification loop

From the implementation worktree set `QWEN3_MODEL_ROOT` to the absolute, read-only snapshot for revision `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25`. Prepare the [locked environment](../../building.md#mlx-lm-tests-and-benchmarks). Keep reference files outside the package and use fresh output directories.

```sh
export PYTHON_FOR_ORACLE="${PYTHON_FOR_ORACLE:-$PWD/.venv/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export QWEN3_LOCK="$PWD/fixtures/manifests/qwen3-4b.json"
export QWEN3_CASES="$(mktemp -d)"
"$PYTHON_FOR_ORACLE" -B -m tools.convert.lock_model verify \
  --lock "$QWEN3_LOCK" --model-root "$QWEN3_MODEL_ROOT"
cmake --preset macos-arm64-debug -DPython3_EXECUTABLE="$PYTHON_FOR_ORACLE"
check_qwen3() {
  cmake --build --preset macos-arm64-debug &&
    ctest --preset macos-arm64-debug -N -R "^T-M1-10[.]($1)$" &&
    ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
      -R "^T-M1-10[.]($1)$"
}
```

Register tests before running each filter. Require every selected case to execute. A skipped real checkpoint on a portable runner can leave the rest of CI useful but cannot earn model qualification.

For the standard M0.03 cases, point `QWEN3_EVIDENCE` at the retained `qwen3-4b` evidence directory. Verify the calibration anchor against a holdout before comparing the native traces. Expect 19 full logits rows and a passing receipt. Keep the original anchor when exporting new scenarios.

```sh
"$PYTHON_FOR_ORACLE" -B -m tools.oracle.qualify_fixtures verify \
  --reference "$QWEN3_EVIDENCE/calibration/r01" --candidate "$QWEN3_EVIDENCE/holdout/r04" \
  --tolerances artifacts/M0/M0.03/tolerances/qwen3-4b.json \
  --out "$QWEN3_CASES/oracle-check.json"
```

### Task 1 — Recover the failing input and make the divergence observable

**Files** Inspect `backends/mlx/bench/native_bench.cpp` and `tools/bench/reference_batch1.py`. Add `tools/oracle/replay_qwen3.py` and tests in `tests/golden/oracle_export_contract.py`. Register `T-M1-10.bf16` in `cmake/tests/Mlx.cmake` using a separate real mode in `tests/golden/qwen3_decoder.cpp`. Preserve the existing synthetic invocation.

- [ ] Inspect the two historical reports. [e905399](https://github.com/skg7on/EdgeLLM/commit/e9053995ceb298cdf2d60de672b212f6c3b746c0) describes decode step 2 before the scale-dtype fix. [c3ab5a6](https://github.com/skg7on/EdgeLLM/commit/c3ab5a68b2371348f4c48c2313b5ad3cded67680) records matching prefill and a remaining near-tie with reference margin 0.0. The later report omits the complete input and step. Treat the earlier step as a lead.
- [ ] Recover the original invocation and raw native/reference records from retained M1.07 runner artifacts. Verify the model revision, lock hashes, input IDs or deterministic input generator, prompt count, chunk boundaries, cache state, warmup, output count, device, versions and source revision. Check hashes against provenance. Keep a verified replay descriptor in `$QWEN3_CASES/replay.json`. Never substitute the checked-in Qwen2.5 throughput samples.
- [ ] For a confirmed repeated-ID benchmark, set `PROMPT_COUNT` and `DECODE_COUNT` from that record. The runners repeat token 100 and return one prefill ID plus `DECODE_COUNT` further IDs. The installed command counts the first ID toward its limit. Match warmup on both sides. For explicit recorded IDs, use the replay harness directly.

```sh
cmake --build --preset macos-arm64-debug --target edgellm_native_bench
./build/macos-arm64-debug/edgellm-native-bench \
  --manifest "$QWEN3_LOCK" --model-root "$QWEN3_MODEL_ROOT" --model qwen3-4b \
  --prompt-tokens "$PROMPT_COUNT" --max-new-tokens "$DECODE_COUNT" \
  --dump-logits > "$QWEN3_CASES/native.json" 2> "$QWEN3_CASES/native-top.log"
"$PYTHON_FOR_ORACLE" -B -I tools/bench/reference_batch1.py \
  --model-root "$QWEN3_MODEL_ROOT" --model qwen3-4b \
  --prompt-tokens "$PROMPT_COUNT" --max-new-tokens "$DECODE_COUNT" \
  > "$QWEN3_CASES/reference.json"
```

- [ ] If provenance is incomplete, record exactly which input or setting is missing. Keep the historical regression open. A new deterministic near-tie is useful as an additional test. Give it a distinct case ID and continue independent diagnostics and text work. It cannot close the historical row.
- [ ] Add comparator tests for a first mismatch on prefill, a later mismatch, unequal output lengths, equal rounded scores with unequal IDs and identical prefixes followed by EOS. Reject mismatched input digests, step counts or profiles before comparing. Run `"$PYTHON_FOR_ORACLE" -B -I tests/golden/oracle_export_contract.py` before and after the comparator change.
- [ ] Collect ordered candidate IDs and exact BF16 values on both sides. The benchmark's `--dump-logits` prints rounded scores without candidate IDs. Capture raw logits before normalization and the actual selection input separately. Sort by score descending then ID ascending, retain all tied maxima and record the top-two margin, chosen ID and cache dtype.
- [ ] Implement `"$PYTHON_FOR_ORACLE" -B -m tools.oracle.replay_qwen3 --lock "$QWEN3_LOCK" --model-root "$QWEN3_MODEL_ROOT" --case "$QWEN3_CASES/replay.json" --out "$QWEN3_CASES/oracle"`. Store the verified input digest, reference history, per-step top candidates, output counts and selected arrays by index. Have the real C++ test read these files from `QWEN3_CASES` and run against `QWEN3_MODEL_ROOT`. Detect changed or incomplete records before loading weights.
- [ ] Run `check_qwen3 bf16` on the verified input before changing math. Expect an exact-ID failure on the real model. Save a redacted descriptor, reference hash, first divergence and failing revision. Keep the test enabled. Commit the replay support and regression independently of any fix.

Use one index convention throughout. Output index `j = 0` comes from final prefill. At index `j > 0` the model consumes reference ID `j - 1` at position `p + j - 1`. After that forward the committed length is `p + j`. Record `j`, phase, call index, query position, prior and new KV lengths and a digest of the common prefix. This removes ambiguity between decode step numbers and emitted ID indices.

### Task 2 — Prove the real recipe and isolate the first different value

**Files** Extend `tests/golden/qwen3_decoder.cpp`, `tools/oracle/replay_qwen3.py` and test-only observations of `backends/mlx/model/{decoder,qwen2,attention,linear,weights}.cpp`. Use `tools/oracle/export_mlx_lm.py` unchanged for the standard short traces.

```sh
"$PYTHON_FOR_ORACLE" -B -m tools.oracle.export_mlx_lm \
  --lock "$QWEN3_LOCK" --model-root "$QWEN3_MODEL_ROOT" \
  --cases fixtures/oracle-cases.json --out "$QWEN3_CASES/short"
```

- [ ] Check 904 physical entries, 36 layers, hidden width 2560, 32 Q heads, eight KV heads, explicit head dimension 128 and vocabulary 151936. Assert logical Q `[4096,2560]`, K/V `[1024,2560]` and O `[2560,4096]`. Reject a head dimension of 80 derived from `2560 / 32`. Verify tied output and no Q/K/V projection bias. Packed uint32 weights still require BF16 affine scales and biases.
- [ ] Verify each Q/K norm weight is `[128]`. Check per-head RMSNorm before split-half RoPE and the correct absolute position offset. Add a deliberately misplaced post-RoPE norm in a test-only control at a nonzero position with nonidentity weights. Require the comparator to name the first affected boundary. Reject missing norms, a changed scale dtype and a wrong KV head count.
- [ ] Run `check_qwen3 bf16` and `T-M1-07.qwen3`. Confirm the synthetic case stays green independently of the real failure. For the five-token prompt run full and `2/2/1` prefill, then decode with identical reference tokens. Test nonzero offsets, the forced case and EOS from `fixtures/oracle-cases.json`.
- [ ] Extend the offline replay tool to drive the reference with exact recorded IDs. Preserve `DenseCapture`'s traced-versus-plain comparison. Verify tracing has no effect on the native result as well. Compare layers 0, 18 and 35 first, then narrow the interval to the first differing layer on the same history. Match shapes, axes, absolute positions and source dtype before comparing values.
- [ ] Compare embedding, attention norm, Q/K before and after RoPE, V, masked attention before O, output projection, residuals, MLP, final norm, tied logits and K/V at the committed extent. Add diagnostic taps only as needed. Inspect **every** layer's materialized K/V for dtype and length. Compare selected values with the M0.03 boundary-specific rules. Record both the earliest bit difference and first tolerance violation, if any.
- [ ] Compare the benchmark's rebuilt past to the incremental commit path once M1.09 is available. Check prior roots and new K/V slices separately. Record whether the first difference follows the computation, cache update or sampling step. Commit the diagnostic tests without changing the locks.

### Task 3 — Fix one demonstrated cause and rerun unforced decoding

**Files** Make the smallest demonstrated correction in `backends/mlx/model/`, `backends/mlx/cache/dense_cache.cpp` or the shared sampling boundary in `src/sampling/reference.cpp`. Keep the focused regression in `tests/golden/qwen3_decoder.cpp`.

- [ ] On the saved history, compare forced decode from the same cache prefix. Save the model's own greedy choice **before** supplying the reference token for the next step. If the choices agree up to the reported position, replay the entire suffix to find the first actual mismatch.
- [ ] Use the first differing observation to choose the change. Add a local failing assertion for it, then rerun `check_qwen3 bf16`.

| First different observation | Inspect and test |
|---|---|
| Q/K or V before attention | Packed group stride, scale dtype, norm axis/epsilon, split-half rotation and cast order |
| Attention or committed KV | GQA head mapping, offset mask, scaling, accumulation order, valid prefix and candidate publication |
| Residual, MLP or final logits | Fused operations, BF16 rounding boundaries, tied projection and the exact MLX-LM operation order |
| Equal logits but unequal selected ID | Raw versus normalized scores, complete tie set and lowest-ID tie rule. Assert `[2,2,1]` selects 0. |

- [ ] Rerun full and supported split schedules with reference inputs, then reset all caches and RNG state and decode freely without instrumentation. Require identical greedy IDs through the historical tie and the **entire** recorded sequence, plus matching stop cause. A logits error within tolerance still fails if the selected ID differs.
- [ ] Repeat on a clean load and verify the negative controls still fail for the intended reasons. Run the filter below. Commit the fix with the replay comparison only when the real case passes. If it still diverges, publish the first remaining mismatch, leave execution disabled and continue independent checks.

```sh
check_qwen3 bf16
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-(04[.](golden|linear|attention)|05[.]dense|06[.]sampler|07[.]qwen3)$'
```

### Task 4 — Verify the Qwen3-specific template and tokenizer

**Files** Extend M1.09's `src/tokenizer/qwen.{hpp,cpp}`, `tests/golden/qwen_tokenizer.cpp`, `cmake/tests/Portable.cmake` and `tools/oracle/export_qwen_cli.py`. Keep the existing `load_qwen_tokenizer`, `encode_user` and `decode_piece` interfaces.

- [ ] Register `T-M1-10.tokenizer`. Run `check_qwen3 tokenizer` before adding the Qwen3 template. Require failure when the Qwen2.5 system prefix or an implicit thinking default is used. Add explicit true/false selection to the offline exporter only. The product command keeps the existing flags.
- [ ] Freeze two independent reference receipts using the proposed M1.09 exporter. Cross-check direct templated encoding against rendering followed by `add_special_tokens=false`. Verify the default against explicit false. Each output directory contains `cli.json` and `prompt-ids.json`.

```sh
for thinking in false true
do
  "$PYTHON_FOR_ORACLE" -B -m tools.oracle.export_qwen_cli \
    --lock "$QWEN3_LOCK" --model-root "$QWEN3_MODEL_ROOT" \
    --prompt "explain how kv cache works" --max-new-tokens 256 \
    --enable-thinking "$thinking" --out "$QWEN3_CASES/$thinking"
done
```

The following input checks use the project prompt and the original snapshot. Hash rendered UTF-8 without a trailing byte added by the shell. Hash IDs as concatenated little-endian uint32 values. The generated IDs and finish reasons come from the separate offline receipts.

| `enable_thinking` | Input IDs | Rendered SHA-256 | ID SHA-256 |
|---|---|---|---|
| `false` (default) | 17 | `8c7fe493fae706553f415628cf03ce52322f7435024cde60ee5329ddf84f0353` | `13183deb4e5fdad6bd50635026520b5bec253f248f0891b3650d4bf2a6252dcd` |
| `true` | 13 | `9deee8d9181836ed15337314f641ad79367d8505730ddd41aa0d473705a2ff6f` | `55dfe4d96a26290852d039292349d8bb88ffd744586565d12b99b5c49281f748` |

- [ ] Implement the pinned single-user template with the assistant generation prefix. For false, append the exact empty thinking block `<think>\n\n</think>\n\n` to that prefix. For true, stop at the prefix. Avoid an extra BOS and do not remove arbitrary generated tags. Reject unexpected template content before applying any recipe.
- [ ] Compare NFC equivalents, CJK, Arabic, emoji, whitespace, empty messages, special literals and adjacent added tokens. Check pad 151643, message start 151644 and effective EOS 151645. Stream split UTF-8, a stop spanning tokens, an overlapping prefix and final incomplete bytes through the M1.09 renderer. Preserve terminal IDs and suppress EOS text.
- [ ] Swap one differing Qwen2.5 text asset into an isolated test view and mutate a template byte. Require rejection for `--prompt`, `--tokens` with `--text` and `--tokens` with `--stop`. Plain IDs must perform zero tokenizer reads. Rerun `check_qwen3 tokenizer` and `T-M1-09.tokenizer`. Commit the Qwen3 vectors and template.

### Task 5 — Integrate the qualified model and measure its own budget

**Files** Extend `tests/integration/{qwen_generation,dense_cache}.cpp`, `cmake/tests/Mlx.cmake`, `src/model/local_recipe.cpp` and `backends/mlx/app/qwen_generation.cpp` from M1.09. Keep all device arrays inside the Apple backend.

- [ ] Register `T-M1-10.native`. Run `check_qwen3 native` before enabling the route. Confirm a valid but unqualified Qwen3 recipe returns `unsupported_capability` with zero forwards. Exercise a renamed root ending in `/`, a conflicting manifest, unknown config, swapped shard or index, bad tensor digest, a missing BF16 capability and the unsupported 8B profile. Reject each invalid case without fallback.
- [ ] After Task 3 passes, bind the registry entry with raw `config.json` SHA-256 `b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b` to the shared direct driver. Check semantic and inventory identities independently. Assert a native MLX execution, one model load and the expected materialized BF16 K/V roots for all layers after every commit.
- [ ] Replay the historical near-tie, the 17-ID default chat input, both template ID sequences, full and `2/2/1` short fixtures and every advertised chunk schedule. Compare exact generated IDs and stop cause plus selected layer, logit and committed K/V values. Force a split across a cache growth boundary. Report unsupported schedules explicitly and ensure the driver rejects them.
- [ ] At the 2,048-position qualification cap within 40,960 configured positions, accept `p=2048,n=1` and reject `p=2048,n=2`. Validate prompt length even for `n=0`. A valid zero-output request makes no forward calls. Check EOS, stop on the final token and cancellation before prefill and during decode. Require one terminal outcome and no output after cancellation.
- [ ] Charge a single ledger across load, staging, scratch, retained weights, previous roots, growth target and pending writes. For BF16 the K/V payload is `2 × 36 × 8 × 128 × 2 = 147,456` bytes per slot. With initial capacity 128, force 128 → 256 slots. Verify the resident cache charge changes from 18,874,368 to 37,748,736 bytes. Account for overlapping allocation lifetimes and fence retirement.
- [ ] Record the independently measured combined load and growth peaks. At each required reservation `B` test `B` and `B - 1` on fresh runs. Expect success then `resource_exhausted`. Compare cursor, cache digest, emitted count and charges before and after rejection. Measure MLX peak and process footprint separately from modeled bytes. Report units, phase, context, capacity and allocation lifetime.
- [ ] Rerun `check_qwen3 'bf16|native'` and `T-M1-09.native`. Commit the driver integration and memory tests. Keep support status pending until installation passes.

### Task 6 — Verify installed CLI parity and deliver the control

**Files** Extend `cmake/tests/Installation.cmake` and `tests/integration/installed_qwen.cmake`. Add `artifacts/M1/M1.10/{README.md,gate.json,divergence.json,parity.json,memory.json}` and redacted transcripts. Update the Qwen3 row in `docs/model-support.md` only from measured results.

- [ ] Register `T-M1-10.installed` with `edgellm_add_install_test` and a separate prefix, work directory, model root and reference receipt. Run `check_qwen3 installed` with a mismatched Qwen2.5 receipt. It must fail on identity even if the executable exits zero. Restore the Qwen3 reference and repeat.
- [ ] Use a moved, offline installation in an empty working directory on Apple silicon. Exclude the checkout, helper, Python, external library paths and model caches from the child environment. Use the unchanged read-only snapshot. Run the acceptance command and verify exit zero, exactly 17 prompt IDs, incremental valid UTF-8 on stdout, and statistics only on stderr.

```sh
edgellm generate --model "$QWEN3_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text
```

- [ ] Repeat with `--greedy`, without `--text` and with `--tokens` receiving the exact JSON input array from `false/prompt-ids.json` in place of the prompt, both as IDs and as text. Compare full emitted IDs, bytes, EOS or `max_tokens` and counts with the offline and direct results. Replay the real near-tie by ID through the installed binary as well. Keep the thinking-on template independently covered without changing the public CLI.
- [ ] Run Debug and the relocated Release suite. Configure the M1.09 snapshot and receipts too for joint regressions. Check the inventory for four cases per model. Run the independent Release build below with tests off and repeat the same replay assertions from its moved prefix. Check the snapshot digests again.

```sh
check_qwen3 'bf16|tokenizer|native|installed'
ctest --preset macos-arm64-debug -N -R '^T-M1-(09|10)[.]'
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-(M1-(06[.]|07[.]qwen3|09[.]|10[.])|M0-01[.]core_audit|M2-02[.]core_audit)'
cmake --preset macos-arm64-release -DPython3_EXECUTABLE="$PYTHON_FOR_ORACLE"
cmake --build --preset macos-arm64-release
ctest --preset macos-arm64-release --no-tests=error --output-on-failure \
  -R '^T-M1-(09|10)[.]installed$'
scratch="$(mktemp -d)"
cmake --preset macos-arm64-release -B "$scratch/build" -DEDGELLM_TESTS=OFF
cmake --build "$scratch/build"
cmake --install "$scratch/build" --prefix "$scratch/stage"
mv "$scratch/stage" "$scratch/moved"
mkdir "$scratch/empty"
(cd "$scratch/empty" && env -i PATH="$scratch/moved/bin" HOME="$scratch/empty" \
  edgellm generate --model "$QWEN3_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text)
```

- [ ] Run `cmake --preset linux-arm64-debug && cmake --build --preset linux-arm64-debug && ctest --preset linux-arm64-debug --no-tests=error --output-on-failure` on native Linux ARM64. Preserve the CPU, tiny, mock and MLX-isolation tests. Commit install coverage.
- [ ] Save the candidate and baseline revisions, lock and fixture digests, build and device details, commands, case statuses, divergence report with before/after candidate margins, free and forced comparison hashes, committed dtypes and capacity results. Keep the old failure intact and link the new evidence. No skipped, synthetic-only or benchmark-only result counts as a pass.
- [ ] Commit the model-specific receipt separately. Add both measured rows to the next M1 gate per the [handoff](../../implementation/detailed/M1-native-inference.md#gate-and-handoff). Preserve the old rollup. Pass the Qwen3 control to [#23](https://github.com/skg7on/EdgeLLM/issues/23) for `T-M2-06.qwen3`, [#47](https://github.com/skg7on/EdgeLLM/issues/47) for versioned catalog checks and [#51](https://github.com/skg7on/EdgeLLM/issues/51) for `T-M7-05.qwen3`.
