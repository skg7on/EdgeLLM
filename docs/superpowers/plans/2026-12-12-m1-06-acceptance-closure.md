# M1.06 Acceptance Closure Implementation Plan

> **Agentic implementation**
>
> Use superpowers:subagent-driven-development or superpowers:executing-plans to implement the plan task by task. Steps use checkboxes for tracking.

**Goal**

Complete issue #16 with an installed token-ID CLI, a verified text recipe, reproducible sampling and streaming tests, and the atomic dense MLX cache/cursor transaction assigned to M1.06.

**Architecture**

Keep the existing CPU-reference CLI and split its single-request generation loop into an app-private unit so the CLI and deterministic tests run the same code. Use one stop decision for both output modes. Validate the text recipe before enabling text operations. On the MLX side, prepare the next cursor and replacement KV roots before publishing either.

**Tech stack**

C++20, POSIX subprocesses and signals on macOS and Linux ARM64, CMake/CTest, and the repository's pinned MLX 0.30.5 for the dense cache.

**Spec**

[Issue #16](https://github.com/skg7on/EdgeLLM/issues/16) · [M1.06 work package](../../implementation/detailed/M1-native-inference.md#m106--expose-token-id-generation-sampling-and-streaming) · [RFC §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [M1.05 deferred findings](../../../artifacts/M1/M1.05/README.md#deferred-findings-for-m106)

## Baseline and delivery

- PR #74 merged the sampler, byte tokenizer, streaming detokenizer, and `generate` command. The December 12 audit at `2c6fe0c` passed the three existing `T-M1-06` tests and `T-M1-05.dense`. The audit also passed a relocated install smoke and reproduced divergent stop behavior and acceptance of an altered template. [PR #74](https://github.com/skg7on/EdgeLLM/pull/74) · [Prior M1.06 evidence](../../../artifacts/M1/M1.06/README.md)
- Deliver the CLI and qualification work in tasks 1–5 as one narrow PR. Deliver the independent MLX transaction work in task 6 as a second PR. Task 7 closes issue #16 once both are merged and the combined revision has evidence.
- The CLI uses the checked-in `tiny-gqa` fixture for M1.06. Real Qwen checkpoint integration, tokenizer qualification, and throughput measurement belong to M1.07.

## Global constraints

- Keep C++20 runtime sources portable. MLX headers and linkage stay private to the MLX build. Python is for offline tooling only.
- Apply the repository's Apache-2.0 source headers and clang-format conventions to new code.
- Reuse the existing CPU-reference forward, sampler, `StreamDecoder`, bounded JSON parser, canonical JSON, and SHA-256 helpers. Keep CLI-specific changes internal to the app and preserve the public ABI.
- Use `Result<T>` and existing status types. Send token IDs or rendered bytes to stdout, with errors and terminal stats on stderr. Preserve typed exits `3` for invalid arguments, `4` for unsupported capability, `5` for I/O errors, and `6` for cancellation.
- Decouple history from rendered text. Retain and count the entire non-EOS sampled token that completes a stop. Both modes terminate at that token. Token-ID mode writes its ID and text mode stops before the match. EOS stays a control token and produces zero output bytes and zero further forward calls. If a stop completes at the output cap, report `stop`.
- Flush each complete token-ID line or nonempty UTF-8 chunk as it is emitted. Text stdout consists of rendered bytes, including when no bytes are emitted. Remove the existing unconditional trailing newline in text mode.
- Use `PASS`, `FAIL`, `NOT_RUN`, and `N/A` for evidence. A zero-test filter is a failure. Preserve the original M1.05 and M1.06 results as historical records.

## Review focus

| Failure mode | Test that pins it |
|---|---|
| An oversized integer wraps into a valid token ID, or a zero-output request bypasses the input context bound | Task 1 input-bound tests |
| A model directory changes template IDs and updates its own digest to match | Task 2 unapproved-recipe tests |
| A stop occurs on the last allowed token, or text output contains half a UTF-8 code point | Task 3 mode parity and UTF-8 tests |
| A cancellation arrives after a token has been flushed or before the first forward | Task 4 synchronized cancellation tests |
| A rejected MLX append changes roots, cursor, or reservations, or an FP16 candidate lands in a BF16 cache | Task 6 rollback and dtype tests |

## Files

| Path | Responsibility |
|---|---|
| `apps/cli/main.cpp` | Parse input, admit the request, select the verified recipe, install signal handling, and report the terminal result. |
| `apps/cli/generation.hpp`, `apps/cli/generation.cpp` | New app-private CPU-reference loop, token history, output rendering, and cancellation checkpoints. |
| `src/sampling/reference.cpp`, `tests/unit/sampler.cpp` | Close sampler validation gaps and pin independent request streams and seed vectors. |
| `tests/integration/cli.cpp`, `tests/integration/cli_generation.cpp`, `tests/golden/tokenizer.cpp` | Exercise the public command, deterministic mid-stream events, and tokenizer parity. |
| `tests/integration/installed_generate.cmake`, `CMakeLists.txt`, `.github/workflows/linux-arm64-ci.yml` | Register M1.06 tests and run the relocated CLI gate on macOS and Linux ARM64. |
| `src/state/sequence_cursor.{hpp,cpp}`, `tests/unit/sequence_cursor.cpp` | Prepare and apply a portable cursor transition. |
| `backends/mlx/cache/dense_cache.{hpp,cpp}`, `tests/integration/dense_cache.cpp` | Validate KV identity, prepare roots behind a real fence, and publish or roll back the append. |
| `artifacts/M1/M1.06/`, `docs/model-support.md`, `docs/building.md`, `CLAUDE.md` | Store new evidence and document verified capabilities and command behavior. |

Run the following from the repository root in the implementation checkout. Repeat the build and relevant CTest filter after adding tests and after implementing the behavior.

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06[.]'
```

## Task 1 — Pin sampler and request boundaries

**Files**

`tests/unit/sampler.cpp`, `src/sampling/reference.cpp`, `tests/integration/cli.cpp`, `apps/cli/main.cpp`.

**Interfaces**

Keep the existing `sample(std::span<const float>, const SamplingOptions &, RequestRng &)` signature. Change the CLI-private token parser to accept `std::string_view text, const ModelSpec &spec` and return `Result<std::vector<TokenId>>`.

- [ ] Add assertions to `T-M1-06.cli` for the cases below. Assert exit code, stdout, and terminal stats where applicable.

  | Input | Expected |
  |---|---|
  | `[]` and `[256]`, greedy, max 2 | Identical token IDs `78, 137`, one prompt token, two forwards, `status=max_tokens`. |
  | 64 zero IDs, max 1 then max 2 | Success with one forward, then exit `3`. |
  | 65 zero IDs, max 0 | Exit `3` without output. |
  | `[4294967296]`, `[-1]`, and `[260]` | Exit `3` without output. |
  | `[1,2,3]`, temperature `1000`, seed `73`, max 4 | Exit `0`, empty stdout, `emitted=0 forward_calls=1 status=eos`. |
  | Valid prompt, max 0 | Exit `0`, empty stdout, `emitted=0 forward_calls=0`. |

- [ ] Extend `T-M1-06.sampler`. Interleave two fixed seeds over equal finite logits, require the two solo sequences to differ, then compare each interleaved stream to its solo sequence. Verify stochastic top-k `0` and `vocab_size` are legal and `vocab_size + 1` is invalid. Retain the existing greedy tie, error matrix, top-p, and RNG vector tests.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06[.](cli|sampler)$'`. Save the failures for the invalid token, over-context zero-output, and top-k cases. Baseline assertions such as EOS can already pass.
- [ ] Use `parse_bounded_json`. Check array length against the model context before allocating the token vector and check signed or unsigned IDs against vocabulary bounds before narrowing. Check `--prompt` against `Limits{}.max_json_string_bytes` before encoding. Validate prompt length even for zero output. For nonzero output, apply `max_new_tokens - 1 <= context_limit - prompt_size` after proving `prompt_size <= context_limit`. Read the manifest before validation and defer weight loading until admission succeeds.
- [ ] Validate stochastic top-k against the actual logits row before processing probabilities. Preserve the request RNG sequence and sampling order for all valid inputs. Use the existing CLI convention that `--temperature` selects stochastic sampling.
- [ ] Rerun the two-test filter, save the passing results, and commit the boundary and sampler changes together.

## Task 2 — Enforce the tokenizer and template lock

**Files**

`apps/cli/main.cpp`, `tests/integration/cli.cpp`, `tests/golden/tokenizer.cpp`.

**Interfaces**

Add CLI-private `Result<Tokenizer> load_verified_tokenizer(const std::string &model_dir, const ModelSpec &spec)`. Use it for `--prompt`, `--text`, and `--stop`. Plain `--tokens` uses `ModelSpec::special_tokens` for BOS/EOS.

- [ ] Keep all 12 tokenizer golden cases. Add CLI cases for the approved `tiny-gqa` template, a temporary copy with template prefix IDs changed from `[256,259]` to `[65,66]`, and a copy with that same change plus the manifest's `digests.tokenizer_sha256` set to `sha256:0146d36b853e0c6e24144d5ed302a66667c845c6e2d609bd474206a5a94575ec`. Both mutations must return exit `4` before generation. Put all fixture mutations in the test's temporary directory.
- [ ] Move `tokenizer.json` out of a test copy. Verify plain token-ID generation still produces the approved fixture's token IDs and a text request reports exit `5`. Add the no-BOS manifest case for empty `--tokens` and assert exit `3`. Change only the manifest's EOS from `257` to `258` and require text input to return exit `4`. Verify approved formatting-only JSON changes still pass the canonical lock.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06[.](cli|tokenizer)$'` and record the missing lock and token-only bypass failures.
- [ ] Compare the parsed model's architecture and canonical config digest against the verified `tiny-gqa` recipe. Calculate `"sha256:" + sha256_hex(canonical_json(document))` for the tokenizer JSON using the bounded parser and the existing canonical serializer's non-ASCII escaping. Compare to the checked-in M0.03 lock, which includes the template. A digest read from the model directory alone cannot authorize a recipe. Use the canonical config digest `853aa8f1ffb119aa6ae47a37ab297ff4d035a94eef83898141e46bf7d2d40bbb` and tokenizer digest `ac34141bac924f27db46e36089073d4152617ccd18e7ef131ea87d7c88b6c1ad`. [Fixture locks](../../../fixtures/tiny-gqa/manifest.json) · [Canonical JSON](../../../src/model/canonical_json.hpp)
- [ ] Parse the adapter after lock verification and require its BOS/EOS IDs to match the parsed manifest's IDs before enabling text. For plain token input use the manifest's BOS/EOS IDs, validate them against the vocabulary when used, and skip tokenizer I/O. Require a verified recipe for token output with stop strings because matching depends on decoded bytes.
- [ ] Rerun the filter, including the original tokenizer fixture parity, and commit the text lock and token-only bypass.

## Task 3 — Use one generation loop for token and text output

**Files**

`apps/cli/generation.hpp`, `apps/cli/generation.cpp`, `apps/cli/main.cpp`, `tests/integration/cli_generation.cpp`, `tests/integration/cli.cpp`, `CMakeLists.txt`.

**Interfaces**

Add these interfaces in the app-private namespace `edgellm::cli`. Build the same generation source into the CLI and the new `T-M1-06.generation` test.

```cpp
enum class FinishReason { eos, max_tokens, stop, cancelled };

struct GenerationOptions {
  SamplingOptions sampling;
  std::uint64_t seed;
  std::uint32_t max_new_tokens;
  bool render_text;
  std::vector<std::string> stop_strings;
};

struct GenerationRun {
  std::vector<TokenId> generated_ids;
  std::uint32_t forward_calls;
  FinishReason reason;
};

Result<GenerationRun> run_generation(
    const ModelSpec &spec, const cpuref::TinyWeights &weights,
    const Tokenizer *verified_tokenizer, std::span<const TokenId> prompt,
    GenerationOptions options, std::ostream &out,
    const std::function<bool()> &is_cancelled);
```

- [ ] Add command tests for prompt `[1,2,3]`, temperature `1000`, seed `289`, and stops `Yp` and `pi`. At caps 2 and 3, both modes must report `emitted=2 forward_calls=2 status=stop`. Token stdout is `89\n112\n` and text stdout is empty. The runner test must assert that `generated_ids == {89, 112}` in both modes. The complete unstopped sequence is `89,112,105` (`Ypi`).
- [ ] Add a UTF-8 runner test for prompt `[1,2,3]`, temperature `1000`, seed `8`, max 2. Assert IDs `213,157` and exactly one flushed rendered chunk with bytes `D5 9D`. A recording stream buffer captures every flush. Add an ID-mode assertion that each line is flushed separately and a text-mode assertion that no synthetic newline is appended.
- [ ] Run the CLI regression cases against the current command first and capture the output-mode divergence. Run the new runner tests as soon as their target links.
- [ ] Move the existing prefill and decode calls, sampling, and output accounting into `run_generation`. Keep immutable prompt IDs and store generated IDs in append order. Check EOS before appending or writing. Feed the same non-EOS token into the decoder in either output mode when text or stop matching is requested. Record and emit the terminal token ID before ending, report a matched stop ahead of the cap, and schedule no forward after any terminal reason.
- [ ] Write exact rendered chunks or newline-delimited IDs and flush at each event. On normal EOS or cap, finalize the decoder according to its existing incomplete-byte policy. Derive `emitted` from `generated_ids.size()`. Return `io_error` for a failed output stream. Wire `generate_main` to the runner. For the initial implementation pass a predicate that always returns false until task 4 wires cancellation.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06[.](cli|generation|tokenizer)$'`. Confirm parity, no extra forward, preserved terminal history, event flushing, and UTF-8 bytes. Commit the streaming changes.

## Task 4 — Wire cooperative CLI cancellation

**Files**

`apps/cli/main.cpp`, `apps/cli/generation.cpp`, `tests/integration/cli.cpp`, `tests/integration/cli_generation.cpp`.

**Interfaces**

Use the existing runner cancellation predicate. Map `FinishReason::cancelled` to `status=cancelled` on stderr and exit `6` from the CLI.

- [ ] Add deterministic runner tests for cancellation before prefill and after the first observed output flush. Use the recording stream buffer to flip the test predicate after the first ID line. Verify prior output and history survive and no second forward occurs. In text mode, allow the prefill, post-forward, and pre-publication checks for seed `8`, then cancel at the next iteration's pre-forward check. Assert one retained ID `213`, one forward, and empty stdout because its UTF-8 byte is incomplete. Repeat with seed `289` and stop `Yp` to confirm a held stop prefix is discarded.
- [ ] Add subprocess cases for `SIGINT` and `SIGTERM`. Give a temporary fixture its own `manifest.json` FIFO. Use bounded polling to connect a parent writer after the child opens the FIFO, send the signal to that child, and provide the valid manifest bytes to unblock its read. Handle `EPIPE` in the parent when running against a baseline child that exits on the signal. Assert normal exit `6`, `status=cancelled`, empty stdout, and zero forwards. Use separate stdout/stderr pipes and a bounded wait that reaps the child on failure.
- [ ] Run the CLI and runner filters and record the current unhandled-signal or missing terminal result.
- [ ] Scope POSIX `sigaction` to the `generate` command. Install `SIGINT` and `SIGTERM` handlers before model I/O, restore previous handlers on exit, and let the handler only assign a `volatile std::sig_atomic_t` flag. Use `SA_RESTART` and check the flag on return from blocking I/O. Check cancellation before every forward, after the synchronous forward returns, and before writing a newly sampled token. Finish one committed output event at a time and keep normal stdout free of cancellation diagnostics.
- [ ] Rerun `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06[.](cli|generation)$'`. Save exit status, emitted count, and forward count for both cancellation checkpoints. Commit the cancellation changes.

## Task 5 — Automate the relocated install gate

**Files**

`tests/integration/installed_generate.cmake`, `CMakeLists.txt`, `.github/workflows/linux-arm64-ci.yml`, `docs/building.md`.

**Interfaces**

Register `T-M1-06.installed` on both platforms. Use a unique scratch directory under the build tree, pass the build directory, config and fixture path from CMake, and follow the existing installed-smoke cleanup bounds. [Existing smoke](../../../tests/integration/installed_smoke.cmake)

- [ ] Install into an empty prefix and move it to a second path. Stage the fixture's manifest, tokenizer, and weights in an unrelated working directory. Run the relocated executable by absolute path with a cleared environment and `PATH` set to an empty directory. Check that neither `python` nor `python3` resolves. Use `otool -L` on macOS or `ldd` on Linux to check for Python and MLX linkage in the portable CLI.
- [ ] Assert `generate --model ./tiny-gqa --tokens '[1,2,3]' --max-new-tokens 2 --greedy` exits `0`, stdout contains only `153\n237\n`, and stderr contains `emitted=2 forward_calls=2 status=max_tokens`. From the relocated install, assert `generate --model ./tiny-gqa --prompt ok --temperature 1000 --seed 4 --max-new-tokens 1 --text` writes exactly `D` and reports one forward. Run once without the staged model directory and assert exit `5` as a negative control.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06[.]installed$'`. Add a Linux ARM64 debug step running the full `^T-M1-06[.]` filter and uploading its transcript. The existing workflow's M0 filters do not exercise this gate.
- [ ] Document the install test, token/text stdout, exit `6`, and the verified fixture in `docs/building.md`. Commit the installed test, CI, and command documentation together.

## Task 6 — Publish dense KV and cursor atomically

**Files**

`backends/mlx/cache/dense_cache.hpp`, `backends/mlx/cache/dense_cache.cpp`, `src/state/sequence_cursor.hpp`, `src/state/sequence_cursor.cpp`, `tests/integration/dense_cache.cpp`, `tests/unit/sequence_cursor.cpp`, `.github/workflows/linux-arm64-ci.yml`.

**Interfaces**

Keep `DenseCache::create`, `reserve_append`, `DenseAppend::publish`, and `commit_step` entry points. Use the existing `DType` enum for `DenseConfig::kv_dtype`, defaulting to `DType::float16`. Add an internal `Sequence::prepare_commit(const CompletedStep &)` returning `Result<Sequence::PreparedCommit>`. A prepared commit is a move-only transition bound to its sequence, applied once under the same owner through `void publish() && noexcept`. Keep `Sequence::commit` as prepare plus publish.

- [ ] Extend `T-M1-05.dense`. Seed a valid committed prefix, snapshot K/V values, capacity, committed count, bytes moved, cursor, and both budget counters. Force an append that would grow the cache and reject each invalid completion independently.

  | Case | Expected |
  |---|---|
  | Append starts at a different position than the logical cursor, or its length differs from `step.query_count` | Invalid argument and unchanged live cache/cursor. |
  | Terminal completion also claims emission, or advances beyond history | Invalid argument and unchanged live cache/cursor. |
  | Missing layer, wrong candidate rank/head count/query count/head size, or wrong K or V dtype | Invalid argument and unchanged live cache/cursor. |
  | Failed attempts followed by a valid retry using the same original position | Both committed counts advance together. The old prefix and appended values match. Resident bytes equal the new allocation and transient reservation is zero. |
  | Identical shapes in FP16 and BF16 configs | Each cache uses the named MLX dtype and charges two bytes per element. A candidate of the other dtype is rejected. |
  | Zero dimensions or capacity, initial capacity above context, unsupported dtype, or overflowing allocation product | Typed error before array allocation and budget unchanged. |

  Compare rejected cases to the snapshot from before reservation, then verify budget and contents again following a valid retry. Keep existing successful direct-publish and cursor cases. Add a cursor-unit assertion that preparation alone changes no state, then publish and compare against the existing commit result.
- [ ] Build and run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-05[.](dense|cursor)$'`. Capture failures for the published-before-rejection path and candidate validation.
- [ ] Map FP16 and BF16 to their explicit MLX dtypes. Derive byte width from the validated dtype and check dimension ranges and products before allocating or reserving. Preserve the growth clamp and count old live roots in the transient reservation.
- [ ] Move the current cursor transition checks into `Sequence::prepare_commit`. Store only the next cursor and terminal bit and apply them without further validation or allocation. Keep the portable cursor independent of MLX and prevent an intervening sequence mutation between preparation and application under the single-owner contract.
- [ ] In `commit_step`, verify the sequence cursor matches `append.write_begin()` and the query count equals `append.write_end() - append.write_begin()`. Prepare the cursor. Before changing cache state, validate K and V for every layer against `[1, heads_kv, query_count, head_dim]` and the configured dtype. Reject a stale append whose start differs from the current cache count.
- [ ] Prepare and materialize all replacement roots while the old roots and reservation are held. Call this completion path after the producer's real fence. Use synchronous MLX evaluation for the replacement roots before moving them into the live cache. Drop the append's obsolete root references before releasing the transient charge. Apply the prepared cursor transition immediately after cache publication. Every validation failure aborts the append and preserves both live states. If device work has been submitted, reclamation requires a confirmed fence under RFC §14.2.
- [ ] Run the dense/cursor filter and `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-02[.]budget$|^T-M1-06[.]'`. Run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-05[.]cursor$'` in the portable workflow. Record the FP16/BF16 and rollback results and commit the MLX transaction changes.

## Task 7 — Record acceptance and close #16

**Files**

`artifacts/M1/M1.06/README.md`, new raw transcripts in `artifacts/M1/M1.06/`, `docs/model-support.md`, `CLAUDE.md`.

- [ ] Verify the combined revision on the nominated macOS ARM64 host and collect the Linux ARM64 debug transcript. Record the exact tested commit, platform and SDK, commands and exit codes, case counts, fixture and tokenizer locks, and evidence state per acceptance row.

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M1-02[.]budget$|^T-M1-05[.](cursor|dense)$|^T-M1-06[.]'
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
git diff --check
```

- [ ] Attach raw targeted CTest output, installed stdout/stderr and relocation/linkage results, deterministic sampler and golden tokenizer results, and the MLX rollback matrix. Append dated evidence to the existing README and retain the earlier transcript. Publish the `tiny-gqa` text recipe against the verified lock and record Qwen tokenizer qualification as `NOT_RUN` here. Refresh the project status in `CLAUDE.md` to describe the verified scope of `generate`.
- [ ] Map the issue's three acceptance boxes to tasks 1, 3–4, and 2/5 respectively. Link the dense transaction evidence for the additional work-package requirement. Mark each checkbox only when its evidence passes, link the merged PRs and tested revision, then close #16 as completed. A missing mandatory result keeps its item open.
