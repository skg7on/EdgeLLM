# M1.09 — Native Qwen2.5-1.5B-Instruct text generation

**Issue:** [#92](https://github.com/skg7on/EdgeLLM/issues/92)
**Date:** 2026-12-27
**Target:** Apple M5 (macOS 27.2.1, arm64), plus native Ubuntu 26.04 ARM64 portability
**Revision:** `b1ec62fa2ae8e82e938a57ba2492f91c99492977`
**Contract:** `T-M1-09` (`resolve`, `tokenizer`, `native`, `installed`)
**Evidence:** [gate.json](gate.json) · [gate-inputs.json](gate-inputs.json) · [parity.json](parity.json) · [memory.json](memory.json) · [transcripts](transcripts/)

The installed `edgellm generate` command accepts the unchanged, read-only
Qwen2.5-1.5B-Instruct affine 4-bit snapshot directly, resolves it by verified
content, renders the pinned Qwen2.5 chat template offline in C++, and streams
text through the native Apple MLX dense decoder with FP16 KV and a single
request budget. No Python, helper executable, copied manifest, conversion,
network or source checkout is used at runtime.

This package qualifies only Qwen2.5-1.5B-Instruct. Qwen3-4B remains `NOT_RUN`
for M1.10 ([#93](https://github.com/skg7on/EdgeLLM/issues/93)); the historical
M1 rollup and M1.08 GPU trace are preserved unchanged.

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Content resolution of unchanged/renamed read-only snapshot with trailing slash | **PASS** | `T-M1-09.resolve`, [parity.json](parity.json) |
| Baseline failures reproduced on the old CLI | **PASS** | [transcripts/baseline-failures.txt](transcripts/baseline-failures.txt) |
| Contradictory/altered roots, duplicate locks, escaping paths, conflicting template/tokenizer/vocab/merges/shard/index identities and oversized input rejected | **PASS** | `T-M1-09.resolve`, `T-M1-09.native` CLI view |
| Qwen2.5 NFC, pinned pretokenizer, byte-level BPE, added tokens and chat template | **PASS** | `T-M1-09.tokenizer` (20 raw, 8 templated vectors) |
| Locked MLX-LM streaming detokenizer: split UTF-8, split/overlapping stops, EOF prefixes, leading-space trim, single-space hold, incomplete-byte U+FFFD finalization and final flush | **PASS** | `T-M1-09.tokenizer` (11 streaming vectors), `T-M1-09.native` token 235 |
| Direct Apple MLX route: one real load, one selected model, all 28 layers validated, real forwards, FP16 cache at every commit | **PASS** | `T-M1-09.native`, observer callbacks |
| Exact greedy IDs and frozen slice parity for `capital-full` and `capital-split` | **PASS** | [parity.json](parity.json), 336 capture checks plus 48 post-publication committed K/V checks within frozen bounds, first mismatch `null` |
| Full vs chunked prefill on 128-token prompt, full and 32/32/32/32 | **PASS** | [parity.json](parity.json) |
| Short-chunk discrepancy beyond five decode steps | **RESOLVED BY EXPLICIT REJECTION** | failing schedules recorded; see below |
| Single request ledger: weights + retained materialized embedding + cache/append/candidates/scratch; B and B-1 | **PASS** | [memory.json](memory.json) |
| Context boundary `(2048,0)`, `(2048,1)`, `(2048,2)`, `(2049,0)` | **PASS / PASS / rejected / rejected** | [memory.json](memory.json) |
| Terminal EOS ID retained once and hidden from text; stop on last token; cancellation pending bytes; write failure; abort candidate; exact CLI token-235 ID and `--text` reproduction | **PASS** | `T-M1-09.native`, `T-M1-09.installed` |
| K/V digest rollback snapshots on B-1 rejection and growth cancellation | **PASS** | `T-M1-09.native`, [memory.json](memory.json) |
| Installed relocated CLI streams exact reference bytes/IDs with cleared offline environment | **PASS** | `T-M1-09.installed`, [transcripts/installed-acceptance.txt](transcripts/installed-acceptance.txt) |
| Debug, Release and separate tests-disabled Release installs; original `--prompt` without `--text` and both `--tokens` replays; Unicode notice | **PASS** | `T-M1-09.installed`, [transcripts/release-gates.txt](transcripts/release-gates.txt) |
| Native Ubuntu 26.04 ARM64 portable build | **PASS** | 50 passed, 1 MLX-only check skipped, [parity.json](parity.json) |
| Qwen3-4B native text | **NOT_RUN** | unchanged; separate M1.10 gate |

Exactly four M1.09 cases are registered in the Debug inventory:
`T-M1-09.native`, `T-M1-09.resolve`, `T-M1-09.tokenizer`, `T-M1-09.installed`.
All four executed and passed. The Mac regression filter
(`T-M0-01.core_audit|installed`, `M1-01..07`, `M1.09`, `M2-02.core_audit`)
passed 30/30 tests.

## Locks and frozen reference hashes

| Input | SHA-256 / identity |
|---|---|
| Qwen2.5 lock (`fixtures/manifests/qwen2.5-1.5b-instruct.json`) | `9a7a65ec20d168508ba0ea267b2a7acbea95dcfa20b95bb7e513000a6aa027ef` |
| Snapshot revision | `8b403126fc14f14cfc99bb4cfa72ecbc129ea677` |
| Config file hash (used for resolution) | `sha256:636d3e2a15e8914b8cf82b05cc2288a811f9bd93c3bf1afc00cab701a70b47c0` |
| Config semantic digest | `sha256:f4c47af769de46ac59942d5b1dfb5b080faced0392aebd57985d78dcaf5af9ef` |
| Tokenizer digest | `sha256:825aedf00e24538d1b3fe379c260ddbd4f670035250270c28625c49ff3917a70` |
| Template digest | `sha256:d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4` |
| Offline exporter | `tools/oracle/export_qwen_cli.py`, SHA-256 `f6006f696f24aad2e3c7fd64af98dc1e184062eacc0662dcf7a159ea29d6ff3b` |
| Frozen `acceptance/cli.json` | `a2cfe42427de673703514ee395455dd82e6decfb16be6a78a43cae3051209fb8` |
| Frozen `acceptance/prompt-ids.json` | `20f4165b7d2d8c80f61f3f6b890383bd2392495de12165b1c223a10d4fa03353` |
| Frozen `short/fixture.json` | `bef658ee59d4e90ec85fecc20b34089f9d6e62cead870019f879de9347ee0a1f` |
| Tokenizer vectors fixture | `4026ee3c40939b86bff52afc8f5a5870a73ca7e125da5b8c88e3d37c0ccfe7ad` |
| Pre-review control `cli.json` / exporter / vectors | `a4f54daf...` / `d9ed2ec4...` / `b83f0a50...` (see [transcripts/frozen-receipts.txt](transcripts/frozen-receipts.txt)) |

The offline exporter now renders through the locked MLX-LM streaming
detokenizer's `add_token` and `finalize` methods instead of copying a C++
decoder port. It produced a deterministic repeat (`cli.json` and
`prompt-ids.json` byte-identical). The accepted prompt's rendered bytes, input
IDs, generated IDs, 1162 decoded bytes and every receipt field hash are
unchanged from the pre-review control; only the exporter identity hash changed,
so `cli.json` is now `a2cfe424...`. The calibration anchor verified PASS with 19
full logits rows ([transcripts/oracle-check.txt](transcripts/oracle-check.txt)).
Acceptance reference: 34 prompt IDs (LE-u32 SHA-256
`b49d40b9af0b289f8fc84532e0869e02dc5d0555807aec0eda1589598e2560cc`), rendered
UTF-8 SHA-256 `3042bc959a51c4334e531de5927fd2209ac20bac0af6ac4e42f77f5c5663cbb5`,
256 generated IDs (LE-u32 SHA-256
`e0f14ad00dcfddf2cf18213b3fdcfed3a57edeb9e7993699615dc4c7ef9cd36e`), 1162
decoded bytes (SHA-256
`198421ea93817ca1363cf465cc0fd4bbef7e6b3bbec17a2ade8a891c12395e99`),
`finish_reason=max_tokens` normalized from reference `length`.

The tokenizer vector fixture was regenerated with the locked detokenizer.
Decoded fields now match locked rendering (leading first-space trim changes the
raw `whitespace-crlf`, `leading-spaces` and `adjacent-special` expectations;
the streaming `incomplete-utf8-eof` and 235 cases finalize as U+FFFD; 9 original
plus `incomplete-single-byte-235` and `leading-space-trim` streaming cases).
C++ raw token pieces and reference detokenizer bytes remain checked separately.

## Baseline failures

On the unmodified installed binary before M1.09, the accepted prompt command
against the original snapshot with a trailing slash exited 5 with empty stdout
and `error: cannot open .../manifest.json` (unconditional `load_spec` read). A
scratch directory containing only the tracked lock as `manifest.json` exited 4
with `error: model: unverified architecture` from `verify_recipe`. Both are
preserved in [transcripts/baseline-failures.txt](transcripts/baseline-failures.txt)
and are gone after the fix.

## Local resolution and checkpoint admission

`resolve_local_recipe` compiles both checked-in Qwen locks into an immutable
registry at build time (declared lock/generator dependencies, verified
regeneration and no build paths). Qwen selection uses the bounded raw
`config.json` bytes and the lock's recorded file SHA-256; directory basename and
config strings never select a recipe. It validates the parsed model spec,
quantization and inventory digests, the six tokenizer file entries, lock
identity, and `open_checkpoint` validates every shard/index length, shape,
dtype, offset, tied alias and streamed SHA-256 before device allocation.
Contradictory local manifests are compared canonically field-by-field against
the embedded lock; template, tokenizer, vocab, merges, shard and index digest
conflicts fail closed before checkpoint admission. The CLI regression uses a
real symlink view with each of those six mutations independently: exit 3,
empty stdout, no stats, no forward. Duplicate registry matches, escaping paths,
missing/extra/truncated shards, altered bytes and oversized input also fail
closed. The resolver returns the same `LocalRecipe` fields for injected
portable roots and the real snapshot under a renamed read-only symlink view
with a trailing slash; the root file set and all 11 file digests are verified
unchanged. Plain `--tokens` without text or stops retains its tokenizer-I/O
bypass.

The MLX loader streams each shard through a charged header/read frame and hashes
the bytes it copies into MLX arrays; a file changed between resolution and
loading is rejected with no published model and no outstanding charge.

## Tokenizer and per-field vectors

`QwenTokenizer` verifies all six locked tokenizer files, the template digest and
the vocab/merges component digests before opening text work. It implements
Unicode 16.0.0 NFC (vendored compact tables with
`third_party/unicode_nfc/PROVENANCE.json` and configure-time digest checks; the
M0-bound `cmake/dependencies.lock.json` stays byte-identical per the M1.01
precedent), the pinned isolated Qwen split regex, byte-level BPE, added-token
normalization/spacing flags, and the pinned Qwen2.5 system policy with no
automatic BOS. `decode_piece` returns whole token byte sequences.

`QwenStreamingDetokenizer` matches the locked MLX-LM
`BPEStreamingDetokenizer` for Qwen (`clean_up_tokenization_spaces=false`): it
holds a trailing incomplete UTF-8 sequence and single-space token, trims one
leading space from the first emitted text, and finalizes incomplete trailing
bytes with maximal-subpart U+FFFD replacement identical to Python
`decode("utf-8", "replace")`. The shared CLI renderer uses this policy for
Qwen; `StreamDecoder` continues to hold stop prefixes (and the historical tiny
CPU path is unchanged). The offline exporter uses the locked
`tokenizer.detokenizer` directly (`add_token`, `last_segment`, `finalize`) plus
an independent stop-prefix matcher. Complete split emoji bytes, split and
mid-piece stops, EOS hiding, cancellation and finalization are tested on both
sides; `--tokens '[100,100,100,100,100]' --max-new-tokens 1 --text` now emits
token 235 as `efbfbd` (U+FFFD) instead of empty output.

Special IDs 151643 (pad), 151644 (message start) and 151645 (message end/EOS)
are checked. Plain `--tokens` without text or stops opens no tokenizer files; a
model view missing tokenizer resources fails before forward in text modes.
Corrupted tokenizer/vocab/merge/template files are rejected (including after
matching file hashes to exercise component digest checks) and malformed UTF-8
or invalid IDs fail.

The 20 raw, 8 templated and 11 streaming vectors in
`fixtures/qwen2.5/tokenizer-vectors.json` cover empty input, composed and
decomposed é, CJK, emoji/ZWJ, Arabic, digits, contractions, CRLF, tabs, trailing
and multiple spaces, adjacent special literals, split emoji bytes, stops split
across three pieces, a stop completed mid-piece, overlapping stops, partial
stop prefixes at EOF, incomplete trailing UTF-8 (9284 and 235), leading-space
trimming and final flush.

## Direct Apple MLX control

The private MLX-free header `apps/cli/qwen_generation.hpp` exposes
`run_qwen_generation` with an injectable test-process observer, including a
`on_cache_snapshot` callback that reports committed K/V SHA-256 digests and
budget state. The Apple implementation validates the Qwen2.5 profile before
weight loading, binds 28 layers with hidden 1536, 12 query heads, two KV heads
and head dimension 128, checks Q/K/V biases, packed uint32 weights,
FP16 scales/biases/norms/embedding and the tied packed `lm_head` (quantized
matmul). Model validation covers all 28 layers (a malformed final
`layers.27.down_proj` is rejected by a direct validator test). After binding and
validation it reserves, commits and retains the materialized embedding charge
before `eval`/`synchronize` and releases it only after model/weight
destruction. It inspects materialized cache buffers at every commit (FP16
despite both configs declaring `bfloat16`), and publishes each emitted ID once.
The final prefill chunk produces the first token; decode processes only the
previous emitted ID; logits are requested only at sampling frontiers. EOS/stop
terminal IDs are retained exactly once while their bytes are hidden, and
cancellation is honored before submit and before publication. A test-only
helper and the installed CLI share the same driver.

Numerical parity for `capital-full` and `capital-split` (`2/2/1`) requires exact
greedy IDs `[12095, 13, 12095]` and 336 boundary capture comparisons (embedding,
selected layer slices, final raw logits and candidate K/V). After each
publication, the committed K/V slices for layers 0, 14 and 27 are read back and
compared again against the frozen FP16 bounds: 8 steps × 3 layers × 2 tensors =
48 post-publication checks, 384 comparisons total, zero mismatches. The
128-token `[100]*128` prompt produces
`[235,76565,198,13874,19324,33975,20030,2142,374,264,943,315,3590,7203,429,21538]`
identically for full prefill and four 32-token chunks (`committed_kv=143`,
`capacity=256`).

### Short-chunk schedule audit

Running the 128-token prompt for 16 greedy tokens before adding the explicit
guard showed exact parity for chunk sizes 1–5, 26, 32, 33 and 64, and a
divergence after five emitted IDs for chunk sizes 6, 7, 8, 12, 16, 17, 20, 24,
25, 28, 29, 30, 31, 40 and 127. The direct driver now advertises and admits only
full prefill, chunked schedules of at most four chunks with every chunk at least
32 tokens, and the short-prompt diagnostic envelope (prompt ≤8 tokens, ≤4
chunks, covering the five-token `2/2/1` case). Any other requested split fails
with `unsupported_capability` before loading weights; it is never silently
switched to full prefill.

## Memory and rollback

One `LocalBudget` outlives staging, resident weights, the retained materialized
FP16 embedding table, dense-cache old/replacement roots, incremental candidate
K/V roots, frontier logits scratch and retained copies; tied embedding storage
and old-root handles are counted once. For FP16, K and V cost
`2 × 28 × 2 × 128 × 2 = 28,672` bytes per slot; the dense payload is
`3,670,016` bytes at 128 slots and `7,340,032` at 256 slots. The materialized
embedding table is `151,936 × 1,536 × 2 = 466,747,392` bytes and is reserved,
committed and retained before evaluation. The corrected combined request peak
for the 128-token prompt with two new tokens is
`868,547,584 + 466,747,392 + 7,340,032 + 3,670,016 + 28,672 + 1,519,360 =
1,347,853,056` bytes. The pre-review peak `881,105,664` that omitted the
embedding is now rejected with `resource_exhausted` before model load, and a
cap equal to packed weights plus embedding still rejects the combined cache
peak.

Exact-peak reservations succeed and `B-1` fails with `resource_exhausted` for
load, the 128→256 growth with the old allocation charged until publish, and the
combined request. `on_cache_snapshot` proves committed K/V digests, cursor
(`committed_kv=128`), capacity (`128`), published IDs (`235`), resident charge
(`1,338,964,992 = weights + embedding + B(128)`) and released temporary
reservations (`0`) are unchanged after B-1 rejection and after aborting a
submitted growth candidate by cancellation. Aborted candidates in the prefill
and growth paths release both resident delta and peak without publication, and
repeated load/unload leaves zero live models or charges. See
[memory.json](memory.json) for modeled bytes, the MLX allocator peak and
process maxrss, with units and sampling points kept separate.

## Installation and relocation

`EDGELLM_TESTS=OFF` builds still produce the driver and dense cache. `edgellm`
is linked to MLX only on Apple with MLX enabled, rewritten to
`@rpath/libmlx.dylib`, given `@loader_path/../lib`, re-signed during install and
packaged with the tested `libmlx.dylib`, `mlx.metallib`, the project `LICENSE`
and the vendored Unicode notice `LICENSE.UNICODE-3.0.txt`. The installed gate
runs from a fresh relocated prefix with only that prefix's `bin` on `PATH` and
a cleared environment: it verifies the Unicode notice, streamed delivery of
the first byte before the child exits, exact 1162-byte/256-ID output, explicit
`--greedy` equality, original `--prompt` without `--text` matching all 256 IDs
and stats, `prompt-ids.json` replay with and without `--text`, matching stats
and receipt hashes, root digests unchanged, bundled library load and hashes,
and failure followed by restore when libmlx, metallib, or model tokenizer files
are withheld. The test-only native helper is not installed. The smoke and core
audits continue to reject MLX in the portable core/archive/consumer and in an
MLX-off CLI (with negative controls); an MLX-enabled Apple CLI is required to
link the expected library and relocated rpath.

## Evidence retention

Structured summaries and redacted/short transcripts are retained under
`artifacts/M1/M1.09/`. Raw full CTest transcripts (`debug-regressions.txt`,
`linux-arm64-debug.txt`, `m109-cases.txt`) were pruned after summarization and
remain retrievable from Git history at the pre-prune snapshot commit
`84cbf005b45a6511f9058d0b4962616dbc5f9757` (the push before review fixes).
Reproduction commands are in [gate-inputs.json](gate-inputs.json); the raw
snapshot can be inspected with:

```sh
git show 84cbf005b45a6511f9058d0b4962616dbc5f9757:artifacts/M1/M1.09/transcripts/linux-arm64-debug.txt
git show 84cbf005b45a6511f9058d0b4962616dbc5f9757:artifacts/M1/M1.09/transcripts/debug-regressions.txt
git show 84cbf005b45a6511f9058d0b4962616dbc5f9757:artifacts/M1/M1.09/transcripts/m109-cases.txt
```

## Commands

```sh
cmake --preset macos-arm64-debug -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-09[.]'
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-(M0-01[.](core_audit|installed)|M1-(0[1-7]|09)[.]|M2-02[.]core_audit)'

cmake --preset macos-arm64-release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset macos-arm64-release
ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M1-09[.]installed$'

scratch="$(mktemp -d)"
cmake --preset macos-arm64-release -B "$scratch/build" -DEDGELLM_TESTS=OFF
cmake --build "$scratch/build"
cmake --install "$scratch/build" --prefix "$scratch/stage"
mv "$scratch/stage" "$scratch/moved"
mkdir "$scratch/empty"
(cd "$scratch/empty" && env -i PATH="$scratch/moved/bin" HOME="$scratch/empty" \
  edgellm generate --model "$QWEN25_MODEL_ROOT" \
  --prompt "explain how kv cache works" --max-new-tokens 256 --text)

cmake --preset linux-arm64-debug
cmake --build --preset linux-arm64-debug
ctest --preset linux-arm64-debug --no-tests=error --output-on-failure
```

## Handoff

[M1.10](https://github.com/skg7on/EdgeLLM/issues/93) reuses the resolver,
tokenizer text adapter, driver entry point, observer and install harness with
its own Qwen3 BF16 qualification. [M2.06](https://github.com/skg7on/EdgeLLM/issues/23)
takes the frozen direct control for `T-M2-06.qwen25`; [#51](https://github.com/skg7on/EdgeLLM/issues/51)
and `T-M7-05.qwen25` keep the same command and digests. Only Qwen2.5 is marked
supported by this package.
