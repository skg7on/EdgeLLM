# M1.10 — Native Qwen3-4B inference and text generation

**Issue:** [#93](https://github.com/skg7on/EdgeLLM/issues/93)
**Date:** 2026-12-27
**Target:** Apple M5 (macOS 27.2.1, arm64), Apple clang 21.0.0, CMake 4.2.3, MLX 0.30.5
**Revision:** `52ffed7ad5797933f36310c370f7f2d8dba4774e`
**Contract:** `T-M1-10` (`bf16`, `tokenizer`, `native`, `installed`)
**Evidence:** [gate.json](gate.json) · [gate-inputs.json](gate-inputs.json) · [divergence.json](divergence.json) · [parity.json](parity.json) · [memory.json](memory.json) · [transcripts](transcripts/)

The installed `edgellm generate` command accepts the unchanged, read-only
Qwen3-4B affine 4-bit snapshot directly, resolves it by verified content,
renders the pinned Qwen3 chat template offline in C++ with
`enable_thinking=false` by default, and streams text through the native Apple
MLX dense decoder with BF16 KV and a single request ledger. No Python, helper
executable, copied manifest, conversion, network or source checkout is used at
runtime. The historical M1.07 evidence and M1.08 GPU trace are preserved
unchanged. Qwen3-8B remains unsupported.

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Content resolution of unchanged/renamed read-only snapshot with trailing slash; raw config SHA `b5efdcf3…` independently from semantic/inventory digests | **PASS** | `T-M1-10.native`, [parity.json](parity.json) |
| Conflicting manifest, unknown config, swapped shard/index, mutated tensor digest, non-BF16 recipe and unsupported 8B/derived-head-dim profiles rejected without fallback | **PASS** | `T-M1-10.native` |
| 904 physical tensor entries, 36 layers, hidden 2560, 32 Q / 8 KV heads, explicit head dim 128, intermediate 9728, vocab 151936, Q `[4096,2560]`, K/V `[1024,2560]`, O `[2560,4096]`, per-head Q/K RMSNorm `[128]`, tied output, no biases | **PASS** | `T-M1-10.native`, [parity.json](parity.json) |
| M1.07 historical near-tie reproduced and frozen; matched schedule `15+1` exact IDs `[804,198,16,13,3070]` including tie `16`/`220` margin `0.0`; full-prefill schedule mismatch identified as cause and native benchmark aligned | **PASS** | [divergence.json](divergence.json), `T-M1-10.bf16` |
| Frozen M0.03 short fixture: 546 selected array checks and 78 post-publication K/V checks across full, `2/2/1` chunked, and teacher-forced cases; BF16 tolerances `atol=0.0005`, `rtol=0.008` unchanged | **PASS** | `T-M1-10.native`, [parity.json](parity.json) |
| Per-head Q/K norm before split-half RoPE: missing norm first corrupts `q_before_rope`; post-RoPE norm control first corrupts `q_after_rope`; validator rejects missing norm, changed scale dtype, wrong KV width | **PASS** | `T-M1-10.native`, [parity.json](parity.json) |
| Both Qwen3 template variants: off default 17 IDs and on 13 IDs with frozen hashes; default exporter equals explicit false; template mutation and swapped Qwen2.5 asset rejected | **PASS** | `T-M1-10.tokenizer`, `T-M1-10.installed`, [parity.json](parity.json) |
| Qwen3 tokenizer vectors: 21 raw, 16 templated, 12 streaming, 151,669-ID scan digest, special IDs, Unicode, NFC, merge-array format | **PASS** | `T-M1-10.tokenizer` |
| Direct native route: one MLX load, 36 layers, BF16 KV at every commit, exact greedy IDs for default chat input, both template ID sequences, full and advertised 32/64/65 chunk schedules; unsupported schedules rejected | **PASS** | `T-M1-10.native` |
| Single request ledger: weights + embedding + cache + candidates + growth + scratch; `B`/`B−1` at load, prefill and growth; cache charge `18,874,368 → 37,748,736` bytes; rollback/cancellation preserve cursor, capacity, charges and K/V digests; MLX peak and process maxrss recorded separately | **PASS** | `T-M1-10.native`, [memory.json](memory.json) |
| Context boundary `(2048,0)`, `(2048,1)`, `(2048,2)`, `(2049,0)`; zero-output no forward | **PASS / PASS / rejected / rejected** | `T-M1-10.native`, [memory.json](memory.json) |
| EOS terminal ID retained once and hidden from text; Unicode label preserved; stop on final token; cancellation before prefill and during decode; one terminal outcome | **PASS** | `T-M1-10.native`, `T-M1-10.installed` |
| Installed relocated CLI streams exact 17-prompt/256-ID/1266-byte receipt from cleared environment; `--greedy`, `--prompt` without `--text`, `--tokens` with/without `--text`, near-tie input replay, EOS and stop-on-final-token; receipt identity rejects mismatched Qwen2.5 receipt | **PASS** | `T-M1-10.installed`, [transcripts/installed-acceptance.txt](transcripts/installed-acceptance.txt) |
| Debug, Release and separate tests-disabled Release installs; four registered cases per model; joint M1.09 regressions | **PASS** | [transcripts/debug-qwen3.txt](transcripts/debug-qwen3.txt), [transcripts/release-gates.txt](transcripts/release-gates.txt) |
| Portable MLX-disabled build on macOS host (53/53 tests, including `T-M1-10.tokenizer`) | **PASS** | [transcripts/release-gates.txt](transcripts/release-gates.txt) |
| Native Linux ARM64 run | **NOT_RUN** | No Linux ARM64 host in this session |

Exactly four M1.10 cases are registered in the Debug inventory:
`T-M1-10.bf16`, `T-M1-10.tokenizer`, `T-M1-10.native`, `T-M1-10.installed`.
Together with the four M1.09 cases (`native`, `resolve`, `tokenizer`,
`installed`) the inventory has four cases per model (eight total).

## Historical divergence

The M1.07 failure is preserved at [M1.07/README.md](../M1.07/README.md).
Replaying the historical input (16 tokens of ID 100, 4 decode tokens, no
warmup) against the offline MLX-LM reference shows the reference prefill was
split `15+1` by `generate_step` (`prefill_step_size=16` leaves the last prompt
token for the first logits step), while the native benchmark forwarded all 16
tokens in one step. At output index 2 the split schedule's BF16 logits are an
exact tie: raw scores `16=14.0625`, `220=14.0625` (selection log-probs
`-3.0625`, margin `0.0`), resolved to the lower ID `16`. The full-prefill
native path computed logits one BF16 step apart (`margin 0.0625`) and chose
`220`; the reference sequence `[804,198,16,13,3070]` and native sequence
`[804,198,220,220,16]` first differ at output index 2.

The historical failing report is commit `c3ab5a68`; the same full-prefill
native-versus-split-reference mismatch was re-observed at the M1.10 base
revision before any math change. No tolerance, precision or token override was
used. The demonstrated cause was a mismatched prefill chunk boundary in the
M1.07 benchmark. `native_bench` now
uses the same `prompt[:-1]` then final-token boundary as MLX-LM
`generate_step`; the matched `15+1` replay passes teacher-forced and free
greedy decoding with exact IDs, candidate IDs and frozen logit tolerances.
The replay descriptor and per-step candidates are in
[divergence.json](divergence.json) and [fixtures/qwen3/replay-case.json](../../../fixtures/qwen3/replay-case.json).
`T-M1-10.bf16` pins the replayed descriptor to the checked-in five-output case,
requires the historical near-tie at output index 2, rejects nonfinite logits
and candidate values before ranking/comparison, and includes negative tests for
a shortened two-output replay and a NaN reference logit. Each negative test
copies the complete valid oracle, asserts that it loads, applies only the
intended mutation and checks the specific rejection reason. The replay
comparator rejects empty or truncated candidate lists. `edgellm-native-bench`
rejects `--prompt-tokens 0` before model loading (CLI regression in
T-M1-10.native). The qualification revision is `52ffed7`; the first-review
hardening rerun was on `97fc95b` and the second-review negative-test follow-up
on `31f4094` (see [gate-inputs.json](gate-inputs.json)).

## Locks and frozen reference hashes

| Input | SHA-256 / identity |
|---|---|
| Qwen3 lock (`fixtures/manifests/qwen3-4b.json`) | `8e2a5d39ac06659d5e05f5417cbde12495103e5cc122b673d9f708ec7b797685` |
| Snapshot revision | `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25` |
| Config raw file SHA | `sha256:b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b` |
| Config semantic digest | `sha256:d7f0811a4ce2947516e3c173c05eba5b612208d9b2ccad71d0ca4b03700fe23b` |
| Inventory digest / manifest digest | `sha256:b6fc89cb5c7ce7c106c0c74820710e5234b361a5c4d45959dd63d28abf0759e9` / `sha256:a1330f1670d98f8fc17bca3c5260cef1bb42b904f858de57ca31eeb5d74d2cf1` |
| Tokenizer digest / template SHA | `sha256:a92094af5d08ce58c286b3c214d74f8f7fef619a45465e118e25ab5d45cf6eca` / `sha256:87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5` |
| Qwen3 tokenizer vectors | `eaf77b11847366b956e39070e4e19378e163052e20e96dcc635f7bfc72857a2e` |
| Replay descriptor | `ca6c403f5a66b60bc04236586b21d222c5d583a3593985d174c532f21c637d22` |
| Offline CLI exporter | `4f53a5aae7d254291a3c822ce4d7993bc2156e070eea4364ec7e6e8f249514b2` |
| Replay exporter | `d947ca9593bae261a553c1eacee8eb1d0506971afc4f92fc122a39c3484721b8` |
| Frozen `false/cli.json` / `prompt-ids.json` | `bd1a3ae2a2a444a2eed439a040a9dee8cc3e0ddf080334922afad682a344d93e` / `76e24ef158bf0b17aeaf50cffc594d6560919369843ddc9b1cc05b0544b2cca2` |
| Frozen `true/cli.json` / `prompt-ids.json` | `d7bb9d73d86543bf727fe4cfa83b9af021571c3c2ee69564472feb9507e12844` / `64514eba34dad856c8c0faaa4eb1f4383f32f028546ffa8a5b180f1f7307b134` |
| Frozen `short/fixture.json` | `76c357466c03608fee82c565fc6ca2f53caab508a1362636082aec5c048b1681` |
| Replay oracle `oracle/reference.json` | `fbda7b016c535a1ca270eb2b3e8ce25e8ba5ff4ce521d8e33a959da27d781d69` |
| Oracle anchor verify (`oracle-check.json`) | `372f075069b0d8f658e08886da0aebf479872da5026d0c7a54454393a11f044f` |

The acceptance prompt renders 17 input IDs with thinking off (default) and 13
with thinking on. Hashes match the frozen table:
off `rendered 8c7fe493…`, `IDs 13183deb…`; on `rendered 9deee8d9…`,
`IDs 55dfe4d9…`. A repeat export with `--enable-thinking` omitted is
byte-identical to explicit `false`; a repeat replay export is byte-identical to
the first `reference.json`.

## Independent memory record

The modeled ledger for Qwen3 BF16 KV uses `2 × 36 × 8 × 128 × 2 = 147,456`
bytes per slot. Packed weights payload is `2,262,920,192` bytes (+ `102,337`
header = `2,263,022,529`-byte shard), materialized embedding `777,912,320`
bytes, frontier scratch `1,519,360` bytes, 128-slot cache `18,874,368` bytes
and 256-slot cache `37,748,736` bytes. Measured combined growth peak is
`3,099,122,432` ledger bytes with MLX allocator peak `3,368,025,396` bytes and
process maxrss `2,395,406,336` bytes recorded separately. Exact `B` succeeds and
`B−1` rejects at materialized load, full-prompt prefill, and growth reserves
while preserving cursor, capacity, charges and K/V digests. See
[memory.json](memory.json).

## Installation and relocation

`EDGELLM_TESTS=OFF` Release builds still produce the driver and dense cache and
install a self-contained `edgellm` linked to bundled `@rpath/libmlx.dylib`
with `mlx.metallib`, project `LICENSE` and Unicode notice. The installed gate
runs from a moved prefix in an empty working directory with a cleared
environment, verifies streamed UTF-8 before process exit, exact 1266-byte /
256-ID output, explicit `--greedy`, prompt-without-text IDs, `--tokens` ID and
text replay, EOS/Unicode, stop-on-final-token, near-tie input replay, receipt
identity checks (including rejection of a Qwen2.5 receipt) and unchanged
snapshot digests. The test-only native helper is not installed. The full run
is summarized in [transcripts/installed-acceptance.txt](transcripts/installed-acceptance.txt).

## Evidence retention

No raw logs, full arrays or model snapshots are committed. Raw receipts,
arrays and logs remain in the ignored local store `.cache/m1.10-cases`, and
every reproduction command and input digest is recorded in
[gate-inputs.json](gate-inputs.json). Summary evidence and redacted/short
transcripts live under `artifacts/M1/M1.10/`.

## Handoff

The qualified Qwen3 control, with `T-M1-10` cases, frozen template/tokenizer
vectors and the Qwen3 snapshot digests, is handed to
[#23](https://github.com/skg7on/EdgeLLM/issues/23) for `T-M2-06.qwen3`,
[#47](https://github.com/skg7on/EdgeLLM/issues/47) for versioned catalog checks
and [#51](https://github.com/skg7on/EdgeLLM/issues/51) for `T-M7-05.qwen3`.
The existing M1.07 throughput shortfall remains for M5; the M1.08 GPU trace is
preserved unchanged.
