# M1.06 — token-ID generation, reference sampling and streaming

> **Raw evidence pruned.** Raw test log `ctest.log` was pruned from this
> directory; summary evidence is retained and the raw snapshot remains in git
> history at `b48d0e22bbe09ef045e713fee134cbc53bce17e3`.

**Date:** 2026-12-06
**Work package:** M1.06 — expose token-ID generation, reference sampling and streaming (issue #16)
**Branch:** `feat/m1-06-token-id-sampling-streaming` (worktree)
**Contract:** `T-M1-06` (`tests/unit/sampler.cpp`, `tests/golden/tokenizer.cpp`, `tests/integration/cli.cpp`)
**Revision:** `8714899`

The portable reference sampler, byte-level tokenizer/template, streaming
detokenizer and the `edgellm generate` CLI are implemented in C++ and pass the
T-M1-06 package on macOS ARM64. The token-ID CLI runs from the install prefix
with Python absent. [Implementation plan](../../../docs/superpowers/plans/2026-12-06-m1-06-token-id-sampling-streaming.md)

## Evidence states

| Item | State | Evidence |
|---|---|---|
| Lowest-ID greedy tie and distinct argmax | **PASS** | `T-M1-06.sampler` |
| Interleaved seeded requests match their solo sequences | **PASS** | `T-M1-06.sampler` |
| Sampler validation (empty/NaN/+inf/all-masked/options) | **PASS** | `T-M1-06.sampler` |
| top-p frequency sanity on synthetic logits | **PASS** | `T-M1-06.sampler` |
| Byte-level tokenizer/template fixture parity (12 fixtures) | **PASS** | `T-M1-06.tokenizer` |
| Split UTF-8, split stop string, overlapping stops, held-back prefixes | **PASS** | `T-M1-06.tokenizer` |
| Zero-output request makes zero forward calls | **PASS** | `T-M1-06.cli` |
| Token-ID generation emits exactly `--max-new-tokens` IDs | **PASS** | `T-M1-06.cli` |
| Prompt-context overflow rejected with exit 3 | **PASS** | `T-M1-06.cli` |
| Malformed `--tokens` rejected with exit 3 | **PASS** | `T-M1-06.cli` |
| Installed token-ID CLI runs with Python absent | **PASS** | `cmake --install` + `edgellm generate` |
| Real-model tokenizer (Qwen2.5/Qwen3 BPE) | **NOT_RUN** | only the tiny byte-level recipe is advertised |

## What was produced

| Component | Files |
|---|---|
| Reference sampler (`SamplingOptions`, `RequestRng`, `sample`) | `src/sampling/reference.{hpp,cpp}` |
| Byte-level tokenizer + chat template | `src/tokenizer/adapter.{hpp,cpp}` |
| Streaming detokenizer (stop strings + UTF-8 buffering) | `src/tokenizer/stream_decoder.{hpp,cpp}` |
| Shared tiny-weight loader | `backends/cpu_ref/load_tiny.{hpp,cpp}` |
| Reference past helpers | `backends/cpu_ref/decoder.{hpp,cpp}` |
| `edgellm generate` command | `apps/cli/main.cpp` |
| Tests | `tests/unit/sampler.cpp`, `tests/golden/tokenizer.cpp`, `tests/integration/cli.cpp` |

## Acceptance mapping

1. **Lowest-ID greedy, independent seeded streams, sampler validation, BOS/EOS
   and max-output behavior; a zero-output request makes zero forward calls.**
   `PASS` — `T-M1-06.sampler` asserts the `[2,2,1] -> 0` tie, the interleaved
   seed independence, and the validation matrix; `T-M1-06.cli` asserts
   `--max-new-tokens 0` reports `forward_calls=0 emitted=0`.
2. **Split and overlapping stop strings, split UTF-8, cancellation and typed
   exits; preserve token history while applying stop behavior to text.**
   `PASS` — `T-M1-06.tokenizer` splits a stop string and a UTF-8 code point
   across feeds and exercises overlapping stops; `T-M1-06.cli` asserts the
   typed `invalid_argument` exit code (3) for malformed input and context
   overflow.
3. **Run the relocated token-ID CLI with Python absent; publish verified text
   recipes and save sampler vectors and golden tokenizer results.** `PASS` —
   `cmake --install` + `edgellm generate --model fixtures/tiny-gqa --tokens
   '[1,2,3]' --max-new-tokens 2 --greedy` emits two token IDs with no Python;
   the tokenizer parity and sampler vectors are below.

## Locks

The CLI consumes `fixtures/tiny-gqa/manifest.json`, `tokenizer.json` and
`weights/{index.json,tensors.bin}` (the M0.03 synthetic fixture). Digests:

| Lock | sha256 |
|---|---|
| config | `853aa8f1ffb119aa6ae47a37ab297ff4d035a94eef83898141e46bf7d2d40bbb` |
| tokenizer | `ac34141bac924f27db46e36089073d4152617ccd18e7ef131ea87d7c88b6c1ad` |
| weight | `0dac11d247c8e119ea4966f24b99f658ad19a6a40267919f6581171e381df246` |
| fixture | `6f22aaf2fde84569ecf9569fd0a944a4e9aa4a662e8d474a79bf93966b9ffc78` |

## Sampler RNG vector

`RequestRng` is xoshiro256\*\* seeded by splitmix64. The seed mapping is pinned:

```
seed = 0x9e3779b97f4a7c15
first next_u64() = 0x422ea740d0977210
next_uniform()   = 0.2585243733634266  // (next_u64() >> 11) * 2^-53
```

## Tokenizer support rows

| Recipe | kind | normalization | matching | template | Status |
|---|---|---|---|---|---|
| tiny-gqa | byte-level | none | added-only | tiny-chatml `[bos,user]+bytes+[eos]` | **PASS** |
| Qwen2.5-1.5B-Instruct | byte-level BPE | NFC | — | — | NOT_RUN |
| Qwen3-4B | byte-level BPE | NFC | — | — | NOT_RUN |

## Commands

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06'

# Regression for the refactored loader and past helpers.
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-0[135]|^T-M0-01.format'

# Installed token-ID CLI smoke (Python absent).
cmake --install build/macos-arm64-debug --prefix /tmp/edgellm-m106-prefix
/tmp/edgellm-m106-prefix/bin/edgellm generate --model fixtures/tiny-gqa \
  --tokens '[1,2,3]' --max-new-tokens 2 --greedy
```

The registered result: `T-M1-06.sampler`, `T-M1-06.tokenizer` and
`T-M1-06.cli` all passed. The wider regression
(`T-M1-01`, `T-M1-03`, `T-M1-05`, `T-M0-01.format`) also passed.

## Acceptance closure (2026-12-12)

Revision `7b3fab1` (6 commits on `feat/m1-06-acceptance-closure`). Full suite: **51/51 pass** on macOS ARM64.

| Acceptance row | Tests | State |
|---|---|---|
| Lowest-ID greedy, seeded streams, sampler validation, BOS/context/EOS/max-output, zero-output | `T-M1-06.sampler`, `T-M1-06.cli` | **PASS** |
| Split/overlapping stop strings, split UTF-8, cancellation, typed exits, token history preserved | `T-M1-06.tokenizer`, `T-M1-06.generation`, `T-M1-06.cli` | **PASS** |
| Relocated token-ID CLI with Python absent; verified text recipe | `T-M1-06.installed` | **PASS** |
| Dense KV/cursor atomic publish, rollback, and FP16/BF16 dtype | `T-M1-05.dense`, `T-M1-05.cursor`, `T-M1-06.sampler` (top-k bound) | **PASS** |

Qwen2.5/Qwen3 byte-level-BPE tokenizer qualification: **NOT_RUN** (M1.07). The
`tiny-gqa` byte-level recipe is the only advertised text recipe.
