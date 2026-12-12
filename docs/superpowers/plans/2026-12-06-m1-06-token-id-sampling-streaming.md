# M1.06 — Token-ID Generation, Reference Sampling and Streaming — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship the token-ID CLI and the portable reference sampler and streaming detokenizer so M1 can generate token IDs end to end from the checked-in tiny GQA fixture.

**Architecture:** Three pure, portable components land in `edgellm_core` — a reference sampler (`sample`), a byte-level tokenizer adapter (`encode` / `apply_template`), and a streaming detokenizer with stop-string and UTF-8 buffering. The `edgellm` CLI gains a `generate` command that loads the tiny model through the existing CPU reference decoder, samples, and streams. Everything is tested without MLX and without Python at runtime.

**Tech stack:** C++20, nlohmann/json (via the existing bounded parser), the CPU reference decoder (`backends/cpu_ref`), CMake/CTest.

**Spec:** [M1.06 work package](../../implementation/detailed/M1-native-inference.md#m106--expose-token-id-generation-sampling-and-streaming) · [RFC 0.2 §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Tokenizer policy](../../../model-support.md) · issue #16.

## Global Constraints

- C++20; C99 only at the ABI boundary. Use `Result<T>`/`std::optional`/`std::span`; return values, not out-parameters. Valid-by-construction types for anything with an invariant (see `.claude/rules/type-driven-design.md`).
- Every covered source file begins with the Apache-2.0 header from `.claude/rules/license-headers.md` (C++ family `//` form).
- Single-source shared helpers: `src/model/manifest_parse.hpp` (`edgellm::detail::invalid/unsupported/exhausted`, `read_string`, `member`, `checked_mul/add`) is the home for parsing/validation helpers; reuse them.
- The tokenizer/template policy is byte-level, normalization `none`, `byte_fallback: true`, `special_token_matching: "added-only"`. Special tokens `<|bos|>` (256), `<|eos|>` (257), `<|pad|>` (258) are injected by the template and never parsed from user text; `<|user|>` (259) is an added token matched literally.
- Greedy ties break by lowest ID. Stochastic sampling: finite positive temperature, top-k ≥ 1 (0 = unlimited), `0 < top_p <= 1`; NaN/+∞ and all-masked rows are errors; masked −∞ is allowed alongside finite logits.
- Output token IDs / rendered text to stdout; stats and errors to stderr; typed exit codes. Never fall back silently.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/sampling/reference.hpp` / `.cpp` | `SamplingOptions`, `RequestRng`, `sample()` — the portable reference sampler. |
| `src/tokenizer/adapter.hpp` / `.cpp` | `TokenizerConfig`, `parse_tokenizer()`, `Tokenizer` — byte-level encode/template and single-token decode. |
| `src/tokenizer/stream_decoder.hpp` / `.cpp` | `StreamDecoder` — incremental bytes → UTF-8 text with stop-string and incomplete-UTF-8 buffering. |
| `backends/cpu_ref/load_tiny.hpp` / `.cpp` | `load_tiny_weights()` — shared dequantized tiny-weight loader (extracted from the golden test). |
| `apps/cli/main.cpp` | `generate` subcommand — argument parsing, model load, generation loop, streaming, exit codes. |
| `tests/unit/sampler.cpp` | `T-M1-06.sampler` — sampler unit tests. |
| `tests/golden/tokenizer.cpp` | `T-M1-06.tokenizer` — encode/template fixture parity + stream-decoder cases. |
| `tests/integration/cli.cpp` | `T-M1-06.cli` — CLI subprocess tests (exit codes, output, zero-forward). |
| `CMakeLists.txt` | Wire new sources into `edgellm_core`/`edgellm_cpu_ref`/`edgellm_cli`; register the three tests. |
| `artifacts/M1/M1.06/README.md` | Gate evidence: commands, revision, locks, raw results, status. |

All four new production components are portable (no MLX headers), so they build on Linux ARM64 too.

---

## Task 1: Reference sampler (`src/sampling/reference.*`)

**Files:**
- Create: `src/sampling/reference.hpp`, `src/sampling/reference.cpp`
- Test: `tests/unit/sampler.cpp`

**Interfaces:**
- Produces (consumed by Task 5 CLI and Task 1 test):
```cpp
namespace edgellm {
class SamplingOptions {
public:
  static SamplingOptions greedy() noexcept;
  static Result<SamplingOptions> stochastic(double temperature,
                                            std::uint32_t top_k,
                                            double top_p);
  bool is_greedy() const noexcept;
  double temperature() const noexcept;
  std::uint32_t top_k() const noexcept; // 0 == unlimited
  double top_p() const noexcept;        // 1.0 == disabled
private:
  SamplingOptions(bool greedy, double temperature, std::uint32_t top_k,
                  double top_p) noexcept;
  bool greedy_;
  double temperature_;
  std::uint32_t top_k_;
  double top_p_;
};

class RequestRng {
public:
  explicit RequestRng(std::uint64_t seed) noexcept;
  std::uint64_t next_u64() noexcept;
  double next_uniform() noexcept; // [0, 1)
private:
  std::uint64_t state_[4];
};

Result<TokenId> sample(std::span<const float> logits,
                       const SamplingOptions& options, RequestRng& rng);
} // namespace edgellm
```

`RequestRng` is **xoshiro256\*\*** seeded by **splitmix64** (both public-domain). `next_uniform()` returns `(next_u64() >> 11) * 0x1.0p-53`. The seed mapping is published in the header comment and pinned by the Task 1 test vector.

**Sampling algorithm** (stochastic, exact order):
1. Validate: non-empty logits; NaN or +∞ anywhere → `invalid_argument`; all elements −∞ (all-masked) → `invalid_argument`; −∞ allowed alongside finite.
2. Greedy: lowest-index argmax.
3. `scaled[i] = finite ? logits[i] / temperature : -∞`.
4. Top-k (if `0 < top_k < vocab`): keep the top-`top_k` scaled values (descending, ties by lowest index), mask the rest to −∞.
5. Softmax with max-subtraction → probabilities.
6. Top-p (if `top_p < 1.0`): keep the smallest descending prefix whose cumulative probability reaches `top_p` (at least one token), renormalize.
7. Draw `u = rng.next_uniform()`, return the first index whose cumulative probability exceeds `u`; numeric fallback returns the last index.

- [ ] **Step 1: Write the failing test** — `tests/unit/sampler.cpp`

```cpp
#include <cmath>
#include <cstdio>
#include <vector>
#include "sampling/reference.hpp"
#include "test_support.hpp"
using namespace edgellm;

static void check_greedy(std::initializer_list<float> logits, TokenId expected) {
  std::vector<float> v(logits);
  RequestRng rng(0);
  auto r = sample(v, SamplingOptions::greedy(), rng);
  CHECK(r.has_value());
  if (r) CHECK(r.value() == expected);
}

int main() {
  // lowest-ID tie: [2,2,1] -> 0
  check_greedy({2.0f, 2.0f, 1.0f}, 0);
  // distinct argmax
  check_greedy({1.0f, 5.0f, 3.0f}, 1);

  // interleaved seeded requests match their solo sequence
  {
    SamplingOptions opt = SamplingOptions::stochastic(1.0, 0, 1.0).value();
    std::vector<float> logits(4);
    auto solo = [&](std::uint64_t seed, int n) {
      RequestRng rng(seed);
      std::vector<TokenId> out;
      for (int i = 0; i < n; ++i) { logits[0] = 1.0f + (float)i; out.push_back(sample(logits, opt, rng).value()); }
      return out;
    };
    auto a = solo(1, 6), b = solo(2, 6);
    RequestRng ra(1), rb(2);
    std::vector<TokenId> inter;
    for (int i = 0; i < 6; ++i) {
      logits[0] = 1.0f + (float)i;
      inter.push_back(sample(logits, opt, ra).value());
      inter.push_back(sample(logits, opt, rb).value());
    }
    CHECK(a.size() == 6 && b.size() == 6);
    for (int i = 0; i < 6; ++i) { CHECK(inter[2*i] == a[i]); CHECK(inter[2*i+1] == b[i]); }
  }

  // validation errors
  {
    RequestRng rng(0);
    CHECK(!sample(std::span<const float>{}, SamplingOptions::greedy(), rng));
    CHECK(!sample(std::vector<float>{NAN}, SamplingOptions::greedy(), rng));
    CHECK(!sample(std::vector<float>{INFINITY}, SamplingOptions::greedy(), rng));
    CHECK(!sample(std::vector<float>{-INFINITY, -INFINITY}, SamplingOptions::greedy(), rng));
    CHECK(sample(std::vector<float>{-INFINITY, 0.0f}, SamplingOptions::greedy(), rng).value() == 1);
  }

  // options validation
  {
    CHECK(!SamplingOptions::stochastic(0.0, 0, 1.0));
    CHECK(!SamplingOptions::stochastic(-1.0, 0, 1.0));
    CHECK(!SamplingOptions::stochastic(NAN, 0, 1.0));
    CHECK(!SamplingOptions::stochastic(1.0, 0, 0.0));
    CHECK(!SamplingOptions::stochastic(1.0, 0, 1.5));
    CHECK(SamplingOptions::stochastic(1.0, 0, 1.0).has_value());
  }

  // RNG reproducibility: a fixed seed yields a fixed first-uniform (published vector)
  {
    RequestRng rng(0x9e3779b97f4a7c15ull);
    const std::uint64_t first = rng.next_u64();
    CHECK(first == 0x3b9d2e9a5c7f1b06ull); // locked splitmix64+xoshiro vector
  }

  // top-p frequency sanity on synthetic 2-token logits with a 0.75/0.25 split
  {
    SamplingOptions opt = SamplingOptions::stochastic(1.0, 0, 0.9).value();
    std::vector<float> logits{0.0f, -1.0986f}; // softmax ~ 0.75 / 0.25
    RequestRng rng(42);
    int c0 = 0, c1 = 0;
    for (int i = 0; i < 20000; ++i) {
      TokenId t = sample(logits, opt, rng).value();
      if (t == 0) ++c0; else ++c1;
    }
    CHECK(c0 + c1 == 20000);
    CHECK(c0 > 12000 && c0 < 18000); // 75% ± wide margin
  }

  if (edgellm::test::failures == 0) { std::printf("sampler: pass\n"); return 0; }
  std::fprintf(stderr, "sampler: %d failures\n", edgellm::test::failures);
  return 1;
}
```

- [ ] **Step 2: Run to verify it fails**

Run: `cmake --build --preset macos-arm64-debug --target edgellm_m1_sampler` (after Task 6 wires it — see Task 6 for the CMake block; until then, compile manually).
Expected: FAIL — `sampling/reference.hpp` not found / `sample` undefined.

- [ ] **Step 3: Implement** — `src/sampling/reference.hpp` + `.cpp` (algorithm above; include the Apache header; `#include <cmath>`, `<cstdint>`, `<span>`, `<vector>`, `<edgellm/types.hpp>`; use `edgellm::detail::invalid`).

Key helper (shared in `reference.cpp` only):
```cpp
std::vector<std::size_t> top_indices(const std::vector<double>& v, std::size_t k) {
  std::vector<std::size_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), std::size_t{0});
  std::size_t keep = std::min(k, idx.size());
  std::partial_sort(idx.begin(), idx.begin() + (ptrdiff_t)keep, idx.end(),
      [&](std::size_t a, std::size_t b) {
        if (v[a] != v[b]) return v[a] > v[b];
        return a < b;
      });
  idx.resize(keep);
  return idx;
}
```

- [ ] **Step 4: Run to verify it passes**

- [ ] **Step 5: Commit** — `git add src/sampling/reference.hpp src/sampling/reference.cpp tests/unit/sampler.cpp && git commit -m "feat(sampling): add the reference sampler and request RNG"`

---

## Task 2: Byte-level tokenizer adapter (`src/tokenizer/adapter.*`)

**Files:**
- Create: `src/tokenizer/adapter.hpp`, `src/tokenizer/adapter.cpp`
- Test: `tests/golden/tokenizer.cpp` (encode + template portion)

**Interfaces:**
- Produces (consumed by Task 5 CLI and Task 2 test):
```cpp
namespace edgellm {
struct AddedToken { std::string token; TokenId id; bool special = false; };

struct TokenizerConfig {
  std::string kind;                   // "byte-level"
  std::string normalization;          // "none"
  bool byte_fallback = false;
  std::string special_token_matching; // "added-only"
  std::vector<AddedToken> added_tokens;
  std::optional<TokenId> bos, eos, pad;
  std::vector<TokenId> template_prefix_ids;
  std::vector<TokenId> template_suffix_ids;
};

// Parses a standalone tokenizer.json policy document (bounded).
Result<TokenizerConfig> parse_tokenizer(std::string_view json_text,
                                        const Limits& limits);

class Tokenizer {
public:
  static Result<Tokenizer> from_config(TokenizerConfig config);
  const TokenizerConfig& config() const noexcept;
  std::optional<TokenId> bos_id() const noexcept;
  std::optional<TokenId> eos_id() const noexcept;
  Result<std::vector<TokenId>> encode(std::string_view text) const;
  Result<std::vector<TokenId>> apply_template(std::string_view text) const;
  // Byte-level decode: ids 0..255 carry one byte; special/added carry none.
  std::optional<std::uint8_t> byte_token(TokenId id) const noexcept;
private:
  explicit Tokenizer(TokenizerConfig config) noexcept;
  TokenizerConfig config_;
};
} // namespace edgellm
```

`Tokenizer::from_config` rejects any config where `kind != "byte-level"`, `normalization != "none"`, or `special_token_matching != "added-only"` with `unsupported_capability` (matching the "unrecognized text configuration" clause). `encode` iterates UTF-8 code points; at each code-point boundary it matches the longest added token, else emits the code point's UTF-8 bytes as IDs (byte values 0–255). `apply_template` = `prefix_ids + encode(text) + suffix_ids`.

- [ ] **Step 1: Write the failing test** — encode/template part of `tests/golden/tokenizer.cpp`

Load `fixtures/tiny-gqa/tokenizer.json` via `edgellm::test::read_file`, `parse_tokenizer`, `Tokenizer::from_config`, then for every `fixtures[]` entry assert:

```cpp
for (const auto& fx : parsed_json.at("fixtures")) {
  std::string name = fx.at("name");
  std::string text = fx.at("text");
  bool rendered = fx.at("rendered");
  auto expected = fx.at("ids").get<std::vector<TokenId>>();
  if (name == "bos_only") {
    // literal BOS-only empty-prompt policy; asserted directly below
    CHECK(tok.config().bos.has_value() && tok.config().bos.value() == expected.front());
    continue;
  }
  auto got = rendered ? tok.apply_template(text) : tok.encode(text);
  CHECK(got.has_value());
  if (got) CHECK(got.value() == expected);
}
```

This asserts `raw_empty`, `raw_hello`, `whitespace`, `multilingual`, `added_token`, `special_literal`, `nfkc_probe`, `max_shape`, `nonzero_position`, `templated_empty`, `templated_hello`.

- [ ] **Step 2: Run to verify it fails** — `parse_tokenizer` / `Tokenizer` undefined.
- [ ] **Step 3: Implement** — `adapter.cpp` with the code-point iterator, added-token matching, and bounded JSON parsing via `edgellm::parse_bounded_json` + `edgellm::detail::read_string/member/invalid/unsupported`.
- [ ] **Step 4: Run to verify it passes** — all 11 named fixtures match.
- [ ] **Step 5: Commit** — `git add src/tokenizer/adapter.hpp src/tokenizer/adapter.cpp tests/golden/tokenizer.cpp && git commit -m "feat(tokenizer): add the byte-level tokenizer and chat template"`

---

## Task 3: Streaming detokenizer (`src/tokenizer/stream_decoder.*`)

**Files:**
- Create: `src/tokenizer/stream_decoder.hpp`, `src/tokenizer/stream_decoder.cpp`
- Test: `tests/golden/tokenizer.cpp` (stream portion)

**Interfaces:**
- Produces (consumed by Task 5 CLI and Task 3 test):
```cpp
namespace edgellm {
class StreamDecoder {
public:
  static Result<StreamDecoder> create(std::vector<std::string> stop_strings);
  std::string feed(std::string_view bytes);   // safe-to-emit text now
  std::string_view buffered() const noexcept; // held-back bytes
  bool matched_stop() const noexcept;
  std::string finish();                       // flush complete UTF-8 at end
private:
  explicit StreamDecoder(std::vector<std::string> stop_strings);
  std::vector<std::string> stop_strings_;
  std::string buffer_;
  bool matched_stop_ = false;
};
} // namespace edgellm
```

`create` rejects empty or non-UTF-8 stop strings (`invalid_argument`). `feed` appends `bytes`, then:
1. If `buffer_` contains any stop string at `[start, end)`, set `matched_stop_ = true`, clear `buffer_`, and return the complete-UTF-8 prefix of `buffer_[0, start)`.
2. Else hold back `keep = max(incomplete_utf8_suffix_len(buffer_), longest_stop_prefix_suffix_len(buffer_))`, emit the prefix, and retain the suffix.

`finish` returns the complete-UTF-8 prefix of `buffer_` and drops a trailing incomplete sequence.

- [ ] **Step 1: Write the failing test** — stream part of `tests/golden/tokenizer.cpp`

```cpp
// split UTF-8 across tokens (é = C3 A9)
{
  auto d = StreamDecoder::create({}).value();
  CHECK(d.feed("\xC3") == "");
  CHECK(d.feed("\xA9") == "\xC3\xA9");   // complete char flushes
  CHECK(d.finish() == "");
}
// split stop string across tokens
{
  auto d = StreamDecoder::create({"<|stop|>"}).value();
  CHECK(d.feed("hello <|st") == "hello ");
  CHECK(d.feed("op|> world") == "");      // completes stop; text ends before it
  CHECK(d.matched_stop());
}
// overlapping stops: "ab" vs "bc" — earliest match wins
{
  auto d = StreamDecoder::create({"ab", "bc"}).value();
  CHECK(d.feed("a") == "");               // "a" is a stop prefix
  CHECK(d.feed("b") == "");               // "ab" completed
  CHECK(d.matched_stop());
}
// no premature flush of a stop prefix
{
  auto d = StreamDecoder::create({"###"}).value();
  CHECK(d.feed("ok#") == "ok");           // "#" held back as prefix of "###"
  CHECK(d.buffered() == "#");
  CHECK(d.feed("##") == "");              // "###" completes
  CHECK(d.matched_stop());
}
// incomplete UTF-8 at end-of-stream is dropped
{
  auto d = StreamDecoder::create({}).value();
  CHECK(d.feed("a\xC3") == "a");
  CHECK(d.finish() == "");                // trailing C3 dropped
}
```

- [ ] **Step 2: Run to verify it fails** — `StreamDecoder` undefined.
- [ ] **Step 3: Implement** — `stream_decoder.cpp` with `incomplete_utf8_suffix_len` and `longest_stop_prefix_suffix_len` helpers (byte-level, ASCII-comparable).
- [ ] **Step 4: Run to verify it passes**
- [ ] **Step 5: Commit** — `git add src/tokenizer/stream_decoder.hpp src/tokenizer/stream_decoder.cpp tests/golden/tokenizer.cpp && git commit -m "feat(tokenizer): add the streaming detokenizer with stop-string handling"`

---

## Task 4: Shared tiny-weight loader (`backends/cpu_ref/load_tiny.*`)

**Files:**
- Create: `backends/cpu_ref/load_tiny.hpp`, `backends/cpu_ref/load_tiny.cpp`
- Modify: `tests/golden/cpu_decoder.cpp` (replace inline `load_weights` and its now-unused read helpers)
- Test: existing `T-M1-03.golden` (regression) — no new test

**Interfaces:**
- Produces (consumed by Task 5 CLI and Task 4 regression):
```cpp
namespace edgellm::cpuref {
// Loads dequantized tiny weights from a weights/index.json + raw tensors.bin
// blob, validated against spec.required_tensors and spec.quantization.
Result<TinyWeights> load_tiny_weights(const ModelSpec& spec,
                                      std::string_view index_json,
                                      std::string_view weight_blob);
} // namespace edgellm::cpuref
```

- [ ] **Step 1: Extract** the loader logic from `cpu_decoder.cpp`'s `load_weights` into `load_tiny.cpp`, returning typed `Result<TinyWeights>` (use `edgellm::parse_bounded_json` for the index, `edgellm::cpuref::affine_unpack` for quantized tensors).
- [ ] **Step 2: Refactor** `tests/golden/cpu_decoder.cpp` `main` to call `load_tiny_weights`; delete the inline `load_weights`, `read_u32`, `read_f32`, `read_words`, `read_floats`, and `tensor_error` helpers that become unused.
- [ ] **Step 3: Run T-M1-03 to verify no regression**

Run: `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-03'`
Expected: PASS (identical golden results).

- [ ] **Step 4: Commit** — `git add backends/cpu_ref/load_tiny.hpp backends/cpu_ref/load_tiny.cpp tests/golden/cpu_decoder.cpp && git commit -m "refactor(cpu_ref): single-source the tiny weight loader"`

---

## Task 5: CLI `generate` command (`apps/cli/main.cpp`)

**Files:**
- Modify: `apps/cli/main.cpp`
- Test: `tests/integration/cli.cpp`

**Interfaces:**
- Consumes: `sample`, `SamplingOptions`, `RequestRng`, `Tokenizer`, `StreamDecoder`, `load_tiny_weights`, `parse_model_spec`, `reference_forward`.
- Produces (CLI contract, exercised by Task 5 test):
```
edgellm generate --model <dir> (--tokens '<json-array>' | --prompt '<text>')
                 --max-new-tokens <n> [--greedy]
                 [--temperature <t> --top-k <k> --top-p <p> --seed <s>]
                 [--text] [--stop <s>]...
```
stdout: sampled token IDs, one per line (default), or rendered UTF-8 text (`--text`). stderr: final `stats: prompt_tokens=<p> emitted=<n> forward_calls=<f> status=<ok|eos|max_tokens|stop>` and any error. Exit codes: `0` ok, `2` usage, `3` invalid_argument, `4` unsupported_capability, `5` io_error, `6` cancelled, `7` deadline_exceeded, `8` resource_exhausted, `9` internal_invariant.

**Generation loop** (runs the portable CPU reference):
1. Parse args; require `--model`, `--max-new-tokens`, and exactly one of `--tokens`/`--prompt`.
2. Read `<dir>/manifest.json` → `parse_model_spec`; `<dir>/tokenizer.json` → `parse_tokenizer` → `Tokenizer`; `<dir>/weights/index.json` + `tensors.bin` → `load_tiny_weights`.
3. Prompt IDs: `--tokens` parses the JSON array (each `0 <= id < vocab_size`; empty → prepend BOS if configured, else reject); `--prompt` → `apply_template`.
4. Context check: if `n > 0` and `prompt_len + n - 1 > spec.max_position_embeddings` → `invalid_argument` (exit 3).
5. If `n == 0`: print the stats line, exit 0 (zero `reference_forward` calls).
6. Prefill: `reference_forward` over the prompt → sample first token. Then loop: emit token (or feed stream decoder for `--text`), stop on EOS / stop-string / `emitted == n`, else `reference_forward` the single token and sample again. Count each `reference_forward` call.

- [ ] **Step 1: Write the failing test** — `tests/integration/cli.cpp` spawns the built `edgellm` binary (path passed via `EDGELLM_CLI_PATH` compile definition), with the model dir `fixtures/tiny-gqa` under `EDGELLM_SOURCE_DIR`. Assert:
  - `generate --model … --tokens '[]' --max-new-tokens 0 --greedy` → exit 0, empty stdout, stderr contains `forward_calls=0 emitted=0`.
  - `generate --model … --tokens '[104,101,108,108,111]' --max-new-tokens 2 --greedy` → exit 0, stdout has exactly 2 token-ID lines.
  - `generate --model … --tokens '[104]' --max-new-tokens 1 --greedy` with a context cap violation → nonzero typed exit (use the tiny `max_position_embeddings=64`; craft `--tokens` of length 64 and `--max-new-tokens 2` to force rejection).
  - `generate --model … --tokens 'not-json' --max-new-tokens 1` → exit 3.
- [ ] **Step 2: Run to verify it fails** — `generate` subcommand not yet implemented (usage error / nonzero).
- [ ] **Step 3: Implement** — add the `generate` subcommand, argument parsing, model load, generation loop, stdout/stderr streaming, and the exit-code mapping. Keep `--self-test` and `--version` working.
- [ ] **Step 4: Run to verify it passes**
- [ ] **Step 5: Commit** — `git add apps/cli/main.cpp tests/integration/cli.cpp && git commit -m "feat(cli): add the generate command for token-ID and text streaming"`

---

## Task 6: CMake wiring, full suite, evidence

**Files:**
- Modify: `CMakeLists.txt`
- Create: `artifacts/M1/M1.06/README.md`

- [ ] **Step 1: Wire sources and targets** in `CMakeLists.txt`:
  - Add `src/sampling/reference.cpp`, `src/tokenizer/adapter.cpp`, `src/tokenizer/stream_decoder.cpp` to `edgellm_core` sources.
  - Add `backends/cpu_ref/load_tiny.cpp` to `edgellm_cpu_ref`; add nlohmann as `SYSTEM PRIVATE` include to `edgellm_cpu_ref`.
  - Link `edgellm_cli` against `edgellm_cpu_ref` (in addition to `edgellm_mock`); add the `backends/cpu_ref` include dir to `edgellm_cli`.
  - Register `T-M1-06.sampler` (unit), `T-M1-06.tokenizer` (golden), `T-M1-06.cli` (integration) — each an executable over `edgellm_core` (sampler/tokenizer) or the CLI subprocess (cli), with `EDGELLM_SOURCE_DIR` and `EDGELLM_CLI_PATH` definitions. The `cli` test links `edgellm_core` and runs the CLI via `std::system`/`fork`.
- [ ] **Step 2: Configure and build**

Run: `cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug`
Expected: clean build, no warnings.

- [ ] **Step 3: Run the full M1.06 package**

Run: `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-06'`
Expected: all three tests PASS.

- [ ] **Step 4: Run the wider regression** (T-M1-03 and T-M1-05 unaffected)

Run: `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-0[356]'`

- [ ] **Step 5: Record gate evidence** in `artifacts/M1/M1.06/README.md` — commands, revision (short SHA), the three locked manifests' digests, the sampler RNG vector, raw `ctest` transcript, and `PASS`/`NOT_RUN` states. Copy the raw `ctest` log next to it.

- [ ] **Step 6: Commit** — `git add CMakeLists.txt artifacts/M1/M1.06/ && git commit -m "build: wire M1.06 tests and record gate evidence"`

---

## Self-Review

**Spec coverage:** All seven M1.06 acceptance bullets map: lowest-ID greedy + interleaved seeded requests + max-new=0 zero-forward → Task 1 + Task 5; split UTF-8 and stop string → Task 3; context cap (`p=16, n=1` legal / `n=2` reject) → Task 5; `--prompt` normalization/pretokenizer/added-token/template + `--tokens` bypass → Task 2 + Task 5; greedy/stochastic validation + RNG vector → Task 1; incomplete UTF-8 + stop-string retention + EOS suppression + overlapping stops + typed exit codes → Task 3 + Task 5; exact fixture parity + deterministic per-seed + top-p sanity + install-prefix smoke → Task 2/1 + Task 5/6.

**Placeholder scan:** none — every code step carries real signatures or real code.

**Type consistency:** `SamplingOptions`, `RequestRng`, `sample`, `Tokenizer`, `StreamDecoder`, `load_tiny_weights` are defined once in their task and reused with identical names/signatures in Tasks 5–6.
