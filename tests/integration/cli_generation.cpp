// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// T-M1-06.generation: the shared CPU-reference generation loop, driven
// directly against the checked-in tiny fixture with deterministic seeds.

#include <cstdio>
#include <optional>
#include <sstream>
#include <streambuf>
#include <string>
#include <vector>

#include "generation.hpp"
#include "load_tiny.hpp"
#include "model/spec.hpp"
#include "test_support.hpp"
#include "tokenizer/adapter.hpp"

using edgellm::ModelSpec;
using edgellm::TokenId;
using edgellm::Tokenizer;
using edgellm::cli::FinishReason;
using edgellm::cli::GenerationOptions;
using edgellm::cli::run_generation;

namespace {

struct Fixture {
  ModelSpec spec;
  edgellm::cpuref::TinyWeights weights;
  Tokenizer tokenizer;
};

std::optional<Fixture> load_fixture() {
  const std::string manifest =
      edgellm::test::read_file("fixtures/tiny-gqa/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest, edgellm::Limits{});
  if (!spec) {
    return std::nullopt;
  }

  const std::string index =
      edgellm::test::read_file("fixtures/tiny-gqa/weights/index.json");
  const std::string blob =
      edgellm::test::read_file("fixtures/tiny-gqa/weights/tensors.bin");
  auto weights = edgellm::cpuref::load_tiny_weights(spec.value(), index, blob);
  if (!weights) {
    return std::nullopt;
  }

  const std::string tokenizer_text =
      edgellm::test::read_file("fixtures/tiny-gqa/tokenizer.json");
  auto config = edgellm::parse_tokenizer(tokenizer_text, edgellm::Limits{});
  if (!config) {
    return std::nullopt;
  }
  auto tokenizer = Tokenizer::from_config(std::move(config.value()));
  if (!tokenizer) {
    return std::nullopt;
  }

  return Fixture{std::move(spec.value()), std::move(weights.value()),
                 std::move(tokenizer.value())};
}

// A stream buffer that records every written byte and every flush, so tests can
// flip a cancellation predicate on the first observed output flush.
class RecordingBuffer : public std::streambuf {
public:
  std::string content;
  int flushes = 0;

protected:
  std::streamsize xsputn(const char *s, std::streamsize n) override {
    content.append(s, static_cast<std::size_t>(n));
    return n;
  }
  int_type overflow(int_type ch) override {
    if (ch != traits_type::eof()) {
      content.push_back(static_cast<char>(ch));
    }
    return ch;
  }
  int sync() override {
    ++flushes;
    return 0;
  }
};

} // namespace

int main() {
  auto fixture = load_fixture();
  CHECK(fixture.has_value());
  if (!fixture) {
    return 1;
  }

  const std::vector<TokenId> prompt{1, 2, 3};
  const auto no_cancel = []() { return false; };
  const auto high_temp = edgellm::SamplingOptions::stochastic(1000.0, 0, 1.0);

  // Stop matching applies to both output modes; the terminal token that
  // completes the stop is retained and reported ahead of the output cap.
  for (const bool render_text : {false, true}) {
    GenerationOptions options{high_temp.value(), /*seed=*/289,
                              /*max_new_tokens=*/3, render_text,
                              /*stop_strings=*/{"Yp", "pi"}};
    std::ostringstream out;
    auto run =
        run_generation(fixture->spec, fixture->weights, &fixture->tokenizer,
                       prompt, options, out, no_cancel);
    CHECK(run.has_value());
    if (!run) {
      continue;
    }
    CHECK(run.value().generated_ids == std::vector<TokenId>({89, 112}));
    CHECK(run.value().forward_calls == 2);
    CHECK(run.value().reason == FinishReason::stop);
    if (render_text) {
      CHECK(out.str().empty());
    } else {
      CHECK(out.str() == "89\n112\n");
    }
  }

  // A UTF-8 code point split across two tokens flushes as one rendered chunk.
  {
    GenerationOptions options{high_temp.value(), /*seed=*/8,
                              /*max_new_tokens=*/2, /*render_text=*/true,
                              /*stop_strings=*/{}};
    std::ostringstream out;
    auto run =
        run_generation(fixture->spec, fixture->weights, &fixture->tokenizer,
                       prompt, options, out, no_cancel);
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().generated_ids == std::vector<TokenId>({213, 157}));
      CHECK(run.value().forward_calls == 2);
      CHECK(run.value().reason == FinishReason::max_tokens);
      CHECK(out.str() == std::string("\xD5\x9D", 2));
      CHECK(out.str().find('\n') == std::string::npos);
    }
  }

  // Cancellation before prefill makes zero forwards.
  {
    GenerationOptions options{high_temp.value(), 289, 4, false, {}};
    RecordingBuffer buffer;
    std::ostream out(&buffer);
    auto run = run_generation(fixture->spec, fixture->weights, nullptr, prompt,
                              options, out, []() { return true; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 0);
      CHECK(run.value().generated_ids.empty());
    }
  }

  // Cancellation after the first flushed ID line keeps prior output and makes
  // no second forward.
  {
    GenerationOptions options{high_temp.value(), 289, 4, false, {}};
    RecordingBuffer buffer;
    std::ostream out(&buffer);
    auto run = run_generation(fixture->spec, fixture->weights, nullptr, prompt,
                              options, out,
                              [&buffer]() { return buffer.flushes > 0; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 1);
      CHECK(run.value().generated_ids == std::vector<TokenId>({89}));
      CHECK(buffer.content == "89\n");
    }
  }

  // In text mode, cancelling after the first flush retains an incomplete UTF-8
  // token and emits no rendered bytes.
  {
    GenerationOptions options{high_temp.value(), 8, 2, true, {}};
    RecordingBuffer buffer;
    std::ostream out(&buffer);
    auto run = run_generation(fixture->spec, fixture->weights,
                              &fixture->tokenizer, prompt, options, out,
                              [&buffer]() { return buffer.flushes > 0; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 1);
      CHECK(run.value().generated_ids == std::vector<TokenId>({213}));
      CHECK(buffer.content.empty());
    }
  }

  if (edgellm::test::failures == 0) {
    std::printf("generation: pass\n");
    return 0;
  }
  std::fprintf(stderr, "generation: %d failures\n", edgellm::test::failures);
  return 1;
}
