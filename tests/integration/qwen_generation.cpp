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

// T-M1-09.native: the direct Apple MLX Qwen2.5 route, its observer contract,
// frozen trace parity, supported chunk splits, rejection of unstable short
// splits, terminal EOS/stop/cancellation behavior and tokenizer-free IDs.

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <ostream>
#include <span>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include "cache/dense_cache.hpp"
#include "generation.hpp"
#include "model/decoder.hpp"
#include "model/file_io.hpp"
#include "model/local_recipe.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "qwen_generation.hpp"
#include "qwen_validation.hpp"
#include "runtime/context.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"
#include "tokenizer/qwen.hpp"
#include "tokenizer/stream_decoder.hpp"
#include "weights/loader.hpp"

namespace {

namespace fs = std::filesystem;
using edgellm::LocalBudget;
using edgellm::LocalRecipe;
using edgellm::MlxWeights;
using edgellm::ModelRoot;
using edgellm::ModelSpec;
using edgellm::QwenTokenizer;
using edgellm::StatusCode;
using edgellm::TokenId;
using edgellm::cli::FinishReason;
using edgellm::cli::GenerationOptions;
using edgellm::cli::GenerationRun;
using edgellm::cli::QwenGenerationObserver;
using edgellm::cli::run_qwen_generation;
using edgellm::mlx_backend::DenseCache;
using edgellm::mlx_backend::DenseConfig;
using edgellm::mlx_backend::ForwardCapture;
using edgellm::mlx_backend::MlxContext;
using edgellm::mlx_backend::MlxModel;
using edgellm::mlx_backend::MlxPast;
using edgellm::mlx_backend::MlxStep;
using edgellm::mlx_backend::StepInput;
using nlohmann::json;

struct TempDir {
  fs::path path;
  TempDir() {
    std::string pattern =
        (fs::temp_directory_path() / "edgellm-m109-native-XXXXXX").string();
    const char *created = ::mkdtemp(pattern.data());
    if (created == nullptr) {
      std::perror("mkdtemp");
      std::abort();
    }
    path = created;
  }
  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;
  ~TempDir() {
    std::error_code error;
    fs::remove_all(path, error);
  }
};

void write_file_missing(const fs::path &path, std::string_view bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string read_text(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

std::vector<float> read_f32_payload(const fs::path &path) {
  const std::string bytes = read_text(path);
  std::vector<float> values(bytes.size() / sizeof(float));
  if (!values.empty()) {
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  }
  return values;
}

class RecordingBuffer : public std::streambuf {
public:
  std::string content;
  int flushes = 0;

protected:
  std::streamsize xsputn(const char *data, std::streamsize size) override {
    content.append(data, static_cast<std::size_t>(size));
    return size;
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

class FailingBuffer : public std::streambuf {
public:
  explicit FailingBuffer(std::size_t limit) : limit_(limit) {}
  std::string content;

protected:
  std::streamsize xsputn(const char *data, std::streamsize size) override {
    if (written_ + static_cast<std::size_t>(size) > limit_) {
      return 0;
    }
    content.append(data, static_cast<std::size_t>(size));
    written_ += static_cast<std::size_t>(size);
    return size;
  }
  int_type overflow(int_type ch) override {
    if (ch == traits_type::eof()) {
      return ch;
    }
    if (written_ >= limit_) {
      return traits_type::eof();
    }
    content.push_back(static_cast<char>(ch));
    ++written_;
    return ch;
  }
  int sync() override { return 0; }

private:
  std::size_t limit_ = 0;
  std::size_t written_ = 0;
};

GenerationOptions greedy_options(std::uint32_t max_new_tokens,
                                 bool render_text = false,
                                 std::vector<std::string> stops = {}) {
  GenerationOptions options{edgellm::SamplingOptions::greedy(), 0,
                            max_new_tokens, render_text, std::move(stops)};
  return options;
}

std::string quote_shell(const std::string &value) {
  std::string out = "'";
  for (const char ch : value) {
    if (ch == '\'') {
      out += "'\\''";
    } else {
      out.push_back(ch);
    }
  }
  out.push_back('\'');
  return out;
}

std::string root_file_digest(const ModelRoot &root, const std::string &name) {
  const fs::path path = fs::path(root.path) / name;
  std::error_code error;
  const std::uint64_t size = fs::file_size(path, error);
  CHECK(!error);
  auto digest = edgellm::detail::hash_file_bounded(path, size, name);
  CHECK(digest.has_value());
  return digest ? digest.value() : std::string();
}

void test_observer_route(const ModelRoot &root, const LocalRecipe &recipe) {
  const std::vector<TokenId> prompt{785, 6722, 315, 9625, 374};
  QwenGenerationObserver observer;
  int input_callbacks = 0;
  int model_loads = 0;
  int terminals = 0;
  int commits = 0;
  bool dtype_ok = true;
  std::size_t layer_count = 0;
  std::vector<TokenId> observed_input;
  std::vector<std::tuple<std::uint32_t, std::uint32_t, bool>> forwards;
  std::vector<std::uint32_t> committed_lengths;
  std::vector<std::uint32_t> capacities;
  std::vector<std::uint64_t> budget_peaks;
  FinishReason terminal_reason = FinishReason::max_tokens;
  std::vector<TokenId> terminal_ids;

  observer.on_input_ids = [&](std::span<const TokenId> ids) {
    ++input_callbacks;
    observed_input.assign(ids.begin(), ids.end());
  };
  observer.on_model_loaded = [&](const ModelSpec &spec,
                                 std::string_view backend) {
    ++model_loads;
    CHECK(spec.architecture == edgellm::Architecture::qwen2);
    CHECK(backend == "apple-mlx");
    CHECK(MlxWeights::live_models() == 1);
  };
  observer.on_forward = [&](std::uint32_t prior, std::uint32_t query,
                            bool frontier) {
    forwards.emplace_back(prior, query, frontier);
  };
  observer.on_commit = [&](std::uint32_t committed, std::uint32_t capacity,
                           edgellm::DType dtype, std::size_t layers) {
    ++commits;
    committed_lengths.push_back(committed);
    capacities.push_back(capacity);
    dtype_ok = dtype_ok && dtype == edgellm::DType::float16;
    layer_count = layers;
  };
  observer.on_budget = [&](std::uint64_t, std::uint64_t, std::uint64_t peak,
                           std::uint64_t) { budget_peaks.push_back(peak); };
  observer.on_terminal = [&](FinishReason reason,
                             std::span<const TokenId> ids) {
    ++terminals;
    terminal_reason = reason;
    terminal_ids.assign(ids.begin(), ids.end());
  };

  std::ostringstream out;
  auto options = greedy_options(3);
  auto run = run_qwen_generation(
      root, recipe, nullptr, prompt, options, out, []() { return false; },
      &observer);
  CHECK(run.has_value());
  if (!run) {
    std::fprintf(stderr, "observer run failed: %s\n",
                 std::string(run.error().context()).c_str());
    return;
  }
  CHECK(run.value().generated_ids == std::vector<TokenId>({12095, 13, 12095}));
  CHECK(run.value().forward_calls == 3);
  CHECK(run.value().reason == FinishReason::max_tokens);
  CHECK(run.value().committed_kv == 7);
  CHECK(run.value().cache_capacity == 10);
  CHECK(run.value().peak_ledger_bytes > 0);
  CHECK(run.value().final_ledger_resident_bytes > 0);
  CHECK(out.str() == "12095\n13\n12095\n");
  CHECK(input_callbacks == 1);
  CHECK(observed_input == prompt);
  CHECK(model_loads == 1);
  CHECK(terminals == 1);
  CHECK(terminal_reason == FinishReason::max_tokens);
  CHECK(terminal_ids == run.value().generated_ids);
  CHECK(forwards ==
        (std::vector<std::tuple<std::uint32_t, std::uint32_t, bool>>{
            {0, 5, true}, {5, 1, true}, {6, 1, true}}));
  CHECK(commits == 3);
  CHECK(committed_lengths == std::vector<std::uint32_t>({5, 6, 7}));
  CHECK(capacities == std::vector<std::uint32_t>({5, 10, 10}));
  CHECK(dtype_ok);
  CHECK(layer_count == 28);
  CHECK(!budget_peaks.empty());
  CHECK(MlxWeights::live_models() == 0);
}

void test_profile_rejections(const ModelRoot &root, const LocalRecipe &recipe) {
  QwenGenerationObserver observer;
  int callbacks = 0;
  observer.on_input_ids = [&](std::span<const TokenId>) { ++callbacks; };
  observer.on_model_loaded = [&](const ModelSpec &, std::string_view) {
    ++callbacks;
  };
  observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
    ++callbacks;
  };

  std::ostringstream out;
  std::vector<TokenId> bad_ids{-1};
  auto options = greedy_options(1);
  auto result = run_qwen_generation(
      root, recipe, nullptr, bad_ids, options, out, []() { return false; },
      &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);
  CHECK(callbacks == 0);

  bad_ids = {static_cast<TokenId>(recipe.spec.vocab_size)};
  result = run_qwen_generation(
      root, recipe, nullptr, bad_ids, options, out, []() { return false; },
      &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);

  std::vector<TokenId> over_cap(edgellm::cli::kQwen25QualificationCap + 1, 100);
  result = run_qwen_generation(
      root, recipe, nullptr, over_cap, options, out, []() { return false; },
      &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);

  std::vector<TokenId> at_cap(edgellm::cli::kQwen25QualificationCap, 100);
  auto two = greedy_options(2);
  result = run_qwen_generation(
      root, recipe, nullptr, at_cap, two, out, []() { return false; },
      &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);

  LocalRecipe other = recipe;
  other.spec.architecture = edgellm::Architecture::qwen3;
  std::vector<TokenId> prompt{100};
  result = run_qwen_generation(
      root, other, nullptr, prompt, options, out, []() { return false; },
      &observer);
  CHECK(!result && result.error().code() == StatusCode::unsupported_capability);

  auto tiny = edgellm::resolve_local_recipe(
      ModelRoot{edgellm::test::source_path("fixtures/tiny-gqa")},
      edgellm::Limits{});
  CHECK(tiny.has_value());
  if (tiny) {
    result = run_qwen_generation(
        root, tiny.value(), nullptr, prompt, options, out,
        []() { return false; }, &observer);
    CHECK(!result &&
          result.error().code() == StatusCode::unsupported_capability);
  }
  CHECK(callbacks == 0);
}

void test_tokenizer_free_ids(const ModelRoot &root, const LocalRecipe &recipe,
                             const QwenTokenizer &tokenizer) {
  // Replacement 128-token prompt with split 32/32/32/32 and full prefill.
  std::vector<TokenId> repeated(128, 100);
  const std::vector<TokenId> expected{235,   76565, 198, 13874, 19324, 33975,
                                      20030, 2142,  374, 264,   943,   315,
                                      3590,  7203,  429, 21538};
  std::ostringstream full_out;
  auto full =
      run_qwen_generation(root, recipe, nullptr, repeated, greedy_options(16),
                          full_out, []() { return false; });
  CHECK(full.has_value());
  if (full) {
    CHECK(full.value().generated_ids == expected);
    CHECK(full.value().committed_kv == 143);
    CHECK(full.value().cache_capacity == 256);
  }
  std::ostringstream split_out;
  auto split_options = greedy_options(16);
  split_options.prefill_chunk_size = 32;
  auto split =
      run_qwen_generation(root, recipe, nullptr, repeated, split_options,
                          split_out, []() { return false; });
  CHECK(split.has_value());
  if (split) {
    CHECK(split.value().generated_ids == expected);
    CHECK(split_out.str() == full_out.str());
    CHECK(split.value().committed_kv == 143);
    CHECK(split.value().cache_capacity == 256);
  }

  // Explicit rejection of schedules outside the advertised envelope. Observed
  // failing schedules with this prompt beyond five decode steps include chunk
  // sizes 6, 7, 8, 12, 16, 17, 20, 24, 25, 28, 29, 30, 31, 40 and 127.
  for (const std::uint32_t rejected_chunk : {6u, 25u, 40u, 127u}) {
    std::ostringstream out;
    auto options = greedy_options(16);
    options.prefill_chunk_size = rejected_chunk;
    QwenGenerationObserver observer;
    int callbacks = 0;
    observer.on_input_ids = [&](std::span<const TokenId>) { ++callbacks; };
    observer.on_model_loaded = [&](const ModelSpec &, std::string_view) {
      ++callbacks;
    };
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++callbacks;
    };
    auto rejected = run_qwen_generation(
        root, recipe, nullptr, repeated, options, out, []() { return false; },
        &observer);
    CHECK(!rejected &&
          rejected.error().code() == StatusCode::unsupported_capability);
    CHECK(callbacks == 0);
    CHECK(out.str().empty());
  }

  // Capital full and 2/2/1 split traces: exact greedy IDs from M0.03.
  const std::vector<TokenId> capital{785, 6722, 315, 9625, 374};
  const std::vector<TokenId> capital_expected{12095, 13, 12095};
  std::ostringstream capital_full_out;
  auto capital_full =
      run_qwen_generation(root, recipe, nullptr, capital, greedy_options(3),
                          capital_full_out, []() { return false; });
  CHECK(capital_full.has_value());
  if (capital_full) {
    CHECK(capital_full.value().generated_ids == capital_expected);
  }
  std::ostringstream capital_split_out;
  auto split_capital_options = greedy_options(3);
  split_capital_options.prefill_chunk_size = 2;
  auto capital_split =
      run_qwen_generation(root, recipe, nullptr, capital, split_capital_options,
                          capital_split_out, []() { return false; });
  CHECK(capital_split.has_value());
  if (capital_split) {
    CHECK(capital_split.value().generated_ids == capital_expected);
    CHECK(capital_split_out.str() == capital_full_out.str());
  }

  // Text route: rendered chat prompt matches the frozen receipt IDs/bytes.
  const json receipt = json::parse(read_text(
      fs::path(std::getenv("QWEN25_CASES")) / "acceptance" / "cli.json"));
  const std::string prompt_text = "explain how kv cache works";
  auto prompt_ids = tokenizer.encode_user(prompt_text);
  CHECK(prompt_ids.has_value());
  if (prompt_ids) {
    std::ostringstream text_out;
    auto text_run =
        run_qwen_generation(root, recipe, &tokenizer, prompt_ids.value(),
                            greedy_options(4, /*render_text=*/true), text_out,
                            []() { return false; });
    CHECK(text_run.has_value());
    if (text_run) {
      std::vector<TokenId> reference_ids;
      for (std::size_t index = 0; index < 4; ++index) {
        reference_ids.push_back(receipt["generated_ids"][index].get<TokenId>());
      }
      CHECK(text_run.value().generated_ids == reference_ids);
      auto decoder = edgellm::StreamDecoder::create({});
      CHECK(decoder.has_value());
      std::string expected;
      for (const TokenId id : reference_ids) {
        auto piece = tokenizer.decode_piece(id);
        CHECK(piece.has_value());
        if (piece) {
          expected += decoder.value().feed(piece.value());
        }
      }
      expected += decoder.value().finish();
      CHECK(text_out.str() == expected);
    }
  }
}

void test_terminal_controls(const ModelRoot &root, const LocalRecipe &recipe,
                            const QwenTokenizer &tokenizer) {
  // EOS is retained once in IDs and hidden from rendered text.
  auto chat_prompt =
      tokenizer.encode_user("What is 2 plus 2? Reply with a number.");
  CHECK(chat_prompt.has_value());
  if (chat_prompt) {
    std::ostringstream out;
    auto run = run_qwen_generation(
        root, recipe, &tokenizer, chat_prompt.value(),
        greedy_options(16, /*render_text=*/true), out, []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::eos);
      CHECK(!run.value().generated_ids.empty());
      CHECK(run.value().generated_ids.back() == 151645);
      const std::string rendered = out.str();
      CHECK(rendered.find("<|im_end|>") == std::string::npos);
      CHECK(rendered == "4");
      CHECK(run.value().committed_kv == chat_prompt.value().size() + 1);
    }
    std::ostringstream ids_out;
    auto ids_run =
        run_qwen_generation(root, recipe, &tokenizer, chat_prompt.value(),
                            greedy_options(16, /*render_text=*/false), ids_out,
                            []() { return false; });
    CHECK(ids_run.has_value());
    if (ids_run) {
      CHECK(ids_run.value().generated_ids.back() == 151645);
      CHECK(ids_out.str().find("151645\n") != std::string::npos);
    }
  }

  // Locked detokenizer finalizes an incomplete trailing token as U+FFFD.
  {
    const std::vector<TokenId> five_hundred(5, 100);
    std::ostringstream out;
    auto run = run_qwen_generation(root, recipe, &tokenizer, five_hundred,
                                   greedy_options(1, /*render_text=*/true), out,
                                   []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().generated_ids == std::vector<TokenId>({235}));
      CHECK(out.str() == std::string_view("\xEF\xBF\xBD", 3));
    }
    std::ostringstream ids_out;
    auto ids_run = run_qwen_generation(root, recipe, &tokenizer, five_hundred,
                                       greedy_options(1, /*render_text=*/false),
                                       ids_out, []() { return false; });
    CHECK(ids_run.has_value());
    if (ids_run) {
      CHECK(ids_run.value().generated_ids == std::vector<TokenId>({235}));
      CHECK(ids_out.str() == "235\n");
    }
  }

  // A stop completed by a deferred standalone space (or by bytes finalized
  // at end of stream) ends on the completing token without an extra forward.
  {
    const std::vector<TokenId> five_hundred(5, 100);
    const std::vector<TokenId> first_five{235, 198, 32, 13, 220};
    const std::string stop_output("\xEF\xBF\xBD\nA.", 6);
    const std::string id_lines = "235\n198\n32\n13\n220\n";
    for (const bool render_text : {false, true}) {
      for (const std::uint32_t cap : {8u, 5u}) {
        std::ostringstream out;
        auto run = run_qwen_generation(root, recipe, &tokenizer, five_hundred,
                                       greedy_options(cap, render_text, {" "}),
                                       out, []() { return false; });
        CHECK(run.has_value());
        if (run) {
          CHECK(run.value().generated_ids == first_five);
          CHECK(run.value().forward_calls == 5);
          CHECK(run.value().reason == FinishReason::stop);
          CHECK(out.str() == (render_text ? stop_output : id_lines));
        }
      }
    }
    // Multi-token stop whose final character is a deferred standalone space.
    for (const bool render_text : {false, true}) {
      std::ostringstream out;
      auto run = run_qwen_generation(root, recipe, &tokenizer, five_hundred,
                                     greedy_options(8, render_text, {". "}),
                                     out, []() { return false; });
      CHECK(run.has_value());
      if (run) {
        CHECK(run.value().generated_ids == first_five);
        CHECK(run.value().forward_calls == 5);
        CHECK(run.value().reason == FinishReason::stop);
        CHECK(out.str() ==
              (render_text ? std::string("\xEF\xBF\xBD\nA", 5) : id_lines));
      }
    }
    // Finalization of the incomplete token 235 completes a stop on the last
    // allowed token: the stop reason must replace max_tokens.
    for (const bool render_text : {false, true}) {
      std::ostringstream out;
      auto run =
          run_qwen_generation(root, recipe, &tokenizer, five_hundred,
                              greedy_options(1, render_text, {"\xEF\xBF\xBD"}),
                              out, []() { return false; });
      CHECK(run.has_value());
      if (run) {
        CHECK(run.value().generated_ids == std::vector<TokenId>({235}));
        CHECK(run.value().forward_calls == 1);
        CHECK(run.value().reason == FinishReason::stop);
        CHECK(out.str() == (render_text ? std::string() : "235\n"));
      }
    }
    // Prompt [126] emits 235 then 126 (raw byte 0xC2 held as an incomplete
    // UTF-8 lead). At the cap the two U+FFFD bytes only complete the stop at
    // finalization.
    const std::vector<TokenId> incomplete_prompt{126};
    std::ostringstream final_out;
    auto final_run = run_qwen_generation(
        root, recipe, &tokenizer, incomplete_prompt,
        greedy_options(2, /*render_text=*/true, {"\xEF\xBF\xBD\xEF\xBF\xBD"}),
        final_out, []() { return false; });
    CHECK(final_run.has_value());
    if (final_run) {
      CHECK(final_run.value().generated_ids ==
            std::vector<TokenId>({235, 126}));
      CHECK(final_run.value().forward_calls == 2);
      CHECK(final_run.value().reason == FinishReason::stop);
      CHECK(final_out.str().empty());
    }
    // Token 9284 (raw bytes F0 9F) is held as a valid incomplete UTF-8 prefix
    // and only yields U+FFFD at finalization, completing a stop there.
    std::ostringstream renderer_out;
    auto renderer_result = edgellm::cli::OutputRenderer::create(
        renderer_out, /*render_text=*/true, {"\xEF\xBF\xBD"},
        edgellm::cli::PieceDecoder([&tokenizer](TokenId token) {
          return tokenizer.decode_piece(token);
        }),
        edgellm::cli::RenderPolicy::qwen_locked_detokenizer);
    CHECK(renderer_result.has_value());
    if (renderer_result) {
      auto renderer = std::move(renderer_result.value());
      auto emitted = renderer.emit(9284);
      CHECK(emitted.has_value());
      if (emitted) {
        CHECK(!emitted.value());
      }
      CHECK(renderer_out.str().empty());
      auto finished = renderer.finish();
      CHECK(finished.has_value());
      if (finished) {
        CHECK(finished.value());
      }
      CHECK(renderer_out.str().empty());
    }
  }

  // Stop completed on the last allowed token beats the output cap.
  const std::vector<TokenId> capital{785, 6722, 315, 9625, 374};
  {
    std::ostringstream out;
    auto run =
        run_qwen_generation(root, recipe, &tokenizer, capital,
                            greedy_options(1, /*render_text=*/true, {"Paris"}),
                            out, []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::stop);
      CHECK(run.value().generated_ids == std::vector<TokenId>({12095}));
      // Locked MLX-LM detokenization trims the first leading space.
      CHECK(out.str().empty());
    }
  }

  // Cancellation with pending bytes flushes only the safe buffered prefix.
  {
    auto piece = tokenizer.decode_piece(12095);
    CHECK(piece.has_value());
    if (piece) {
      // Locked detokenizer trims the leading space of the first token.
      std::string rendered = piece.value();
      if (!rendered.empty() && rendered.front() == ' ') {
        rendered.erase(rendered.begin());
      }
      std::string stop = rendered;
      stop += "ZZZ";
      RecordingBuffer buffer;
      std::ostream out(&buffer);
      auto options = greedy_options(4, /*render_text=*/true, {stop});
      auto run =
          run_qwen_generation(root, recipe, &tokenizer, capital, options, out,
                              [&buffer]() { return buffer.flushes > 0; });
      CHECK(run.has_value());
      if (run) {
        CHECK(run.value().reason == FinishReason::cancelled);
        CHECK(run.value().generated_ids == std::vector<TokenId>({12095}));
        CHECK(run.value().forward_calls == 1);
        CHECK(buffer.content == rendered);
      }
    }
  }

  // Cancellation before prefill and abort after submission make no
  // publication and one terminal result.
  {
    std::ostringstream out;
    auto run =
        run_qwen_generation(root, recipe, &tokenizer, capital,
                            greedy_options(4), out, []() { return true; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 0);
      CHECK(run.value().generated_ids.empty());
      CHECK(run.value().committed_kv == 0);
    }
  }
  {
    bool abort = false;
    int commits = 0;
    int forwards = 0;
    int terminals = 0;
    std::uint64_t last_reserved_peak = 1;
    QwenGenerationObserver observer;
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_before_publish = [&](std::uint32_t, std::uint32_t) {
      abort = true;
    };
    observer.on_commit = [&](std::uint32_t, std::uint32_t, edgellm::DType,
                             std::size_t) { ++commits; };
    observer.on_budget = [&](std::uint64_t, std::uint64_t reserved_peak,
                             std::uint64_t, std::uint64_t) {
      last_reserved_peak = reserved_peak;
    };
    observer.on_terminal = [&](FinishReason reason,
                               std::span<const TokenId> ids) {
      ++terminals;
      CHECK(reason == FinishReason::cancelled);
      CHECK(ids.empty());
    };
    std::ostringstream out;
    auto run = run_qwen_generation(
        root, recipe, nullptr, capital, greedy_options(1), out,
        [&abort]() { return abort; }, &observer);
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 1);
      CHECK(run.value().generated_ids.empty());
      CHECK(run.value().committed_kv == 0);
      CHECK(out.str().empty());
    }
    CHECK(forwards == 1);
    CHECK(commits == 0);
    CHECK(terminals == 1);
    CHECK(last_reserved_peak == 0);
  }

  // Output write failure is a typed I/O error after partial output.
  {
    FailingBuffer buffer(6);
    std::ostream out(&buffer);
    auto run =
        run_qwen_generation(root, recipe, nullptr, capital, greedy_options(2),
                            out, []() { return false; });
    CHECK(!run && run.error().code() == StatusCode::io_error);
    CHECK(buffer.content == "12095\n");
  }
  CHECK(MlxWeights::live_models() == 0);
}

void test_cli_conflicting_manifest(const std::string &cli_path,
                                   const ModelRoot &root) {
  const fs::path lock_path = fs::path(EDGELLM_SOURCE_DIR) / "fixtures" /
                             "manifests" / "qwen2.5-1.5b-instruct.json";
  const json original_lock = json::parse(read_text(lock_path));
  TempDir temp;
  const fs::path view = temp.path / "view";
  fs::create_directory(view);
  const fs::path real_root(root.path);
  for (const char *name :
       {"config.json", "model.safetensors", "model.safetensors.index.json",
        "added_tokens.json", "merges.txt", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.json"}) {
    fs::create_symlink(real_root / name, view / name);
  }
  const fs::path empty = temp.path / "empty";
  fs::create_directory(empty);
  const auto run_cli = [&](std::string &stdout_text, std::string &stderr_text) {
    const fs::path out_path = temp.path / "out.txt";
    const fs::path err_path = temp.path / "err.txt";
    std::string command =
        "/usr/bin/env -i " + quote_shell("PATH=" + empty.string()) + " " +
        quote_shell("HOME=" + empty.string()) + " " + quote_shell(cli_path) +
        " generate --model " + quote_shell(view.string()) +
        " --prompt hi --max-new-tokens 1 --greedy --text > " +
        quote_shell(out_path.string()) + " 2> " +
        quote_shell(err_path.string());
    const int status = std::system(command.c_str());
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    stdout_text = read_text(out_path);
    stderr_text = read_text(err_path);
    return code;
  };
  for (const std::string mutation :
       {"template", "tokenizer", "vocab", "merges", "shard", "index"}) {
    json manifest = original_lock;
    if (mutation == "template") {
      manifest["tokenizer"]["template"]["sha256"] =
          "sha256:" + std::string(64, '0');
    } else if (mutation == "tokenizer") {
      manifest["tokenizer"]["digest"] = "sha256:" + std::string(64, '0');
    } else if (mutation == "vocab") {
      manifest["tokenizer"]["vocab_sha256"] = "sha256:" + std::string(64, '0');
    } else if (mutation == "merges") {
      manifest["tokenizer"]["merges_sha256"] = "sha256:" + std::string(64, '0');
    } else if (mutation == "shard") {
      for (json &entry : manifest["files"]) {
        if (entry["role"] == "shard") {
          entry["sha256"] = "sha256:" + std::string(64, '0');
        }
      }
    } else {
      for (json &entry : manifest["files"]) {
        if (entry["role"] == "shard_index") {
          entry["sha256"] = "sha256:" + std::string(64, '0');
        }
      }
    }
    write_file_missing(view / "manifest.json", manifest.dump());
    std::string out;
    std::string err;
    const int code = run_cli(out, err);
    CHECK(code == 3);
    CHECK(out.empty());
    CHECK(err.find("conflicting local manifest") != std::string::npos);
    CHECK(err.find("stats:") == std::string::npos);
  }
}

void test_memory_bounds(const ModelRoot &root, const LocalRecipe &recipe,
                        const std::string &helper_path) {
  std::uint64_t weights_payload = 0;
  for (const edgellm::ValidatedRange &range : recipe.checkpoint.ranges) {
    weights_payload += range.length;
  }
  CHECK(recipe.checkpoint.shards.size() == 1);
  const std::uint64_t data_start = recipe.checkpoint.shards[0].data_start;
  const std::uint64_t load_peak = weights_payload + data_start;
  CHECK(load_peak == recipe.checkpoint.shards[0].bytes);

  DenseConfig geometry;
  geometry.max_context = edgellm::cli::kQwen25QualificationCap;
  geometry.initial_capacity = 128;
  geometry.num_layers = 28;
  geometry.heads_kv = 2;
  geometry.head_dim = 128;
  geometry.kv_dtype = edgellm::DType::float16;
  geometry.growth_factor = 2.0;
  const std::uint64_t b128 =
      edgellm::mlx_backend::dense_buffer_bytes(geometry, 128);
  const std::uint64_t b256 =
      edgellm::mlx_backend::dense_buffer_bytes(geometry, 256);
  const std::uint64_t b1 =
      edgellm::mlx_backend::dense_buffer_bytes(geometry, 1);
  const std::uint64_t scratch =
      static_cast<std::uint64_t>(recipe.spec.vocab_size) * 10;
  const std::uint64_t embedding_bytes =
      static_cast<std::uint64_t>(recipe.spec.vocab_size) *
      recipe.spec.hidden_size * 2;
  CHECK(embedding_bytes == 466747392);
  CHECK(b128 == 3670016);
  CHECK(b256 == 7340032);
  CHECK(b1 == 28672);

  const std::vector<TokenId> repeated(128, 100);
  // The old peak that omitted the materialized embedding table must now fail.
  const std::uint64_t old_peak = weights_payload + b256 + b128 + b1 + scratch;

  // A cap that fits packed weights and the cache separately but omits the
  // materialized embedding table must reject cleanly before any forward.
  {
    int model_loads = 0;
    int forwards = 0;
    int terminals = 0;
    std::uint64_t last_charged = 0;
    std::uint64_t last_reserved = 1;
    QwenGenerationObserver observer;
    observer.on_model_loaded = [&](const ModelSpec &, std::string_view) {
      ++model_loads;
    };
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_budget = [&](std::uint64_t charged, std::uint64_t reserved,
                             std::uint64_t, std::uint64_t) {
      last_charged = charged;
      last_reserved = reserved;
    };
    observer.on_terminal = [&](FinishReason, std::span<const TokenId>) {
      ++terminals;
    };
    std::ostringstream out;
    auto options = greedy_options(0);
    options.budget_bytes = old_peak;
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, options, out, []() { return false; },
        &observer);
    CHECK(!run && run.error().code() == StatusCode::resource_exhausted);
    CHECK(model_loads == 0);
    CHECK(forwards == 0);
    CHECK(terminals == 0);
    CHECK(out.str().empty());
    CHECK(last_charged == weights_payload);
    CHECK(last_reserved == 0);
    CHECK(old_peak > b128);
    CHECK(old_peak < weights_payload + embedding_bytes);
    CHECK(MlxWeights::live_models() == 0);
  }
  {
    // One byte below the packed-weights-plus-materialized-embedding peak
    // fails before embedding materialization, with weights charges released.
    int model_loads = 0;
    int forwards = 0;
    int terminals = 0;
    std::uint64_t last_charged = 0;
    std::uint64_t last_reserved = 1;
    QwenGenerationObserver observer;
    observer.on_model_loaded = [&](const ModelSpec &, std::string_view) {
      ++model_loads;
    };
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_budget = [&](std::uint64_t charged, std::uint64_t reserved,
                             std::uint64_t, std::uint64_t) {
      last_charged = charged;
      last_reserved = reserved;
    };
    observer.on_terminal = [&](FinishReason, std::span<const TokenId>) {
      ++terminals;
    };
    std::ostringstream out;
    auto options = greedy_options(0);
    options.budget_bytes = weights_payload + embedding_bytes - 1;
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, options, out, []() { return false; },
        &observer);
    CHECK(!run && run.error().code() == StatusCode::resource_exhausted);
    CHECK(model_loads == 0);
    CHECK(forwards == 0);
    CHECK(terminals == 0);
    CHECK(out.str().empty());
    CHECK(last_charged == weights_payload);
    CHECK(last_reserved == 0);
    CHECK(MlxWeights::live_models() == 0);
  }
  {
    int model_loads = 0;
    int forwards = 0;
    int terminals = 0;
    std::uint64_t last_charged = 0;
    std::uint64_t last_reserved = 1;
    QwenGenerationObserver observer;
    observer.on_model_loaded = [&](const ModelSpec &, std::string_view) {
      ++model_loads;
    };
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_budget = [&](std::uint64_t charged, std::uint64_t reserved,
                             std::uint64_t, std::uint64_t) {
      last_charged = charged;
      last_reserved = reserved;
    };
    observer.on_terminal = [&](FinishReason, std::span<const TokenId>) {
      ++terminals;
    };
    std::ostringstream out;
    auto options = greedy_options(0);
    // Fits packed weights plus materialized embedding, and fits the cache
    // alone, but rejects their combined request peak.
    options.budget_bytes = weights_payload + embedding_bytes;
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, options, out, []() { return false; },
        &observer);
    CHECK(!run && run.error().code() == StatusCode::resource_exhausted);
    CHECK(model_loads == 1);
    CHECK(forwards == 0);
    CHECK(terminals == 0);
    CHECK(out.str().empty());
    CHECK(last_charged == weights_payload + embedding_bytes);
    CHECK(last_reserved == 0);
    CHECK(MlxWeights::live_models() == 0);
  }

  // The helper inherits the single request budget and fails the same cap with
  // the resource-exhausted exit code instead of using independent budgets.
  {
    TempDir temp;
    const fs::path empty = temp.path / "empty";
    fs::create_directory(empty);
    const fs::path out_path = temp.path / "out.txt";
    const fs::path err_path = temp.path / "err.txt";
    const std::string tokens = "[" + [&]() {
      std::string text;
      for (std::size_t index = 0; index < 128; ++index) {
        if (index > 0) {
          text += ",";
        }
        text += "100";
      }
      return text;
    }() + "]";
    std::string command =
        "/usr/bin/env -i " + quote_shell("PATH=" + empty.string()) + " " +
        quote_shell("HOME=" + empty.string()) + " " + quote_shell(helper_path) +
        " --model-root " + quote_shell(root.path) + " --tokens " +
        quote_shell(tokens) + " --max-new-tokens 0 " + "--budget-bytes " +
        std::to_string(load_peak) + " > " + quote_shell(out_path.string()) +
        " 2> " + quote_shell(err_path.string());
    const int status = std::system(command.c_str());
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    CHECK(code == 8);
    CHECK(read_text(out_path).empty());
    const std::string err = read_text(err_path);
    CHECK(err.find("FAIL:") != std::string::npos);
    CHECK(MlxWeights::live_models() == 0);
  }

  // Measure the combined request peak for a two-token request from 128 slots
  // (growth 128 -> 256) using the ledger itself.
  std::uint64_t measured_peak = 0;
  {
    mlx::core::synchronize();
    mlx::core::clear_cache();
    mlx::core::reset_peak_memory();
    std::ostringstream out;
    auto options = greedy_options(2);
    auto run = run_qwen_generation(root, recipe, nullptr, repeated, options,
                                   out, []() { return false; });
    CHECK(run.has_value());
    if (!run) {
      return;
    }
    CHECK(run.value().generated_ids == std::vector<TokenId>({235, 76565}));
    CHECK(run.value().committed_kv == 129);
    CHECK(run.value().cache_capacity == 256);
    measured_peak = run.value().peak_ledger_bytes;
    const std::uint64_t expected_peak =
        weights_payload + embedding_bytes + b256 + b128 + b1 + scratch;
    CHECK(measured_peak == expected_peak);
    CHECK(run.value().final_ledger_resident_bytes ==
          weights_payload + embedding_bytes + b256);
    const std::size_t mlx_peak = mlx::core::get_peak_memory();
    struct rusage usage{};
    CHECK(getrusage(RUSAGE_SELF, &usage) == 0);
    std::printf("memory: sample=after_run ledger_peak_bytes=%llu "
                "mlx_allocator_peak_bytes=%zu process_maxrss_bytes=%ld\n",
                static_cast<unsigned long long>(measured_peak), mlx_peak,
                static_cast<long>(usage.ru_maxrss));
  }
  CHECK(MlxWeights::live_models() == 0);

  // Fresh state at exact B succeeds; B - 1 rejects at growth with the prior
  // cursor, published IDs, resident charges and root digests preserved.
  const std::string shard_name = recipe.checkpoint.shards[0].name;
  const std::string shard_before = root_file_digest(root, shard_name);
  {
    std::ostringstream out;
    auto options = greedy_options(2);
    options.budget_bytes = measured_peak;
    auto run = run_qwen_generation(root, recipe, nullptr, repeated, options,
                                   out, []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().generated_ids == std::vector<TokenId>({235, 76565}));
      CHECK(run.value().peak_ledger_bytes == measured_peak);
      CHECK(out.str() == "235\n76565\n");
    }
  }
  CHECK(MlxWeights::live_models() == 0);
  {
    struct Snapshot {
      std::uint32_t committed = 0;
      std::uint32_t capacity = 0;
      std::uint64_t charged = 0;
      std::uint64_t reserved = 0;
      std::string k_sha256;
      std::string v_sha256;
    };
    int forwards = 0;
    int commits = 0;
    int terminals = 0;
    std::uint32_t last_committed = 0;
    std::uint64_t last_charged = 0;
    std::uint64_t last_reserved = 1;
    std::vector<Snapshot> snapshots;
    QwenGenerationObserver observer;
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_commit = [&](std::uint32_t committed, std::uint32_t,
                             edgellm::DType, std::size_t) {
      ++commits;
      last_committed = committed;
    };
    observer.on_budget = [&](std::uint64_t charged, std::uint64_t reserved,
                             std::uint64_t, std::uint64_t) {
      last_charged = charged;
      last_reserved = reserved;
    };
    observer.on_cache_snapshot =
        [&](std::uint32_t committed, std::uint32_t capacity,
            std::uint64_t charged, std::uint64_t reserved, std::uint64_t,
            std::string_view k_sha256, std::string_view v_sha256) {
          snapshots.push_back(Snapshot{committed, capacity, charged, reserved,
                                       std::string(k_sha256),
                                       std::string(v_sha256)});
        };
    observer.on_terminal = [&](FinishReason, std::span<const TokenId>) {
      ++terminals;
    };
    std::ostringstream out;
    auto options = greedy_options(2);
    options.budget_bytes = measured_peak - 1;
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, options, out, []() { return false; },
        &observer);
    CHECK(!run && run.error().code() == StatusCode::resource_exhausted);
    CHECK(forwards == 1);
    CHECK(commits == 1);
    CHECK(last_committed == 128);
    CHECK(terminals == 0);
    CHECK(out.str() == "235\n");
    CHECK(last_charged == weights_payload + embedding_bytes + b128);
    CHECK(last_reserved == 0);
    CHECK(snapshots.size() >= 2);
    if (snapshots.size() >= 2) {
      const Snapshot &before_growth = snapshots.front();
      const Snapshot &after_rejection = snapshots.back();
      CHECK(before_growth.committed == 128);
      CHECK(before_growth.capacity == 128);
      CHECK(before_growth.charged == weights_payload + embedding_bytes + b128);
      CHECK(before_growth.reserved == 0);
      CHECK(after_rejection.committed == before_growth.committed);
      CHECK(after_rejection.capacity == before_growth.capacity);
      CHECK(after_rejection.charged == before_growth.charged);
      CHECK(after_rejection.reserved == 0);
      CHECK(after_rejection.k_sha256 == before_growth.k_sha256);
      CHECK(after_rejection.v_sha256 == before_growth.v_sha256);
      CHECK(!before_growth.k_sha256.empty());
      CHECK(!before_growth.v_sha256.empty());
      CHECK(before_growth.k_sha256 != before_growth.v_sha256);
    }
    CHECK(MlxWeights::live_models() == 0);
  }
  CHECK(root_file_digest(root, shard_name) == shard_before);

  // Abort a submitted candidate: retain prior cursor/output and release the
  // candidate and growth charges without publication.
  {
    bool abort = false;
    int commits = 0;
    int forwards = 0;
    int terminals = 0;
    std::uint64_t last_reserved = 1;
    QwenGenerationObserver observer;
    observer.on_before_publish = [&](std::uint32_t, std::uint32_t) {
      abort = true;
    };
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_commit = [&](std::uint32_t, std::uint32_t, edgellm::DType,
                             std::size_t) { ++commits; };
    observer.on_budget = [&](std::uint64_t, std::uint64_t reserved,
                             std::uint64_t,
                             std::uint64_t) { last_reserved = reserved; };
    observer.on_terminal = [&](FinishReason reason,
                               std::span<const TokenId> ids) {
      ++terminals;
      CHECK(reason == FinishReason::cancelled);
      CHECK(ids.empty());
    };
    std::ostringstream out;
    auto options = greedy_options(1);
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, options, out,
        [&abort]() { return abort; }, &observer);
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 1);
      CHECK(run.value().generated_ids.empty());
      CHECK(run.value().committed_kv == 0);
      CHECK(run.value().final_ledger_resident_bytes ==
            weights_payload + embedding_bytes + b128);
      CHECK(run.value().peak_ledger_bytes ==
            weights_payload + embedding_bytes + 3 * b128 + scratch);
    }
    CHECK(forwards == 1);
    CHECK(commits == 0);
    CHECK(terminals == 1);
    CHECK(out.str().empty());
    CHECK(last_reserved == 0);
    CHECK(MlxWeights::live_models() == 0);
  }

  // Cancellation during a growth append aborts after submission and restores
  // the prior committed K/V, cursor, capacity, output and charges.
  {
    struct Snapshot {
      std::uint32_t committed = 0;
      std::uint32_t capacity = 0;
      std::uint64_t charged = 0;
      std::uint64_t reserved = 0;
      std::string k_sha256;
      std::string v_sha256;
    };
    bool abort = false;
    std::uint32_t decode_prior = 999;
    int commits = 0;
    int forwards = 0;
    int terminals = 0;
    std::vector<Snapshot> snapshots;
    QwenGenerationObserver observer;
    observer.on_forward = [&](std::uint32_t prior, std::uint32_t, bool) {
      ++forwards;
      if (forwards == 2) {
        decode_prior = prior;
      }
    };
    observer.on_before_publish = [&](std::uint32_t prior,
                                     std::uint32_t query_count) {
      if (prior == 128 && query_count == 1) {
        abort = true;
      }
    };
    observer.on_commit = [&](std::uint32_t, std::uint32_t, edgellm::DType,
                             std::size_t) { ++commits; };
    observer.on_budget = [&](std::uint64_t, std::uint64_t, std::uint64_t,
                             std::uint64_t) {};
    observer.on_cache_snapshot =
        [&](std::uint32_t committed, std::uint32_t capacity,
            std::uint64_t charged, std::uint64_t reserved, std::uint64_t,
            std::string_view k_sha256, std::string_view v_sha256) {
          snapshots.push_back(Snapshot{committed, capacity, charged, reserved,
                                       std::string(k_sha256),
                                       std::string(v_sha256)});
        };
    observer.on_terminal = [&](FinishReason reason,
                               std::span<const TokenId> ids) {
      ++terminals;
      CHECK(reason == FinishReason::cancelled);
      CHECK(ids.size() == 1 && !ids.empty() && ids[0] == 235);
    };
    std::ostringstream out;
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, greedy_options(2), out,
        [&abort]() { return abort; }, &observer);
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 2);
      CHECK(run.value().generated_ids == std::vector<TokenId>({235}));
      CHECK(run.value().committed_kv == 128);
      CHECK(run.value().cache_capacity == 128);
      CHECK(run.value().final_ledger_resident_bytes ==
            weights_payload + embedding_bytes + b128);
      CHECK(out.str() == "235\n");
    }
    CHECK(forwards == 2);
    CHECK(decode_prior == 128);
    CHECK(commits == 1);
    CHECK(terminals == 1);
    CHECK(snapshots.size() >= 2);
    if (snapshots.size() >= 2) {
      const Snapshot &before_growth = snapshots.front();
      const Snapshot &after_abort = snapshots.back();
      CHECK(before_growth.committed == 128);
      CHECK(before_growth.capacity == 128);
      CHECK(before_growth.reserved == 0);
      CHECK(after_abort.committed == 128);
      CHECK(after_abort.capacity == 128);
      CHECK(after_abort.charged == before_growth.charged);
      CHECK(after_abort.charged == weights_payload + embedding_bytes + b128);
      CHECK(after_abort.reserved == 0);
      CHECK(after_abort.k_sha256 == before_growth.k_sha256);
      CHECK(after_abort.v_sha256 == before_growth.v_sha256);
    }
    CHECK(MlxWeights::live_models() == 0);
  }

  // Context boundary pairs: (2048,0) and (2048,1) succeed; (2048,2) and
  // (2049,0) reject before loading weights or running any forward.
  {
    std::vector<TokenId> at_cap(edgellm::cli::kQwen25QualificationCap, 100);
    std::ostringstream out;
    auto zero_options = greedy_options(0);
    auto zero = run_qwen_generation(root, recipe, nullptr, at_cap, zero_options,
                                    out, []() { return false; });
    CHECK(zero.has_value());
    if (zero) {
      CHECK(zero.value().forward_calls == 0);
      CHECK(zero.value().generated_ids.empty());
      CHECK(zero.value().committed_kv == 0);
      CHECK(zero.value().reason == FinishReason::max_tokens);
      CHECK(out.str().empty());
    }
    CHECK(MlxWeights::live_models() == 0);

    std::ostringstream one_out;
    auto one =
        run_qwen_generation(root, recipe, nullptr, at_cap, greedy_options(1),
                            one_out, []() { return false; });
    CHECK(one.has_value());
    if (one) {
      CHECK(one.value().forward_calls == 1);
      CHECK(one.value().generated_ids.size() == 1);
      CHECK(one.value().committed_kv == edgellm::cli::kQwen25QualificationCap);
      CHECK(one_out.str().size() > 0);
    }
    CHECK(MlxWeights::live_models() == 0);

    std::ostringstream reject_out;
    auto reject_two =
        run_qwen_generation(root, recipe, nullptr, at_cap, greedy_options(2),
                            reject_out, []() { return false; });
    CHECK(!reject_two &&
          reject_two.error().code() == StatusCode::invalid_argument);
    CHECK(reject_out.str().empty());
    std::vector<TokenId> over_cap(at_cap);
    over_cap.push_back(100);
    auto reject_over =
        run_qwen_generation(root, recipe, nullptr, over_cap, greedy_options(0),
                            reject_out, []() { return false; });
    CHECK(!reject_over &&
          reject_over.error().code() == StatusCode::invalid_argument);
    CHECK(reject_out.str().empty());
    CHECK(MlxWeights::live_models() == 0);
  }

  // Repeated real load/unload releases live models and budget charges.
  {
    const std::vector<TokenId> tiny_prompt{100};
    for (int iteration = 0; iteration < 2; ++iteration) {
      std::ostringstream out;
      auto options = greedy_options(0);
      auto run = run_qwen_generation(root, recipe, nullptr, tiny_prompt,
                                     options, out, []() { return false; });
      CHECK(run.has_value());
      CHECK(MlxWeights::live_models() == 0);
    }
  }
}

void test_cli_tokenizer_view(const std::string &cli_path,
                             const ModelRoot &root) {
  TempDir temp;
  const fs::path view = temp.path / "view";
  fs::create_directory(view);
  const fs::path real_root(root.path);
  for (const char *name :
       {"config.json", "model.safetensors", "model.safetensors.index.json"}) {
    fs::create_symlink(real_root / name, view / name);
  }
  const fs::path empty = temp.path / "empty";
  fs::create_directory(empty);
  const auto run_cli = [&](const std::vector<std::string> &args,
                           std::string &stdout_text, std::string &stderr_text) {
    const fs::path out_path = temp.path / "out.txt";
    const fs::path err_path = temp.path / "err.txt";
    std::string command =
        "/usr/bin/env -i " + quote_shell("PATH=" + empty.string()) + " " +
        quote_shell("HOME=" + empty.string()) + " " + quote_shell(cli_path);
    for (const std::string &arg : args) {
      command += " " + quote_shell(arg);
    }
    command += " > " + quote_shell(out_path.string()) + " 2> " +
               quote_shell(err_path.string());
    const int status = std::system(command.c_str());
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    stdout_text = read_text(out_path);
    stderr_text = read_text(err_path);
    return code;
  };

  std::string out;
  std::string err;
  const std::vector<std::string> base{
      "generate",  "--model",          view.string(), "--tokens",
      "[100,100]", "--max-new-tokens", "0",           "--greedy"};
  int code = run_cli(base, out, err);
  CHECK(code == 0);
  CHECK(out.empty());
  CHECK(err.find("stats: prompt_tokens=2 emitted=0 forward_calls=0") !=
        std::string::npos);

  for (const std::vector<std::string> &args :
       {std::vector<std::string>{"generate", "--model", view.string(),
                                 "--tokens", "[100,100]", "--max-new-tokens",
                                 "1", "--text", "--greedy"},
        std::vector<std::string>{"generate", "--model", view.string(),
                                 "--tokens", "[100,100]", "--max-new-tokens",
                                 "1", "--stop", "x", "--greedy"},
        std::vector<std::string>{"generate", "--model", view.string(),
                                 "--prompt", "hi", "--max-new-tokens", "1",
                                 "--greedy"}}) {
    code = run_cli(args, out, err);
    CHECK(code != 0);
    CHECK(out.empty());
    CHECK(err.find("stats:") == std::string::npos);
  }

  // The CLI subprocess route matches the accepted prompt receipt prefix.
  const json receipt = json::parse(read_text(
      fs::path(std::getenv("QWEN25_CASES")) / "acceptance" / "cli.json"));
  code = run_cli({"generate", "--model", root.path, "--prompt",
                  "explain how kv cache works", "--max-new-tokens", "4",
                  "--greedy", "--text"},
                 out, err);
  CHECK(code == 0);
  CHECK(out == "KV Cache, or");
  CHECK(err.find("stats: prompt_tokens=34 emitted=4 forward_calls=4 "
                 "status=max_tokens") != std::string::npos);
  const std::string decoded = read_text(fs::path(std::getenv("QWEN25_CASES")) /
                                        "acceptance" / "prompt-ids.json");
  CHECK(!decoded.empty());
  for (std::size_t index = 0; index < 4; ++index) {
    CHECK(receipt["generated_ids"][index].get<TokenId>() > 0);
  }

  // Exact CLI reproduction for the incomplete trailing token 235.
  code = run_cli({"generate", "--model", root.path, "--tokens",
                  "[100,100,100,100,100]", "--max-new-tokens", "1"},
                 out, err);
  CHECK(code == 0);
  CHECK(out == "235\n");
  CHECK(err.find("stats: prompt_tokens=5 emitted=1 forward_calls=1 "
                 "status=max_tokens") != std::string::npos);
  code = run_cli({"generate", "--model", root.path, "--tokens",
                  "[100,100,100,100,100]", "--max-new-tokens", "1", "--text"},
                 out, err);
  CHECK(code == 0);
  CHECK(out == std::string_view("\xEF\xBF\xBD", 3));
  CHECK(err.find("stats: prompt_tokens=5 emitted=1 forward_calls=1 "
                 "status=max_tokens") != std::string::npos);
}

struct ParityLoader {
  LocalBudget budget{8ull << 30};
  std::optional<MlxWeights> weights;
  std::optional<MlxModel> model;
};

bool load_parity_model(const LocalRecipe &recipe, ParityLoader &loaded) {
  auto weights = edgellm::load_weights(recipe.checkpoint, loaded.budget);
  CHECK(weights.has_value());
  if (!weights) {
    std::fprintf(stderr, "parity load failed: %s\n",
                 std::string(weights.error().context()).c_str());
    return false;
  }
  loaded.weights.emplace(std::move(weights.value()));
  auto model = edgellm::mlx_backend::bind_model(recipe.spec, *loaded.weights);
  CHECK(model.has_value());
  if (!model) {
    return false;
  }
  loaded.model.emplace(std::move(model.value()));
  return true;
}

mlx::core::array select_fixture_slice(const mlx::core::array &value,
                                      const json &entry,
                                      const std::string &label) {
  const std::vector<int> source_shape =
      entry["source_shape"].get<std::vector<int>>();
  if (value.shape().size() != source_shape.size()) {
    std::fprintf(stderr, "FAIL: %s rank differs\n", label.c_str());
    ++edgellm::test::failures;
    return mlx::core::astype(value, mlx::core::float32);
  }
  for (std::size_t axis = 0; axis < source_shape.size(); ++axis) {
    if (value.shape()[axis] != source_shape[axis]) {
      std::fprintf(stderr, "FAIL: %s shape differs\n", label.c_str());
      ++edgellm::test::failures;
      break;
    }
  }
  mlx::core::array selected = value;
  const json &indices = entry["indices"];
  for (std::size_t axis = 0; axis < indices.size(); ++axis) {
    if (indices[axis].is_null()) {
      continue;
    }
    const std::vector<int> picks = indices[axis].get<std::vector<int>>();
    if (picks.empty()) {
      continue;
    }
    mlx::core::array index_array(picks.data(), {static_cast<int>(picks.size())},
                                 mlx::core::int32);
    selected = mlx::core::take(selected, index_array, static_cast<int>(axis));
  }
  return mlx::core::astype(selected, mlx::core::float32);
}

void compare_values(const std::string &label, const std::vector<float> &actual,
                    const std::vector<float> &expected, double atol,
                    double rtol) {
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "FAIL: %s size %zu != %zu\n", label.c_str(),
                 actual.size(), expected.size());
    ++edgellm::test::failures;
    return;
  }
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const double difference =
        std::fabs(static_cast<double>(actual[index]) - expected[index]);
    if (!std::isfinite(actual[index]) ||
        difference > atol + rtol * std::fabs(expected[index])) {
      std::fprintf(stderr, "FAIL: %s[%zu] actual=%g expected=%g\n",
                   label.c_str(), index, static_cast<double>(actual[index]),
                   expected[index]);
      ++edgellm::test::failures;
      return;
    }
  }
}

void test_parity_slices(const LocalRecipe &recipe,
                        const fs::path &fixture_dir) {
  const json fixture = json::parse(read_text(fixture_dir / "fixture.json"));
  const json tolerances = json::parse(edgellm::test::read_file(
      "artifacts/M0/M0.03/tolerances/qwen2.5-1.5b-instruct.json"));
  ParityLoader loaded;
  if (!load_parity_model(recipe, loaded)) {
    return;
  }
  const ModelSpec &spec = loaded.model->spec;
  int capture_checks = 0;
  int post_publish_checks = 0;
  int fixture_arrays = 0;
  for (const json &entry : fixture["arrays"]) {
    if (entry["case"] == "capital-full" || entry["case"] == "capital-split") {
      ++fixture_arrays;
    }
  }
  for (const std::string case_id : {"capital-full", "capital-split"}) {
    struct PendingCheck {
      std::string label;
      std::vector<float> expected;
      double atol = 0.0;
      double rtol = 0.0;
      mlx::core::array actual;
    };
    std::vector<PendingCheck> pending;
    std::map<std::pair<int, std::string>, const json *> metadata;
    for (const json &entry : fixture["arrays"]) {
      if (entry["case"] != case_id) {
        continue;
      }
      const int layer =
          entry["layer"].is_null() ? -1 : entry["layer"].get<int>();
      const std::string step = entry["step"].get<std::string>();
      metadata[{layer, step + "/" + entry["boundary"].get<std::string>()}] =
          &entry;
    }

    DenseConfig cache_config;
    cache_config.max_context = edgellm::cli::kQwen25QualificationCap;
    cache_config.initial_capacity = 5;
    cache_config.num_layers = spec.num_hidden_layers;
    cache_config.heads_kv = spec.num_key_value_heads;
    cache_config.head_dim = spec.head_dim;
    cache_config.kv_dtype = spec.quantization.scales_dtype;
    cache_config.growth_factor = 2.0;
    auto cache_result = DenseCache::create(cache_config, loaded.budget);
    CHECK(cache_result.has_value());
    if (!cache_result) {
      continue;
    }
    DenseCache cache = std::move(cache_result.value());
    MlxContext context;

    for (const json &step_record : fixture["steps"]) {
      if (step_record["case"] != case_id) {
        continue;
      }
      const std::string step_name = step_record["step"].get<std::string>();
      const std::vector<TokenId> ids =
          step_record["input_ids"].get<std::vector<TokenId>>();
      const std::uint32_t near_prior = static_cast<std::uint32_t>(
          step_record["query_positions"][0].get<int>());
      CHECK(cache.committed_kv() == near_prior);
      auto append = edgellm::mlx_backend::reserve_append(
          cache, near_prior, static_cast<std::uint32_t>(ids.size()),
          loaded.budget);
      CHECK(append.has_value());
      if (!append) {
        continue;
      }
      MlxPast past;
      past.prior_kv = near_prior;
      if (near_prior > 0) {
        past.k = cache.committed_k();
        past.v = cache.committed_v();
      }
      StepInput input;
      input.token_ids = ids;
      input.prior_kv = near_prior;
      input.selected_rows = {static_cast<std::uint32_t>(ids.size() - 1)};

      ForwardCapture capture;
      capture.on_array = [&](std::string_view boundary,
                             std::optional<std::size_t> layer,
                             const mlx::core::array &value) {
        const int layer_index =
            layer.has_value() ? static_cast<int>(layer.value()) : -1;
        const auto found = metadata.find(
            {layer_index, step_name + "/" + std::string(boundary)});
        if (found == metadata.end()) {
          return;
        }
        const json &entry = *found->second;
        const std::string label = case_id + "/" + step_name + "/" +
                                  std::to_string(layer_index) + "/" +
                                  std::string(boundary);
        const std::string payload =
            (fixture_dir / entry["payload"].get<std::string>()).string();
        const json &bound = tolerances["boundaries"]["float16"][boundary];
        pending.push_back(PendingCheck{
            label, read_f32_payload(payload), bound["atol"].get<double>(),
            bound["rtol"].get<double>(),
            select_fixture_slice(value, entry, label)});
      };

      auto step_result =
          edgellm::mlx_backend::forward_dense_incremental_capture(
              *loaded.model, past, input, capture);
      CHECK(step_result.has_value());
      if (!step_result) {
        append.value().abort();
        continue;
      }
      MlxStep step = std::move(step_result.value());
      // Raw final logits row is compared with fixture bound "logits".
      const auto logits_entry = metadata.find({-1, step_name + "/logits"});
      if (logits_entry != metadata.end() && step.logits.has_value()) {
        const json &entry = *logits_entry->second;
        std::vector<int> source_shape =
            entry["source_shape"].get<std::vector<int>>();
        mlx::core::array logits = *step.logits;
        if (source_shape.size() == 1) {
          logits = mlx::core::reshape(logits, {source_shape[0]});
        }
        const std::string label = case_id + "/" + step_name + "/logits";
        const std::string payload =
            (fixture_dir / entry["payload"].get<std::string>()).string();
        const json &bound = tolerances["boundaries"]["float16"]["logits"];
        pending.push_back(PendingCheck{
            label, read_f32_payload(payload), bound["atol"].get<double>(),
            bound["rtol"].get<double>(),
            select_fixture_slice(logits, entry, label)});
      }
      append.value().attach_candidates(step.k_roots, step.v_roots);
      std::vector<mlx::core::array> roots = step.k_roots;
      roots.insert(roots.end(), step.v_roots.begin(), step.v_roots.end());
      if (step.logits.has_value()) {
        roots.push_back(*step.logits);
      }
      for (const PendingCheck &check : pending) {
        roots.push_back(check.actual);
      }
      context.submit(roots);
      context.synchronize();
      for (const PendingCheck &check : pending) {
        mlx::core::array readback = mlx::core::contiguous(check.actual);
        mlx::core::eval(readback);
        std::vector<float> actual(readback.size());
        std::memcpy(actual.data(), readback.data<float>(),
                    actual.size() * sizeof(float));
        compare_values(check.label, actual, check.expected, check.atol,
                       check.rtol);
      }
      capture_checks += static_cast<int>(pending.size());
      pending.clear();
      CHECK(append.value().publish().has_value());
      CHECK(cache.committed_kv() ==
            static_cast<std::uint32_t>(step_record["committed_kv"].get<int>()));

      // Read back the materialized committed cache roots after publication
      // and compare them against the frozen trace bounds.
      const std::vector<mlx::core::array> committed_k = cache.committed_k();
      const std::vector<mlx::core::array> committed_v = cache.committed_v();
      for (const int layer : {0, 14, 27}) {
        for (const std::string_view boundary : {"k_cache", "v_cache"}) {
          const auto found =
              metadata.find({layer, step_name + "/" + std::string(boundary)});
          CHECK(found != metadata.end());
          if (found == metadata.end()) {
            continue;
          }
          const json &entry = *found->second;
          const std::string label = case_id + "/" + step_name + "/post-" +
                                    std::to_string(layer) + "/" +
                                    std::string(boundary);
          const std::string payload =
              (fixture_dir / entry["payload"].get<std::string>()).string();
          const json &bound = tolerances["boundaries"]["float16"][boundary];
          const mlx::core::array &slice =
              boundary == "k_cache"
                  ? committed_k[static_cast<std::size_t>(layer)]
                  : committed_v[static_cast<std::size_t>(layer)];
          mlx::core::array selected = select_fixture_slice(slice, entry, label);
          mlx::core::array readback = mlx::core::contiguous(selected);
          mlx::core::eval(readback);
          mlx::core::synchronize();
          std::vector<float> actual(readback.size());
          std::memcpy(actual.data(), readback.data<float>(),
                      actual.size() * sizeof(float));
          compare_values(label, actual, read_f32_payload(payload),
                         bound["atol"].get<double>(),
                         bound["rtol"].get<double>());
          ++post_publish_checks;
        }
      }
    }
  }
  CHECK(capture_checks == fixture_arrays);
  CHECK(capture_checks == 336);
  CHECK(post_publish_checks == 48);

  // The validator must check every layer, including the final layer's down
  // projection, rather than returning after layer 0.
  loaded.model->layers.back().down_proj.weight =
      mlx::core::zeros({1, 1}, mlx::core::uint32);
  auto invalid =
      edgellm::cli::validate_qwen25_model(*loaded.model, *loaded.weights);
  CHECK(!invalid.has_value());
  if (!invalid) {
    CHECK(invalid.error().context().find("layers.27.down_proj.weight") !=
          std::string::npos);
  }
  loaded.model.reset();
  loaded.weights.reset();
  CHECK(MlxWeights::live_models() == 0);
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <edgellm-cli-path> <native-helper-path>\n",
                 argv[0]);
    return 2;
  }
  const char *root_env = std::getenv("QWEN25_MODEL_ROOT");
  const char *cases_env = std::getenv("QWEN25_CASES");
  CHECK(root_env != nullptr && *root_env != '\0');
  CHECK(cases_env != nullptr && *cases_env != '\0');
  if (root_env == nullptr || cases_env == nullptr || *root_env == '\0' ||
      *cases_env == '\0') {
    return 1;
  }
  const ModelRoot root{root_env};
  const fs::path cases(cases_env);
  CHECK(fs::is_regular_file(cases / "acceptance" / "cli.json"));
  CHECK(fs::is_regular_file(cases / "short" / "fixture.json"));
  auto recipe = edgellm::resolve_local_recipe(root, edgellm::Limits{});
  CHECK(recipe.has_value());
  if (!recipe) {
    std::fprintf(stderr, "resolve failed: %s\n",
                 std::string(recipe.error().context()).c_str());
    return 1;
  }
  auto tokenizer = edgellm::load_qwen_tokenizer(root, recipe.value());
  CHECK(tokenizer.has_value());
  if (!tokenizer) {
    std::fprintf(stderr, "tokenizer failed: %s\n",
                 std::string(tokenizer.error().context()).c_str());
    return 1;
  }

  test_observer_route(root, recipe.value());
  test_profile_rejections(root, recipe.value());
  test_tokenizer_free_ids(root, recipe.value(), tokenizer.value());
  test_terminal_controls(root, recipe.value(), tokenizer.value());
  test_cli_tokenizer_view(argv[1], root);
  test_cli_conflicting_manifest(argv[1], root);
  test_memory_bounds(root, recipe.value(), argv[2]);
  test_parity_slices(recipe.value(), cases / "short");

  if (edgellm::test::failures == 0) {
    std::printf("qwen_generation: pass\n");
    return 0;
  }
  std::fprintf(stderr, "qwen_generation: %d failures\n",
               edgellm::test::failures);
  return 1;
}
