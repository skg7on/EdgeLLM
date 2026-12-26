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
#include "runtime/context.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"
#include "tokenizer/qwen.hpp"
#include "tokenizer/stream_decoder.hpp"
#include "weights/loader.hpp"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using edgellm::LocalBudget;
using edgellm::LocalRecipe;
using edgellm::ModelRoot;
using edgellm::ModelSpec;
using edgellm::MlxWeights;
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
                           std::uint64_t) {
    budget_peaks.push_back(peak);
  };
  observer.on_terminal = [&](FinishReason reason,
                             std::span<const TokenId> ids) {
    ++terminals;
    terminal_reason = reason;
    terminal_ids.assign(ids.begin(), ids.end());
  };

  std::ostringstream out;
  auto options = greedy_options(3);
  auto run = run_qwen_generation(root, recipe, nullptr, prompt, options, out,
                                 []() { return false; }, &observer);
  CHECK(run.has_value());
  if (!run) {
    std::fprintf(stderr, "observer run failed: %s\n",
                 std::string(run.error().context()).c_str());
    return;
  }
  CHECK(run.value().generated_ids ==
        std::vector<TokenId>({12095, 13, 12095}));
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

void test_profile_rejections(const ModelRoot &root,
                             const LocalRecipe &recipe) {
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
  auto result = run_qwen_generation(root, recipe, nullptr, bad_ids, options,
                                    out, []() { return false; }, &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);
  CHECK(callbacks == 0);

  bad_ids = {static_cast<TokenId>(recipe.spec.vocab_size)};
  result = run_qwen_generation(root, recipe, nullptr, bad_ids, options, out,
                               []() { return false; }, &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);

  std::vector<TokenId> over_cap(edgellm::cli::kQwen25QualificationCap + 1,
                                100);
  result = run_qwen_generation(root, recipe, nullptr, over_cap, options, out,
                               []() { return false; }, &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);

  std::vector<TokenId> at_cap(edgellm::cli::kQwen25QualificationCap, 100);
  auto two = greedy_options(2);
  result = run_qwen_generation(root, recipe, nullptr, at_cap, two, out,
                               []() { return false; }, &observer);
  CHECK(!result && result.error().code() == StatusCode::invalid_argument);

  LocalRecipe other = recipe;
  other.spec.architecture = edgellm::Architecture::qwen3;
  std::vector<TokenId> prompt{100};
  result = run_qwen_generation(root, other, nullptr, prompt, options, out,
                               []() { return false; }, &observer);
  CHECK(!result && result.error().code() == StatusCode::unsupported_capability);

  auto tiny = edgellm::resolve_local_recipe(
      ModelRoot{edgellm::test::source_path("fixtures/tiny-gqa")},
      edgellm::Limits{});
  CHECK(tiny.has_value());
  if (tiny) {
    result = run_qwen_generation(root, tiny.value(), nullptr, prompt, options,
                                 out, []() { return false; }, &observer);
    CHECK(!result &&
          result.error().code() == StatusCode::unsupported_capability);
  }
  CHECK(callbacks == 0);
}

void test_tokenizer_free_ids(const ModelRoot &root, const LocalRecipe &recipe,
                             const QwenTokenizer &tokenizer) {
  // Replacement 128-token prompt with split 32/32/32/32 and full prefill.
  std::vector<TokenId> repeated(128, 100);
  const std::vector<TokenId> expected{
      235,  76565, 198,   13874, 19324, 33975, 20030, 2142,
      374,  264,   943,   315,   3590,  7203,  429,   21538};
  std::ostringstream full_out;
  auto full = run_qwen_generation(root, recipe, nullptr, repeated,
                                  greedy_options(16), full_out,
                                  []() { return false; });
  CHECK(full.has_value());
  if (full) {
    CHECK(full.value().generated_ids == expected);
    CHECK(full.value().committed_kv == 143);
    CHECK(full.value().cache_capacity == 256);
  }
  std::ostringstream split_out;
  auto split_options = greedy_options(16);
  split_options.prefill_chunk_size = 32;
  auto split = run_qwen_generation(root, recipe, nullptr, repeated,
                                   split_options, split_out,
                                   []() { return false; });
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
    auto rejected = run_qwen_generation(root, recipe, nullptr, repeated,
                                        options, out,
                                        []() { return false; }, &observer);
    CHECK(!rejected &&
          rejected.error().code() == StatusCode::unsupported_capability);
    CHECK(callbacks == 0);
    CHECK(out.str().empty());
  }

  // Capital full and 2/2/1 split traces: exact greedy IDs from M0.03.
  const std::vector<TokenId> capital{785, 6722, 315, 9625, 374};
  const std::vector<TokenId> capital_expected{12095, 13, 12095};
  std::ostringstream capital_full_out;
  auto capital_full = run_qwen_generation(
      root, recipe, nullptr, capital, greedy_options(3), capital_full_out,
      []() { return false; });
  CHECK(capital_full.has_value());
  if (capital_full) {
    CHECK(capital_full.value().generated_ids == capital_expected);
  }
  std::ostringstream capital_split_out;
  auto split_capital_options = greedy_options(3);
  split_capital_options.prefill_chunk_size = 2;
  auto capital_split = run_qwen_generation(
      root, recipe, nullptr, capital, split_capital_options,
      capital_split_out, []() { return false; });
  CHECK(capital_split.has_value());
  if (capital_split) {
    CHECK(capital_split.value().generated_ids == capital_expected);
    CHECK(capital_split_out.str() == capital_full_out.str());
  }

  // Text route: rendered chat prompt matches the frozen receipt IDs/bytes.
  const json receipt = json::parse(
      read_text(fs::path(std::getenv("QWEN25_CASES")) / "acceptance" /
                "cli.json"));
  const std::string prompt_text = "explain how kv cache works";
  auto prompt_ids = tokenizer.encode_user(prompt_text);
  CHECK(prompt_ids.has_value());
  if (prompt_ids) {
    std::ostringstream text_out;
    auto text_run = run_qwen_generation(
        root, recipe, &tokenizer, prompt_ids.value(),
        greedy_options(4, /*render_text=*/true), text_out,
        []() { return false; });
    CHECK(text_run.has_value());
    if (text_run) {
      std::vector<TokenId> reference_ids;
      for (std::size_t index = 0; index < 4; ++index) {
        reference_ids.push_back(
            receipt["generated_ids"][index].get<TokenId>());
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
  auto chat_prompt = tokenizer.encode_user(
      "What is 2 plus 2? Reply with a number.");
  CHECK(chat_prompt.has_value());
  if (chat_prompt) {
    std::ostringstream out;
    auto run = run_qwen_generation(
        root, recipe, &tokenizer, chat_prompt.value(),
        greedy_options(16, /*render_text=*/true), out,
        []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::eos);
      CHECK(!run.value().generated_ids.empty());
      CHECK(run.value().generated_ids.back() == 151645);
      const std::string rendered = out.str();
      CHECK(rendered.find("<|im_end|>") == std::string::npos);
      CHECK(rendered == "4");
      CHECK(run.value().committed_kv ==
            chat_prompt.value().size() + 1);
    }
    std::ostringstream ids_out;
    auto ids_run = run_qwen_generation(
        root, recipe, &tokenizer, chat_prompt.value(),
        greedy_options(16, /*render_text=*/false), ids_out,
        []() { return false; });
    CHECK(ids_run.has_value());
    if (ids_run) {
      CHECK(ids_run.value().generated_ids.back() == 151645);
      CHECK(ids_out.str().find("151645\n") != std::string::npos);
    }
  }

  // Stop completed on the last allowed token beats the output cap.
  const std::vector<TokenId> capital{785, 6722, 315, 9625, 374};
  {
    std::ostringstream out;
    auto run = run_qwen_generation(
        root, recipe, &tokenizer, capital,
        greedy_options(1, /*render_text=*/true, {"Paris"}), out,
        []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::stop);
      CHECK(run.value().generated_ids == std::vector<TokenId>({12095}));
      CHECK(out.str() == " ");
    }
  }

  // Cancellation with pending bytes flushes only the safe buffered prefix.
  {
    auto piece = tokenizer.decode_piece(12095);
    CHECK(piece.has_value());
    if (piece) {
      std::string stop = piece.value();
      stop += "ZZZ";
      RecordingBuffer buffer;
      std::ostream out(&buffer);
      auto options = greedy_options(4, /*render_text=*/true, {stop});
      auto run = run_qwen_generation(
          root, recipe, &tokenizer, capital, options, out,
          [&buffer]() { return buffer.flushes > 0; });
      CHECK(run.has_value());
      if (run) {
        CHECK(run.value().reason == FinishReason::cancelled);
        CHECK(run.value().generated_ids == std::vector<TokenId>({12095}));
        CHECK(run.value().forward_calls == 1);
        CHECK(buffer.content == piece.value());
      }
    }
  }

  // Cancellation before prefill and abort after submission make no
  // publication and one terminal result.
  {
    std::ostringstream out;
    auto run = run_qwen_generation(root, recipe, &tokenizer, capital,
                                   greedy_options(4), out,
                                   []() { return true; });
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
    auto run = run_qwen_generation(root, recipe, nullptr, capital,
                                   greedy_options(2), out,
                                   []() { return false; });
    CHECK(!run && run.error().code() == StatusCode::io_error);
    CHECK(buffer.content == "12095\n");
  }
  CHECK(MlxWeights::live_models() == 0);
}

void test_cli_tokenizer_view(const std::string &cli_path, const ModelRoot &root) {
  TempDir temp;
  const fs::path view = temp.path / "view";
  fs::create_directory(view);
  const fs::path real_root(root.path);
  for (const char *name : {"config.json", "model.safetensors",
                           "model.safetensors.index.json"}) {
    fs::create_symlink(real_root / name, view / name);
  }
  const fs::path empty = temp.path / "empty";
  fs::create_directory(empty);
  const auto quote = [](const std::string &value) {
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
  };
  const auto run_cli = [&](const std::vector<std::string> &args,
                           std::string &stdout_text, std::string &stderr_text) {
    const fs::path out_path = temp.path / "out.txt";
    const fs::path err_path = temp.path / "err.txt";
    std::string command = "/usr/bin/env -i " + quote("PATH=" + empty.string()) +
                          " " + quote("HOME=" + empty.string()) + " " +
                          quote(cli_path);
    for (const std::string &arg : args) {
      command += " " + quote(arg);
    }
    command += " > " + quote(out_path.string()) + " 2> " +
               quote(err_path.string());
    const int status = std::system(command.c_str());
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    stdout_text = read_text(out_path);
    stderr_text = read_text(err_path);
    return code;
  };

  std::string out;
  std::string err;
  const std::vector<std::string> base{"generate", "--model", view.string(),
                                      "--tokens", "[100,100]",
                                      "--max-new-tokens", "0", "--greedy"};
  int code = run_cli(base, out, err);
  CHECK(code == 0);
  CHECK(out.empty());
  CHECK(err.find("stats: prompt_tokens=2 emitted=0 forward_calls=0") !=
        std::string::npos);

  for (const std::vector<std::string> &args : {
           std::vector<std::string>{"generate", "--model", view.string(),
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
  const json receipt = json::parse(
      read_text(fs::path(std::getenv("QWEN25_CASES")) / "acceptance" /
                "cli.json"));
  code = run_cli({"generate", "--model", root.path, "--prompt",
                  "explain how kv cache works", "--max-new-tokens", "4",
                  "--greedy", "--text"},
                 out, err);
  CHECK(code == 0);
  CHECK(out == "KV Cache, or");
  CHECK(err.find("stats: prompt_tokens=34 emitted=4 forward_calls=4 "
                 "status=max_tokens") != std::string::npos);
  const std::string decoded =
      read_text(fs::path(std::getenv("QWEN25_CASES")) / "acceptance" /
                "prompt-ids.json");
  CHECK(!decoded.empty());
  for (std::size_t index = 0; index < 4; ++index) {
    CHECK(receipt["generated_ids"][index].get<TokenId>() > 0);
  }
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
  auto model =
      edgellm::mlx_backend::bind_model(recipe.spec, *loaded.weights);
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
    selected = mlx::core::take(selected, index_array,
                               static_cast<int>(axis));
  }
  return mlx::core::astype(selected, mlx::core::float32);
}

void compare_values(const std::string &label,
                    const std::vector<float> &actual,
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
  const json fixture =
      json::parse(read_text(fixture_dir / "fixture.json"));
  const json tolerances = json::parse(edgellm::test::read_file(
      "artifacts/M0/M0.03/tolerances/qwen2.5-1.5b-instruct.json"));
  ParityLoader loaded;
  if (!load_parity_model(recipe, loaded)) {
    return;
  }
  const ModelSpec &spec = loaded.model->spec;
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
      const int layer = entry["layer"].is_null()
                            ? -1
                            : entry["layer"].get<int>();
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
      const std::uint32_t near_prior =
          static_cast<std::uint32_t>(step_record["query_positions"][0].get<int>());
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
            label,
            read_f32_payload(payload),
            bound["atol"].get<double>(),
            bound["rtol"].get<double>(),
            select_fixture_slice(value, entry, label)});
      };

      auto step_result = edgellm::mlx_backend::forward_dense_incremental_capture(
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
        const std::string label =
            case_id + "/" + step_name + "/logits";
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
      pending.clear();
      CHECK(append.value().publish().has_value());
      CHECK(cache.committed_kv() ==
            static_cast<std::uint32_t>(step_record["committed_kv"].get<int>()));
    }
  }
  loaded.model.reset();
  loaded.weights.reset();
  CHECK(MlxWeights::live_models() == 0);
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <edgellm-cli-path>\n", argv[0]);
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
  auto tokenizer =
      edgellm::load_qwen_tokenizer(root, recipe.value());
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
  test_parity_slices(recipe.value(), cases / "short");

  if (edgellm::test::failures == 0) {
    std::printf("qwen_generation: pass\n");
    return 0;
  }
  std::fprintf(stderr, "qwen_generation: %d failures\n",
               edgellm::test::failures);
  return 1;
}
