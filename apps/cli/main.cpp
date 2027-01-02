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

#include <edgellm/backend/registry.hpp>
#include <edgellm/version.hpp>

#include <nlohmann/json.hpp>

#include "decoder.hpp"
#include "engine_generation.hpp"
#include "generation.hpp"
#include "load_tiny.hpp"
#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/local_recipe.hpp"
#include "model/sha256.hpp"
#include "model/spec.hpp"
#include "qwen_generation.hpp"
#include "sampling/reference.hpp"
#include "tokenizer/adapter.hpp"
#include "tokenizer/qwen.hpp"
#include "tokenizer/stream_decoder.hpp"
#include "weights/loader.hpp"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <edgellm/engine.hpp>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kAddendA = 2;
constexpr int kAddendB = 3;
// One-slot portable engine budget for the tiny CPU recipe. The fixture's host
// baseline, weights and staging peak are well below this bound.
constexpr std::uint64_t kCliTinyBudget = std::uint64_t{64} << 20;

constexpr int kExitUsage = 2;
constexpr int kExitInvalidArgument = 3;
constexpr int kExitUnsupported = 4;
constexpr int kExitIoError = 5;
constexpr int kExitCancelled = 6;
constexpr int kExitDeadline = 7;
constexpr int kExitResourceExhausted = 8;
constexpr int kExitInternal = 9;

int exit_code(edgellm::StatusCode code) {
  using edgellm::StatusCode;
  switch (code) {
  case StatusCode::ok:
    return 0;
  case StatusCode::invalid_argument:
    return kExitInvalidArgument;
  case StatusCode::unsupported_capability:
    return kExitUnsupported;
  case StatusCode::io_error:
    return kExitIoError;
  case StatusCode::cancelled:
    return kExitCancelled;
  case StatusCode::deadline_exceeded:
    return kExitDeadline;
  case StatusCode::resource_exhausted:
    return kExitResourceExhausted;
  default:
    return kExitInternal;
  }
}

edgellm::Result<std::string> read_file(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return edgellm::fail<std::string>(
        edgellm::Error(edgellm::StatusCode::io_error, "cannot open " + path));
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  return edgellm::ok(contents.str());
}

bool parse_u32(std::string_view text, std::uint32_t &out) {
  const std::string owned(text);
  char *end = nullptr;
  errno = 0;
  const unsigned long value = std::strtoul(owned.c_str(), &end, 10);
  if (errno != 0 || end == owned.c_str() || *end != '\0' ||
      value > 0xFFFFFFFFUL) {
    return false;
  }
  out = static_cast<std::uint32_t>(value);
  return true;
}

bool parse_u64(std::string_view text, std::uint64_t &out) {
  const std::string owned(text);
  char *end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(owned.c_str(), &end, 10);
  if (errno != 0 || end == owned.c_str() || *end != '\0') {
    return false;
  }
  out = static_cast<std::uint64_t>(value);
  return true;
}

bool parse_double(std::string_view text, double &out) {
  const std::string owned(text);
  char *end = nullptr;
  errno = 0;
  const double value = std::strtod(owned.c_str(), &end);
  if (errno != 0 || end == owned.c_str() || *end != '\0') {
    return false;
  }
  out = value;
  return true;
}

void print_usage(const char *program) {
  std::fprintf(stderr, "usage: %s [--self-test | --version]\n", program);
}

void print_generate_usage(std::FILE *stream) {
  std::fprintf(
      stream,
      "usage: edgellm generate --model <dir> (--tokens '<json>' | --prompt "
      "'<text>')\n"
      "       --max-new-tokens <n> [--greedy | --temperature <t> --top-k <k> "
      "--top-p <p> --seed <s>]\n"
      "       [--text] [--stop <s>]...\n");
}

int self_test() {
  edgellm::BackendRegistry registry;
  if (auto registered = edgellm::register_mock(registry); !registered) {
    std::fprintf(stderr, "error: cannot register mock backend: %s\n",
                 std::string(registered.error().context()).c_str());
    return 1;
  }

  const auto backend = registry.find("mock");
  if (!backend) {
    std::fprintf(stderr, "error: required mock backend is not registered: %s\n",
                 std::string(backend.error().context()).c_str());
    return 1;
  }

  const int sum = kAddendA + kAddendB;
  std::cout << "edgellm " << edgellm::version_string() << '\n';
  std::cout << "backend=" << backend.value().id
            << " device=" << backend.value().device << '\n';
  std::cout << "materialized: " << kAddendA << " + " << kAddendB
            << " == " << sum << '\n';
  std::cout << "result=" << sum << '\n';
  return sum == 5 ? 0 : 2;
}

// Verified M0.03 tokenizer digest for the tiny-gqa recipe.
constexpr std::string_view kTinyTokenizerDigest =
    "ac34141bac924f27db46e36089073d4152617ccd18e7ef131ea87d7c88b6c1ad";

edgellm::Result<edgellm::Tokenizer>
load_verified_tokenizer(const std::string &dir,
                        const edgellm::ModelSpec &spec) {
  auto text = read_file(dir + "/tokenizer.json");
  if (!text) {
    return edgellm::fail<edgellm::Tokenizer>(text.error());
  }
  auto parsed = edgellm::parse_bounded_json(text.value(), edgellm::Limits{});
  if (!parsed) {
    return edgellm::fail<edgellm::Tokenizer>(parsed.error());
  }
  const std::string digest =
      "sha256:" + edgellm::sha256_hex(edgellm::canonical_json(parsed.value()));
  if (digest != std::string("sha256:") + std::string(kTinyTokenizerDigest)) {
    return edgellm::fail<edgellm::Tokenizer>(
        edgellm::Error(edgellm::StatusCode::unsupported_capability,
                       "tokenizer: unverified digest"));
  }
  auto config = edgellm::parse_tokenizer(text.value(), edgellm::Limits{});
  if (!config) {
    return edgellm::fail<edgellm::Tokenizer>(config.error());
  }
  auto tokenizer = edgellm::Tokenizer::from_config(std::move(config.value()));
  if (!tokenizer) {
    return edgellm::fail<edgellm::Tokenizer>(tokenizer.error());
  }
  if (tokenizer.value().bos_id() != spec.special_tokens.bos ||
      tokenizer.value().eos_id() != spec.special_tokens.eos) {
    return edgellm::fail<edgellm::Tokenizer>(
        edgellm::Error(edgellm::StatusCode::unsupported_capability,
                       "tokenizer: special tokens do not match the manifest"));
  }
  return tokenizer;
}

edgellm::Result<std::vector<edgellm::TokenId>>
parse_tokens(std::string_view text, const edgellm::ModelSpec &spec) {
  auto parsed = edgellm::parse_bounded_json(text, edgellm::Limits{});
  if (!parsed) {
    return edgellm::fail<std::vector<edgellm::TokenId>>(parsed.error());
  }
  const edgellm::Json &array = parsed.value();
  if (!array.is_array()) {
    return edgellm::fail<std::vector<edgellm::TokenId>>(
        edgellm::Error(edgellm::StatusCode::invalid_argument,
                       "tokens: expected a JSON array"));
  }
  if (array.size() > spec.max_position_embeddings) {
    return edgellm::fail<std::vector<edgellm::TokenId>>(
        edgellm::Error(edgellm::StatusCode::invalid_argument,
                       "tokens: prompt exceeds the model context limit"));
  }
  std::vector<edgellm::TokenId> ids;
  ids.reserve(array.size());
  for (const auto &element : array) {
    if (element.is_number_unsigned()) {
      const std::uint64_t value = element.get<std::uint64_t>();
      if (value >= spec.vocab_size) {
        return edgellm::fail<std::vector<edgellm::TokenId>>(
            edgellm::Error(edgellm::StatusCode::invalid_argument,
                           "tokens: token id out of vocabulary"));
      }
      ids.push_back(static_cast<edgellm::TokenId>(value));
    } else if (element.is_number_integer()) {
      const std::int64_t value = element.get<std::int64_t>();
      if (value < 0 || static_cast<std::uint64_t>(value) >= spec.vocab_size) {
        return edgellm::fail<std::vector<edgellm::TokenId>>(
            edgellm::Error(edgellm::StatusCode::invalid_argument,
                           "tokens: token id out of vocabulary"));
      }
      ids.push_back(static_cast<edgellm::TokenId>(value));
    } else {
      return edgellm::fail<std::vector<edgellm::TokenId>>(
          edgellm::Error(edgellm::StatusCode::invalid_argument,
                         "tokens: expected integer IDs"));
    }
  }
  return edgellm::ok(std::move(ids));
}

volatile std::sig_atomic_t g_cancelled = 0;

void handle_signal(int) { g_cancelled = 1; }

// Installs SIGINT/SIGTERM handlers for the duration of one `generate` command
// and restores the previous handlers on exit. The handler only sets the flag;
// SA_RESTART lets blocking reads resume and return.
class SignalGuard {
public:
  SignalGuard() {
    struct sigaction action{};
    action.sa_handler = handle_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    sigaction(SIGINT, &action, &old_int_);
    sigaction(SIGTERM, &action, &old_term_);
  }
  SignalGuard(const SignalGuard &) = delete;
  SignalGuard &operator=(const SignalGuard &) = delete;
  ~SignalGuard() {
    sigaction(SIGINT, &old_int_, nullptr);
    sigaction(SIGTERM, &old_term_, nullptr);
  }
  bool cancelled() const noexcept { return g_cancelled != 0; }

private:
  struct sigaction old_int_{};
  struct sigaction old_term_{};
};

int generate_main(int argc, char **argv) {
  std::string model_dir;
  std::optional<std::string> tokens_text;
  std::optional<std::string> prompt_text;
  std::uint32_t max_new_tokens = 0;
  bool use_greedy = true;
  double temperature = 1.0;
  std::uint32_t top_k = 0;
  double top_p = 1.0;
  std::uint64_t seed = 0;
  bool text_output = false;
  std::vector<std::string> stop_strings;

  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    auto require_value = [&](std::string_view name) -> std::string_view {
      if (index + 1 >= argc) {
        std::fprintf(stderr, "error: missing value for %.*s\n",
                     static_cast<int>(name.size()), name.data());
        print_generate_usage(stderr);
        std::exit(kExitUsage);
      }
      return argv[++index];
    };
    if (argument == "--model") {
      model_dir = require_value("--model");
    } else if (argument == "--tokens") {
      tokens_text = std::string(require_value("--tokens"));
    } else if (argument == "--prompt") {
      prompt_text = std::string(require_value("--prompt"));
    } else if (argument == "--max-new-tokens") {
      const std::string_view value = require_value("--max-new-tokens");
      if (!parse_u32(value, max_new_tokens)) {
        print_generate_usage(stderr);
        return kExitUsage;
      }
    } else if (argument == "--greedy") {
      use_greedy = true;
    } else if (argument == "--temperature") {
      const std::string_view value = require_value("--temperature");
      if (!parse_double(value, temperature)) {
        print_generate_usage(stderr);
        return kExitUsage;
      }
      use_greedy = false;
    } else if (argument == "--top-k") {
      const std::string_view value = require_value("--top-k");
      if (!parse_u32(value, top_k)) {
        print_generate_usage(stderr);
        return kExitUsage;
      }
    } else if (argument == "--top-p") {
      const std::string_view value = require_value("--top-p");
      if (!parse_double(value, top_p)) {
        print_generate_usage(stderr);
        return kExitUsage;
      }
    } else if (argument == "--seed") {
      const std::string_view value = require_value("--seed");
      if (!parse_u64(value, seed)) {
        print_generate_usage(stderr);
        return kExitUsage;
      }
    } else if (argument == "--text") {
      text_output = true;
    } else if (argument == "--stop") {
      stop_strings.emplace_back(require_value("--stop"));
    } else {
      print_generate_usage(stderr);
      return kExitUsage;
    }
  }

  if (model_dir.empty() ||
      (tokens_text.has_value() == prompt_text.has_value())) {
    print_generate_usage(stderr);
    return kExitUsage;
  }

  edgellm::SamplingOptions sampling = edgellm::SamplingOptions::greedy();
  if (!use_greedy) {
    auto stochastic =
        edgellm::SamplingOptions::stochastic(temperature, top_k, top_p);
    if (!stochastic) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(stochastic.error().context()).c_str());
      return exit_code(stochastic.error().code());
    }
    sampling = std::move(stochastic.value());
  }

  SignalGuard signals;

  // Resolve one local recipe by verified contents before any request
  // validation or text file access.
  auto resolved = edgellm::resolve_local_recipe(edgellm::ModelRoot{model_dir},
                                                edgellm::Limits{});
  if (!resolved) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(resolved.error().context()).c_str());
    return exit_code(resolved.error().code());
  }
  edgellm::LocalRecipe local_recipe = std::move(resolved.value());
  const edgellm::ModelSpec &spec = local_recipe.spec;

  if (!local_recipe.tiny) {
#ifdef EDGELLM_CLI_MLX
    if (spec.architecture != edgellm::Architecture::qwen2 &&
        spec.architecture != edgellm::Architecture::qwen3) {
      std::fprintf(stderr, "error: model: unsupported architecture\n");
      return kExitUnsupported;
    }
    std::optional<edgellm::QwenTokenizer> qwen_tokenizer;
    auto load_text_tokenizer = [&]() -> int {
      if (qwen_tokenizer.has_value()) {
        return 0;
      }
      auto loaded = edgellm::load_qwen_tokenizer(edgellm::ModelRoot{model_dir},
                                                 local_recipe);
      if (!loaded) {
        std::fprintf(stderr, "error: %s\n",
                     std::string(loaded.error().context()).c_str());
        return exit_code(loaded.error().code());
      }
      qwen_tokenizer.emplace(std::move(loaded.value()));
      return 0;
    };
    std::vector<edgellm::TokenId> prompt;
    if (tokens_text.has_value()) {
      auto tokens = parse_tokens(tokens_text.value(), spec);
      if (!tokens) {
        std::fprintf(stderr, "error: %s\n",
                     std::string(tokens.error().context()).c_str());
        return exit_code(tokens.error().code());
      }
      prompt = std::move(tokens.value());
      if (prompt.empty()) {
        if (!spec.special_tokens.bos) {
          std::fprintf(stderr,
                       "error: empty prompt without a model BOS policy\n");
          return kExitInvalidArgument;
        }
        prompt.push_back(spec.special_tokens.bos.value());
      }
      if (text_output || !stop_strings.empty()) {
        const int code = load_text_tokenizer();
        if (code != 0) {
          return code;
        }
      }
    } else {
      const int code = load_text_tokenizer();
      if (code != 0) {
        return code;
      }
      auto encoded = qwen_tokenizer->encode_user(prompt_text.value(), false);
      if (!encoded) {
        std::fprintf(stderr, "error: %s\n",
                     std::string(encoded.error().context()).c_str());
        return exit_code(encoded.error().code());
      }
      prompt = std::move(encoded.value());
    }
    edgellm::cli::GenerationOptions options{std::move(sampling), seed,
                                            max_new_tokens, text_output,
                                            std::move(stop_strings)};
    options.prefill_chunk_size = 0;
    options.budget_bytes = 8ull << 30;
    const edgellm::QwenTokenizer *tokenizer_ptr =
        qwen_tokenizer.has_value() ? &qwen_tokenizer.value() : nullptr;
    const auto cancelled = [&signals]() { return signals.cancelled(); };
    auto run = edgellm::cli::run_qwen_generation(
        edgellm::ModelRoot{model_dir}, local_recipe, tokenizer_ptr, prompt,
        options, std::cout, cancelled);
    if (!run) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(run.error().context()).c_str());
      return exit_code(run.error().code());
    }
    const char *status = "max_tokens";
    switch (run.value().reason) {
    case edgellm::cli::FinishReason::eos:
      status = "eos";
      break;
    case edgellm::cli::FinishReason::max_tokens:
      status = "max_tokens";
      break;
    case edgellm::cli::FinishReason::stop:
      status = "stop";
      break;
    case edgellm::cli::FinishReason::cancelled:
      status = "cancelled";
      break;
    }
    std::fprintf(stderr,
                 "stats: prompt_tokens=%zu emitted=%zu forward_calls=%u "
                 "status=%s\n",
                 prompt.size(), run.value().generated_ids.size(),
                 run.value().forward_calls, status);
    return run.value().reason == edgellm::cli::FinishReason::cancelled
               ? kExitCancelled
               : 0;
#else
    std::fprintf(stderr, "error: model: native generation unavailable for this "
                         "verified recipe\n");
    return kExitUnsupported;
#endif
  }

  // Build the prompt. The tokenizer is loaded only when text is involved.
  std::optional<edgellm::Tokenizer> tokenizer;
  std::vector<edgellm::TokenId> prompt;
  if (tokens_text.has_value()) {
    auto tokens = parse_tokens(tokens_text.value(), spec);
    if (!tokens) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(tokens.error().context()).c_str());
      return exit_code(tokens.error().code());
    }
    prompt = std::move(tokens.value());
    if (prompt.empty()) {
      if (!spec.special_tokens.bos) {
        std::fprintf(stderr,
                     "error: empty prompt without a model BOS policy\n");
        return kExitInvalidArgument;
      }
      prompt.push_back(spec.special_tokens.bos.value());
    }
  } else {
    auto loaded_tokenizer = load_verified_tokenizer(model_dir, spec);
    if (!loaded_tokenizer) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(loaded_tokenizer.error().context()).c_str());
      return exit_code(loaded_tokenizer.error().code());
    }
    tokenizer = std::move(loaded_tokenizer.value());
    auto templated = tokenizer->apply_template(prompt_text.value());
    if (!templated) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(templated.error().context()).c_str());
      return exit_code(templated.error().code());
    }
    prompt = std::move(templated.value());
  }

  if ((text_output || !stop_strings.empty()) && !tokenizer.has_value()) {
    auto loaded_tokenizer = load_verified_tokenizer(model_dir, spec);
    if (!loaded_tokenizer) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(loaded_tokenizer.error().context()).c_str());
      return exit_code(loaded_tokenizer.error().code());
    }
    tokenizer = std::move(loaded_tokenizer.value());
  }

  // Validate the prompt against the context even for zero-output requests, then
  // apply the output cap.
  const std::size_t context_limit = spec.max_position_embeddings;
  if (prompt.size() > context_limit) {
    std::fprintf(stderr, "error: prompt exceeds the model context limit\n");
    return kExitInvalidArgument;
  }
  if (max_new_tokens > 0 && static_cast<std::size_t>(max_new_tokens) - 1 >
                                context_limit - prompt.size()) {
    std::fprintf(stderr,
                 "error: prompt plus output exceeds the model context limit\n");
    return kExitInvalidArgument;
  }

  // A cancellation observed while resolving the recipe stops before any
  // engine work: zero forwards and the cancelled status, matching M1.
  if (signals.cancelled()) {
    std::fprintf(stderr,
                 "stats: prompt_tokens=%zu emitted=0 forward_calls=0 "
                 "status=cancelled\n",
                 prompt.size());
    return kExitCancelled;
  }

  // The tiny route runs through the public engine: create, load the verified
  // model, submit the moved request, render polled events and drain on every
  // exit. The direct CPU loop remains only for the M1 tests.
  auto engine_config = edgellm::EngineConfig::from("cpu_ref", kCliTinyBudget);
  if (!engine_config) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(engine_config.error().context()).c_str());
    return exit_code(engine_config.error().code());
  }
  auto created = edgellm::Engine::create(std::move(engine_config).value());
  if (!created) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(created.error().context()).c_str());
    return exit_code(created.error().code());
  }
  std::unique_ptr<edgellm::Engine> engine = std::move(created).value();
  const auto drain_engine = [&engine]() -> int {
    auto drained = engine->shutdown(std::chrono::seconds(10));
    if (!drained) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(drained.error().context()).c_str());
      return exit_code(drained.error().code());
    }
    return 0;
  };
  auto model_config =
      edgellm::ModelConfig::from(model_dir, edgellm::KvPrecision::fp32);
  if (!model_config) {
    const int code = exit_code(model_config.error().code());
    std::fprintf(stderr, "error: %s\n",
                 std::string(model_config.error().context()).c_str());
    (void)drain_engine();
    return code;
  }
  auto loaded = engine->load_model(std::move(model_config).value());
  if (!loaded) {
    const int code = exit_code(loaded.error().code());
    std::fprintf(stderr, "error: %s\n",
                 std::string(loaded.error().context()).c_str());
    (void)drain_engine();
    return code;
  }

  auto request = edgellm::RequestSpec::from(prompt, max_new_tokens, sampling, 0,
                                            edgellm::Deadline::max(), seed);
  if (!request) {
    const int code = exit_code(request.error().code());
    std::fprintf(stderr, "error: %s\n",
                 std::string(request.error().context()).c_str());
    (void)drain_engine();
    return code;
  }

  edgellm::cli::PieceDecoder decode;
  if (tokenizer.has_value()) {
    const edgellm::Tokenizer *ptr = &tokenizer.value();
    decode = [ptr](edgellm::TokenId token) { return ptr->decode_piece(token); };
  }
  auto renderer_result = edgellm::cli::OutputRenderer::create(
      std::cout, text_output, std::move(stop_strings), std::move(decode));
  if (!renderer_result) {
    const int code = exit_code(renderer_result.error().code());
    std::fprintf(stderr, "error: %s\n",
                 std::string(renderer_result.error().context()).c_str());
    (void)drain_engine();
    return code;
  }
  edgellm::cli::OutputRenderer renderer = std::move(renderer_result.value());

  const auto cancelled = [&signals]() { return signals.cancelled(); };
  auto run = edgellm::cli::run_engine_generation(
      *engine, std::move(request).value(), renderer, cancelled);
  if (!run) {
    const int code = exit_code(run.error().code());
    std::fprintf(stderr, "error: %s\n",
                 std::string(run.error().context()).c_str());
    const int drain_code = drain_engine();
    return drain_code != 0 ? drain_code : code;
  }

  const char *status = "max_tokens";
  switch (run.value().reason) {
  case edgellm::cli::FinishReason::eos:
    status = "eos";
    break;
  case edgellm::cli::FinishReason::max_tokens:
    status = "max_tokens";
    break;
  case edgellm::cli::FinishReason::stop:
    status = "stop";
    break;
  case edgellm::cli::FinishReason::cancelled:
    status = "cancelled";
    break;
  }

  std::fprintf(stderr,
               "stats: prompt_tokens=%zu emitted=%zu forward_calls=%u "
               "status=%s\n",
               prompt.size(), run.value().generated_ids.size(),
               run.value().forward_calls, status);
  const int drain_code = drain_engine();
  if (drain_code != 0) {
    return drain_code;
  }
  const char *receipt = std::getenv("EDGELLM_EXECUTION_RECEIPT");
  if (receipt != nullptr && std::strcmp(receipt, "1") == 0) {
    edgellm::cli::write_execution_receipt(*engine, prompt, run.value(),
                                          std::cerr);
  }
  return run.value().reason == edgellm::cli::FinishReason::cancelled
             ? kExitCancelled
             : 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc >= 2 && std::strcmp(argv[1], "generate") == 0) {
    return generate_main(argc - 1, argv + 1);
  }
  if (argc == 1) {
    return self_test();
  }
  if (argc == 2 && std::strcmp(argv[1], "--self-test") == 0) {
    return self_test();
  }
  if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
    std::cout << edgellm::version_string() << '\n';
    return 0;
  }
  print_usage(argv[0]);
  return 64;
}
