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
#include "load_tiny.hpp"
#include "model/spec.hpp"
#include "sampling/reference.hpp"
#include "tokenizer/adapter.hpp"
#include "tokenizer/stream_decoder.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        edgellm::Error(edgellm::StatusCode::io_error,
                       "cannot open " + path));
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
  edgellm::register_mock(registry);

  const auto backend = registry.find("mock");
  if (!backend) {
    std::fprintf(stderr, "error: required mock backend is not registered\n");
    return 1;
  }

  const int sum = kAddendA + kAddendB;
  std::cout << "edgellm " << edgellm::version_string() << '\n';
  std::cout << "backend=" << backend->id << " device=" << backend->device
            << '\n';
  std::cout << "materialized: " << kAddendA << " + " << kAddendB << " == "
            << sum << '\n';
  std::cout << "result=" << sum << '\n';
  return sum == 5 ? 0 : 2;
}

struct LoadedModel {
  edgellm::ModelSpec spec;
  edgellm::Tokenizer tokenizer;
  edgellm::cpuref::TinyWeights weights;
};

edgellm::Result<LoadedModel> load_model(const std::string &dir) {
  auto manifest = read_file(dir + "/manifest.json");
  if (!manifest) {
    return edgellm::fail<LoadedModel>(manifest.error());
  }
  auto spec = edgellm::parse_model_spec(manifest.value(), edgellm::Limits{});
  if (!spec) {
    return edgellm::fail<LoadedModel>(spec.error());
  }

  auto tokenizer_text = read_file(dir + "/tokenizer.json");
  if (!tokenizer_text) {
    return edgellm::fail<LoadedModel>(tokenizer_text.error());
  }
  auto tokenizer_config =
      edgellm::parse_tokenizer(tokenizer_text.value(), edgellm::Limits{});
  if (!tokenizer_config) {
    return edgellm::fail<LoadedModel>(tokenizer_config.error());
  }
  auto tokenizer =
      edgellm::Tokenizer::from_config(std::move(tokenizer_config.value()));
  if (!tokenizer) {
    return edgellm::fail<LoadedModel>(tokenizer.error());
  }

  auto index = read_file(dir + "/weights/index.json");
  if (!index) {
    return edgellm::fail<LoadedModel>(index.error());
  }
  auto blob = read_file(dir + "/weights/tensors.bin");
  if (!blob) {
    return edgellm::fail<LoadedModel>(blob.error());
  }
  auto weights =
      edgellm::cpuref::load_tiny_weights(spec.value(), index.value(),
                                         blob.value());
  if (!weights) {
    return edgellm::fail<LoadedModel>(weights.error());
  }

  return edgellm::ok(LoadedModel{std::move(spec.value()),
                                 std::move(tokenizer.value()),
                                 std::move(weights.value())});
}

edgellm::Result<std::vector<edgellm::TokenId>>
parse_tokens(std::string_view text) {
  try {
    const nlohmann::json array = nlohmann::json::parse(text);
    if (!array.is_array()) {
      return edgellm::fail<std::vector<edgellm::TokenId>>(
          edgellm::Error(edgellm::StatusCode::invalid_argument,
                         "tokens: expected a JSON array"));
    }
    std::vector<edgellm::TokenId> ids;
    for (const auto &element : array) {
      if (!element.is_number_integer()) {
        return edgellm::fail<std::vector<edgellm::TokenId>>(
            edgellm::Error(edgellm::StatusCode::invalid_argument,
                           "tokens: expected integer IDs"));
      }
      ids.push_back(element.get<edgellm::TokenId>());
    }
    return edgellm::ok(std::move(ids));
  } catch (const std::exception &) {
    return edgellm::fail<std::vector<edgellm::TokenId>>(
        edgellm::Error(edgellm::StatusCode::invalid_argument,
                       "tokens: invalid JSON"));
  }
}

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

  if (model_dir.empty() || (tokens_text.has_value() == prompt_text.has_value())) {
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

  auto loaded = load_model(model_dir);
  if (!loaded) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(loaded.error().context()).c_str());
    return exit_code(loaded.error().code());
  }
  LoadedModel model = std::move(loaded.value());

  std::vector<edgellm::TokenId> prompt;
  if (tokens_text.has_value()) {
    auto tokens = parse_tokens(tokens_text.value());
    if (!tokens) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(tokens.error().context()).c_str());
      return exit_code(tokens.error().code());
    }
    prompt = std::move(tokens.value());
    for (const edgellm::TokenId id : prompt) {
      if (id < 0 || static_cast<std::uint32_t>(id) >= model.spec.vocab_size) {
        std::fprintf(stderr, "error: token id %d out of vocabulary\n", id);
        return kExitInvalidArgument;
      }
    }
    if (prompt.empty()) {
      const auto bos = model.tokenizer.bos_id();
      if (!bos) {
        std::fprintf(stderr, "error: empty prompt without a model BOS policy\n");
        return kExitInvalidArgument;
      }
      prompt.push_back(bos.value());
    }
  } else {
    auto templated = model.tokenizer.apply_template(prompt_text.value());
    if (!templated) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(templated.error().context()).c_str());
      return exit_code(templated.error().code());
    }
    prompt = std::move(templated.value());
  }

  if (max_new_tokens > 0 &&
      prompt.size() + static_cast<std::size_t>(max_new_tokens) - 1 >
          model.spec.max_position_embeddings) {
    std::fprintf(stderr,
                 "error: prompt plus output exceeds the model context limit\n");
    return kExitInvalidArgument;
  }

  edgellm::RequestRng rng(seed);
  std::uint32_t forward_calls = 0;
  std::uint32_t emitted = 0;
  std::string status = "ok";

  auto decoder_result = edgellm::StreamDecoder::create(stop_strings);
  if (!decoder_result) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(decoder_result.error().context()).c_str());
    return exit_code(decoder_result.error().code());
  }
  edgellm::StreamDecoder decoder = std::move(decoder_result.value());

  if (max_new_tokens == 0) {
    std::fprintf(stderr,
                 "stats: prompt_tokens=%zu emitted=%u forward_calls=%u "
                 "status=%s\n",
                 prompt.size(), emitted, forward_calls, status.c_str());
    return 0;
  }

  edgellm::cpuref::RefPast past = edgellm::cpuref::fresh_past(model.spec);
  std::vector<std::uint32_t> positions(prompt.size());
  for (std::size_t index = 0; index < prompt.size(); ++index) {
    positions[index] = static_cast<std::uint32_t>(index);
  }
  auto step_result =
      edgellm::cpuref::reference_forward(model.spec, model.weights, past,
                                         prompt, positions);
  if (!step_result) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(step_result.error().context()).c_str());
    return exit_code(step_result.error().code());
  }
  ++forward_calls;
  edgellm::cpuref::RefStep step = std::move(step_result.value());
  past = edgellm::cpuref::extend_past(
      past, step, static_cast<std::uint32_t>(prompt.size()));

  auto sampled = edgellm::sample(step.logits, sampling, rng);
  if (!sampled) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(sampled.error().context()).c_str());
    return exit_code(sampled.error().code());
  }
  edgellm::TokenId current = sampled.value();

  while (emitted < max_new_tokens) {
    const auto eos = model.tokenizer.eos_id();
    if (eos && current == eos.value()) {
      status = "eos";
      break;
    }

    if (!text_output) {
      std::cout << current << '\n';
    } else if (const auto byte = model.tokenizer.byte_token(current)) {
      const char value = static_cast<char>(byte.value());
      const std::string chunk = decoder.feed(std::string_view(&value, 1));
      if (!chunk.empty()) {
        std::cout << chunk;
      }
    }
    ++emitted;

    if (emitted >= max_new_tokens) {
      status = "max_tokens";
      break;
    }
    if (text_output && decoder.matched_stop()) {
      status = "stop";
      break;
    }

    const std::uint32_t position =
        static_cast<std::uint32_t>(prompt.size() + emitted - 1);
    auto next_result = edgellm::cpuref::reference_forward(
        model.spec, model.weights, past,
        std::span<const edgellm::TokenId>(&current, 1),
        std::span<const std::uint32_t>(&position, 1));
    if (!next_result) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(next_result.error().context()).c_str());
      return exit_code(next_result.error().code());
    }
    ++forward_calls;
    edgellm::cpuref::RefStep next_step = std::move(next_result.value());
    past = edgellm::cpuref::extend_past(past, next_step, 1);

    sampled = edgellm::sample(next_step.logits, sampling, rng);
    if (!sampled) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(sampled.error().context()).c_str());
      return exit_code(sampled.error().code());
    }
    current = sampled.value();
  }

  if (text_output && !decoder.matched_stop()) {
    const std::string tail = decoder.finish();
    if (!tail.empty()) {
      std::cout << tail;
    }
  }
  if (text_output) {
    std::cout << '\n';
  }

  std::fprintf(stderr,
               "stats: prompt_tokens=%zu emitted=%u forward_calls=%u "
               "status=%s\n",
               prompt.size(), emitted, forward_calls, status.c_str());
  return 0;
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
