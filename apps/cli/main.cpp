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

#include <algorithm>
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
#include <span>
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
// One-slot portable engine budget for the verified Qwen snapshots. The M2.06
// ledger remains authoritative; this bound covers the loaded weights, retained
// embedding and the largest bounded step grant.
constexpr std::uint64_t kCliQwenBudget = std::uint64_t{8} << 30;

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
  std::fprintf(
      stderr,
      "usage: %s [--self-test | --version | generate ... | probe ...]\n",
      program);
}

void print_generate_usage(std::FILE *stream) {
  std::fprintf(
      stream,
      "usage: edgellm generate --model <dir> (--tokens '<json>' | --prompt "
      "'<text>')\n"
      "       --max-new-tokens <n> [--greedy | --temperature <t> --top-k <k> "
      "--top-p <p> --seed <s>]\n"
      "       [--text] [--stop <s>]... [--backend <id>] "
      "[--kv-dtype fp32|fp16|bf16]\n");
}

void print_probe_usage(std::FILE *stream) {
  std::fprintf(stream, "usage: edgellm probe [--backend <id>] [--model <dir>]\n"
                       "       [--kv-dtype fp32|fp16|bf16]\n");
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

enum class KvPrecisionChoice { fp32, fp16, bf16 };

const char *kv_choice_name(KvPrecisionChoice kv) {
  switch (kv) {
  case KvPrecisionChoice::fp32:
    return "fp32";
  case KvPrecisionChoice::fp16:
    return "fp16";
  case KvPrecisionChoice::bf16:
    return "bf16";
  }
  return "unknown";
}

bool parse_kv_choice(std::string_view text, KvPrecisionChoice &out) {
  if (text == "fp32") {
    out = KvPrecisionChoice::fp32;
    return true;
  }
  if (text == "fp16") {
    out = KvPrecisionChoice::fp16;
    return true;
  }
  if (text == "bf16") {
    out = KvPrecisionChoice::bf16;
    return true;
  }
  return false;
}

edgellm::KvPrecision to_public_kv(KvPrecisionChoice kv) {
  switch (kv) {
  case KvPrecisionChoice::fp32:
    return edgellm::KvPrecision::fp32;
  case KvPrecisionChoice::fp16:
    return edgellm::KvPrecision::fp16;
  case KvPrecisionChoice::bf16:
    return edgellm::KvPrecision::bf16;
  }
  return edgellm::KvPrecision::fp32;
}

std::uint32_t kv_abi_dtype(KvPrecisionChoice kv) {
  return kv == KvPrecisionChoice::fp32   ? ELLM_DTYPE_F32
         : kv == KvPrecisionChoice::fp16 ? ELLM_DTYPE_F16
                                         : ELLM_DTYPE_BF16;
}

const char *abi_dtype_name(std::uint32_t dtype) {
  switch (dtype) {
  case ELLM_DTYPE_F32:
    return "fp32";
  case ELLM_DTYPE_F16:
    return "fp16";
  case ELLM_DTYPE_BF16:
    return "bf16";
  case ELLM_DTYPE_Q4_AFFINE:
    return "q4_affine";
  default:
    return "unspecified";
  }
}

const char *architecture_name(edgellm::Architecture architecture) {
  switch (architecture) {
  case edgellm::Architecture::tiny_gqa:
    return "tiny-gqa";
  case edgellm::Architecture::qwen2:
    return "qwen2";
  case edgellm::Architecture::qwen3:
    return "qwen3";
  }
  return "unknown";
}

nlohmann::json feature_flags_json(std::uint32_t flags) {
  nlohmann::json features;
  features["dense"] = (flags & ELLM_FEATURE_DENSE) != 0;
  features["paged"] = (flags & ELLM_FEATURE_PAGED) != 0;
  features["opaque"] = (flags & ELLM_FEATURE_OPAQUE) != 0;
  features["ragged_batch"] = (flags & ELLM_FEATURE_RAGGED_BATCH) != 0;
  features["snapshot"] = (flags & ELLM_FEATURE_SNAPSHOT) != 0;
  features["device_sampling"] = (flags & ELLM_FEATURE_DEVICE_SAMPLING) != 0;
  features["prefix_sharing"] = (flags & ELLM_FEATURE_PREFIX_SHARING) != 0;
  features["copy"] = (flags & ELLM_FEATURE_COPY) != 0;
  features["rollback"] = (flags & ELLM_FEATURE_ROLLBACK) != 0;
  features["transaction"] = (flags & ELLM_FEATURE_TRANSACTION) != 0;
  features["memory_report"] = (flags & ELLM_FEATURE_MEMORY_REPORT) != 0;
  return features;
}

nlohmann::json caps_json(const ellm_model_caps &caps) {
  nlohmann::json row;
  row["state_mode"] = caps.state_mode == ELLM_STATE_MODE_DENSE   ? "dense"
                      : caps.state_mode == ELLM_STATE_MODE_PAGED ? "paged"
                      : caps.state_mode == ELLM_STATE_MODE_OPAQUE
                          ? "opaque"
                          : "unspecified";
  row["layout"] = caps.layout_id == ELLM_LAYOUT_DENSE    ? "dense"
                  : caps.layout_id == ELLM_LAYOUT_PAGED  ? "paged"
                  : caps.layout_id == ELLM_LAYOUT_OPAQUE ? "opaque"
                                                         : "unspecified";
  row["dtype"] = abi_dtype_name(caps.dtype);
  row["max_batch"] = caps.max_batch;
  row["max_query"] = caps.max_query;
  row["max_context"] = caps.max_context;
  row["features"] = feature_flags_json(caps.feature_flags);
  return row;
}

struct ExecutionSelection {
  std::string backend;
  KvPrecisionChoice kv = KvPrecisionChoice::fp32;
};

// Shared selection logic for `generate` and `probe`: explicit backend and KV
// overrides intersect with the verified recipe. Tiny defaults to cpu_ref/FP32;
// verified Qwen recipes default to mlx with their locked KV precision.
edgellm::Result<ExecutionSelection>
select_execution(const edgellm::LocalRecipe &recipe,
                 const std::string &backend_override,
                 const std::optional<std::string> &kv_override) {
  edgellm::BackendRegistry registry;
  if (auto registered = edgellm::register_builtins(registry); !registered) {
    return edgellm::fail<ExecutionSelection>(registered.error());
  }
  std::string backend = backend_override;
  if (backend.empty()) {
    backend = recipe.tiny ? "cpu_ref" : "mlx";
  }
  if (auto found = registry.find(backend); !found) {
    return edgellm::fail<ExecutionSelection>(found.error());
  }
  KvPrecisionChoice kv = KvPrecisionChoice::fp32;
  if (kv_override.has_value()) {
    if (!parse_kv_choice(*kv_override, kv)) {
      return edgellm::fail<ExecutionSelection>(
          edgellm::Error(edgellm::StatusCode::invalid_argument,
                         "kv-dtype: expected fp32, fp16 or bf16"));
    }
  } else {
    switch (recipe.spec.architecture) {
    case edgellm::Architecture::tiny_gqa:
      kv = KvPrecisionChoice::fp32;
      break;
    case edgellm::Architecture::qwen2:
      kv = KvPrecisionChoice::fp16;
      break;
    case edgellm::Architecture::qwen3:
      kv = KvPrecisionChoice::bf16;
      break;
    default:
      return edgellm::fail<ExecutionSelection>(
          edgellm::Error(edgellm::StatusCode::unsupported_capability,
                         "model: unsupported architecture"));
    }
  }
  if (recipe.tiny) {
    if (kv != KvPrecisionChoice::fp32) {
      return edgellm::fail<ExecutionSelection>(edgellm::Error(
          edgellm::StatusCode::unsupported_capability,
          "model: unsupported KV precision for the tiny recipe"));
    }
  } else if (recipe.spec.architecture == edgellm::Architecture::qwen2 ||
             recipe.spec.architecture == edgellm::Architecture::qwen3) {
    const KvPrecisionChoice expected =
        recipe.spec.architecture == edgellm::Architecture::qwen2
            ? KvPrecisionChoice::fp16
            : KvPrecisionChoice::bf16;
    if (kv != expected) {
      return edgellm::fail<ExecutionSelection>(edgellm::Error(
          edgellm::StatusCode::unsupported_capability,
          "model: unsupported KV precision for the verified Qwen recipe"));
    }
    if (backend != "mlx") {
      return edgellm::fail<ExecutionSelection>(edgellm::Error(
          edgellm::StatusCode::unsupported_capability,
          "model: native generation unavailable for this backend"));
    }
  } else {
    return edgellm::fail<ExecutionSelection>(
        edgellm::Error(edgellm::StatusCode::unsupported_capability,
                       "model: unsupported architecture"));
  }
  return edgellm::ok(ExecutionSelection{std::move(backend), kv});
}

// The verified model capability row before any checkpoint payload is loaded.
// Tiny keeps the FP32 64-position transaction-qualified row; verified Qwen
// recipes claim only the 2,048-position serving context once their physical
// dense transaction path is qualified.
edgellm::Result<ellm_profile_row>
verified_model_row(const edgellm::LocalRecipe &recipe, KvPrecisionChoice kv) {
  const edgellm::ModelSpec &spec = recipe.spec;
  ellm_model_caps caps{};
  caps.header.abi_version = ELLM_ABI_VERSION;
  caps.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_model_caps));
  caps.state_mode = ELLM_STATE_MODE_DENSE;
  caps.layout_id = ELLM_LAYOUT_DENSE;
  caps.max_batch = 1;
  caps.page_span = 0;
  if (recipe.tiny) {
    if (kv != KvPrecisionChoice::fp32) {
      return edgellm::fail<ellm_profile_row>(edgellm::Error(
          edgellm::StatusCode::unsupported_capability,
          "model: unsupported KV precision for the tiny recipe"));
    }
    caps.dtype = ELLM_DTYPE_F32;
    caps.max_context = spec.max_position_embeddings;
    caps.max_query = spec.max_position_embeddings;
    caps.feature_flags = ELLM_FEATURE_DENSE | ELLM_FEATURE_TRANSACTION |
                         ELLM_FEATURE_MEMORY_REPORT;
  } else if (spec.architecture == edgellm::Architecture::qwen2 ||
             spec.architecture == edgellm::Architecture::qwen3) {
    const bool qwen2 = spec.architecture == edgellm::Architecture::qwen2;
    if ((qwen2 && kv != KvPrecisionChoice::fp16) ||
        (!qwen2 && kv != KvPrecisionChoice::bf16)) {
      return edgellm::fail<ellm_profile_row>(edgellm::Error(
          edgellm::StatusCode::unsupported_capability,
          "model: unsupported KV precision for the verified Qwen recipe"));
    }
    caps.dtype = qwen2 ? ELLM_DTYPE_F16 : ELLM_DTYPE_BF16;
    const std::uint32_t context =
        std::min<std::uint32_t>(spec.max_position_embeddings, 2048);
    if (context == 0) {
      return edgellm::fail<ellm_profile_row>(
          edgellm::Error(edgellm::StatusCode::unsupported_capability,
                         "model: verified context is zero"));
    }
    caps.max_context = context;
    caps.max_query = context;
    caps.feature_flags = ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT |
                         ELLM_FEATURE_TRANSACTION;
  } else {
    return edgellm::fail<ellm_profile_row>(
        edgellm::Error(edgellm::StatusCode::unsupported_capability,
                       "model: unsupported architecture"));
  }
  ellm_profile_row row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_profile_row));
  row.caps = caps;
  row.exact_batch = 1;
  row.exact_query = 0;
  row.vocab_size = spec.vocab_size;
  row.reserved = 0;
  return edgellm::ok(row);
}

struct ProbeTextCheck {
  bool tokenizer_verified = false;
  bool template_verified = false;
  std::string error;
};

ProbeTextCheck check_text_assets(const std::string &model_dir,
                                 const edgellm::LocalRecipe &recipe) {
  ProbeTextCheck check;
  if (recipe.tiny) {
    auto loaded = load_verified_tokenizer(model_dir, recipe.spec);
    if (!loaded) {
      check.error = "tiny tokenizer verification failed";
      return check;
    }
    check.tokenizer_verified = true;
    check.template_verified = true;
    return check;
  }
  bool template_ok = false;
  auto text = read_file(model_dir + "/tokenizer_config.json");
  if (text) {
    auto parsed = edgellm::parse_bounded_json(text.value(), edgellm::Limits{});
    if (parsed && parsed.value().is_object()) {
      const auto found = parsed.value().find("chat_template");
      if (found != parsed.value().end() && found->is_string()) {
        const std::string template_text = found->get<std::string>();
        template_ok = "sha256:" + edgellm::sha256_hex(template_text) ==
                      recipe.template_sha256;
      }
    }
  }
  check.template_verified = template_ok;
  auto loaded =
      edgellm::load_qwen_tokenizer(edgellm::ModelRoot{model_dir}, recipe);
  if (!loaded) {
    check.error = "tokenizer verification failed";
    return check;
  }
  check.tokenizer_verified = true;
  return check;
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
  std::string backend_override;
  std::optional<std::string> kv_override;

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
    } else if (argument == "--backend") {
      backend_override = std::string(require_value("--backend"));
    } else if (argument == "--kv-dtype") {
      kv_override = std::string(require_value("--kv-dtype"));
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
  auto selection =
      select_execution(local_recipe, backend_override, kv_override);
  if (!selection) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(selection.error().context()).c_str());
    return exit_code(selection.error().code());
  }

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

    // Enforce the verified 2,048-position serving context in the CLI before
    // creating engine work.
    const std::size_t context_limit =
        std::min<std::size_t>(spec.max_position_embeddings, 2048);
    if (prompt.size() > context_limit) {
      std::fprintf(stderr, "error: prompt exceeds the model context limit\n");
      return kExitInvalidArgument;
    }
    if (max_new_tokens > 0 && static_cast<std::size_t>(max_new_tokens) - 1 >
                                  context_limit - prompt.size()) {
      std::fprintf(stderr,
                   "error: prompt plus output exceeds the model context "
                   "limit\n");
      return kExitInvalidArgument;
    }

    auto engine_config =
        edgellm::EngineConfig::from(selection.value().backend, kCliQwenBudget);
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
      auto drained = engine->shutdown(std::chrono::seconds(30));
      if (!drained) {
        std::fprintf(stderr, "error: %s\n",
                     std::string(drained.error().context()).c_str());
        return exit_code(drained.error().code());
      }
      return 0;
    };
    auto model_config = edgellm::ModelConfig::from(
        model_dir, to_public_kv(selection.value().kv));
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
    auto request = edgellm::RequestSpec::from(
        prompt, max_new_tokens, sampling, 0, edgellm::Deadline::max(), seed);
    if (!request) {
      const int code = exit_code(request.error().code());
      std::fprintf(stderr, "error: %s\n",
                   std::string(request.error().context()).c_str());
      (void)drain_engine();
      return code;
    }
    edgellm::cli::PieceDecoder decode;
    if (qwen_tokenizer.has_value()) {
      const edgellm::QwenTokenizer *ptr = &qwen_tokenizer.value();
      decode = [ptr](edgellm::TokenId token) {
        return ptr->decode_piece(token);
      };
    }
    auto renderer_result = edgellm::cli::OutputRenderer::create(
        std::cout, text_output, std::move(stop_strings), std::move(decode),
        edgellm::cli::RenderPolicy::qwen_locked_detokenizer);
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
  auto engine_config =
      edgellm::EngineConfig::from(selection.value().backend, kCliTinyBudget);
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
      edgellm::ModelConfig::from(model_dir, to_public_kv(selection.value().kv));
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

int probe_main(int argc, char **argv) {
  std::string backend_filter;
  std::string model_dir;
  std::optional<std::string> kv_override;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    auto require_value = [&](std::string_view name) -> std::string_view {
      if (index + 1 >= argc) {
        std::fprintf(stderr, "error: missing value for %.*s\n",
                     static_cast<int>(name.size()), name.data());
        print_probe_usage(stderr);
        std::exit(kExitUsage);
      }
      return argv[++index];
    };
    if (argument == "--backend") {
      backend_filter = std::string(require_value("--backend"));
    } else if (argument == "--model") {
      model_dir = std::string(require_value("--model"));
    } else if (argument == "--kv-dtype") {
      kv_override = std::string(require_value("--kv-dtype"));
    } else {
      print_probe_usage(stderr);
      return kExitUsage;
    }
  }

  edgellm::BackendRegistry registry;
  if (auto registered = edgellm::register_builtins(registry); !registered) {
    std::fprintf(stderr, "error: %s\n",
                 std::string(registered.error().context()).c_str());
    return exit_code(registered.error().code());
  }
  if (!backend_filter.empty()) {
    if (auto found = registry.find(backend_filter); !found) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(found.error().context()).c_str());
      return exit_code(found.error().code());
    }
  }
  if (kv_override.has_value()) {
    KvPrecisionChoice parsed;
    if (!parse_kv_choice(*kv_override, parsed)) {
      std::fprintf(stderr, "error: kv-dtype: expected fp32, fp16 or bf16\n");
      return kExitInvalidArgument;
    }
  }

  std::optional<edgellm::LocalRecipe> recipe;
  std::optional<ExecutionSelection> selection;
  if (!model_dir.empty()) {
    auto resolved = edgellm::resolve_local_recipe(edgellm::ModelRoot{model_dir},
                                                  edgellm::Limits{});
    if (!resolved) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(resolved.error().context()).c_str());
      return exit_code(resolved.error().code());
    }
    recipe.emplace(std::move(resolved.value()));
    auto selected = select_execution(*recipe, backend_filter, kv_override);
    if (!selected) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(selected.error().context()).c_str());
      return exit_code(selected.error().code());
    }
    selection.emplace(std::move(selected.value()));
  }

  const std::string probe_target =
      selection.has_value() ? selection->backend : backend_filter;
  nlohmann::json out;
  nlohmann::json builtins = nlohmann::json::array();
  for (const edgellm::BackendDescriptor &descriptor : registry.all()) {
    builtins.push_back(descriptor.id);
  }
  out["builtins"] = builtins;

  nlohmann::json backends = nlohmann::json::array();
  std::vector<ellm_model_caps> chosen_rows;
  for (const edgellm::BackendDescriptor &descriptor : registry.all()) {
    if (!probe_target.empty() && descriptor.id != probe_target) {
      continue;
    }
    nlohmann::json entry;
    entry["id"] = descriptor.id;
    entry["device"] = descriptor.device;
    auto probed = registry.open_device(descriptor.id);
    if (!probed) {
      entry["probed"] = false;
      entry["error"] = "device probe failed";
    } else {
      entry["probed"] = true;
      nlohmann::json rows = nlohmann::json::array();
      for (const ellm_model_caps &row : probed.value().device_rows()) {
        rows.push_back(caps_json(row));
        if (descriptor.id == probe_target) {
          chosen_rows.push_back(row);
        }
      }
      entry["rows"] = rows;
    }
    backends.push_back(entry);
  }
  out["backends"] = backends;

  if (recipe.has_value() && selection.has_value()) {
    auto model_row_result = verified_model_row(*recipe, selection->kv);
    if (!model_row_result) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(model_row_result.error().context()).c_str());
      return exit_code(model_row_result.error().code());
    }
    if (chosen_rows.empty()) {
      std::fprintf(stderr, "error: backend device rows unavailable\n");
      return exit_code(edgellm::StatusCode::unsupported_capability);
    }
    const ellm_profile_row model_row = model_row_result.value();
    edgellm::ProfileRequest request;
    request.state_mode = ELLM_STATE_MODE_DENSE;
    request.layout_id = ELLM_LAYOUT_DENSE;
    request.dtype = kv_abi_dtype(selection->kv);
    request.page_span = 0;
    request.batch = 1;
    request.query = model_row.caps.max_query;
    request.context = model_row.caps.max_context;
    request.required_features = ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT;
    auto negotiated = edgellm::NegotiatedProfile::select(
        chosen_rows, std::span<const ellm_profile_row>(&model_row, 1),
        std::span<const edgellm::ProfileRequest>(&request, 1));
    if (!negotiated) {
      std::fprintf(stderr, "error: %s\n",
                   std::string(negotiated.error().context()).c_str());
      return exit_code(negotiated.error().code());
    }
    const ellm_profile_row &actual = negotiated.value().actual;
    const ProbeTextCheck text = check_text_assets(model_dir, *recipe);
    nlohmann::json model;
    model["resolved"] = true;
    model["lock"] = recipe->lock_id;
    model["architecture"] = architecture_name(recipe->spec.architecture);
    model["backend"] = selection->backend;
    model["kv"] = kv_choice_name(selection->kv);
    model["dtype"] = abi_dtype_name(actual.caps.dtype);
    model["batch"] = actual.caps.max_batch;
    model["query"] = actual.caps.max_query;
    model["context"] = actual.caps.max_context;
    model["vocab_size"] = actual.vocab_size;
    model["features"] = feature_flags_json(actual.caps.feature_flags);
    model["transaction_available"] =
        (actual.caps.feature_flags & ELLM_FEATURE_TRANSACTION) != 0;
    model["tokenizer_verified"] = text.tokenizer_verified;
    model["template_verified"] = text.template_verified;
    model["text_available"] = text.tokenizer_verified && text.template_verified;
    if (!text.error.empty()) {
      model["text_error"] = text.error;
    }
    out["model"] = model;
  }

  std::cout << out.dump() << '\n';
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc >= 2 && std::strcmp(argv[1], "generate") == 0) {
    return generate_main(argc - 1, argv + 1);
  }
  if (argc >= 2 && std::strcmp(argv[1], "probe") == 0) {
    return probe_main(argc - 1, argv + 1);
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
