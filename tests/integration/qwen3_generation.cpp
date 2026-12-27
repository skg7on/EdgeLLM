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

// T-M1-10.native: the direct Apple MLX Qwen3-4B route: real snapshot identity,
// projection/norm/tied-output validation, BF16 cache commits and exact greedy
// parity, frozen M0.03 slice comparison, chunk schedules, context boundaries,
// a single memory ledger and cancellation/stop/EOS terminal behavior.

#include <sys/resource.h>
#include <sys/wait.h>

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
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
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
        (fs::temp_directory_path() / "edgellm-m110-native-XXXXXX").string();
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

void write_file(const fs::path &path, std::string_view bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string read_text(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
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

std::vector<float> read_f32_payload(const fs::path &path) {
  const std::string bytes = read_text(path);
  std::vector<float> values(bytes.size() / sizeof(float));
  if (!values.empty()) {
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  }
  return values;
}

GenerationOptions greedy_options(std::uint32_t max_new_tokens,
                                 bool render_text = false,
                                 std::vector<std::string> stops = {}) {
  GenerationOptions options{edgellm::SamplingOptions::greedy(), 0,
                            max_new_tokens, render_text, std::move(stops)};
  return options;
}

// A symlink view of the read-only snapshot with one path replaced.
fs::path snapshot_view(const fs::path &source, const fs::path &view_root,
                       const std::string &replace_name,
                       const fs::path &replacement, bool add_file = false) {
  std::error_code error;
  fs::create_directories(view_root, error);
  for (const auto &entry : fs::directory_iterator(source, error)) {
    const std::string name = entry.path().filename().string();
    if (!add_file && name == replace_name) {
      continue;
    }
    fs::create_symlink(entry.path(), view_root / name, error);
  }
  if (!replace_name.empty()) {
    fs::create_symlink(replacement, view_root / replace_name, error);
  }
  return view_root;
}

void test_snapshot_identity(const ModelRoot &root, const LocalRecipe &recipe) {
  CHECK(!recipe.tiny);
  CHECK(recipe.lock_id == "qwen3-4b-4bit");
  CHECK(recipe.revision == "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25");
  const ModelSpec &spec = recipe.spec;
  CHECK(spec.architecture == edgellm::Architecture::qwen3);
  CHECK(spec.vocab_size == 151936);
  CHECK(spec.hidden_size == 2560);
  CHECK(spec.num_hidden_layers == 36);
  CHECK(spec.num_attention_heads == 32);
  CHECK(spec.num_key_value_heads == 8);
  CHECK(spec.head_dim == 128);
  CHECK(spec.intermediate_size == 9728);
  CHECK(spec.max_position_embeddings == 40960);
  CHECK(spec.rope_theta == 1000000.0);
  CHECK(spec.qk_norm && !spec.attention_bias && spec.tie_word_embeddings);
  CHECK(spec.quantization.scales_dtype == edgellm::DType::bfloat16);
  CHECK(spec.quantization.biases_dtype == edgellm::DType::bfloat16);
  CHECK(spec.quantization.word_dtype == edgellm::DType::uint32);
  auto require_tensor = [&](std::string_view name,
                            std::vector<std::uint64_t> logical) {
    const edgellm::TensorRequirement *found = nullptr;
    for (const edgellm::TensorRequirement &tensor : spec.required_tensors) {
      if (tensor.name == name) {
        found = &tensor;
        break;
      }
    }
    CHECK(found != nullptr);
    if (found != nullptr) {
      const std::vector<std::uint64_t> &shape =
          found->logical_shape.empty() ? found->shape : found->logical_shape;
      CHECK(shape == logical);
    }
  };
  require_tensor("model.layers.0.self_attn.q_proj.weight", {4096, 2560});
  require_tensor("model.layers.0.self_attn.k_proj.weight", {1024, 2560});
  require_tensor("model.layers.0.self_attn.v_proj.weight", {1024, 2560});
  require_tensor("model.layers.0.self_attn.o_proj.weight", {2560, 4096});
  require_tensor("model.layers.0.self_attn.q_norm.weight", {128});
  require_tensor("model.layers.0.self_attn.k_norm.weight", {128});
  CHECK(recipe.config_file_sha256 ==
        "sha256:"
        "b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b");
  CHECK(recipe.config_semantic_digest ==
        "sha256:"
        "d7f0811a4ce2947516e3c173c05eba5b612208d9b2ccad71d0ca4b03700fe23b");
  CHECK(recipe.checkpoint.ranges.size() == 904);
  CHECK(recipe.checkpoint.shards.size() == 1);
  CHECK(recipe.checkpoint.shards[0].bytes == 2263022529);
  CHECK(recipe.manifest.inventory_digest ==
        "sha256:"
        "b6fc89cb5c7ce7c106c0c74820710e5234b361a5c4d45959dd63d28abf0759e9");
  CHECK(recipe.tokenizer_files.size() == 6);
  CHECK(recipe.ordered_stop_ids == std::vector<TokenId>{151645});
  CHECK(recipe.tokenizer_digest ==
        "sha256:"
        "a92094af5d08ce58c286b3c214d74f8f7fef619a45465e118e25ab5d45cf6eca");
  CHECK(recipe.template_sha256 ==
        "sha256:"
        "87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5");

  // Renamed, read-only view with a trailing slash resolves to the same
  // content identity rather than a directory name.
  TempDir view;
  const fs::path link = view.path / "renamed-qwen3-view";
  fs::create_directory_symlink(root.path, link);
  std::string renamed = link.string();
  renamed.push_back('/');
  auto from_view =
      edgellm::resolve_local_recipe(ModelRoot{renamed}, edgellm::Limits{});
  CHECK(from_view.has_value());
  if (from_view) {
    CHECK(from_view.value().lock_id == recipe.lock_id);
    CHECK(from_view.value().revision == recipe.revision);
    CHECK(from_view.value().checkpoint.ranges.size() == 904);
    CHECK(from_view.value().config_file_sha256 == recipe.config_file_sha256);
  }
}

void test_recipe_rejections(const ModelRoot &root, const LocalRecipe &recipe) {
  QwenGenerationObserver observer;
  int callbacks = 0;
  observer.on_input_ids = [&](std::span<const TokenId>) { ++callbacks; };
  observer.on_model_loaded = [&](const ModelSpec &, std::string_view) {
    ++callbacks;
  };
  observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
    ++callbacks;
  };
  auto expect_rejected = [&](const ModelRoot &view_root,
                             std::string_view label) -> bool {
    auto resolved = edgellm::resolve_local_recipe(view_root, edgellm::Limits{});
    if (!resolved) {
      const int before = callbacks;
      std::ostringstream out;
      std::vector<TokenId> prompt{100};
      auto run = run_qwen_generation(
          view_root, recipe, nullptr, prompt, greedy_options(1), out,
          []() { return false; }, &observer);
      CHECK(!run);
      CHECK(callbacks == before);
      return true;
    }
    std::ostringstream out;
    std::vector<TokenId> prompt{100};
    auto run = run_qwen_generation(
        view_root, resolved.value(), nullptr, prompt, greedy_options(1), out,
        []() { return false; }, &observer);
    if (run) {
      std::fprintf(stderr, "FAIL: root rejection %.*s succeeded\n",
                   static_cast<int>(label.size()), label.data());
      ++edgellm::test::failures;
      return false;
    }
    CHECK(run.error().code() == StatusCode::unsupported_capability ||
          run.error().code() == StatusCode::invalid_argument ||
          run.error().code() == StatusCode::io_error);
    CHECK(callbacks == 0);
    return true;
  };

  TempDir temp;
  // (1) Conflicting local manifest beside a matching config.
  {
    const fs::path source = temp.path / "conflict-source";
    fs::create_directories(source);
    for (const auto &entry : fs::directory_iterator(root.path)) {
      fs::create_symlink(entry.path(), source / entry.path().filename());
    }
    write_file(source / "manifest.json",
               edgellm::test::read_file(
                   "fixtures/manifests/qwen2.5-1.5b-instruct.json"));
    auto resolved = edgellm::resolve_local_recipe(ModelRoot{source.string()},
                                                  edgellm::Limits{});
    CHECK(!resolved);
    if (!resolved) {
      CHECK(resolved.error().code() == StatusCode::invalid_argument);
    }
  }
  // (2) Unknown config bytes.
  {
    const fs::path config = temp.path / "unknown-config.json";
    write_file(config, "{\"model_type\":\"qwen3-is-unknown\"}\n");
    const fs::path view = snapshot_view(root.path, temp.path / "unknown-config",
                                        "config.json", config);
    CHECK(!edgellm::resolve_local_recipe(ModelRoot{view.string()},
                                         edgellm::Limits{}));
  }
  // (3) Swapped shard index from another snapshot.
  {
    const char *qwen25 = std::getenv("QWEN25_MODEL_ROOT");
    fs::path replacement;
    if (qwen25 != nullptr && *qwen25 != '\0') {
      replacement = fs::path(qwen25) / "model.safetensors.index.json";
    }
    if (replacement.empty() || !fs::exists(replacement)) {
      replacement =
          edgellm::test::source_path("fixtures/qwen2.5/tokenizer-vectors.json");
    }
    const fs::path view =
        snapshot_view(root.path, temp.path / "swapped-index",
                      "model.safetensors.index.json", replacement);
    auto resolved = edgellm::resolve_local_recipe(ModelRoot{view.string()},
                                                  edgellm::Limits{});
    if (resolved) {
      CHECK(expect_rejected(ModelRoot{view.string()}, "swapped index"));
    } else {
      CHECK(!resolved);
    }
  }
  // (4) Swapped shard payload.
  {
    const char *qwen25 = std::getenv("QWEN25_MODEL_ROOT");
    fs::path replacement;
    if (qwen25 != nullptr && *qwen25 != '\0') {
      replacement = fs::path(qwen25) / "model.safetensors";
    }
    if (replacement.empty() || !fs::exists(replacement)) {
      replacement = edgellm::test::source_path(
          "fixtures/qwen3-safetensors/model.safetensors");
    }
    const fs::path view = snapshot_view(root.path, temp.path / "swapped-shard",
                                        "model.safetensors", replacement);
    auto resolved = edgellm::resolve_local_recipe(ModelRoot{view.string()},
                                                  edgellm::Limits{});
    if (resolved) {
      std::ostringstream out;
      std::vector<TokenId> prompt{100};
      auto run = run_qwen_generation(
          ModelRoot{view.string()}, resolved.value(), nullptr, prompt,
          greedy_options(1), out, []() { return false; }, &observer);
      CHECK(!run);
      CHECK(callbacks == 0);
    } else {
      CHECK(!resolved);
    }
  }
  // (5) Missing BF16 capability (float16 scales) and an unqualified 8B shape
  // are rejected before any callback or forward.
  {
    LocalRecipe wrong_dtype = recipe;
    wrong_dtype.spec.quantization.scales_dtype = edgellm::DType::float16;
    wrong_dtype.spec.quantization.biases_dtype = edgellm::DType::float16;
    std::ostringstream out;
    std::vector<TokenId> prompt{100};
    auto run = run_qwen_generation(
        root, wrong_dtype, nullptr, prompt, greedy_options(1), out,
        []() { return false; }, &observer);
    CHECK(!run && run.error().code() == StatusCode::unsupported_capability);
    CHECK(callbacks == 0);

    LocalRecipe eight_b = recipe;
    eight_b.spec.hidden_size = 4096;
    eight_b.spec.intermediate_size = 12288;
    auto rejected = run_qwen_generation(
        root, eight_b, nullptr, prompt, greedy_options(1), out,
        []() { return false; }, &observer);
    CHECK(!rejected &&
          rejected.error().code() == StatusCode::unsupported_capability);
    CHECK(callbacks == 0);

    LocalRecipe wrong_head_dim = recipe;
    wrong_head_dim.spec.head_dim = 80; // 2560 / 32 must not be derived
    auto rejected_head = run_qwen_generation(
        root, wrong_head_dim, nullptr, prompt, greedy_options(1), out,
        []() { return false; }, &observer);
    CHECK(!rejected_head &&
          rejected_head.error().code() == StatusCode::unsupported_capability);
    CHECK(callbacks == 0);
  }
  // (6) Mutated lock tensor digest fails identity validation before weights.
  {
    json lock = json::parse(
        edgellm::test::read_file("fixtures/manifests/qwen3-4b.json"));
    lock["tensor_inventory"][0]["dtype"] = "float16";
    std::vector<edgellm::EmbeddedLockView> registry{
        {"mutated-qwen3", lock.dump()}};
    const fs::path link = temp.path / "mutated-lock-view";
    fs::create_directory_symlink(root.path, link);
    auto resolved = edgellm::resolve_local_recipe(
        ModelRoot{link.string()}, edgellm::Limits{},
        std::span<const edgellm::EmbeddedLockView>(registry));
    CHECK(!resolved);
  }
}

void test_profile_validation(const ModelRoot &root, const LocalRecipe &recipe) {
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
  auto options = greedy_options(1);

  auto expect_invalid = [&](const std::vector<TokenId> &prompt,
                            const char *label) {
    auto run = run_qwen_generation(
        root, recipe, nullptr, prompt, options, out, []() { return false; },
        &observer);
    if (run || run.error().code() != StatusCode::invalid_argument) {
      std::fprintf(stderr, "FAIL: %s was not rejected as invalid\n", label);
      ++edgellm::test::failures;
    }
    CHECK(callbacks == 0);
  };
  expect_invalid({-1}, "negative token");
  expect_invalid({static_cast<TokenId>(recipe.spec.vocab_size)},
                 "out-of-vocab token");
  expect_invalid({}, "empty prompt");
  std::vector<TokenId> over_cap(edgellm::cli::kQwen3QualificationCap + 1, 100);
  expect_invalid(over_cap, "prompt over cap");
  std::vector<TokenId> at_cap(edgellm::cli::kQwen3QualificationCap, 100);
  auto two = greedy_options(2);
  auto capped = run_qwen_generation(
      root, recipe, nullptr, at_cap, two, out, []() { return false; },
      &observer);
  CHECK(!capped && capped.error().code() == StatusCode::invalid_argument);

  std::vector<TokenId> p16(16, 100);
  auto bad_chunk = greedy_options(1);
  bad_chunk.prefill_chunk_size = 15;
  auto chunked = run_qwen_generation(
      root, recipe, nullptr, p16, bad_chunk, out, []() { return false; },
      &observer);
  CHECK(!chunked &&
        chunked.error().code() == StatusCode::unsupported_capability);
  std::vector<TokenId> p128(128, 100);
  auto bad_chunk32 = greedy_options(1);
  bad_chunk32.prefill_chunk_size = 16;
  auto chunked32 = run_qwen_generation(
      root, recipe, nullptr, p128, bad_chunk32, out, []() { return false; },
      &observer);
  CHECK(!chunked32 &&
        chunked32.error().code() == StatusCode::unsupported_capability);
  CHECK(callbacks == 0);
}

void test_observer_route(const ModelRoot &root, const LocalRecipe &recipe,
                         const fs::path &cases) {
  const json prompt_ids =
      json::parse(read_text(cases / "false" / "prompt-ids.json"));
  const json receipt = json::parse(read_text(cases / "false" / "cli.json"));
  std::vector<TokenId> prompt;
  for (const json &value : prompt_ids) {
    prompt.push_back(value.get<TokenId>());
  }
  CHECK(prompt.size() == 17);
  std::vector<TokenId> expected_ids;
  for (std::size_t index = 0; index < 8; ++index) {
    expected_ids.push_back(receipt["generated_ids"][index].get<TokenId>());
  }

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
  std::uint64_t peak_budget = 0;
  FinishReason terminal_reason = FinishReason::max_tokens;
  std::vector<TokenId> terminal_ids;
  observer.on_input_ids = [&](std::span<const TokenId> ids) {
    ++input_callbacks;
    observed_input.assign(ids.begin(), ids.end());
  };
  observer.on_model_loaded = [&](const ModelSpec &spec,
                                 std::string_view backend) {
    ++model_loads;
    CHECK(spec.architecture == edgellm::Architecture::qwen3);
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
    dtype_ok = dtype_ok && dtype == edgellm::DType::bfloat16;
    layer_count = layers;
  };
  observer.on_budget = [&](std::uint64_t, std::uint64_t, std::uint64_t peak,
                           std::uint64_t) { peak_budget = peak; };
  observer.on_terminal = [&](FinishReason reason,
                             std::span<const TokenId> ids) {
    ++terminals;
    terminal_reason = reason;
    terminal_ids.assign(ids.begin(), ids.end());
  };
  std::ostringstream out;
  auto run = run_qwen_generation(
      root, recipe, nullptr, prompt, greedy_options(8), out,
      []() { return false; }, &observer);
  CHECK(run.has_value());
  if (!run) {
    std::fprintf(stderr, "observer run failed: %s\n",
                 std::string(run.error().context()).c_str());
    return;
  }
  CHECK(run.value().generated_ids == expected_ids);
  CHECK(run.value().forward_calls == 8);
  CHECK(run.value().reason == FinishReason::max_tokens);
  CHECK(run.value().committed_kv == 24);
  CHECK(run.value().cache_capacity == 34);
  CHECK(peak_budget == run.value().peak_ledger_bytes);
  CHECK(input_callbacks == 1);
  CHECK(observed_input == prompt);
  CHECK(model_loads == 1);
  CHECK(terminals == 1);
  CHECK(terminal_reason == FinishReason::max_tokens);
  CHECK(terminal_ids == run.value().generated_ids);
  CHECK(forwards.size() == 8);
  if (forwards.size() == 8) {
    CHECK(std::get<0>(forwards.front()) == 0);
    CHECK(std::get<1>(forwards.front()) == 17);
    CHECK(std::get<2>(forwards.front()));
    CHECK(std::get<0>(forwards[1]) == 17);
    CHECK(std::get<1>(forwards[1]) == 1);
    CHECK(std::get<0>(forwards.back()) == 23);
  }
  CHECK(commits == 8);
  CHECK(committed_lengths.back() == 24);
  CHECK(capacities.front() == 17);
  CHECK(capacities.back() == 34);
  CHECK(dtype_ok);
  CHECK(layer_count == 36);
  CHECK(MlxWeights::live_models() == 0);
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

// Captures a single step with a test-only control and reports the first
// boundary whose slice differs from the frozen fixture.
struct BoundaryCheck {
  std::string boundary;
  std::vector<float> expected;
  double atol = 0.0;
  double rtol = 0.0;
};

void test_parity_slices(const LocalRecipe &recipe, const fs::path &fixture_dir,
                        const ModelRoot &root) {
  const json fixture = json::parse(read_text(fixture_dir / "fixture.json"));
  const json tolerances = json::parse(
      edgellm::test::read_file("artifacts/M0/M0.03/tolerances/qwen3-4b.json"));
  ParityLoader loaded;
  if (!load_parity_model(recipe, loaded)) {
    return;
  }
  const ModelSpec &spec = loaded.model->spec;
  std::vector<std::string> cases;
  for (const json &step : fixture["steps"]) {
    const std::string id = step["case"].get<std::string>();
    if (std::find(cases.begin(), cases.end(), id) == cases.end()) {
      cases.push_back(id);
    }
  }
  int capture_checks = 0;
  int post_publish_checks = 0;
  int fixture_arrays = 0;
  for (const json &entry : fixture["arrays"]) {
    if (entry["case"] == "capital-full" || entry["case"] == "capital-split" ||
        entry["case"] == "capital-forced") {
      ++fixture_arrays;
    }
  }
  for (const std::string &case_id : cases) {
    if (case_id != "capital-full" && case_id != "capital-split" &&
        case_id != "capital-forced") {
      continue;
    }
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
    std::size_t prompt_len = 0;
    for (const json &step : fixture["steps"]) {
      if (step["case"] == case_id) {
        prompt_len = step["prompt_len"].get<std::size_t>();
        break;
      }
    }
    DenseConfig cache_config;
    cache_config.max_context = edgellm::cli::kQwen3QualificationCap;
    cache_config.initial_capacity = static_cast<std::uint32_t>(prompt_len);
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
        const json &bound = tolerances["boundaries"]["bfloat16"][boundary];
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
        const json &bound = tolerances["boundaries"]["bfloat16"]["logits"];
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

      const std::vector<mlx::core::array> committed_k = cache.committed_k();
      const std::vector<mlx::core::array> committed_v = cache.committed_v();
      for (const int layer : {0, 18, 35}) {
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
          const json &bound = tolerances["boundaries"]["bfloat16"][boundary];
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
  CHECK(capture_checks == 546);
  CHECK(post_publish_checks == 78);

  // Negative controls against the frozen fixture at a nonzero position:
  //   * a missing per-head Q/K norm first corrupts q_before_rope;
  //   * a norm placed after split-half RoPE corrupts q_after_rope;
  //   * changing a scale dtype, removing the norm binding or changing the KV
  //     projection width is rejected by validate_qwen_model.
  {
    const std::string case_id = "capital-split";
    const json *step = nullptr;
    for (const json &candidate : fixture["steps"]) {
      if (candidate["case"] == case_id &&
          candidate["query_positions"][0].get<int>() > 0 &&
          candidate["step"].get<std::string>() == "prefill-1") {
        step = &candidate;
        break;
      }
    }
    CHECK(step != nullptr);
    if (step != nullptr) {
      const std::string step_name = step->at("step").get<std::string>();
      const std::vector<TokenId> ids =
          step->at("input_ids").get<std::vector<TokenId>>();
      const std::uint32_t start =
          static_cast<std::uint32_t>(step->at("query_positions")[0].get<int>());
      std::map<std::string, const json *> meta;
      for (const json &entry : fixture["arrays"]) {
        if (entry["case"] != case_id || entry["step"] != step_name ||
            entry["layer"].is_null() || entry["layer"].get<int>() != 0) {
          continue;
        }
        meta[entry["boundary"].get<std::string>()] = &entry;
      }
      const std::vector<std::string> order{
          "attn_norm",    "q_before_rope",      "k_before_rope",
          "q_after_rope", "k_after_rope",       "k_cache",
          "v_cache",      "attn_before_o_proj", "attn_out",
          "residual1",    "ffn_norm",           "ffn_out",
          "residual2"};
      auto compare_boundary = [&](const std::string &boundary,
                                  const mlx::core::array &value) -> bool {
        const auto found = meta.find(boundary);
        if (found == meta.end()) {
          return true;
        }
        const json &entry = *found->second;
        std::vector<float> actual;
        if (value.shape().size() != entry["source_shape"].size()) {
          return false;
        }
        mlx::core::array selected =
            select_fixture_slice(value, entry, "control/" + boundary);
        mlx::core::array readback = mlx::core::contiguous(selected);
        mlx::core::eval(readback);
        actual.resize(readback.size());
        std::memcpy(actual.data(), readback.data<float>(),
                    actual.size() * sizeof(float));
        const std::vector<float> expected = read_f32_payload(
            (fixture_dir / entry["payload"].get<std::string>()).string());
        const json &bound = tolerances["boundaries"]["bfloat16"][boundary];
        if (actual.size() != expected.size()) {
          return false;
        }
        const double atol = bound["atol"].get<double>();
        const double rtol = bound["rtol"].get<double>();
        for (std::size_t index = 0; index < actual.size(); ++index) {
          if (!std::isfinite(actual[index]) ||
              std::fabs(static_cast<double>(actual[index]) - expected[index]) >
                  atol + rtol * std::fabs(expected[index])) {
            return false;
          }
        }
        return true;
      };
      auto first_mismatch =
          [&](std::map<std::string, mlx::core::array> &values) -> std::string {
        for (const std::string &boundary : order) {
          const auto found = values.find(boundary);
          if (found == values.end()) {
            continue;
          }
          if (!meta.contains(boundary)) {
            continue;
          }
          if (!compare_boundary(boundary, found->second)) {
            return boundary;
          }
        }
        return {};
      };
      auto run_capture = [&](MlxModel &model,
                             std::map<std::string, mlx::core::array> &values) {
        // Rebuild the 2-token prefix by replaying prefill-0 (the
        // incremental commit path is already covered by the slice checks).
        MlxPast prefix_past;
        for (const json &prior : fixture["steps"]) {
          if (prior["case"] != case_id ||
              prior["step"].get<std::string>() != "prefill-0") {
            continue;
          }
          StepInput prior_input;
          prior_input.token_ids =
              prior["input_ids"].get<std::vector<TokenId>>();
          prior_input.prior_kv = 0;
          auto prior_step = edgellm::mlx_backend::forward_dense(
              model, prefix_past, prior_input);
          CHECK(prior_step.has_value());
          if (!prior_step) {
            return;
          }
          prefix_past.prior_kv =
              static_cast<std::uint32_t>(prior_input.token_ids.size());
          prefix_past.k = prior_step.value().k_roots;
          prefix_past.v = prior_step.value().v_roots;
        }
        ForwardCapture capture;
        capture.on_array = [&](std::string_view boundary,
                               std::optional<std::size_t> layer,
                               const mlx::core::array &value) {
          if (!layer.has_value() || layer.value() != 0) {
            return;
          }
          values.insert_or_assign(std::string(boundary), value);
        };
        StepInput input;
        input.token_ids = ids;
        input.prior_kv = start;
        input.selected_rows = {static_cast<std::uint32_t>(ids.size() - 1)};
        auto result = edgellm::mlx_backend::forward_dense_incremental_capture(
            model, prefix_past, input, capture);
        CHECK(result.has_value());
        if (result) {
          mlx::core::eval(result.value().k_roots);
          mlx::core::eval(result.value().v_roots);
          for (auto &[name, array] : values) {
            mlx::core::eval(array);
          }
          mlx::core::synchronize();
        }
      };
      MlxModel control = *loaded.model;
      std::map<std::string, mlx::core::array> observed;
      run_capture(control, observed);
      CHECK(observed.size() >= order.size());
      CHECK(first_mismatch(observed).empty());

      MlxModel missing_norm = *loaded.model;
      missing_norm.layers[0].q_norm_w.reset();
      missing_norm.layers[0].k_norm_w.reset();
      std::map<std::string, mlx::core::array> missing_values;
      run_capture(missing_norm, missing_values);
      const std::string missing_first = first_mismatch(missing_values);
      CHECK(missing_first == "q_before_rope");
      if (missing_first != "q_before_rope") {
        std::fprintf(stderr, "control: missing norm first mismatch '%s'\n",
                     missing_first.c_str());
      }

      if (observed.count("q_before_rope") == 1 &&
          observed.count("q_after_rope") == 1) {
        const mlx::core::array &q_before = observed.at("q_before_rope");
        mlx::core::array rotated = edgellm::mlx_backend::apply_rope(
            q_before, spec.head_dim, /*traditional=*/false, spec.rope_theta,
            start);
        mlx::core::array misplaced = mlx::core::fast::rms_norm(
            rotated, *loaded.model->layers[0].q_norm_w,
            static_cast<float>(spec.rms_norm_eps));
        std::map<std::string, mlx::core::array> misplaced_values = observed;
        misplaced_values.insert_or_assign("q_after_rope", misplaced);
        const std::string misplaced_first = first_mismatch(misplaced_values);
        CHECK(misplaced_first == "q_after_rope");
        if (misplaced_first != "q_after_rope") {
          std::fprintf(stderr, "control: post-RoPE norm first mismatch '%s'\n",
                       misplaced_first.c_str());
        }
      }

      // Validator must reject missing norms, a changed scale dtype and a
      // wrong KV projection width.
      auto valid =
          edgellm::cli::validate_qwen_model(*loaded.model, *loaded.weights);
      CHECK(valid.has_value());
      MlxModel copied = *loaded.model;
      copied.layers[0].q_norm_w.reset();
      auto missing = edgellm::cli::validate_qwen_model(copied, *loaded.weights);
      CHECK(!missing.has_value());
      MlxModel wrong_dtype = *loaded.model;
      wrong_dtype.layers[0].q_proj.scales = mlx::core::astype(
          wrong_dtype.layers[0].q_proj.scales, mlx::core::float16);
      mlx::core::eval(wrong_dtype.layers[0].q_proj.scales);
      auto dtype_check =
          edgellm::cli::validate_qwen_model(wrong_dtype, *loaded.weights);
      CHECK(!dtype_check.has_value());
      MlxModel wrong_heads = *loaded.model;
      wrong_heads.layers[0].k_proj.weight =
          mlx::core::zeros({512, 320}, mlx::core::uint32);
      auto heads_check =
          edgellm::cli::validate_qwen_model(wrong_heads, *loaded.weights);
      CHECK(!heads_check.has_value());
    }
  }
  loaded.model.reset();
  loaded.weights.reset();
  CHECK(MlxWeights::live_models() == 0);
  (void)root;
}

void test_growth_and_memory(const ModelRoot &root, const LocalRecipe &recipe,
                            const fs::path &cases) {
  (void)cases;
  std::uint64_t weights_payload = 0;
  for (const edgellm::ValidatedRange &range : recipe.checkpoint.ranges) {
    weights_payload += range.length;
  }
  CHECK(weights_payload == 2262920192);
  CHECK(recipe.checkpoint.shards.size() == 1);
  CHECK(recipe.checkpoint.shards[0].data_start == 102337);
  CHECK(recipe.checkpoint.shards[0].bytes == 2263022529);

  DenseConfig geometry;
  geometry.max_context = edgellm::cli::kQwen3QualificationCap;
  geometry.initial_capacity = 128;
  geometry.num_layers = 36;
  geometry.heads_kv = 8;
  geometry.head_dim = 128;
  geometry.kv_dtype = edgellm::DType::bfloat16;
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
  CHECK(embedding_bytes == 777912320);
  CHECK(b128 == 18874368);
  CHECK(b256 == 37748736);
  CHECK(b1 == 147456);
  CHECK(scratch == 1519360);

  const std::vector<TokenId> repeated(128, 100);
  const std::uint64_t old_peak = weights_payload + b256 + b128 + b1 + scratch;
  CHECK(weights_payload + embedding_bytes > old_peak);

  auto check_rejected_before_load = [&](std::uint64_t budget,
                                        int expected_model_loads,
                                        const char *label) {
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
    options.budget_bytes = budget;
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, options, out, []() { return false; },
        &observer);
    if (run || run.error().code() != StatusCode::resource_exhausted) {
      std::fprintf(stderr, "FAIL: %s was not rejected as resource_exhausted\n",
                   label);
      ++edgellm::test::failures;
    }
    CHECK(model_loads == expected_model_loads);
    CHECK(forwards == 0);
    CHECK(terminals == 0);
    CHECK(out.str().empty());
    CHECK(last_reserved == 0);
    CHECK(MlxWeights::live_models() == 0);
  };
  check_rejected_before_load(old_peak, 0, "old peak omitting embedding");
  check_rejected_before_load(weights_payload + embedding_bytes - 1, 0,
                             "materialized load boundary minus one");
  check_rejected_before_load(weights_payload + embedding_bytes, 1,
                             "combined load boundary without cache");

  std::uint64_t measured_peak = 0;
  {
    mlx::core::synchronize();
    mlx::core::clear_cache();
    mlx::core::reset_peak_memory();
    std::ostringstream out;
    auto run =
        run_qwen_generation(root, recipe, nullptr, repeated, greedy_options(2),
                            out, []() { return false; });
    CHECK(run.has_value());
    if (!run) {
      return;
    }
    CHECK(run.value().generated_ids == std::vector<TokenId>({804, 198}));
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
    CHECK(mlx_peak > 0);
    CHECK(usage.ru_maxrss > 0);
    std::printf("memory: sample=qwen3 ledger_peak_bytes=%llu "
                "mlx_allocator_peak_bytes=%zu process_maxrss_bytes=%ld\n",
                static_cast<unsigned long long>(measured_peak), mlx_peak,
                static_cast<long>(usage.ru_maxrss));
  }
  CHECK(MlxWeights::live_models() == 0);

  // Fresh run at B succeeds; B - 1 rejects at growth preserving state.
  {
    std::ostringstream out;
    auto options = greedy_options(2);
    options.budget_bytes = measured_peak;
    auto run = run_qwen_generation(root, recipe, nullptr, repeated, options,
                                   out, []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().generated_ids == std::vector<TokenId>({804, 198}));
      CHECK(run.value().peak_ledger_bytes == measured_peak);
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
                             edgellm::DType dtype, std::size_t layers) {
      ++commits;
      CHECK(dtype == edgellm::DType::bfloat16);
      CHECK(layers == 36);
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
      CHECK(before_growth.k_sha256 != before_growth.v_sha256);
    }
    CHECK(MlxWeights::live_models() == 0);
  }

  // The full-prompt prefill reservation is a second required boundary: B
  // succeeds while B - 1 rejects before the first forward.
  {
    const std::uint64_t prefill_peak =
        weights_payload + embedding_bytes + 3 * b128 + scratch;
    CHECK(prefill_peak < measured_peak);
    std::ostringstream out;
    auto options = greedy_options(1);
    options.budget_bytes = prefill_peak;
    auto run = run_qwen_generation(root, recipe, nullptr, repeated, options,
                                   out, []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().generated_ids == std::vector<TokenId>({804}));
      CHECK(run.value().peak_ledger_bytes == prefill_peak);
    }
    CHECK(MlxWeights::live_models() == 0);
    int model_loads = 0;
    int forwards = 0;
    int terminals = 0;
    QwenGenerationObserver observer;
    observer.on_model_loaded = [&](const ModelSpec &, std::string_view) {
      ++model_loads;
    };
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_terminal = [&](FinishReason, std::span<const TokenId>) {
      ++terminals;
    };
    std::ostringstream reject_out;
    auto reject_options = greedy_options(1);
    reject_options.budget_bytes = prefill_peak - 1;
    auto rejected = run_qwen_generation(
        root, recipe, nullptr, repeated, reject_options, reject_out,
        []() { return false; }, &observer);
    CHECK(!rejected &&
          rejected.error().code() == StatusCode::resource_exhausted);
    CHECK(model_loads == 1);
    CHECK(forwards == 0);
    CHECK(terminals == 0);
    CHECK(reject_out.str().empty());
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
      CHECK(ids.size() == 1 && !ids.empty() && ids[0] == 804);
    };
    std::ostringstream out;
    auto run = run_qwen_generation(
        root, recipe, nullptr, repeated, greedy_options(2), out,
        [&abort]() { return abort; }, &observer);
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 2);
      CHECK(run.value().generated_ids == std::vector<TokenId>({804}));
      CHECK(run.value().committed_kv == 128);
      CHECK(run.value().cache_capacity == 128);
      CHECK(run.value().final_ledger_resident_bytes ==
            weights_payload + embedding_bytes + b128);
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

  // Context boundary pairs: (2048,0), (2048,1) accepted; (2048,2) and
  // (2049,0) rejected before loading weights.
  {
    std::vector<TokenId> at_cap(edgellm::cli::kQwen3QualificationCap, 100);
    std::ostringstream out;
    auto zero =
        run_qwen_generation(root, recipe, nullptr, at_cap, greedy_options(0),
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
      CHECK(one.value().committed_kv == edgellm::cli::kQwen3QualificationCap);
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
    CHECK(MlxWeights::live_models() == 0);
  }
}

void test_terminal_and_schedules(const ModelRoot &root,
                                 const LocalRecipe &recipe,
                                 const QwenTokenizer &tokenizer,
                                 const fs::path &cases) {
  // Stop on the final token: the second decoded token completes the stop
  // string; the stop wins over the cap and only prior text is emitted.
  {
    const json prompt_ids =
        json::parse(read_text(cases / "false" / "prompt-ids.json"));
    std::vector<TokenId> prompt;
    for (const json &value : prompt_ids) {
      prompt.push_back(value.get<TokenId>());
    }
    std::ostringstream out;
    auto options = greedy_options(2, /*render_text=*/true, {" Cache"});
    auto run = run_qwen_generation(root, recipe, &tokenizer, prompt, options,
                                   out, []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::stop);
      CHECK(run.value().generated_ids.size() == 2);
      CHECK(run.value().forward_calls == 2);
      CHECK(out.str() == "KV");
    }
    CHECK(MlxWeights::live_models() == 0);
  }

  // EOS is retained once as the terminal ID and hidden from rendered text.
  {
    auto encoded = tokenizer.encode_user("hi", false);
    CHECK(encoded.has_value());
    if (encoded) {
      std::ostringstream out;
      auto options = greedy_options(32, /*render_text=*/true);
      auto run = run_qwen_generation(root, recipe, &tokenizer, encoded.value(),
                                     options, out, []() { return false; });
      CHECK(run.has_value());
      if (run) {
        CHECK(run.value().reason == FinishReason::eos);
        CHECK(!run.value().generated_ids.empty());
        CHECK(run.value().generated_ids.back() == 151645);
        CHECK(run.value().forward_calls == run.value().generated_ids.size());
        const std::string text = out.str();
        CHECK(text.find("<|im_end|>") == std::string::npos);
        CHECK(text == "Hi! How can I assist you today? \xF0\x9F\x98\x8A");
      }
    }
    CHECK(MlxWeights::live_models() == 0);
  }

  // Cancellation before prefill makes no forward call and one terminal event.
  {
    int terminals = 0;
    FinishReason reason = FinishReason::max_tokens;
    QwenGenerationObserver observer;
    observer.on_terminal = [&](FinishReason value,
                               std::span<const TokenId> ids) {
      ++terminals;
      reason = value;
      CHECK(ids.empty());
    };
    std::ostringstream out;
    std::vector<TokenId> prompt{785, 6722, 315, 9625, 374};
    auto run = run_qwen_generation(
        root, recipe, nullptr, prompt, greedy_options(3), out,
        []() { return true; }, &observer);
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 0);
      CHECK(run.value().generated_ids.empty());
      CHECK(run.value().committed_kv == 0);
    }
    CHECK(terminals == 1);
    CHECK(reason == FinishReason::cancelled);
    CHECK(out.str().empty());
    CHECK(MlxWeights::live_models() == 0);
  }

  // Cancellation during a decode step after submission aborts the pending
  // append without publishing; one terminal outcome and no later output.
  {
    bool cancel = false;
    int terminals = 0;
    int forwards = 0;
    int commits = 0;
    QwenGenerationObserver observer;
    observer.on_forward = [&](std::uint32_t, std::uint32_t, bool) {
      ++forwards;
    };
    observer.on_before_publish = [&](std::uint32_t prior,
                                     std::uint32_t query_count) {
      if (prior == 5 && query_count == 1) {
        cancel = true;
      }
    };
    observer.on_commit = [&](std::uint32_t, std::uint32_t, edgellm::DType,
                             std::size_t) { ++commits; };
    observer.on_terminal = [&](FinishReason reason,
                               std::span<const TokenId> ids) {
      ++terminals;
      CHECK(reason == FinishReason::cancelled);
      CHECK(ids.size() == 1 && !ids.empty() && ids[0] == 12095);
    };
    std::ostringstream out;
    std::vector<TokenId> prompt{785, 6722, 315, 9625, 374};
    auto run = run_qwen_generation(
        root, recipe, nullptr, prompt, greedy_options(3), out,
        [&cancel]() { return cancel; }, &observer);
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().reason == FinishReason::cancelled);
      CHECK(run.value().forward_calls == 2);
      CHECK(run.value().generated_ids == std::vector<TokenId>({12095}));
      CHECK(run.value().committed_kv == 5);
      CHECK(run.value().cache_capacity == 5);
    }
    CHECK(forwards == 2);
    CHECK(commits == 1);
    CHECK(terminals == 1);
    CHECK(out.str() == "12095\n");
    CHECK(MlxWeights::live_models() == 0);
  }

  // The thinking-on template ID sequence is covered independently of the
  // public CLI (which defaults to thinking=false).
  {
    const json thinking_ids =
        json::parse(read_text(cases / "true" / "prompt-ids.json"));
    const json thinking_receipt =
        json::parse(read_text(cases / "true" / "cli.json"));
    std::vector<TokenId> prompt;
    for (const json &value : thinking_ids) {
      prompt.push_back(value.get<TokenId>());
    }
    CHECK(prompt.size() == 13);
    std::ostringstream out;
    auto run =
        run_qwen_generation(root, recipe, &tokenizer, prompt, greedy_options(8),
                            out, []() { return false; });
    CHECK(run.has_value());
    if (run) {
      CHECK(run.value().generated_ids.size() == 8);
      for (std::size_t index = 0; index < 8; ++index) {
        CHECK(run.value().generated_ids[index] ==
              thinking_receipt["generated_ids"][index].get<TokenId>());
      }
    }
    CHECK(MlxWeights::live_models() == 0);
  }

  // Advertised chunk schedules match full prefill IDs: the short [2,2,1]
  // schedule is frozen in the short fixture; here 32/64/65-token schedules on
  // the 128-token prompt are compared with the full prefill.
  {
    std::vector<TokenId> repeated(128, 100);
    std::ostringstream full_out;
    auto full =
        run_qwen_generation(root, recipe, nullptr, repeated, greedy_options(4),
                            full_out, []() { return false; });
    CHECK(full.has_value());
    for (const std::uint32_t chunk : {32u, 64u, 65u}) {
      std::ostringstream split_out;
      auto split_options = greedy_options(4);
      split_options.prefill_chunk_size = chunk;
      auto split =
          run_qwen_generation(root, recipe, nullptr, repeated, split_options,
                              split_out, []() { return false; });
      CHECK(split.has_value());
      if (full && split) {
        CHECK(split.value().generated_ids == full.value().generated_ids);
        CHECK(split.value().generated_ids.size() == 4);
        CHECK(split.value().generated_ids.front() == 804);
        const std::uint32_t chunks = (128u + chunk - 1) / chunk;
        CHECK(split.value().forward_calls == chunks + 3);
      }
      CHECK(MlxWeights::live_models() == 0);
    }
  }
}

void test_bench_rejects_zero_prompt(const std::string &bench_path) {
  TempDir temp;
  const fs::path missing_root = temp.path / "missing-model-root";
  const fs::path out = temp.path / "bench.out";
  const fs::path err = temp.path / "bench.err";
  const std::string command = quote_shell(bench_path) + " --model-root " +
                              quote_shell(missing_root.string()) +
                              " --prompt-tokens 0 --max-new-tokens 1 > " +
                              quote_shell(out.string()) + " 2> " +
                              quote_shell(err.string());
  const int status = std::system(command.c_str());
  const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  CHECK(code == 2);
  CHECK(read_text(out).empty());
  CHECK(read_text(err).find("--prompt-tokens must be positive") !=
        std::string::npos);
}

} // namespace

int main(int argc, char **argv) {
  CHECK(argc >= 2);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <native-bench-path>\n", argv[0]);
    return 2;
  }

  const char *root_env = std::getenv("QWEN3_MODEL_ROOT");
  const char *cases_env = std::getenv("QWEN3_CASES");
  CHECK(root_env != nullptr && *root_env != '\0');
  CHECK(cases_env != nullptr && *cases_env != '\0');
  if (root_env == nullptr || cases_env == nullptr || *root_env == '\0' ||
      *cases_env == '\0') {
    return 1;
  }
  const ModelRoot root{root_env};
  const fs::path cases(cases_env);
  CHECK(fs::is_regular_file(cases / "replay.json"));
  CHECK(fs::is_regular_file(cases / "oracle" / "reference.json"));
  CHECK(fs::is_regular_file(cases / "short" / "fixture.json"));
  CHECK(fs::is_regular_file(cases / "false" / "cli.json"));
  CHECK(fs::is_regular_file(cases / "true" / "cli.json"));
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

  test_snapshot_identity(root, recipe.value());
  test_recipe_rejections(root, recipe.value());
  test_profile_validation(root, recipe.value());
  test_observer_route(root, recipe.value(), cases);
  test_parity_slices(recipe.value(), cases / "short", root);
  test_growth_and_memory(root, recipe.value(), cases);
  test_terminal_and_schedules(root, recipe.value(), tokenizer.value(), cases);
  test_bench_rejects_zero_prompt(argv[1]);

  if (edgellm::test::failures == 0) {
    std::printf("qwen3_generation: pass\n");
    return 0;
  }
  std::fprintf(stderr, "qwen3_generation: %d failures\n",
               edgellm::test::failures);
  return 1;
}
