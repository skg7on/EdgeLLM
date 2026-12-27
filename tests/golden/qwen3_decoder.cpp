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

// T-M1-07.qwen3: qualifies the Qwen3 recipe in the native MLX path. It loads the
// synthetic Qwen3 fixture (split-half RoPE, nonidentity per-head Q/K RMSNorm,
// attention width != hidden size) and compares the selected logits and cache
// roots against the frozen oracle. Because the Q/K norms are nonidentity and the
// oracle applies them before RoPE, a missing or misplaced Q/K norm (e.g. applied
// after RoPE, or folded over the full hidden dimension) changes the produced
// logits/cache and fails the comparison.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include "model/decoder.hpp"
#include "model/sha256.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "runtime/context.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"

namespace {

using edgellm::Architecture;
using edgellm::ModelSpec;
using edgellm::mlx_backend::MlxContext;
using edgellm::mlx_backend::MlxModel;
using edgellm::mlx_backend::MlxPast;
using edgellm::mlx_backend::MlxStep;
using edgellm::mlx_backend::StepInput;
using nlohmann::json;

// Float32 accumulation tolerance that still catches structural (O(1)) errors
// such as a transposed axis or a missing per-head norm. Greedy top-1 agreement
// uses a lower margin threshold than the tiny-gqa decoder because the Qwen3
// fixture's smallest observed top-1 margin is ~0.14.
constexpr double kAtol = 5e-2;
constexpr double kRtol = 5e-2;
constexpr double kStableMargin = 0.05;

struct Loaded {
  MlxModel model;
  json oracle;
};

std::vector<float> read_floats(const mlx::core::array &value) {
  mlx::core::array readback =
      value.dtype() == mlx::core::float32
          ? mlx::core::contiguous(value)
          : mlx::core::astype(value, mlx::core::float32);
  mlx::core::eval(readback);
  const float *data = readback.data<float>();
  return std::vector<float>(data, data + readback.size());
}

void compare(const std::string &label, const std::vector<float> &actual,
             const std::vector<float> &expected, double atol, double rtol) {
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "FAIL: %s size %zu != %zu\n", label.c_str(),
                 actual.size(), expected.size());
    ++edgellm::test::failures;
    return;
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
      std::fprintf(stderr, "FAIL: %s[%zu] nonfinite actual=%g expected=%g\n",
                   label.c_str(), i, static_cast<double>(actual[i]),
                   static_cast<double>(expected[i]));
      ++edgellm::test::failures;
      return;
    }
    const double diff = std::fabs(static_cast<double>(actual[i]) - expected[i]);
    if (diff > atol + rtol * std::fabs(expected[i])) {
      std::fprintf(stderr, "FAIL: %s[%zu] actual=%g expected=%g\n",
                   label.c_str(), i, static_cast<double>(actual[i]),
                   static_cast<double>(expected[i]));
      ++edgellm::test::failures;
      return;
    }
  }
}

int argmax(const std::vector<float> &logits) {
  int best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[static_cast<std::size_t>(best)]) {
      best = static_cast<int>(i);
    }
  }
  return best;
}

// The oracle's cache slice: positions {0, last}, kv_heads {0..}, dims {0..3},
// flattened in [position][kv_head][dim] order over the MLX [1, Hkv, K, D] root.
std::vector<float> cache_slice(const std::vector<float> &root, int kv_heads,
                               int kv_len, int head_dim) {
  const int dims = head_dim < 4 ? head_dim : 4;
  std::vector<float> out;
  const int last = kv_len - 1;
  for (const int position : {0, last}) {
    for (int head = 0; head < kv_heads; ++head) {
      for (int dim = 0; dim < dims; ++dim) {
        out.push_back(
            root[static_cast<std::size_t>(head * kv_len + position) * head_dim +
                 dim]);
      }
    }
  }
  return out;
}

std::optional<Loaded> load_model() {
  const std::string manifest_json =
      edgellm::test::read_file("fixtures/qwen3-safetensors/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest_json, edgellm::Limits{});
  auto index = edgellm::parse_tensor_index(manifest_json, edgellm::Limits{});
  if (!spec || !index) {
    std::fprintf(stderr, "FAIL: manifest parse\n");
    return std::nullopt;
  }
  auto manifest = edgellm::validate_inventory(spec.value(), index.value());
  if (!manifest) {
    std::fprintf(stderr, "FAIL: validate_inventory\n");
    return std::nullopt;
  }
  edgellm::ModelRoot root{
      edgellm::test::source_path("fixtures/qwen3-safetensors")};
  auto checkpoint =
      edgellm::open_checkpoint(root, manifest.value(), edgellm::ReaderLimits{});
  if (!checkpoint) {
    std::fprintf(stderr, "FAIL: open_checkpoint: %s\n",
                 std::string(checkpoint.error().context()).c_str());
    return std::nullopt;
  }
  edgellm::LocalBudget budget(1ull << 30);
  auto weights = edgellm::load_weights(checkpoint.value(), budget);
  if (!weights) {
    std::fprintf(stderr, "FAIL: load_weights: %s\n",
                 std::string(weights.error().context()).c_str());
    return std::nullopt;
  }
  auto model = edgellm::mlx_backend::bind_model(spec.value(), weights.value());
  if (!model) {
    std::fprintf(stderr, "FAIL: bind_model: %s\n",
                 std::string(model.error().context()).c_str());
    return std::nullopt;
  }
  try {
    json oracle = json::parse(
        edgellm::test::read_file("fixtures/qwen3/oracle/slices.json"));
    return Loaded{std::move(model.value()), std::move(oracle)};
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: oracle parse: %s\n", error.what());
    return std::nullopt;
  }
}

bool run_record(const Loaded &loaded, const MlxPast &past, const json &record,
                MlxStep &step) {
  const auto token_ids =
      record.at("token_ids").get<std::vector<std::int32_t>>();
  StepInput input;
  input.token_ids.reserve(token_ids.size());
  for (const std::int32_t id : token_ids) {
    input.token_ids.push_back(static_cast<edgellm::TokenId>(id));
  }
  input.prior_kv = past.prior_kv;
  input.selected_rows = {static_cast<std::uint32_t>(token_ids.size() - 1)};

  auto result = edgellm::mlx_backend::forward_dense(loaded.model, past, input);
  if (!result) {
    std::fprintf(stderr, "FAIL: forward_dense: %s\n",
                 std::string(result.error().context()).c_str());
    return false;
  }
  step = std::move(result.value());
  return true;
}

void check_logits_and_cache(const Loaded &loaded, const json &record,
                            const MlxPast &past, MlxStep &step, MlxContext &ctx,
                            const std::string &name) {
  const ModelSpec &spec = loaded.model.spec;

  std::vector<mlx::core::array> roots = step.k_roots;
  roots.insert(roots.end(), step.v_roots.begin(), step.v_roots.end());
  if (step.logits.has_value()) {
    roots.push_back(*step.logits);
  }
  ctx.submit(roots);
  ctx.synchronize();

  if (step.logits.has_value()) {
    const auto actual = read_floats(*step.logits);
    const auto expected = record.at("stages")
                              .at("logits")
                              .at("float32")
                              .get<std::vector<float>>();
    compare(name + " logits", actual, expected, kAtol, kRtol);

    const int actual_argmax = argmax(actual);
    const int expected_argmax = record.at("greedy").at("argmax").get<int>();
    const double margin = record.at("greedy").at("top1_margin").get<double>();
    if (margin >= kStableMargin) {
      CHECK(actual_argmax == expected_argmax);
    }
  }

  const int kv_heads = static_cast<int>(spec.num_key_value_heads);
  const int head_dim = static_cast<int>(spec.head_dim);
  const int q_len = static_cast<int>(record.at("token_ids").size());
  const int kv_len = static_cast<int>(past.prior_kv) + q_len;
  for (std::size_t layer = 0; layer < step.k_roots.size(); ++layer) {
    const std::string key = "layers." + std::to_string(layer);

    const auto k_actual = cache_slice(read_floats(step.k_roots[layer]),
                                      kv_heads, kv_len, head_dim);
    const auto k_expected = record.at("stages")
                                .at(key + ".k_cache")
                                .at("float32")
                                .get<std::vector<float>>();
    compare(key + " k_cache", k_actual, k_expected, kAtol, kRtol);

    const auto v_actual = cache_slice(read_floats(step.v_roots[layer]),
                                      kv_heads, kv_len, head_dim);
    const auto v_expected = record.at("stages")
                                .at(key + ".v_cache")
                                .at("float32")
                                .get<std::vector<float>>();
    compare(key + " v_cache", v_actual, v_expected, kAtol, kRtol);
  }
}

// ---------------------------------------------------------------------------
// T-M1-10.bf16: real Qwen3-4B BF16 greedy replay against the frozen reference
// descriptor and replay arrays.

struct RealReplayStep {
  int j = -1;
  std::int32_t selected_id = -1;
  std::vector<float> raw_logits;
  std::vector<std::pair<std::int32_t, float>> candidates;
  nlohmann::json raw_json;
};

struct RealReplay {
  std::vector<edgellm::TokenId> prompt;
  std::vector<int> chunk_sizes;
  int output_count = 0;
  std::vector<RealReplayStep> steps;
  std::vector<edgellm::TokenId> generated_ids;
};

std::string sha256_file(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return {};
  }
  std::string bytes((std::istreambuf_iterator<char>(input)),
                    std::istreambuf_iterator<char>());
  return edgellm::sha256_hex(bytes);
}

std::string read_binary(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return {};
  }
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

std::string le32_digest(const std::vector<edgellm::TokenId> &ids) {
  edgellm::Sha256 hasher;
  for (const edgellm::TokenId token : ids) {
    const std::array<std::uint8_t, 4> little{
        static_cast<std::uint8_t>(token & 0xFF),
        static_cast<std::uint8_t>((token >> 8) & 0xFF),
        static_cast<std::uint8_t>((token >> 16) & 0xFF),
        static_cast<std::uint8_t>((token >> 24) & 0xFF)};
    hasher.update(little);
  }
  return edgellm::hex_encode(hasher.finish());
}

std::vector<float> logits_f32(const mlx::core::array &logits) {
  mlx::core::array readback =
      logits.dtype() == mlx::core::float32
          ? mlx::core::contiguous(logits)
          : mlx::core::astype(logits, mlx::core::float32);
  mlx::core::eval(readback);
  mlx::core::synchronize();
  const float *data = readback.data<float>();
  return std::vector<float>(data, data + readback.size());
}

bool all_finite(const std::vector<float> &values) {
  return std::all_of(values.begin(), values.end(),
                     [](float value) { return std::isfinite(value); });
}

std::int32_t lowest_id_argmax(const std::vector<float> &scores) {
  std::int32_t best = 0;
  for (std::size_t index = 1; index < scores.size(); ++index) {
    if (scores[index] > scores[static_cast<std::size_t>(best)]) {
      best = static_cast<std::int32_t>(index);
    }
  }
  return best;
}

std::vector<std::pair<std::int32_t, float>>
top_candidates(const std::vector<float> &scores, std::size_t count) {
  std::vector<std::int32_t> order(scores.size());
  for (std::size_t index = 0; index < order.size(); ++index) {
    order[index] = static_cast<std::int32_t>(index);
  }
  const std::size_t take = std::min(count, order.size());
  std::partial_sort(order.begin(),
                    order.begin() + static_cast<std::ptrdiff_t>(take),
                    order.end(), [&](std::int32_t left, std::int32_t right) {
                      const float lv = scores[static_cast<std::size_t>(left)];
                      const float rv = scores[static_cast<std::size_t>(right)];
                      if (lv != rv) {
                        return lv > rv;
                      }
                      return left < right;
                    });
  std::vector<std::pair<std::int32_t, float>> result;
  result.reserve(take);
  for (std::size_t index = 0; index < take; ++index) {
    const std::int32_t id = order[index];
    result.emplace_back(id, scores[static_cast<std::size_t>(id)]);
  }
  return result;
}

std::optional<RealReplay> load_replay(const std::filesystem::path &cases,
                                      bool report = true,
                                      std::string *error_out = nullptr) {
  const auto replay_path = cases / "replay.json";
  const auto oracle_path = cases / "oracle" / "reference.json";
  auto record_error = [&](const char *message) {
    if (error_out != nullptr && error_out->empty()) {
      *error_out = message;
    }
  };
  if (!std::filesystem::is_regular_file(replay_path) ||
      !std::filesystem::is_regular_file(oracle_path)) {
    if (report) {
      std::fprintf(stderr,
                   "T-M1-10.bf16 replay descriptor or oracle missing\n");
      ++edgellm::test::failures;
    }
    record_error("replay descriptor or oracle missing");
    return std::nullopt;
  }
  json replay;
  json reference;
  try {
    replay = json::parse(read_binary(replay_path));
    reference = json::parse(read_binary(oracle_path));
  } catch (const std::exception &error) {
    if (report) {
      std::fprintf(stderr, "T-M1-10.bf16 replay parse failed: %s\n",
                   error.what());
      ++edgellm::test::failures;
    }
    record_error("replay parse failed");
    return std::nullopt;
  }
  const std::string lock_sha = sha256_file(
      edgellm::test::source_path("fixtures/manifests/qwen3-4b.json"));
  json lock;
  json checked_in_case;
  try {
    lock = json::parse(
        edgellm::test::read_file("fixtures/manifests/qwen3-4b.json"));
    checked_in_case = json::parse(
        edgellm::test::read_file("fixtures/qwen3/replay-case.json"));
  } catch (const std::exception &error) {
    if (report) {
      std::fprintf(stderr, "T-M1-10.bf16 lock parse failed: %s\n",
                   error.what());
      ++edgellm::test::failures;
    }
    record_error("replay lock parse failed");
    return std::nullopt;
  }
  bool valid = true;
  auto require = [&](bool condition, const char *message) {
    if (!condition) {
      if (report) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++edgellm::test::failures;
      }
      record_error(message);
      valid = false;
    }
  };
  require(replay == checked_in_case,
          "replay descriptor differs from the checked-in M1.10 case");
  require(replay.value("schema", "") == "edgellm.qwen3-replay-case/1",
          "replay schema");
  require(reference.value("schema", "") == "edgellm.qwen3-replay-reference/1",
          "oracle schema");
  require(replay.value("profile", "") == "qwen3-4b-4bit" &&
              reference.value("profile", "") == "qwen3-4b-4bit",
          "replay profile");
  require(replay.value("lock_sha256", "") == lock_sha &&
              reference.value("lock_sha256", "") == lock_sha &&
              reference.value("identity", json::object())
                      .value("lock_sha256", "") == lock_sha,
          "replay lock digest");
  const std::string revision = lock["revision"]["resolved_commit"];
  require(replay.value("model_revision", "") == revision &&
              reference.value("model_revision", "") == revision,
          "replay model revision");
  // Raw config identity lives on the lock files list.
  std::string raw_config;
  for (const json &entry : lock["files"]) {
    if (entry.value("path", "") == "config.json") {
      raw_config = entry.value("sha256", "");
    }
  }
  require(!raw_config.empty() &&
              replay.value("config_sha256", "") == raw_config &&
              reference.value("config_sha256", "") == raw_config,
          "replay config identity");
  require(replay.value("cache_dtype", "") == "bfloat16" &&
              reference.value("cache_dtype", "") == "bfloat16",
          "replay cache dtype");
  require(replay.value("selection", "") == "logprobs" &&
              reference.value("selection", "") == "logprobs",
          "replay selection semantics");
  const json &prompt_json = replay["prompt"];
  require(prompt_json.is_object() &&
              prompt_json.value("repeat_token", -1) >= 0 &&
              prompt_json.value("count", 0) > 0,
          "replay prompt definition");
  if (!valid) {
    return std::nullopt;
  }
  std::vector<edgellm::TokenId> prompt(
      static_cast<std::size_t>(prompt_json["count"].get<int>()),
      static_cast<edgellm::TokenId>(prompt_json["repeat_token"].get<int>()));
  require(static_cast<int>(prompt.size()) == replay.value("prompt_count", -1) &&
              prompt.size() == reference["prompt_count"].get<std::size_t>(),
          "replay prompt count");
  const std::string input_digest = le32_digest(prompt);
  require(replay.value("input_ids_sha256", "") == input_digest &&
              reference.value("input_ids_sha256", "") == input_digest,
          "replay input digest");
  const int output_count = replay.value("output_count", 0);
  require(output_count == 5 &&
              replay.value("decode_count", -1) == output_count - 1 &&
              reference.value("output_count", 0) == output_count &&
              reference.value("decode_count", -1) == output_count - 1,
          "replay must cover all five historical outputs");
  const auto chunk_sizes_json = replay["chunk_sizes"];
  require(chunk_sizes_json.is_array() && !chunk_sizes_json.empty() &&
              reference["chunk_sizes"] == chunk_sizes_json,
          "replay chunk schedule match");
  std::vector<int> chunk_sizes;
  int chunk_total = 0;
  for (const json &value : chunk_sizes_json) {
    const int size = value.get<int>();
    require(size > 0, "replay chunk size");
    chunk_sizes.push_back(size);
    chunk_total += size;
  }
  require(chunk_total == static_cast<int>(prompt.size()),
          "replay chunk schedule covers prompt");
  // The exporter identity must still match the checked-in replay tool.
  const std::string exporter_sha =
      sha256_file(edgellm::test::source_path("tools/oracle/replay_qwen3.py"));
  require(!exporter_sha.empty() && reference["identity"].value(
                                       "exporter_sha256", "") == exporter_sha,
          "replay exporter identity changed; re-export the oracle");
  const auto steps = reference["steps"];
  require(steps.is_array() && static_cast<int>(steps.size()) == output_count,
          "replay oracle step count");

  RealReplay parsed;
  parsed.prompt = prompt;
  parsed.chunk_sizes = chunk_sizes;
  parsed.output_count = output_count;
  if (!valid) {
    return std::nullopt;
  }
  for (int index = 0; index < output_count; ++index) {
    const json &step = steps[static_cast<std::size_t>(index)];
    require(step.value("j", -1) == index, "replay step index");
    require(step.value("phase", "") == (index == 0 ? "prefill" : "decode"),
            "replay step phase");
    require(step.value("cache_dtype", "") == "bfloat16",
            "replay step cache dtype");
    const int logits_count = step.value("logits_count", 0);
    require(logits_count == 151936, "replay logit vocabulary size");
    for (const char *section_name : {"raw", "selection"}) {
      const json &section = step[section_name];
      require(section.is_object() && section.contains("candidates") &&
                  section["candidates"].is_array() &&
                  !section["candidates"].empty(),
              "replay candidate list must be nonempty");
      if (section.is_object() && section.contains("candidates") &&
          section["candidates"].is_array()) {
        for (const json &candidate : section["candidates"]) {
          require(candidate.is_object() && candidate.contains("id") &&
                      candidate["id"].is_number_integer() &&
                      candidate.contains("score") &&
                      candidate["score"].is_number() &&
                      std::isfinite(candidate["score"].get<double>()),
                  "replay candidate id/score must be finite");
        }
      }
      require(section.is_object() && section.contains("margin") &&
                  section["margin"].is_number() &&
                  std::isfinite(section["margin"].get<double>()),
              "replay candidate margin must be finite");
    }
    const std::string raw_file = step.value("raw_logits_file", "");
    const auto raw_path = cases / "oracle" / raw_file;
    const std::string raw_bytes = read_binary(raw_path);
    require(raw_bytes.size() ==
                static_cast<std::size_t>(logits_count) * sizeof(float),
            "replay raw logits array length");
    require(!raw_bytes.empty() && edgellm::sha256_hex(raw_bytes) ==
                                      step.value("raw_logits_sha256", ""),
            "replay raw logits digest");
    if (raw_bytes.size() !=
        static_cast<std::size_t>(logits_count) * sizeof(float)) {
      continue;
    }
    RealReplayStep parsed_step;
    parsed_step.j = index;
    parsed_step.selected_id = step.value("selected_id", -1);
    parsed_step.raw_json = step;
    parsed_step.raw_logits.resize(static_cast<std::size_t>(logits_count));
    std::memcpy(parsed_step.raw_logits.data(), raw_bytes.data(),
                raw_bytes.size());
    require(all_finite(parsed_step.raw_logits),
            "replay raw logits must be finite");
    parsed.steps.push_back(std::move(parsed_step));
  }
  const json &generated = reference["generated_ids"];
  if (generated.is_array()) {
    for (const json &value : generated) {
      parsed.generated_ids.push_back(value.get<edgellm::TokenId>());
    }
  }
  require(static_cast<int>(parsed.generated_ids.size()) == output_count,
          "replay generated ID count");
  require(reference["generated_ids"] == json::array({804, 198, 16, 13, 3070}),
          "replay reference history differs from the locked historical case");
  if (steps.is_array() && steps.size() == 5) {
    require(steps[2]["selection"].value("margin", -1.0) == 0.0,
            "replay must exercise the margin-0.0 near-tie at output index 2");
  }
  if (!valid) {
    return std::nullopt;
  }
  return parsed;
}

struct ReplayTempDir {
  std::filesystem::path path;
  ReplayTempDir() {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "edgellm-bf16-neg-XXXXXX")
            .string();
    const char *created = ::mkdtemp(pattern.data());
    if (created == nullptr) {
      std::perror("mkdtemp");
      std::abort();
    }
    path = created;
  }
  ReplayTempDir(const ReplayTempDir &) = delete;
  ReplayTempDir &operator=(const ReplayTempDir &) = delete;
  ~ReplayTempDir() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

void write_json_file(const std::filesystem::path &path, const json &value) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output << value.dump(2) << '\n';
}

void copy_valid_replay(const std::filesystem::path &cases,
                       const std::filesystem::path &destination) {
  std::filesystem::create_directories(destination / "oracle");
  std::filesystem::copy_file(cases / "replay.json",
                             destination / "replay.json");
  for (const auto &entry :
       std::filesystem::directory_iterator(cases / "oracle")) {
    if (entry.is_regular_file()) {
      std::filesystem::copy_file(entry.path(), destination / "oracle" /
                                                   entry.path().filename());
    }
  }
}

void test_replay_metadata_negatives(const std::filesystem::path &cases) {
  const json replay = json::parse(read_binary(cases / "replay.json"));
  const json reference =
      json::parse(read_binary(cases / "oracle" / "reference.json"));

  // Start from a complete, loadable copy, then shorten only the descriptor and
  // reference output count. The gate must reject it for the pinned-case reason.
  {
    ReplayTempDir temp;
    copy_valid_replay(cases, temp.path);
    auto valid = load_replay(temp.path, /*report=*/false);
    CHECK(valid.has_value());
    json shortened_replay = replay;
    json shortened_reference = reference;
    shortened_replay["output_count"] = 2;
    shortened_replay["decode_count"] = 1;
    shortened_reference["output_count"] = 2;
    shortened_reference["decode_count"] = 1;
    shortened_reference["steps"] =
        json::array({reference["steps"][0], reference["steps"][1]});
    shortened_reference["generated_ids"] = json::array(
        {reference["generated_ids"][0], reference["generated_ids"][1]});
    write_json_file(temp.path / "replay.json", shortened_replay);
    write_json_file(temp.path / "oracle" / "reference.json",
                    shortened_reference);
    const int before = edgellm::test::failures;
    std::string error;
    auto result = load_replay(temp.path, /*report=*/false, &error);
    CHECK(!result.has_value());
    CHECK(error.find("checked-in M1.10 case") != std::string::npos);
    CHECK(edgellm::test::failures == before);
  }

  // Start from a complete, loadable copy, then inject a NaN into one raw logit
  // payload and update its digest. Only the finite-logit check can reject it.
  {
    ReplayTempDir temp;
    copy_valid_replay(cases, temp.path);
    auto valid = load_replay(temp.path, /*report=*/false);
    CHECK(valid.has_value());
    json tampered_reference = reference;
    const std::string raw_name =
        reference["steps"][0]["raw_logits_file"].get<std::string>();
    std::string raw_bytes = read_binary(temp.path / "oracle" / raw_name);
    if (raw_bytes.size() >= sizeof(float)) {
      float value = 0.0f;
      std::memcpy(&value, raw_bytes.data(), sizeof(float));
      value = std::numeric_limits<float>::quiet_NaN();
      std::memcpy(raw_bytes.data(), &value, sizeof(float));
    }
    std::ofstream output(temp.path / "oracle" / raw_name,
                         std::ios::binary | std::ios::trunc);
    output.write(raw_bytes.data(),
                 static_cast<std::streamsize>(raw_bytes.size()));
    output.close();
    tampered_reference["steps"][0]["raw_logits_sha256"] =
        edgellm::sha256_hex(raw_bytes);
    write_json_file(temp.path / "oracle" / "reference.json",
                    tampered_reference);
    const int before = edgellm::test::failures;
    std::string error;
    auto result = load_replay(temp.path, /*report=*/false, &error);
    CHECK(!result.has_value());
    CHECK(error.find("raw logits must be finite") != std::string::npos);
    CHECK(edgellm::test::failures == before);
  }
}

void record_bf16_failure(const char *label, int index, int expected, int actual,
                         const RealReplayStep &step) {
  std::fprintf(stderr,
               "T-M1-10.bf16 %s first divergence at output index %d: "
               "expected %d actual %d; reference margin=%g tied=%zu\n",
               label, index, expected, actual,
               step.raw_json["selection"].value("margin", -1.0),
               step.raw_json["selection"]["tied_max"].size());
  ++edgellm::test::failures;
}

int run_real_replay() {
  const char *root_env = std::getenv("QWEN3_MODEL_ROOT");
  const char *cases_env = std::getenv("QWEN3_CASES");
  CHECK(root_env != nullptr && *root_env != '\0');
  CHECK(cases_env != nullptr && *cases_env != '\0');
  if (root_env == nullptr || cases_env == nullptr || *root_env == '\0' ||
      *cases_env == '\0') {
    return 1;
  }
  const std::filesystem::path cases(cases_env);
  auto replay = load_replay(cases);
  if (!replay.has_value()) {
    std::fprintf(stderr,
                 "T-M1-10.bf16: invalid or incomplete replay records\n");
    return 1;
  }
  test_replay_metadata_negatives(cases);
  std::printf("T-M1-10.bf16 replay input verified: %zu prompt IDs, chunks=%zu, "
              "output_count=%d\n",
              replay->prompt.size(), replay->chunk_sizes.size(),
              replay->output_count);

  // Validate frozen M0.03 tolerances are still the locked values before
  // loading the real checkpoint.
  json tolerance;
  try {
    tolerance = json::parse(edgellm::test::read_file(
        "artifacts/M0/M0.03/tolerances/qwen3-4b.json"));
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: cannot parse Qwen3 tolerances: %s\n",
                 error.what());
    return 1;
  }
  const json &logit_tol = tolerance["boundaries"]["bfloat16"]["logits"];
  const double atol = logit_tol["atol"].get<double>();
  const double rtol = logit_tol["rtol"].get<double>();
  CHECK(atol == 0.0005);
  CHECK(rtol == 0.008);

  const std::string manifest_json =
      edgellm::test::read_file("fixtures/manifests/qwen3-4b.json");
  auto spec = edgellm::parse_model_spec(manifest_json, edgellm::Limits{});
  auto index = edgellm::parse_tensor_index(manifest_json, edgellm::Limits{});
  if (!spec || !index) {
    std::fprintf(stderr, "FAIL: Qwen3 manifest parse\n");
    return 1;
  }
  auto manifest = edgellm::validate_inventory(spec.value(), index.value());
  if (!manifest) {
    std::fprintf(stderr, "FAIL: validate_inventory\n");
    return 1;
  }
  edgellm::ModelRoot root{root_env};
  auto checkpoint =
      edgellm::open_checkpoint(root, manifest.value(), edgellm::ReaderLimits{});
  if (!checkpoint) {
    std::fprintf(stderr, "FAIL: open_checkpoint: %s\n",
                 std::string(checkpoint.error().context()).c_str());
    return 1;
  }
  edgellm::LocalBudget budget(6ull << 30);
  auto weights = edgellm::load_weights(checkpoint.value(), budget);
  if (!weights) {
    std::fprintf(stderr, "FAIL: load_weights: %s\n",
                 std::string(weights.error().context()).c_str());
    return 1;
  }
  auto model = edgellm::mlx_backend::bind_model(spec.value(), weights.value());
  if (!model) {
    std::fprintf(stderr, "FAIL: bind_model: %s\n",
                 std::string(model.error().context()).c_str());
    return 1;
  }

  const ModelSpec &real = model.value().spec;
  CHECK(real.architecture == Architecture::qwen3);
  CHECK(real.num_hidden_layers == 36);
  CHECK(real.hidden_size == 2560);
  CHECK(real.num_attention_heads == 32);
  CHECK(real.num_key_value_heads == 8);
  CHECK(real.head_dim == 128);
  CHECK(real.intermediate_size == 9728);
  CHECK(real.qk_norm && !real.attention_bias && real.tie_word_embeddings);
  CHECK(real.quantization.scales_dtype == edgellm::DType::bfloat16);
  CHECK(real.quantization.biases_dtype == edgellm::DType::bfloat16);
  CHECK(model.value().layers.size() == 36);
  for (const auto &layer : model.value().layers) {
    CHECK(layer.q_norm_w.has_value() && layer.k_norm_w.has_value());
    if (layer.q_norm_w.has_value() && layer.k_norm_w.has_value()) {
      CHECK(layer.q_norm_w->shape() ==
            mlx::core::Shape({static_cast<int>(real.head_dim)}));
      CHECK(layer.k_norm_w->shape() ==
            mlx::core::Shape({static_cast<int>(real.head_dim)}));
    }
    CHECK(!layer.q_bias.has_value() && !layer.k_bias.has_value() &&
          !layer.v_bias.has_value());
  }

  // Teacher-forced replay with the frozen reference inputs at every step.
  auto run_forced = [&](bool free_decode, const char *label) {
    MlxPast past;
    std::vector<edgellm::TokenId> generated;
    bool diverged = false;
    for (int j = 0; j < replay->output_count; ++j) {
      if (j == 0) {
        // Feed all prefill chunks; logits only on the final chunk.
        for (std::size_t ci = 0; ci < replay->chunk_sizes.size(); ++ci) {
          const int size = replay->chunk_sizes[ci];
          StepInput input;
          const std::size_t begin = static_cast<std::size_t>(
              std::min<int>(static_cast<int>(past.prior_kv),
                            static_cast<int>(replay->prompt.size())));
          input.token_ids.assign(replay->prompt.begin() +
                                     static_cast<std::ptrdiff_t>(begin),
                                 replay->prompt.begin() +
                                     static_cast<std::ptrdiff_t>(begin + size));
          input.prior_kv = past.prior_kv;
          const bool last_chunk = ci + 1 == replay->chunk_sizes.size();
          if (last_chunk) {
            input.selected_rows = {static_cast<std::uint32_t>(size - 1)};
          }
          auto step =
              edgellm::mlx_backend::forward_dense(model.value(), past, input);
          CHECK(step.has_value());
          if (!step) {
            return;
          }
          if (last_chunk) {
            const auto actual = logits_f32(*step.value().logits);
            const RealReplayStep &expected = replay->steps[0];
            CHECK(actual.size() == expected.raw_logits.size());
            const bool actual_finite = all_finite(actual);
            const bool expected_finite = all_finite(expected.raw_logits);
            if (!actual_finite || !expected_finite) {
              std::fprintf(stderr,
                           "FAIL: %s prefill logits contain nonfinite values\n",
                           label);
              ++edgellm::test::failures;
              diverged = true;
            }
            double max_diff = 0.0;
            std::size_t violations = 0;
            for (std::size_t i = 0;
                 i < std::min(actual.size(), expected.raw_logits.size()); ++i) {
              if (!std::isfinite(actual[i]) ||
                  !std::isfinite(expected.raw_logits[i])) {
                ++violations;
                continue;
              }
              const double diff = std::fabs(static_cast<double>(actual[i]) -
                                            expected.raw_logits[i]);
              max_diff = std::max(max_diff, diff);
              if (diff > atol + rtol * std::fabs(expected.raw_logits[i])) {
                ++violations;
              }
            }
            if (violations != 0) {
              std::fprintf(stderr,
                           "FAIL: %s prefill logits %zu violations max=%g\n",
                           label, violations, max_diff);
              ++edgellm::test::failures;
            }
            std::int32_t native_id = expected.selected_id;
            if (actual_finite) {
              native_id = lowest_id_argmax(actual);
            }
            if (actual_finite && native_id != expected.selected_id) {
              record_bf16_failure(label, 0, expected.selected_id, native_id,
                                  expected);
              diverged = true;
            }
            if (actual_finite) {
              const auto candidates = top_candidates(actual, 8);
              const json &wanted = expected.raw_json["raw"]["candidates"];
              CHECK(candidates.size() == wanted.size());
              for (std::size_t rank = 0;
                   rank < std::min(candidates.size(), wanted.size()); ++rank) {
                const double wanted_score = wanted[rank]["score"].get<double>();
                if (!std::isfinite(candidates[rank].second) ||
                    !std::isfinite(wanted_score)) {
                  std::fprintf(
                      stderr, "FAIL: %s prefill candidate rank %zu nonfinite\n",
                      label, rank);
                  ++edgellm::test::failures;
                  continue;
                }
                if (candidates[rank].first != wanted[rank]["id"].get<int>()) {
                  std::fprintf(
                      stderr,
                      "FAIL: %s prefill candidate rank %zu id %d != %d\n",
                      label, rank, candidates[rank].first,
                      wanted[rank]["id"].get<int>());
                  ++edgellm::test::failures;
                }
                const double diff =
                    std::fabs(static_cast<double>(candidates[rank].second) -
                              wanted_score);
                if (diff > atol + rtol * std::fabs(wanted_score)) {
                  std::fprintf(
                      stderr,
                      "FAIL: %s prefill candidate rank %zu score %g != %g\n",
                      label, rank, candidates[rank].second, wanted_score);
                  ++edgellm::test::failures;
                }
              }
            }
            generated.push_back(native_id);
          }
          past.prior_kv += static_cast<std::uint32_t>(size);
          past.k = step.value().k_roots;
          past.v = step.value().v_roots;
        }
        continue;
      }
      const edgellm::TokenId previous =
          free_decode ? generated.back() : replay->generated_ids[j - 1];
      StepInput input;
      input.token_ids = {previous};
      input.prior_kv = past.prior_kv;
      input.selected_rows = {0};
      auto step =
          edgellm::mlx_backend::forward_dense(model.value(), past, input);
      CHECK(step.has_value());
      if (!step) {
        return;
      }
      const auto actual = logits_f32(*step.value().logits);
      const RealReplayStep &expected =
          replay->steps[static_cast<std::size_t>(j)];
      CHECK(actual.size() == expected.raw_logits.size());
      const bool actual_finite = all_finite(actual);
      const bool expected_finite = all_finite(expected.raw_logits);
      if (!actual_finite || !expected_finite) {
        std::fprintf(stderr,
                     "FAIL: %s index %d logits contain nonfinite values\n",
                     label, j);
        ++edgellm::test::failures;
        if (!diverged) {
          diverged = true;
        }
      }
      double max_diff = 0.0;
      std::size_t violations = 0;
      for (std::size_t i = 0;
           i < std::min(actual.size(), expected.raw_logits.size()); ++i) {
        if (!std::isfinite(actual[i]) ||
            !std::isfinite(expected.raw_logits[i])) {
          ++violations;
          continue;
        }
        const double diff =
            std::fabs(static_cast<double>(actual[i]) - expected.raw_logits[i]);
        max_diff = std::max(max_diff, diff);
        if (diff > atol + rtol * std::fabs(expected.raw_logits[i])) {
          ++violations;
        }
      }
      if (violations != 0 && !diverged) {
        std::fprintf(stderr, "FAIL: %s index %d logits %zu violations max=%g\n",
                     label, j, violations, max_diff);
        ++edgellm::test::failures;
      }
      std::int32_t native_id = expected.selected_id;
      if (actual_finite) {
        native_id = lowest_id_argmax(actual);
      }
      if (actual_finite && native_id != expected.selected_id && !diverged) {
        record_bf16_failure(label, j, expected.selected_id, native_id,
                            expected);
        diverged = true;
      }
      if (actual_finite) {
        const auto candidates = top_candidates(actual, 8);
        const json &wanted = expected.raw_json["raw"]["candidates"];
        CHECK(candidates.size() == wanted.size());
        for (std::size_t rank = 0;
             rank < std::min(candidates.size(), wanted.size()); ++rank) {
          const double wanted_score = wanted[rank]["score"].get<double>();
          if (!std::isfinite(candidates[rank].second) ||
              !std::isfinite(wanted_score)) {
            std::fprintf(stderr,
                         "FAIL: %s index %d candidate rank %zu nonfinite\n",
                         label, j, rank);
            ++edgellm::test::failures;
            continue;
          }
          if (candidates[rank].first != wanted[rank]["id"].get<int>()) {
            if (!diverged) {
              std::fprintf(stderr,
                           "FAIL: %s index %d candidate rank %zu id %d != %d\n",
                           label, j, rank, candidates[rank].first,
                           wanted[rank]["id"].get<int>());
              ++edgellm::test::failures;
            }
          }
          const double diff = std::fabs(
              static_cast<double>(candidates[rank].second) - wanted_score);
          if (diff > atol + rtol * std::fabs(wanted_score)) {
            std::fprintf(
                stderr, "FAIL: %s index %d candidate rank %zu score %g != %g\n",
                label, j, rank, candidates[rank].second, wanted_score);
            ++edgellm::test::failures;
          }
        }
      }
      generated.push_back(native_id);
      past.prior_kv += 1;
      past.k = step.value().k_roots;
      past.v = step.value().v_roots;
    }
    CHECK(generated == replay->generated_ids);
  };

  run_forced(/*free_decode=*/false, "forced");
  run_forced(/*free_decode=*/true, "free");
  std::printf("T-M1-10.bf16 replay finished: reference IDs [");
  for (std::size_t i = 0; i < replay->generated_ids.size(); ++i) {
    std::printf("%s%d", i == 0 ? "" : ",", replay->generated_ids[i]);
  }
  std::printf("], failures=%d\n", edgellm::test::failures);
  return edgellm::test::failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "real") {
    const int code = run_real_replay();
    if (code != 0) {
      std::fprintf(stderr, "qwen3_decoder real: %d failures\n",
                   edgellm::test::failures);
    }
    return code;
  }
  auto loaded = load_model();
  if (!loaded.has_value()) {
    return 1;
  }

  const ModelSpec &spec = loaded->model.spec;

  // Explicit Qwen3 head-dimension recipe: split-half RoPE, per-head Q/K norms,
  // and an attention width (heads * head_dim) that differs from hidden_size,
  // matching the real Qwen3-4B relationship (4096 vs 2560).
  CHECK(spec.architecture == Architecture::qwen3);
  CHECK(spec.num_attention_heads == 8);
  CHECK(spec.num_key_value_heads == 4);
  CHECK(spec.head_dim == 16);
  CHECK(spec.hidden_size == 64);
  CHECK(spec.qk_norm);
  CHECK(static_cast<std::uint64_t>(spec.num_attention_heads) * spec.head_dim !=
        spec.hidden_size);

  // The fixture's Q/K norm weights are nonidentity, so the pre-RoPE oracle is a
  // meaningful detector: skipping or misplacing the norm changes the output.
  {
    const auto q_norm = read_floats(*loaded->model.layers[0].q_norm_w);
    bool nonidentity = q_norm.size() == static_cast<std::size_t>(spec.head_dim);
    for (const float value : q_norm) {
      if (std::fabs(value - 1.0f) > 1e-3f) {
        nonidentity = true;
      }
    }
    CHECK(nonidentity);
  }

  MlxContext ctx;
  const json &prefills = loaded->oracle.at("prefill");
  const json &decodes = loaded->oracle.at("decode");
  std::vector<bool> decode_used(decodes.size(), false);

  for (std::size_t p = 0; p < prefills.size(); ++p) {
    const json &record = prefills.at(p);
    if (record.value("start_position", 0) != 0) {
      continue;
    }
    const std::string name = record.at("name").get<std::string>();

    MlxPast past;
    MlxStep step;
    if (!run_record(*loaded, past, record, step)) {
      return 1;
    }
    check_logits_and_cache(*loaded, record, past, step, ctx, name);

    MlxPast next = past;
    next.prior_kv = static_cast<std::uint32_t>(past.prior_kv +
                                               record.at("token_ids").size());
    next.k = step.k_roots;
    next.v = step.v_roots;
    std::uint32_t position = next.prior_kv;

    for (;;) {
      std::size_t matched = decodes.size();
      for (std::size_t d = 0; d < decodes.size(); ++d) {
        if (!decode_used[d] && decodes.at(d).at("name") == name &&
            decodes.at(d).at("start_position") == position) {
          matched = d;
          break;
        }
      }
      if (matched == decodes.size()) {
        break;
      }
      decode_used[matched] = true;
      const json &decode = decodes.at(matched);

      MlxStep decode_step;
      if (!run_record(*loaded, next, decode, decode_step)) {
        return 1;
      }
      check_logits_and_cache(*loaded, decode, next, decode_step, ctx,
                             name + " decode");

      next.prior_kv += 1;
      next.k = decode_step.k_roots;
      next.v = decode_step.v_roots;
      position += 1;
    }
  }

  for (const bool used : decode_used) {
    CHECK(used);
  }

  if (edgellm::test::failures == 0) {
    std::printf("qwen3_decoder: pass\n");
    return 0;
  }
  std::fprintf(stderr, "qwen3_decoder: %d failures\n", edgellm::test::failures);
  return 1;
}
