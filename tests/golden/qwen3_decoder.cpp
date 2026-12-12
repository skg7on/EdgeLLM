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

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include "model/decoder.hpp"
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

} // namespace

int main() {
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
