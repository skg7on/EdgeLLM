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

// M1.07 native batch-1 benchmark: loads a real checkpoint through the MLX
// dense path and measures warm prefill and steady decode throughput. The prompt
// is a fixed token sequence so the same IDs can be replayed through the MLX-LM
// reference. Greedy tokens and the KV dtype are reported for parity and for the
// matched-pair gate.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include "model/decoder.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "runtime/context.hpp"
#include "state/local_budget.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"

namespace {

using edgellm::LocalBudget;
using edgellm::ModelSpec;
using edgellm::TokenId;
using edgellm::mlx_backend::MlxContext;
using edgellm::mlx_backend::MlxModel;
using edgellm::mlx_backend::MlxPast;
using edgellm::mlx_backend::MlxStep;
using edgellm::mlx_backend::StepInput;
using nlohmann::json;

struct Args {
  std::string manifest = "fixtures/manifests/qwen2.5-1.5b-instruct.json";
  std::string model_root;
  std::uint32_t prompt_tokens = 512;
  std::uint32_t max_new_tokens = 128;
  bool warmup = true;
  bool dump_logits = false;
  std::string model = "qwen2.5-1.5b-instruct";
};

std::string read_file(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  return std::string(std::istreambuf_iterator<char>(input), {});
}

double now_seconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::uint32_t argmax_token(const mlx::core::array &logits) {
  mlx::core::array best = mlx::core::argmax(logits, -1);
  mlx::core::eval(best);
  return best.data<std::uint32_t>()[0];
}

std::string dtype_name(const mlx::core::Dtype &dtype) {
  if (dtype == mlx::core::float16) {
    return "float16";
  }
  if (dtype == mlx::core::bfloat16) {
    return "bfloat16";
  }
  if (dtype == mlx::core::float32) {
    return "float32";
  }
  return "other";
}

void dump_top(const mlx::core::array &logits, const std::string &label) {
  mlx::core::array flat = mlx::core::reshape(logits, {-1});
  mlx::core::array as_f32 = mlx::core::astype(flat, mlx::core::float32);
  mlx::core::eval(as_f32);
  const float *vals = as_f32.data<float>();
  const std::size_t n = as_f32.size();
  float t1 = -std::numeric_limits<float>::infinity();
  float t2 = t1;
  float t3 = t1;
  for (std::size_t i = 0; i < n; ++i) {
    const float v = vals[i];
    if (v > t1) {
      t3 = t2;
      t2 = t1;
      t1 = v;
    } else if (v > t2) {
      t3 = t2;
      t2 = v;
    } else if (v > t3) {
      t3 = v;
    }
  }
  std::fprintf(
      stderr, "%s: logits_dtype=%s top1=%.6f top2=%.6f top3=%.6f margin=%.6f\n",
      label.c_str(), dtype_name(logits.dtype()).c_str(), t1, t2, t3, t1 - t2);
}

struct Loaded {
  MlxModel model;
};

std::optional<Loaded> load(const Args &args) {
  const std::string manifest_json = read_file(args.manifest);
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
  edgellm::ModelRoot root{args.model_root};
  auto checkpoint =
      edgellm::open_checkpoint(root, manifest.value(), edgellm::ReaderLimits{});
  if (!checkpoint) {
    std::fprintf(stderr, "FAIL: open_checkpoint: %s\n",
                 std::string(checkpoint.error().context()).c_str());
    return std::nullopt;
  }
  LocalBudget budget(8ull << 30);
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
  return Loaded{std::move(model.value())};
}

MlxStep run_step(const MlxModel &model, const MlxPast &past,
                 const std::vector<TokenId> &ids, bool with_logits) {
  StepInput input;
  input.token_ids = ids;
  input.prior_kv = past.prior_kv;
  if (with_logits) {
    input.selected_rows = {static_cast<std::uint32_t>(ids.size() - 1)};
  }
  auto result = edgellm::mlx_backend::forward_dense(model, past, input);
  if (!result) {
    std::fprintf(stderr, "FAIL: forward_dense: %s\n",
                 std::string(result.error().context()).c_str());
    std::exit(1);
  }
  return std::move(result.value());
}

void materialize(MlxContext &ctx, const MlxStep &step) {
  std::vector<mlx::core::array> roots = step.k_roots;
  roots.insert(roots.end(), step.v_roots.begin(), step.v_roots.end());
  if (step.logits.has_value()) {
    roots.push_back(*step.logits);
  }
  ctx.submit(roots);
  ctx.synchronize();
}

// Mirrors mlx_lm.generate.generate_step's prefill boundaries: all but the final
// prompt token are processed first, then the final token is forwarded on its
// own to produce the first greedy logits. Matching the chunk boundaries is
// required for numerically identical near-tie results and throughput stages.
MlxStep run_prefill(const MlxModel &model, MlxPast &past,
                    const std::vector<TokenId> &prompt, MlxContext &ctx) {
  if (prompt.size() > 1) {
    const std::vector<TokenId> head(prompt.begin(), prompt.end() - 1);
    MlxStep first = run_step(model, past, head, false);
    materialize(ctx, first);
    past.k = std::move(first.k_roots);
    past.v = std::move(first.v_roots);
    past.prior_kv += static_cast<std::uint32_t>(head.size());
  }
  return run_step(model, past, {prompt.back()}, /*with_logits=*/true);
}

} // namespace

int main(int argc, char **argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() { return i + 1 < argc ? argv[++i] : ""; };
    if (arg == "--manifest") {
      args.manifest = next();
    } else if (arg == "--model-root") {
      args.model_root = next();
    } else if (arg == "--prompt-tokens") {
      args.prompt_tokens = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--max-new-tokens") {
      args.max_new_tokens = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--no-warmup") {
      args.warmup = false;
    } else if (arg == "--dump-logits") {
      args.dump_logits = true;
    } else if (arg == "--model") {
      args.model = next();
    }
  }
  if (args.prompt_tokens == 0) {
    std::fprintf(stderr, "--prompt-tokens must be positive\n");
    return 2;
  }
  if (args.model_root.empty()) {
    std::fprintf(stderr, "--model-root is required\n");
    return 2;
  }

  mlx::core::reset_peak_memory();
  auto loaded = load(args);
  if (!loaded.has_value()) {
    return 1;
  }
  const MlxModel &model = loaded->model;
  const ModelSpec &spec = model.spec;
  MlxContext ctx;

  const std::vector<TokenId> prompt(args.prompt_tokens, 100);

  if (args.warmup) {
    // Warm both stages, matching the reference's full-run warmup: prefill plus
    // a full decode, so neither side pays first-step kernel compilation.
    MlxPast past;
    MlxStep step = run_prefill(model, past, prompt, ctx);
    materialize(ctx, step);
    TokenId tok = argmax_token(*step.logits);
    past.k = std::move(step.k_roots);
    past.v = std::move(step.v_roots);
    past.prior_kv = args.prompt_tokens;
    for (std::uint32_t i = 0; i < args.max_new_tokens; ++i) {
      MlxStep decode = run_step(model, past, {tok}, true);
      materialize(ctx, decode);
      tok = argmax_token(*decode.logits);
      past.k = std::move(decode.k_roots);
      past.v = std::move(decode.v_roots);
      past.prior_kv += 1;
    }
  }

  MlxPast past;
  const double t0 = now_seconds();
  MlxStep prefill = run_prefill(model, past, prompt, ctx);
  materialize(ctx, prefill);
  // The first greedy token is part of the prefill stage, matching the reference
  // where `next(iterator)` returns prefill plus the first sampled token.
  TokenId current = argmax_token(*prefill.logits);
  const double t1 = now_seconds();

  std::vector<TokenId> tokens;
  if (args.dump_logits) {
    dump_top(*prefill.logits, "prefill");
  }
  tokens.push_back(current);

  past.k = prefill.k_roots;
  past.v = prefill.v_roots;
  past.prior_kv = args.prompt_tokens;

  const double t2 = now_seconds();
  for (std::uint32_t i = 0; i < args.max_new_tokens; ++i) {
    MlxStep decode = run_step(model, past, {current}, true);
    materialize(ctx, decode);
    if (args.dump_logits) {
      dump_top(*decode.logits, "decode " + std::to_string(i));
    }
    current = argmax_token(*decode.logits);
    tokens.push_back(current);
    past.k = std::move(decode.k_roots);
    past.v = std::move(decode.v_roots);
    past.prior_kv += 1;
  }
  const double t3 = now_seconds();

  const std::string kv_dtype =
      prefill.k_roots.empty() ? "unknown"
                              : dtype_name(prefill.k_roots.front().dtype());

  json report = {
      {"model", args.model},
      {"kv_dtype", kv_dtype},
      {"cache", "empty"},
      {"prompt_tokens", args.prompt_tokens},
      {"decode_tokens", args.max_new_tokens},
      {"prefill_seconds", t1 - t0},
      {"decode_seconds", t3 - t2},
      {"prefill_tokens_per_second", args.prompt_tokens / (t1 - t0)},
      {"decode_tokens_per_second", args.max_new_tokens / (t3 - t2)},
      {"peak_bytes", mlx::core::get_peak_memory()},
      {"head_dim", spec.head_dim},
      {"num_layers", spec.num_hidden_layers},
      {"token_ids", tokens},
  };
  std::printf("%s\n", report.dump().c_str());
  return 0;
}
