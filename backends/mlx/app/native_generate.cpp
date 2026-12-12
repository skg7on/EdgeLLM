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

// M1.06 native generation: loads a locked checkpoint through the MLX dense
// path, commits KV through the bounded DenseCache, and streams greedy token
// IDs. Token-ID mode only; text recipes stay disabled until qualified.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include "cache/dense_cache.hpp"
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
using edgellm::mlx_backend::DenseCache;
using edgellm::mlx_backend::DenseConfig;
using edgellm::mlx_backend::MlxContext;
using edgellm::mlx_backend::MlxModel;
using edgellm::mlx_backend::MlxPast;
using edgellm::mlx_backend::MlxStep;
using edgellm::mlx_backend::StepInput;
using nlohmann::json;

// Verified Qwen2.5-1.5B-Instruct config lock (artifacts/M1/M1.01/digests.json).
constexpr std::string_view kQwen25ConfigDigest =
    "f4c47af769de46ac59942d5b1dfb5b080faced0392aebd57985d78dcaf5af9ef";

struct Args {
  std::string manifest = "fixtures/manifests/qwen2.5-1.5b-instruct.json";
  std::string model_root;
  std::string tokens = "[]";
  std::uint32_t max_new_tokens = 0;
  std::uint64_t budget_bytes = 8ull << 30;
  std::uint32_t chunk_size = 0; // 0 = full prefill; else chunked prefill
};

std::string read_file(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  return std::string(std::istreambuf_iterator<char>(input), {});
}

std::uint32_t argmax_token(const mlx::core::array &logits) {
  mlx::core::array best = mlx::core::argmax(logits, -1);
  mlx::core::eval(best);
  return best.data<std::uint32_t>()[0];
}

// Materialize the step's logits (and transitively the K/V roots) so argmax
// reads a completed result before the append publishes the incremental roots.
void materialize(MlxContext &ctx, const MlxStep &step) {
  std::vector<mlx::core::array> roots = step.k_roots;
  roots.insert(roots.end(), step.v_roots.begin(), step.v_roots.end());
  if (step.logits.has_value()) {
    roots.push_back(*step.logits);
  }
  ctx.submit(roots);
  ctx.synchronize();
}

edgellm::Result<void> verify_recipe(const ModelSpec &spec) {
  if (spec.architecture != edgellm::Architecture::qwen2) {
    return edgellm::fail<void>(
        edgellm::Error(edgellm::StatusCode::unsupported_capability,
                       "model: unverified architecture"));
  }
  const std::string expected = "sha256:" + std::string(kQwen25ConfigDigest);
  if (spec.config_digest != expected) {
    return edgellm::fail<void>(
        edgellm::Error(edgellm::StatusCode::unsupported_capability,
                       "model: unverified config digest"));
  }
  return edgellm::ok();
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
  auto verified = verify_recipe(spec.value());
  if (!verified) {
    std::fprintf(stderr, "FAIL: %s\n",
                 std::string(verified.error().context()).c_str());
    std::exit(4);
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
  LocalBudget budget(args.budget_bytes);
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
                 const std::vector<TokenId> &ids) {
  StepInput input;
  input.token_ids = ids;
  input.prior_kv = past.prior_kv;
  input.selected_rows = {static_cast<std::uint32_t>(ids.size() - 1)};
  auto result =
      edgellm::mlx_backend::forward_dense_incremental(model, past, input);
  if (!result) {
    std::fprintf(stderr, "FAIL: forward: %s\n",
                 std::string(result.error().context()).c_str());
    std::exit(1);
  }
  return std::move(result.value());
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
    } else if (arg == "--tokens") {
      args.tokens = next();
    } else if (arg == "--max-new-tokens") {
      args.max_new_tokens = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--budget-bytes") {
      args.budget_bytes = std::stoull(next());
    } else if (arg == "--chunk-size") {
      args.chunk_size = static_cast<std::uint32_t>(std::stoul(next()));
    }
  }
  if (args.model_root.empty()) {
    std::fprintf(stderr, "--model-root is required\n");
    return 2;
  }

  auto loaded = load(args);
  if (!loaded.has_value()) {
    return 1;
  }
  const MlxModel &model = loaded->model;
  const ModelSpec &spec = model.spec;

  std::vector<TokenId> prompt;
  try {
    json parsed = json::parse(args.tokens);
    prompt = parsed.get<std::vector<TokenId>>();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "invalid --tokens: %s\n", error.what());
    return 3;
  }
  if (prompt.empty()) {
    std::fprintf(stderr, "empty prompt\n");
    return 3;
  }

  DenseConfig cache_cfg;
  cache_cfg.max_context = spec.max_position_embeddings;
  cache_cfg.initial_capacity = static_cast<std::uint32_t>(
      std::min<std::size_t>(prompt.size(), spec.max_position_embeddings));
  cache_cfg.num_layers = spec.num_hidden_layers;
  cache_cfg.heads_kv = spec.num_key_value_heads;
  cache_cfg.head_dim = spec.head_dim;
  cache_cfg.kv_dtype = spec.quantization.scales_dtype;
  cache_cfg.growth_factor = 2.0;

  LocalBudget budget(args.budget_bytes);
  auto cache = DenseCache::create(cache_cfg, budget);
  if (!cache) {
    std::fprintf(stderr, "FAIL: dense cache: %s\n",
                 std::string(cache.error().context()).c_str());
    return 8;
  }

  MlxContext ctx;

  // Commit a step's incremental K/V roots into the cache at `prior_kv`.
  auto commit = [&](std::uint32_t prior_kv, std::uint32_t query_count,
                    const std::vector<mlx::core::array> &k,
                    const std::vector<mlx::core::array> &v) -> bool {
    auto append = edgellm::mlx_backend::reserve_append(cache.value(), prior_kv,
                                                       query_count, budget);
    if (!append) {
      std::fprintf(stderr, "FAIL: reserve append: %s\n",
                   std::string(append.error().context()).c_str());
      return false;
    }
    append.value().attach_candidates(k, v);
    auto published = append.value().publish();
    if (!published) {
      std::fprintf(stderr, "FAIL: publish append: %s\n",
                   std::string(published.error().context()).c_str());
      return false;
    }
    return true;
  };

  // Prefill: full or chunked dense commits, then the first greedy token.
  const std::uint32_t chunk = args.chunk_size == 0
                                  ? static_cast<std::uint32_t>(prompt.size())
                                  : args.chunk_size;
  MlxPast past;
  TokenId current = 0;
  for (std::size_t start = 0; start < prompt.size(); start += chunk) {
    const std::size_t end = std::min(start + chunk, prompt.size());
    std::vector<TokenId> ids(prompt.begin() + start, prompt.begin() + end);
    MlxStep step = run_step(model, past, ids);
    materialize(ctx, step);
    if (!commit(static_cast<std::uint32_t>(start),
                static_cast<std::uint32_t>(ids.size()), step.k_roots,
                step.v_roots)) {
      return 8;
    }
    past.prior_kv = cache.value().committed_kv();
    past.k = cache.value().committed_k();
    past.v = cache.value().committed_v();
    if (end == prompt.size()) {
      current = argmax_token(*step.logits);
    }
  }

  std::printf("%u\n", current);
  std::vector<TokenId> generated{current};

  const auto eos = spec.special_tokens.eos;
  for (std::uint32_t step = 1; step < args.max_new_tokens; ++step) {
    if (eos.has_value() && current == eos.value()) {
      break;
    }

    past.prior_kv = cache.value().committed_kv();
    past.k = cache.value().committed_k();
    past.v = cache.value().committed_v();

    MlxStep decode = run_step(model, past, {current});
    materialize(ctx, decode);
    TokenId next = argmax_token(*decode.logits);

    if (!commit(cache.value().committed_kv(), 1, decode.k_roots,
                decode.v_roots)) {
      return 8;
    }

    std::printf("%u\n", next);
    generated.push_back(next);
    current = next;
  }

  std::fprintf(
      stderr,
      "stats: prompt_tokens=%zu emitted=%zu committed_kv=%u "
      "capacity=%u charged_resident=%llu\n",
      prompt.size(), generated.size(), cache.value().committed_kv(),
      cache.value().capacity(),
      static_cast<unsigned long long>(budget.charged_resident_bytes()));
  return 0;
}
