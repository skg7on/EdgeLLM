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

#include "qwen_generation.hpp"
#include "qwen_validation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "cache/dense_cache.hpp"
#include "model/decoder.hpp"
#include "model/manifest_parse.hpp"
#include "model/sha256.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "runtime/context.hpp"
#include "sampling/reference.hpp"
#include "state/local_budget.hpp"
#include "state/sequence_cursor.hpp"
#include "tokenizer/qwen.hpp"
#include "weights/loader.hpp"

namespace edgellm::cli {

using namespace detail;
using mlx_backend::DenseAppend;
using mlx_backend::DenseCache;
using mlx_backend::DenseConfig;
using mlx_backend::MlxContext;
using mlx_backend::MlxModel;
using mlx_backend::MlxPast;
using mlx_backend::MlxStep;
using mlx_backend::StepInput;

namespace {

Error internal(std::string context) {
  return Error(StatusCode::internal_invariant, std::move(context));
}

mlx::core::Dtype backend_dtype(DType dtype) {
  switch (dtype) {
  case DType::float16:
    return mlx::core::float16;
  case DType::bfloat16:
    return mlx::core::bfloat16;
  case DType::float32:
    return mlx::core::float32;
  case DType::uint32:
    return mlx::core::uint32;
  }
  return mlx::core::float32;
}

class ReservedPeakGuard {
public:
  ReservedPeakGuard(LocalBudget &budget, MemoryEstimate estimate)
      : budget_(&budget), estimate_(estimate) {}
  ReservedPeakGuard(const ReservedPeakGuard &) = delete;
  ReservedPeakGuard &operator=(const ReservedPeakGuard &) = delete;
  ~ReservedPeakGuard() { release(); }
  void release() noexcept {
    if (budget_ != nullptr) {
      budget_->commit(estimate_);
      budget_ = nullptr;
    }
  }

private:
  LocalBudget *budget_;
  MemoryEstimate estimate_;
};

class RetainedResidentCharge {
public:
  RetainedResidentCharge() = default;
  RetainedResidentCharge(LocalBudget &budget, MemoryEstimate estimate)
      : budget_(&budget), estimate_(estimate) {}
  RetainedResidentCharge(const RetainedResidentCharge &) = delete;
  RetainedResidentCharge &operator=(const RetainedResidentCharge &) = delete;
  RetainedResidentCharge(RetainedResidentCharge &&other) noexcept
      : budget_(std::exchange(other.budget_, nullptr)),
        estimate_(other.estimate_) {}
  RetainedResidentCharge &operator=(RetainedResidentCharge &&other) noexcept {
    if (this != &other) {
      release_now();
      budget_ = std::exchange(other.budget_, nullptr);
      estimate_ = other.estimate_;
    }
    return *this;
  }
  ~RetainedResidentCharge() { release_now(); }

  void release_now() noexcept {
    if (budget_ != nullptr) {
      budget_->release(estimate_);
      budget_ = nullptr;
    }
  }

private:
  LocalBudget *budget_ = nullptr;
  MemoryEstimate estimate_{};
};

std::pair<std::string, std::string> cache_kv_digests(const DenseCache &cache,
                                                     std::size_t layers) {
  if (cache.committed_kv() == 0) {
    Sha256 empty;
    const std::string digest = hex_encode(empty.finish());
    return {digest, digest};
  }
  const std::vector<mlx::core::array> k_slices = cache.committed_k();
  const std::vector<mlx::core::array> v_slices = cache.committed_v();
  if (k_slices.size() != layers || v_slices.size() != layers) {
    return {"invalid-k-layers", "invalid-v-layers"};
  }
  try {
    std::vector<mlx::core::array> roots;
    roots.reserve(layers * 2);
    for (std::size_t layer = 0; layer < layers; ++layer) {
      roots.push_back(mlx::core::astype(k_slices[layer], mlx::core::float32));
      roots.push_back(mlx::core::astype(v_slices[layer], mlx::core::float32));
    }
    mlx::core::eval(roots);
    mlx::core::synchronize();
    Sha256 k_hasher;
    Sha256 v_hasher;
    for (std::size_t layer = 0; layer < layers; ++layer) {
      const mlx::core::array &k = roots[layer * 2];
      const mlx::core::array &v = roots[layer * 2 + 1];
      const float *k_data = k.data<float>();
      const float *v_data = v.data<float>();
      k_hasher.update(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(k_data),
          k.size() * sizeof(float)));
      v_hasher.update(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(v_data),
          v.size() * sizeof(float)));
    }
    return {hex_encode(k_hasher.finish()), hex_encode(v_hasher.finish())};
  } catch (const std::exception &) {
    return {"cache-digest-error", "cache-digest-error"};
  }
}

Status validate_profile(const LocalRecipe &recipe,
                        std::span<const TokenId> prompt,
                        std::uint32_t max_new_tokens,
                        std::uint32_t prefill_chunk_size) {
  if (recipe.tiny) {
    return fail<void>(unsupported("generation: verified Qwen recipe required"));
  }
  const ModelSpec &spec = recipe.spec;
  DType expected_scales = DType::float16;
  if (spec.architecture == Architecture::qwen2) {
    if (spec.vocab_size != 151936 || spec.hidden_size != 1536 ||
        spec.num_hidden_layers != 28 || spec.num_attention_heads != 12 ||
        spec.num_key_value_heads != 2 || spec.head_dim != 128 ||
        spec.intermediate_size != 8960 || !spec.attention_bias ||
        spec.qk_norm || !spec.tie_word_embeddings ||
        spec.max_position_embeddings < kQwen25QualificationCap) {
      return fail<void>(
          unsupported("model: unsupported Qwen2.5 execution profile"));
    }
    expected_scales = DType::float16;
  } else if (spec.architecture == Architecture::qwen3) {
    if (spec.vocab_size != 151936 || spec.hidden_size != 2560 ||
        spec.num_hidden_layers != 36 || spec.num_attention_heads != 32 ||
        spec.num_key_value_heads != 8 || spec.head_dim != 128 ||
        spec.intermediate_size != 9728 || spec.attention_bias ||
        !spec.qk_norm || !spec.tie_word_embeddings ||
        spec.max_position_embeddings < kQwen3QualificationCap) {
      return fail<void>(
          unsupported("model: unsupported Qwen3 execution profile"));
    }
    expected_scales = DType::bfloat16;
  } else {
    return fail<void>(unsupported("model: unsupported architecture"));
  }
  if (spec.quantization.mode != QuantMode::affine ||
      spec.quantization.bits != 4 || spec.quantization.group_size != 64 ||
      spec.quantization.pack_order != PackOrder::low_nibble_first ||
      spec.quantization.word_dtype != DType::uint32 ||
      spec.quantization.scales_dtype != expected_scales ||
      spec.quantization.biases_dtype != expected_scales) {
    return fail<void>(
        unsupported("model: unsupported Qwen quantization profile"));
  }
  for (const TokenId token : prompt) {
    if (token < 0 || static_cast<std::uint64_t>(token) >= spec.vocab_size) {
      return fail<void>(invalid("generation: token id out of vocabulary"));
    }
  }
  if (prompt.empty()) {
    return fail<void>(invalid("generation: prompt must not be empty"));
  }
  if (prompt.size() > kQwen25QualificationCap) {
    return fail<void>(
        invalid("generation: prompt exceeds the qualification context limit"));
  }
  if (max_new_tokens > 0 && static_cast<std::uint64_t>(max_new_tokens) - 1 >
                                kQwen25QualificationCap - prompt.size()) {
    return fail<void>(invalid(
        "generation: prompt plus output exceeds the qualification context "
        "limit"));
  }
  // Only full prefill and the advertised chunk envelopes are supported. The
  // short-chunk schedules below this envelope exhibit an MLX SDPA precision
  // cliff; reject them explicitly instead of silently using full prefill.
  if (prefill_chunk_size != 0 && prefill_chunk_size < prompt.size()) {
    const std::size_t chunk = prefill_chunk_size;
    const std::size_t chunks = (prompt.size() + chunk - 1) / chunk;
    const std::size_t last =
        prompt.size() % chunk == 0 ? chunk : prompt.size() % chunk;
    const bool small_prompt = prompt.size() <= 8 && chunks <= 4;
    const bool advertised = chunks <= 4 && chunk >= 32 && last >= 32;
    if (!small_prompt && !advertised) {
      return fail<void>(
          unsupported("generation: unsupported prefill chunk schedule"));
    }
  }
  return ok();
}

Status check_array(const mlx::core::array &array, mlx::core::Dtype dtype,
                   std::initializer_list<int> shape, const std::string &label) {
  if (array.dtype() != dtype) {
    return fail<void>(
        internal("model: " + label + ": unexpected tensor dtype"));
  }
  const mlx::core::Shape &actual = array.shape();
  if (actual.size() != shape.size()) {
    return fail<void>(internal("model: " + label + ": unexpected tensor rank"));
  }
  std::size_t index = 0;
  for (const int dimension : shape) {
    if (actual[index] != dimension) {
      return fail<void>(
          internal("model: " + label + ": unexpected tensor shape"));
    }
    ++index;
  }
  return ok();
}

Status validate_model(const MlxModel &model, const MlxWeights &weights) {
  const ModelSpec &spec = model.spec;
  const mlx::core::Dtype weight_dtype =
      backend_dtype(spec.quantization.scales_dtype);
  const int hidden = static_cast<int>(spec.hidden_size);
  const int attention_width =
      static_cast<int>(spec.num_attention_heads * spec.head_dim);
  const int kv_width =
      static_cast<int>(spec.num_key_value_heads * spec.head_dim);
  const int packed_hidden =
      static_cast<int>(spec.hidden_size * spec.quantization.bits / 32);
  const int packed_attention =
      static_cast<int>(attention_width * spec.quantization.bits / 32);
  const int packed_intermediate =
      static_cast<int>(spec.intermediate_size * spec.quantization.bits / 32);
  const int hidden_groups =
      static_cast<int>(spec.hidden_size / spec.quantization.group_size);
  const int attention_groups =
      static_cast<int>(attention_width / spec.quantization.group_size);
  const int intermediate_groups =
      static_cast<int>(spec.intermediate_size / spec.quantization.group_size);

  if (auto status = check_array(model.embedding, weight_dtype,
                                {static_cast<int>(spec.vocab_size), hidden},
                                "model.embed_tokens");
      !status) {
    return status;
  }
  if (auto status = check_array(model.final_norm_w, weight_dtype, {hidden},
                                "model.norm.weight");
      !status) {
    return status;
  }
  const mlx::core::array *embedding = weights.find("model.embed_tokens.weight");
  const mlx::core::array *lm_head = weights.find("lm_head.weight");
  if (embedding == nullptr || lm_head == nullptr || lm_head != embedding) {
    return fail<void>(
        internal("model: tied lm_head.weight does not resolve to embedding"));
  }
  if (!model.lm_head_weight.has_value() || !model.lm_head_scales.has_value() ||
      !model.lm_head_biases.has_value()) {
    return fail<void>(
        internal("model: tied packed embedding projection is missing"));
  }
  if (auto status = check_array(
          *model.lm_head_weight, mlx::core::uint32,
          {static_cast<int>(spec.vocab_size), packed_hidden}, "lm_head.weight");
      !status) {
    return status;
  }
  if (auto status = check_array(
          *model.lm_head_scales, weight_dtype,
          {static_cast<int>(spec.vocab_size), hidden_groups}, "lm_head.scales");
      !status) {
    return status;
  }
  if (auto status = check_array(
          *model.lm_head_biases, weight_dtype,
          {static_cast<int>(spec.vocab_size), hidden_groups}, "lm_head.biases");
      !status) {
    return status;
  }
  if (model.layers.size() != spec.num_hidden_layers) {
    return fail<void>(internal("model: unexpected layer count"));
  }
  for (std::size_t layer_index = 0; layer_index < model.layers.size();
       ++layer_index) {
    const std::string prefix = "layers." + std::to_string(layer_index) + ".";
    const MlxModel::Layer &layer = model.layers[layer_index];
    auto check_linear = [&](const std::string &name,
                            const mlx_backend::QuantizedLinear &linear,
                            int rows, int packed_cols, int groups) -> Status {
      if (auto status =
              check_array(linear.weight, mlx::core::uint32, {rows, packed_cols},
                          prefix + name + ".weight");
          !status) {
        return status;
      }
      if (auto status = check_array(linear.scales, weight_dtype, {rows, groups},
                                    prefix + name + ".scales");
          !status) {
        return status;
      }
      return check_array(linear.biases, weight_dtype, {rows, groups},
                         prefix + name + ".biases");
    };
    if (auto status = check_array(layer.attn_norm_w, weight_dtype, {hidden},
                                  prefix + "attn_norm");
        !status) {
      return status;
    }
    if (auto status = check_array(layer.ffn_norm_w, weight_dtype, {hidden},
                                  prefix + "ffn_norm");
        !status) {
      return status;
    }
    if (spec.qk_norm) {
      if (!layer.q_norm_w.has_value() || !layer.k_norm_w.has_value()) {
        return fail<void>(internal("model: Q/K norms are required"));
      }
      if (auto status =
              check_array(*layer.q_norm_w, weight_dtype,
                          {static_cast<int>(spec.head_dim)}, prefix + "q_norm");
          !status) {
        return status;
      }
      if (auto status =
              check_array(*layer.k_norm_w, weight_dtype,
                          {static_cast<int>(spec.head_dim)}, prefix + "k_norm");
          !status) {
        return status;
      }
    } else if (layer.q_norm_w.has_value() || layer.k_norm_w.has_value()) {
      return fail<void>(internal("model: unexpected Q/K norms"));
    }
    if (spec.attention_bias) {
      if (!layer.q_bias.has_value() || !layer.k_bias.has_value() ||
          !layer.v_bias.has_value()) {
        return fail<void>(internal("model: Q/K/V biases are required"));
      }
      if (auto status = check_array(*layer.q_bias, weight_dtype,
                                    {attention_width}, prefix + "q_bias");
          !status) {
        return status;
      }
      if (auto status = check_array(*layer.k_bias, weight_dtype, {kv_width},
                                    prefix + "k_bias");
          !status) {
        return status;
      }
      if (auto status = check_array(*layer.v_bias, weight_dtype, {kv_width},
                                    prefix + "v_bias");
          !status) {
        return status;
      }
    } else if (layer.q_bias.has_value() || layer.k_bias.has_value() ||
               layer.v_bias.has_value()) {
      return fail<void>(internal("model: unexpected Q/K/V biases"));
    }
    if (auto status = check_linear("q_proj", layer.q_proj, attention_width,
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("k_proj", layer.k_proj, kv_width,
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("v_proj", layer.v_proj, kv_width,
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("o_proj", layer.o_proj, hidden,
                                   packed_attention, attention_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("gate_proj", layer.gate_proj,
                                   static_cast<int>(spec.intermediate_size),
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("up_proj", layer.up_proj,
                                   static_cast<int>(spec.intermediate_size),
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("down_proj", layer.down_proj, hidden,
                                   packed_intermediate, intermediate_groups);
        !status) {
      return status;
    }
  }
  return ok();
}

Result<TokenId> sample_logits(const mlx::core::array &logits,
                              std::uint32_t vocab_size,
                              const SamplingOptions &sampling,
                              RequestRng &rng) {
  if (logits.shape().size() != 2 || logits.shape()[0] != 1 ||
      static_cast<std::uint32_t>(logits.shape()[1]) != vocab_size) {
    return fail<TokenId>(
        internal("generation: unexpected selected logits shape"));
  }
  mlx::core::array readback =
      logits.dtype() == mlx::core::float32
          ? ::mlx::core::contiguous(logits)
          : ::mlx::core::astype(logits, mlx::core::float32);
  ::mlx::core::eval(readback);
  ::mlx::core::synchronize();
  std::vector<float> row(vocab_size);
  const float *data = readback.data<float>();
  std::copy_n(data, row.size(), row.begin());
  return sample(row, sampling, rng);
}

} // namespace

Status validate_qwen_model(const mlx_backend::MlxModel &model,
                           const MlxWeights &weights) {
  return validate_model(model, weights);
}

Status validate_qwen25_model(const mlx_backend::MlxModel &model,
                             const MlxWeights &weights) {
  return validate_model(model, weights);
}

Result<GenerationRun>
run_qwen_generation(const ModelRoot &root, const LocalRecipe &recipe,
                    const QwenTokenizer *verified_tokenizer,
                    std::span<const TokenId> prompt, GenerationOptions options,
                    std::ostream &out,
                    const std::function<bool()> &is_cancelled,
                    const QwenGenerationObserver *observer) {
  (void)root;
  if (auto status = validate_profile(recipe, prompt, options.max_new_tokens,
                                     options.prefill_chunk_size);
      !status) {
    return fail<GenerationRun>(status.error());
  }
  if ((options.render_text || !options.stop_strings.empty()) &&
      verified_tokenizer == nullptr) {
    return fail<GenerationRun>(invalid(
        "generation: verified tokenizer required for text or stop output"));
  }
  if (observer != nullptr && observer->on_input_ids) {
    observer->on_input_ids(prompt);
  }

  PieceDecoder decode;
  if (verified_tokenizer != nullptr) {
    decode = [verified_tokenizer](TokenId token) {
      return verified_tokenizer->decode_piece(token);
    };
  }
  auto renderer_result = OutputRenderer::create(
      out, options.render_text, options.stop_strings, std::move(decode),
      RenderPolicy::qwen_locked_detokenizer);
  if (!renderer_result) {
    return fail<GenerationRun>(renderer_result.error());
  }
  OutputRenderer renderer = std::move(renderer_result.value());

  LocalBudget budget(options.budget_bytes);
  auto notify_budget = [&]() {
    if (observer != nullptr && observer->on_budget) {
      observer->on_budget(
          budget.charged_resident_bytes(), budget.reserved_peak_bytes(),
          budget.peak_charge_bytes(), budget.application_limit());
    }
  };
  auto fail_run = [&](Error error) -> Result<GenerationRun> {
    notify_budget();
    return fail<GenerationRun>(error);
  };

  std::optional<RetainedResidentCharge> embedding_charge;
  auto weights_result = load_weights(recipe.checkpoint, budget);
  if (!weights_result) {
    return fail_run(weights_result.error());
  }
  MlxWeights weights = std::move(weights_result.value());
  notify_budget();
  auto model_result = edgellm::mlx_backend::bind_model(recipe.spec, weights);
  if (!model_result) {
    return fail_run(model_result.error());
  }
  MlxModel model = std::move(model_result.value());
  if (auto status = validate_model(model, weights); !status) {
    return fail_run(status.error());
  }
  auto embedding_bytes =
      checked_mul(static_cast<std::uint64_t>(model.spec.vocab_size),
                  static_cast<std::uint64_t>(model.spec.hidden_size),
                  "generation embedding table");
  if (embedding_bytes) {
    embedding_bytes =
        checked_mul(embedding_bytes.value(),
                    dtype_size(model.spec.quantization.scales_dtype),
                    "generation embedding table");
  }
  if (!embedding_bytes) {
    return fail_run(embedding_bytes.error());
  }
  const MemoryEstimate embedding_estimate{embedding_bytes.value(), 0, 0, 0};
  if (auto reserved = budget.reserve(embedding_estimate); !reserved) {
    return fail_run(reserved.error());
  }
  budget.commit(embedding_estimate);
  embedding_charge.emplace(budget, embedding_estimate);
  notify_budget();
  try {
    mlx::core::eval(model.embedding);
    mlx::core::synchronize();
  } catch (const std::bad_alloc &) {
    return fail_run(Error(StatusCode::resource_exhausted,
                          "generation: cannot materialize embedding table"));
  } catch (const std::runtime_error &error) {
    return fail_run(Error(StatusCode::internal_invariant,
                          std::string("generation: embedding "
                                      "materialization failed: ") +
                              error.what()));
  }
  if (observer != nullptr && observer->on_model_loaded) {
    observer->on_model_loaded(model.spec, "apple-mlx");
  }

  DenseConfig cache_config;
  cache_config.max_context = kQwen25QualificationCap;
  cache_config.initial_capacity = static_cast<std::uint32_t>(
      std::min<std::size_t>(prompt.size(), kQwen25QualificationCap));
  cache_config.num_layers = model.spec.num_hidden_layers;
  cache_config.heads_kv = model.spec.num_key_value_heads;
  cache_config.head_dim = model.spec.head_dim;
  cache_config.kv_dtype = model.spec.quantization.scales_dtype;
  cache_config.growth_factor = 2.0;
  auto cache_result = DenseCache::create(cache_config, budget);
  if (!cache_result) {
    return fail_run(cache_result.error());
  }
  DenseCache cache = std::move(cache_result.value());
  notify_budget();
  auto notify_cache_snapshot = [&]() {
    if (observer == nullptr || !observer->on_cache_snapshot) {
      return;
    }
    const auto digests = cache_kv_digests(cache, model.layers.size());
    observer->on_cache_snapshot(
        cache.committed_kv(), cache.capacity(), budget.charged_resident_bytes(),
        budget.reserved_peak_bytes(), budget.peak_charge_bytes(), digests.first,
        digests.second);
  };

  const ModelSpec &spec = model.spec;
  std::vector<TokenId> prompt_tokens(prompt.begin(), prompt.end());
  auto sequence_result = Sequence::from_prompt(std::move(prompt_tokens));
  if (!sequence_result) {
    return fail_run(sequence_result.error());
  }
  Sequence sequence = std::move(sequence_result.value());
  if (auto reserved = sequence.reserve_generated(options.max_new_tokens);
      !reserved) {
    return fail_run(reserved.error());
  }

  MlxContext ctx;
  RequestRng rng(options.seed);
  GenerationRun run;

  struct StepOutcome {
    bool cancelled = false;
    bool has_token = false;
    TokenId token = 0;
  };

  auto process_step = [&](std::span<const TokenId> ids,
                          bool frontier) -> Result<StepOutcome> {
    if (is_cancelled()) {
      return ok(StepOutcome{/*cancelled=*/true, false, 0});
    }
    const std::uint32_t query_count = static_cast<std::uint32_t>(ids.size());
    const std::uint32_t prior_kv = cache.committed_kv();
    auto append_result =
        mlx_backend::reserve_append(cache, prior_kv, query_count, budget);
    if (!append_result) {
      return fail<StepOutcome>(append_result.error());
    }
    DenseAppend append = std::move(append_result.value());
    notify_budget();

    // The frontier logits output plus its float32 readback and host row are
    // transient scratch counted while the append reservation is still held.
    MemoryEstimate scratch;
    if (frontier) {
      auto scratch_bytes =
          checked_mul(static_cast<std::uint64_t>(spec.vocab_size), 10ull,
                      "generation logits scratch");
      if (!scratch_bytes) {
        append.abort();
        return fail<StepOutcome>(scratch_bytes.error());
      }
      scratch.extra_peak_temp_bytes = scratch_bytes.value();
      if (auto reserved = budget.reserve(scratch); !reserved) {
        append.abort();
        return fail<StepOutcome>(reserved.error());
      }
      notify_budget();
    }
    ReservedPeakGuard scratch_guard(budget, scratch);

    MlxPast past;
    past.prior_kv = prior_kv;
    if (prior_kv > 0) {
      past.k = cache.committed_k();
      past.v = cache.committed_v();
    }
    StepInput input;
    input.token_ids.assign(ids.begin(), ids.end());
    input.prior_kv = prior_kv;
    if (frontier) {
      input.selected_rows = {query_count - 1};
    }
    auto step_result =
        mlx_backend::forward_dense_incremental(model, past, input);
    if (!step_result) {
      append.abort();
      return fail<StepOutcome>(step_result.error());
    }
    ++run.forward_calls;
    MlxStep step = std::move(step_result.value());
    if (step.k_roots.size() != model.layers.size() ||
        step.v_roots.size() != model.layers.size()) {
      append.abort();
      return fail<StepOutcome>(
          internal("generation: unexpected candidate layer count"));
    }
    if (frontier != step.logits.has_value()) {
      append.abort();
      return fail<StepOutcome>(
          internal("generation: logits requested at the wrong frontier"));
    }
    if (observer != nullptr && observer->on_forward) {
      observer->on_forward(prior_kv, query_count, frontier);
    }
    append.attach_candidates(step.k_roots, step.v_roots);
    std::vector<mlx::core::array> roots = step.k_roots;
    roots.insert(roots.end(), step.v_roots.begin(), step.v_roots.end());
    if (step.logits.has_value()) {
      roots.push_back(*step.logits);
    }
    ctx.submit(roots);
    ctx.synchronize();
    if (!MlxContext::available(roots)) {
      append.abort();
      return fail<StepOutcome>(
          internal("generation: forward roots did not materialize"));
    }
    if (observer != nullptr && observer->on_before_publish) {
      observer->on_before_publish(prior_kv, query_count);
    }
    if (is_cancelled()) {
      append.abort();
      return ok(StepOutcome{/*cancelled=*/true, false, 0});
    }
    StepOutcome outcome;
    if (frontier) {
      auto sampled =
          sample_logits(*step.logits, spec.vocab_size, options.sampling, rng);
      if (!sampled) {
        append.abort();
        return fail<StepOutcome>(sampled.error());
      }
      outcome.has_token = true;
      outcome.token = sampled.value();
      scratch_guard.release();
      sequence.append_generated(sampled.value());
      if (auto committed = mlx_backend::commit_step(
              sequence, std::move(append),
              CompletedStep{query_count, /*emitted_token=*/true,
                            /*terminal=*/false});
          !committed) {
        return fail<StepOutcome>(committed.error());
      }
    } else {
      scratch_guard.release();
      if (auto committed = mlx_backend::commit_step(
              sequence, std::move(append),
              CompletedStep{query_count, /*emitted_token=*/false,
                            /*terminal=*/false});
          !committed) {
        return fail<StepOutcome>(committed.error());
      }
    }
    const std::vector<mlx::core::Dtype> k_dtypes = cache.k_buffer_dtypes();
    const std::vector<mlx::core::Dtype> v_dtypes = cache.v_buffer_dtypes();
    if (k_dtypes.size() != model.layers.size() ||
        v_dtypes.size() != model.layers.size() ||
        !cache.all_buffers_available()) {
      return fail<StepOutcome>(
          internal("generation: cache buffers were not materialized"));
    }
    const mlx::core::Dtype expected_kv =
        backend_dtype(spec.quantization.scales_dtype);
    for (const mlx::core::Dtype dtype : k_dtypes) {
      if (dtype != expected_kv) {
        return fail<StepOutcome>(
            internal("generation: committed K cache dtype is wrong"));
      }
    }
    for (const mlx::core::Dtype dtype : v_dtypes) {
      if (dtype != expected_kv) {
        return fail<StepOutcome>(
            internal("generation: committed V cache dtype is wrong"));
      }
    }
    if (observer != nullptr && observer->on_commit) {
      observer->on_commit(cache.committed_kv(), cache.capacity(),
                          spec.quantization.scales_dtype, model.layers.size());
    }
    notify_budget();
    notify_cache_snapshot();
    return ok(outcome);
  };

  FinishReason reason = FinishReason::max_tokens;
  bool finished = false;

  if (options.max_new_tokens == 0) {
    finished = true;
  } else {
    const std::size_t configured_chunk = options.prefill_chunk_size == 0
                                             ? prompt.size()
                                             : options.prefill_chunk_size;
    const std::size_t chunk_size = std::max<std::size_t>(1, configured_chunk);
    std::size_t offset = 0;
    while (offset < prompt.size() && !finished) {
      const std::size_t take = std::min(chunk_size, prompt.size() - offset);
      const bool frontier = offset + take == prompt.size();
      auto outcome = process_step(prompt.subspan(offset, take), frontier);
      if (!outcome) {
        notify_cache_snapshot();
        return fail_run(outcome.error());
      }
      if (outcome.value().cancelled) {
        reason = FinishReason::cancelled;
        break;
      }
      offset += take;
      if (!frontier) {
        continue;
      }
      const TokenId token = outcome.value().token;
      run.generated_ids.push_back(token);
      const bool is_eos = spec.special_tokens.eos.has_value() &&
                          token == spec.special_tokens.eos.value();
      if (is_eos) {
        if (auto hidden = renderer.emit_hidden_text(token); !hidden) {
          notify_cache_snapshot();
          return fail_run(hidden.error());
        }
        reason = FinishReason::eos;
        finished = true;
        break;
      }
      auto emitted = renderer.emit(token);
      if (!emitted) {
        notify_cache_snapshot();
        return fail_run(emitted.error());
      }
      if (emitted.value()) {
        reason = FinishReason::stop;
        finished = true;
        break;
      }
      if (run.generated_ids.size() >= options.max_new_tokens) {
        reason = FinishReason::max_tokens;
        finished = true;
        break;
      }
    }

    while (!finished && run.generated_ids.size() < options.max_new_tokens &&
           !run.generated_ids.empty()) {
      const TokenId previous = run.generated_ids.back();
      const std::array<TokenId, 1> step_ids{previous};
      auto outcome = process_step(step_ids, /*frontier=*/true);
      if (!outcome) {
        notify_cache_snapshot();
        return fail_run(outcome.error());
      }
      if (outcome.value().cancelled) {
        reason = FinishReason::cancelled;
        break;
      }
      const TokenId token = outcome.value().token;
      run.generated_ids.push_back(token);
      const bool is_eos = spec.special_tokens.eos.has_value() &&
                          token == spec.special_tokens.eos.value();
      if (is_eos) {
        if (auto hidden = renderer.emit_hidden_text(token); !hidden) {
          notify_cache_snapshot();
          return fail_run(hidden.error());
        }
        reason = FinishReason::eos;
        finished = true;
        break;
      }
      auto emitted = renderer.emit(token);
      if (!emitted) {
        notify_cache_snapshot();
        return fail_run(emitted.error());
      }
      if (emitted.value()) {
        reason = FinishReason::stop;
        finished = true;
        break;
      }
      if (run.generated_ids.size() >= options.max_new_tokens) {
        reason = FinishReason::max_tokens;
        finished = true;
        break;
      }
    }
  }

  auto rendered_tail = renderer.finish();
  if (!rendered_tail) {
    notify_cache_snapshot();
    return fail_run(rendered_tail.error());
  }
  if (rendered_tail.value() && reason != FinishReason::cancelled) {
    reason = FinishReason::stop;
  }
  run.reason = reason;
  run.committed_kv = cache.committed_kv();
  run.cache_capacity = cache.capacity();
  run.peak_ledger_bytes = budget.peak_charge_bytes();
  run.final_ledger_resident_bytes = budget.charged_resident_bytes();
  notify_cache_snapshot();
  if (observer != nullptr && observer->on_terminal) {
    observer->on_terminal(run.reason, run.generated_ids);
  }
  notify_budget();
  (void)finished;
  return ok(std::move(run));
}

} // namespace edgellm::cli
