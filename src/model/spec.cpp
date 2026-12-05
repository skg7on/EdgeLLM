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

#include "model/spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/registry.hpp"
#include "model/sha256.hpp"

namespace edgellm {
namespace {

Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

Error unsupported(std::string context) {
  return Error(StatusCode::unsupported_capability, std::move(context));
}

Error exhausted(std::string context) {
  return Error(StatusCode::resource_exhausted, std::move(context));
}

Result<std::uint64_t> checked_mul(std::uint64_t left, std::uint64_t right,
                                  std::string_view what) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return fail<std::uint64_t>(
        exhausted(std::string(what) + ": size overflow"));
  }
  return ok(left * right);
}

Result<std::uint64_t> checked_add(std::uint64_t left, std::uint64_t right,
                                  std::string_view what) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    return fail<std::uint64_t>(
        exhausted(std::string(what) + ": size overflow"));
  }
  return ok(left + right);
}

const Json *member(const Json &object, std::string_view name) {
  if (!object.is_object()) {
    return nullptr;
  }
  const auto it = object.find(std::string(name));
  return it == object.end() ? nullptr : &*it;
}

Result<std::string> read_string(const Json &object, std::string_view name,
                                const std::string &path) {
  const Json *value = member(object, name);
  if (value == nullptr) {
    return fail<std::string>(invalid(path + ": missing required field"));
  }
  if (!value->is_string()) {
    return fail<std::string>(invalid(path + ": expected a string"));
  }
  return ok(value->get<std::string>());
}

Result<std::string> read_optional_string(const Json &object,
                                         std::string_view name,
                                         const std::string &path,
                                         std::string_view fallback) {
  const Json *value = member(object, name);
  if (value == nullptr) {
    return ok(std::string(fallback));
  }
  if (!value->is_string()) {
    return fail<std::string>(invalid(path + ": expected a string"));
  }
  return ok(value->get<std::string>());
}

Result<bool> read_bool(const Json &object, std::string_view name,
                       const std::string &path) {
  const Json *value = member(object, name);
  if (value == nullptr) {
    return fail<bool>(invalid(path + ": missing required field"));
  }
  if (!value->is_boolean()) {
    return fail<bool>(invalid(path + ": expected a boolean"));
  }
  return ok(value->get<bool>());
}

Result<double> read_number(const Json &object, std::string_view name,
                           const std::string &path) {
  const Json *value = member(object, name);
  if (value == nullptr) {
    return fail<double>(invalid(path + ": missing required field"));
  }
  if (!value->is_number()) {
    return fail<double>(invalid(path + ": expected a number"));
  }
  const double number = value->get<double>();
  if (!std::isfinite(number)) {
    return fail<double>(invalid(path + ": expected a finite number"));
  }
  return ok(number);
}

// Accepts a JSON integer stored as either a signed or an unsigned value. A
// negative value is an invalid recipe; a value above UINT32_MAX is rejected
// with resource_exhausted before narrowing.
Result<std::uint32_t> read_u32(const Json &object, std::string_view name,
                               const std::string &path) {
  const Json *value = member(object, name);
  if (value == nullptr) {
    return fail<std::uint32_t>(invalid(path + ": missing required field"));
  }
  std::uint64_t raw = 0;
  if (value->is_number_unsigned()) {
    raw = value->get<std::uint64_t>();
  } else if (value->is_number_integer()) {
    const std::int64_t signed_value = value->get<std::int64_t>();
    if (signed_value < 0) {
      return fail<std::uint32_t>(
          invalid(path + ": must be a non-negative integer"));
    }
    raw = static_cast<std::uint64_t>(signed_value);
  } else {
    return fail<std::uint32_t>(
        invalid(path + ": expected an unsigned integer"));
  }
  if (raw > std::numeric_limits<std::uint32_t>::max()) {
    return fail<std::uint32_t>(exhausted(path + ": exceeds 32 bits"));
  }
  return ok(static_cast<std::uint32_t>(raw));
}

Result<std::uint32_t> read_bounded_u32(const Json &object,
                                       std::string_view name,
                                       const std::string &path,
                                       std::uint32_t limit) {
  auto raw = read_u32(object, name, path);
  if (!raw) {
    return fail<std::uint32_t>(raw.error());
  }
  if (raw.value() == 0) {
    return fail<std::uint32_t>(invalid(path + ": must be positive"));
  }
  if (raw.value() > limit) {
    return fail<std::uint32_t>(
        exhausted(path + ": exceeds the configured limit"));
  }
  return raw;
}

Status assign_u32(const Json &object, std::string_view name,
                  const std::string &path, std::uint32_t limit,
                  std::uint32_t &out) {
  auto value = read_bounded_u32(object, name, path, limit);
  if (!value) {
    return fail<void>(value.error());
  }
  out = value.value();
  return ok();
}

Status assign_bool(const Json &object, std::string_view name,
                   const std::string &path, bool &out) {
  auto value = read_bool(object, name, path);
  if (!value) {
    return fail<void>(value.error());
  }
  out = value.value();
  return ok();
}

Status assign_number(const Json &object, std::string_view name,
                     const std::string &path, double &out) {
  auto value = read_number(object, name, path);
  if (!value) {
    return fail<void>(value.error());
  }
  out = value.value();
  return ok();
}

Status require_value(const std::string &value, std::string_view expected,
                     const std::string &path) {
  if (value != expected) {
    return fail<void>(unsupported(path + ": unsupported value '" + value +
                                  "', expected '" + std::string(expected) +
                                  "'"));
  }
  return ok();
}

std::optional<DType> dtype_from_text(std::string_view text) {
  if (text == "float32")
    return DType::float32;
  if (text == "float16")
    return DType::float16;
  if (text == "bfloat16")
    return DType::bfloat16;
  if (text == "uint32")
    return DType::uint32;
  return std::nullopt;
}

bool is_float_dtype(DType dtype) { return dtype != DType::uint32; }

std::uint64_t dtype_size(DType dtype) {
  switch (dtype) {
  case DType::float32:
    return 4;
  case DType::float16:
    return 2;
  case DType::bfloat16:
    return 2;
  case DType::uint32:
    return 4;
  }
  return 0;
}

Status assign_quantization_dtype(const Json &object, std::string_view name,
                                 const std::string &path, DType &out) {
  const Json *value = member(object, name);
  if (value == nullptr) {
    return ok();
  }
  if (!value->is_string()) {
    return fail<void>(invalid(path + ": expected a string"));
  }
  const std::string text = value->get<std::string>();
  const auto dtype = dtype_from_text(text);
  if (!dtype.has_value() || !is_float_dtype(*dtype)) {
    return fail<void>(unsupported(path + ": unsupported dtype '" + text + "'"));
  }
  out = *dtype;
  return ok();
}

Result<TokenId> read_token_id(const Json &value, const std::string &path,
                              std::uint32_t vocab_size) {
  if (!value.is_number_integer()) {
    return fail<TokenId>(invalid(path + ": expected an integer id"));
  }
  std::int64_t raw = 0;
  if (value.is_number_unsigned()) {
    const std::uint64_t unsigned_raw = value.get<std::uint64_t>();
    if (unsigned_raw >
        static_cast<std::uint64_t>(std::numeric_limits<TokenId>::max())) {
      return fail<TokenId>(invalid(path + ": id must be in [0, vocab_size)"));
    }
    raw = static_cast<std::int64_t>(unsigned_raw);
  } else {
    raw = value.get<std::int64_t>();
  }
  if (raw < 0 || raw >= static_cast<std::int64_t>(vocab_size)) {
    return fail<TokenId>(invalid(path + ": id must be in [0, vocab_size)"));
  }
  return ok(static_cast<TokenId>(raw));
}

Status parse_tokenizer(const Json &root, std::uint32_t vocab_size,
                       SpecialTokenIds &tokens) {
  const Json *tokenizer = member(root, "tokenizer");
  if (tokenizer == nullptr) {
    return ok();
  }
  if (!tokenizer->is_object()) {
    return fail<void>(invalid("tokenizer: expected an object"));
  }
  const Json *special = member(*tokenizer, "special_tokens");
  if (special != nullptr) {
    if (!special->is_object()) {
      return fail<void>(
          invalid("tokenizer.special_tokens: expected an object"));
    }
    struct Slot {
      const char *name;
      std::optional<TokenId> *value;
    };
    Slot slots[] = {{"bos", &tokens.bos},
                    {"eos", &tokens.eos},
                    {"pad", &tokens.pad},
                    {"unk", &tokens.unk}};
    for (const Slot &slot : slots) {
      const Json *entry = member(*special, slot.name);
      if (entry == nullptr || entry->is_null()) {
        continue;
      }
      if (!entry->is_object()) {
        return fail<void>(invalid("tokenizer.special_tokens." +
                                  std::string(slot.name) +
                                  ": expected an object"));
      }
      const Json *id = member(*entry, "id");
      if (id == nullptr) {
        return fail<void>(invalid("tokenizer.special_tokens." +
                                  std::string(slot.name) +
                                  ".id: missing required field"));
      }
      auto parsed = read_token_id(
          *id, "tokenizer.special_tokens." + std::string(slot.name),
          vocab_size);
      if (!parsed) {
        return fail<void>(parsed.error());
      }
      *slot.value = parsed.value();
    }
  }
  struct ConfigSlot {
    const char *name;
    std::optional<TokenId> *value;
  };
  ConfigSlot config_slots[] = {{"config_bos_token_id", &tokens.config_bos},
                               {"config_eos_token_id", &tokens.config_eos}};
  for (const ConfigSlot &slot : config_slots) {
    const Json *value = member(*tokenizer, slot.name);
    if (value == nullptr || value->is_null()) {
      continue;
    }
    auto parsed = read_token_id(*value, "tokenizer." + std::string(slot.name),
                                vocab_size);
    if (!parsed) {
      return fail<void>(parsed.error());
    }
    *slot.value = parsed.value();
  }
  return ok();
}

class RequirementBuilder {
public:
  RequirementBuilder(const ModelSpec &spec, const Limits &limits)
      : spec_(spec), limits_(limits) {}

  Status add_quantized(const std::string &name, std::uint64_t rows,
                       std::uint64_t cols) {
    const std::uint32_t group_size = spec_.quantization.group_size;
    if (cols % group_size != 0) {
      return fail<void>(invalid("quantization.group_size: input width " +
                                std::to_string(cols) + " of " + name +
                                " is not divisible by group_size " +
                                std::to_string(group_size)));
    }
    auto packed = checked_mul(cols, spec_.quantization.bits, name);
    if (!packed) {
      return fail<void>(packed.error());
    }
    const std::uint64_t packed_cols = packed.value() / 32;
    const std::uint64_t groups = cols / group_size;

    TensorRequirement weight;
    weight.name = name;
    weight.role = TensorRole::packed_affine_weight;
    weight.dtype = spec_.quantization.word_dtype;
    weight.shape = {rows, packed_cols};
    weight.logical_shape = {rows, cols};
    weight.quantized = true;
    if (auto status = append(std::move(weight)); !status) {
      return status;
    }

    TensorRequirement scales;
    scales.name = parameter(name) + ".scales";
    scales.role = TensorRole::affine_scale;
    scales.dtype = spec_.quantization.scales_dtype;
    scales.shape = {rows, groups};
    if (auto status = append(std::move(scales)); !status) {
      return status;
    }

    TensorRequirement biases;
    biases.name = parameter(name) + ".biases";
    biases.role = TensorRole::affine_bias;
    biases.dtype = spec_.quantization.biases_dtype;
    biases.shape = {rows, groups};
    if (auto status = append(std::move(biases)); !status) {
      return status;
    }
    return ok();
  }

  Status add_dense(const std::string &name, std::vector<std::uint64_t> shape,
                   TensorRole role) {
    TensorRequirement requirement;
    requirement.name = name;
    requirement.role = role;
    requirement.shape = std::move(shape);
    requirement.quantized = false;
    return append(std::move(requirement));
  }

  std::vector<TensorRequirement> take() {
    std::sort(
        requirements_.begin(), requirements_.end(),
        [](const TensorRequirement &left, const TensorRequirement &right) {
          return left.name < right.name;
        });
    return std::move(requirements_);
  }

private:
  static std::string parameter(const std::string &weight_name) {
    constexpr std::string_view suffix = ".weight";
    return weight_name.substr(0, weight_name.size() - suffix.size());
  }

  Status append(TensorRequirement requirement) {
    if (auto status = check_size(requirement); !status) {
      return status;
    }
    auto next = checked_add(count_, 1, "required_tensors");
    if (!next) {
      return fail<void>(next.error());
    }
    count_ = next.value();
    if (count_ > limits_.max_inventory_entries) {
      return fail<void>(
          exhausted("required_tensors: exceeds max_inventory_entries"));
    }
    requirements_.push_back(std::move(requirement));
    return ok();
  }

  Status check_size(const TensorRequirement &requirement) const {
    std::uint64_t elements = 1;
    for (const std::uint64_t dimension : requirement.shape) {
      auto next = checked_mul(elements, dimension, requirement.name);
      if (!next) {
        return fail<void>(next.error());
      }
      elements = next.value();
    }
    // A dense requirement gets its concrete float dtype at inventory
    // validation time; reserve the widest supported element (float32).
    const std::uint64_t element_bytes =
        requirement.dtype.has_value() ? dtype_size(*requirement.dtype) : 4;
    auto bytes = checked_mul(elements, element_bytes, requirement.name);
    if (!bytes) {
      return fail<void>(bytes.error());
    }
    if (bytes.value() > limits_.max_tensor_bytes) {
      return fail<void>(
          exhausted(requirement.name + ": exceeds max_tensor_bytes"));
    }
    return ok();
  }

  const ModelSpec &spec_;
  const Limits &limits_;
  std::vector<TensorRequirement> requirements_;
  std::uint64_t count_ = 0;
};

Result<std::vector<TensorRequirement>>
derive_required_tensors(const ModelSpec &spec, const Limits &limits) {
  RequirementBuilder builder(spec, limits);
  std::optional<Error> error;
  const auto add_quantized = [&](const std::string &name, std::uint64_t rows,
                                 std::uint64_t cols) {
    if (error)
      return;
    auto status = builder.add_quantized(name, rows, cols);
    if (!status)
      error = status.error();
  };
  const auto add_dense = [&](const std::string &name,
                             std::vector<std::uint64_t> shape,
                             TensorRole role) {
    if (error)
      return;
    auto status = builder.add_dense(name, std::move(shape), role);
    if (!status)
      error = status.error();
  };

  auto attention_width = checked_mul(spec.num_attention_heads, spec.head_dim,
                                     "config.num_attention_heads");
  if (!attention_width) {
    return fail<std::vector<TensorRequirement>>(attention_width.error());
  }
  auto kv_width = checked_mul(spec.num_key_value_heads, spec.head_dim,
                              "config.num_key_value_heads");
  if (!kv_width) {
    return fail<std::vector<TensorRequirement>>(kv_width.error());
  }

  const std::uint64_t hidden = spec.hidden_size;
  const std::uint64_t intermediate = spec.intermediate_size;
  const std::uint64_t q_width = attention_width.value();
  const std::uint64_t kv = kv_width.value();

  add_quantized("model.embed_tokens.weight", spec.vocab_size, hidden);
  add_dense("model.norm.weight", {hidden}, TensorRole::norm_weight);
  for (std::uint32_t layer = 0; layer < spec.num_hidden_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    add_dense(prefix + ".input_layernorm.weight", {hidden},
              TensorRole::norm_weight);
    add_dense(prefix + ".post_attention_layernorm.weight", {hidden},
              TensorRole::norm_weight);
    add_quantized(prefix + ".self_attn.q_proj.weight", q_width, hidden);
    add_quantized(prefix + ".self_attn.k_proj.weight", kv, hidden);
    add_quantized(prefix + ".self_attn.v_proj.weight", kv, hidden);
    add_quantized(prefix + ".self_attn.o_proj.weight", hidden, q_width);
    if (spec.qk_norm) {
      add_dense(prefix + ".self_attn.q_norm.weight", {spec.head_dim},
                TensorRole::norm_weight);
      add_dense(prefix + ".self_attn.k_norm.weight", {spec.head_dim},
                TensorRole::norm_weight);
    }
    if (spec.attention_bias) {
      add_dense(prefix + ".self_attn.q_proj.bias", {q_width},
                TensorRole::attention_bias);
      add_dense(prefix + ".self_attn.k_proj.bias", {kv},
                TensorRole::attention_bias);
      add_dense(prefix + ".self_attn.v_proj.bias", {kv},
                TensorRole::attention_bias);
    }
    add_quantized(prefix + ".mlp.gate_proj.weight", intermediate, hidden);
    add_quantized(prefix + ".mlp.up_proj.weight", intermediate, hidden);
    add_quantized(prefix + ".mlp.down_proj.weight", hidden, intermediate);
  }
  if (!spec.tie_word_embeddings) {
    add_quantized("lm_head.weight", spec.vocab_size, hidden);
  }
  if (error) {
    return fail<std::vector<TensorRequirement>>(*error);
  }
  return ok(builder.take());
}

} // namespace

Result<ModelSpec> parse_model_spec(std::string_view manifest_json,
                                   const Limits &limits) {
  auto document = parse_bounded_json(manifest_json, limits);
  if (!document) {
    return fail<ModelSpec>(document.error());
  }
  const Json &root = document.value();
  if (!root.is_object()) {
    return fail<ModelSpec>(invalid("manifest: expected a JSON object"));
  }

  auto schema = read_string(root, "schema", "schema");
  if (!schema) {
    return fail<ModelSpec>(schema.error());
  }
  if (schema.value() != "edgellm.model-manifest/1") {
    return fail<ModelSpec>(
        unsupported("schema: unsupported schema '" + schema.value() + "'"));
  }

  const Json *config = member(root, "config");
  if (config == nullptr || !config->is_object()) {
    return fail<ModelSpec>(invalid("config: expected an object"));
  }
  const Json *quantization = member(root, "quantization");
  if (quantization == nullptr || !quantization->is_object()) {
    return fail<ModelSpec>(invalid("quantization: expected an object"));
  }

  ModelSpec spec;

  auto architecture_name =
      read_string(*config, "architecture", "config.architecture");
  if (!architecture_name) {
    return fail<ModelSpec>(architecture_name.error());
  }
  auto architecture = resolve_architecture(architecture_name.value());
  if (!architecture) {
    return fail<ModelSpec>(architecture.error());
  }
  spec.architecture = architecture.value();

  if (auto status = assign_u32(*config, "vocab_size", "config.vocab_size",
                               limits.max_vocab_size, spec.vocab_size);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_u32(*config, "hidden_size", "config.hidden_size",
                               limits.max_hidden_size, spec.hidden_size);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status =
          assign_u32(*config, "num_hidden_layers", "config.num_hidden_layers",
                     limits.max_layers, spec.num_hidden_layers);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_u32(
          *config, "num_attention_heads", "config.num_attention_heads",
          limits.max_attention_heads, spec.num_attention_heads);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_u32(
          *config, "num_key_value_heads", "config.num_key_value_heads",
          limits.max_attention_heads, spec.num_key_value_heads);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_u32(*config, "head_dim", "config.head_dim",
                               limits.max_head_dim, spec.head_dim);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status =
          assign_u32(*config, "intermediate_size", "config.intermediate_size",
                     limits.max_intermediate_size, spec.intermediate_size);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_u32(
          *config, "max_position_embeddings", "config.max_position_embeddings",
          limits.max_positions, spec.max_position_embeddings);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_number(*config, "rms_norm_eps",
                                  "config.rms_norm_eps", spec.rms_norm_eps);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_number(*config, "rope_theta", "config.rope_theta",
                                  spec.rope_theta);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status =
          assign_bool(*config, "tie_word_embeddings",
                      "config.tie_word_embeddings", spec.tie_word_embeddings);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status =
          assign_bool(*config, "qk_norm", "config.qk_norm", spec.qk_norm);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_bool(*config, "attention_bias",
                                "config.attention_bias", spec.attention_bias);
      !status) {
    return fail<ModelSpec>(status.error());
  }

  if (!std::isfinite(spec.rms_norm_eps) || spec.rms_norm_eps <= 0.0) {
    return fail<ModelSpec>(
        invalid("config.rms_norm_eps: must be a positive finite number"));
  }
  if (!std::isfinite(spec.rope_theta) || spec.rope_theta <= 0.0) {
    return fail<ModelSpec>(
        invalid("config.rope_theta: must be a positive finite number"));
  }

  auto attention_kind =
      read_string(*config, "attention_kind", "config.attention_kind");
  if (!attention_kind) {
    return fail<ModelSpec>(attention_kind.error());
  }
  if (auto status =
          require_value(attention_kind.value(), "gqa", "config.attention_kind");
      !status) {
    return fail<ModelSpec>(status.error());
  }
  auto hidden_act = read_string(*config, "hidden_act", "config.hidden_act");
  if (!hidden_act) {
    return fail<ModelSpec>(hidden_act.error());
  }
  if (auto status =
          require_value(hidden_act.value(), "silu", "config.hidden_act");
      !status) {
    return fail<ModelSpec>(status.error());
  }
  auto mlp_kind = read_string(*config, "mlp_kind", "config.mlp_kind");
  if (!mlp_kind) {
    return fail<ModelSpec>(mlp_kind.error());
  }
  if (auto status =
          require_value(mlp_kind.value(), "swiglu", "config.mlp_kind");
      !status) {
    return fail<ModelSpec>(status.error());
  }
  auto norm_kind = read_string(*config, "norm_kind", "config.norm_kind");
  if (!norm_kind) {
    return fail<ModelSpec>(norm_kind.error());
  }
  if (auto status =
          require_value(norm_kind.value(), "rmsnorm", "config.norm_kind");
      !status) {
    return fail<ModelSpec>(status.error());
  }

  auto attention_mask = read_optional_string(
      *config, "attention_mask", "config.attention_mask", "dense-causal");
  if (!attention_mask) {
    return fail<ModelSpec>(attention_mask.error());
  }
  if (auto status = require_value(attention_mask.value(), "dense-causal",
                                  "config.attention_mask");
      !status) {
    return fail<ModelSpec>(status.error());
  }
  auto rope_convention = read_optional_string(
      *config, "rope_convention", "config.rope_convention", "split-half");
  if (!rope_convention) {
    return fail<ModelSpec>(rope_convention.error());
  }
  if (auto status = require_value(rope_convention.value(), "split-half",
                                  "config.rope_convention");
      !status) {
    return fail<ModelSpec>(status.error());
  }
  const Json *rope_scaling = member(*config, "rope_scaling");
  if (rope_scaling != nullptr && !rope_scaling->is_null()) {
    return fail<ModelSpec>(
        unsupported("config.rope_scaling: only null is supported"));
  }
  const Json *configured_dtype = member(*config, "configured_dtype");
  if (configured_dtype != nullptr && !configured_dtype->is_null()) {
    if (!configured_dtype->is_string()) {
      return fail<ModelSpec>(
          invalid("config.configured_dtype: expected a string or null"));
    }
    const std::string text = configured_dtype->get<std::string>();
    const auto dtype = dtype_from_text(text);
    if (!dtype.has_value() || !is_float_dtype(*dtype)) {
      return fail<ModelSpec>(unsupported(
          "config.configured_dtype: unsupported dtype '" + text + "'"));
    }
    spec.configured_dtype = *dtype;
  }

  const RecipeRules &rules = recipe_rules(spec.architecture);
  if (spec.qk_norm != rules.requires_qk_norm) {
    return fail<ModelSpec>(unsupported("config.qk_norm: architecture '" +
                                       architecture_name.value() +
                                       "' does not support this setting"));
  }
  if (spec.attention_bias && !rules.allows_attention_bias) {
    return fail<ModelSpec>(unsupported("config.attention_bias: architecture '" +
                                       architecture_name.value() +
                                       "' does not support attention bias"));
  }
  if (spec.num_key_value_heads > spec.num_attention_heads ||
      spec.num_attention_heads % spec.num_key_value_heads != 0) {
    return fail<ModelSpec>(
        invalid("config.num_attention_heads: must be a multiple of "
                "config.num_key_value_heads"));
  }

  auto mode = read_string(*quantization, "mode", "quantization.mode");
  if (!mode) {
    return fail<ModelSpec>(mode.error());
  }
  if (mode.value() != "affine") {
    return fail<ModelSpec>(unsupported("quantization.mode: unsupported mode '" +
                                       mode.value() + "'"));
  }
  spec.quantization.mode = QuantMode::affine;

  auto bits = read_u32(*quantization, "bits", "quantization.bits");
  if (!bits) {
    return fail<ModelSpec>(bits.error());
  }
  if (bits.value() != 2 && bits.value() != 4 && bits.value() != 8) {
    return fail<ModelSpec>(
        unsupported("quantization.bits: unsupported bit width " +
                    std::to_string(bits.value())));
  }
  spec.quantization.bits = bits.value();

  auto group_size =
      read_u32(*quantization, "group_size", "quantization.group_size");
  if (!group_size) {
    return fail<ModelSpec>(group_size.error());
  }
  const std::uint32_t values_per_word = 32u / spec.quantization.bits;
  if (group_size.value() == 0 || group_size.value() % values_per_word != 0) {
    return fail<ModelSpec>(
        invalid("quantization.group_size: must be a positive multiple of " +
                std::to_string(values_per_word)));
  }
  spec.quantization.group_size = group_size.value();

  auto word_dtype =
      read_string(*quantization, "word_dtype", "quantization.word_dtype");
  if (!word_dtype) {
    return fail<ModelSpec>(word_dtype.error());
  }
  if (word_dtype.value() != "uint32") {
    return fail<ModelSpec>(
        unsupported("quantization.word_dtype: unsupported dtype '" +
                    word_dtype.value() + "'"));
  }
  spec.quantization.word_dtype = DType::uint32;

  auto pack_order =
      read_string(*quantization, "pack_order", "quantization.pack_order");
  if (!pack_order) {
    return fail<ModelSpec>(pack_order.error());
  }
  if (pack_order.value() != "low-nibble-first") {
    return fail<ModelSpec>(
        unsupported("quantization.pack_order: unsupported order '" +
                    pack_order.value() + "'"));
  }
  spec.quantization.pack_order = PackOrder::low_nibble_first;

  if (auto status = assign_quantization_dtype(*quantization, "scales_dtype",
                                              "quantization.scales_dtype",
                                              spec.quantization.scales_dtype);
      !status) {
    return fail<ModelSpec>(status.error());
  }
  if (auto status = assign_quantization_dtype(*quantization, "biases_dtype",
                                              "quantization.biases_dtype",
                                              spec.quantization.biases_dtype);
      !status) {
    return fail<ModelSpec>(status.error());
  }

  if (auto status = parse_tokenizer(root, spec.vocab_size, spec.special_tokens);
      !status) {
    return fail<ModelSpec>(status.error());
  }

  auto required = derive_required_tensors(spec, limits);
  if (!required) {
    return fail<ModelSpec>(required.error());
  }
  spec.required_tensors = std::move(required.value());

  spec.config_digest = "sha256:" + sha256_hex(canonical_json(*config));
  spec.quantization_digest =
      "sha256:" + sha256_hex(canonical_json(*quantization));
  return ok(std::move(spec));
}

} // namespace edgellm
