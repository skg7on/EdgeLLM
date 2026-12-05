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

#include "weights/manifest.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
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

Result<std::vector<std::uint64_t>> read_u64_array(const Json &value,
                                                  const std::string &path) {
  if (!value.is_array()) {
    return fail<std::vector<std::uint64_t>>(
        invalid(path + ": expected an array"));
  }
  std::vector<std::uint64_t> result;
  result.reserve(value.size());
  for (const Json &element : value) {
    if (element.is_number_unsigned()) {
      result.push_back(element.get<std::uint64_t>());
    } else if (element.is_number_integer()) {
      const std::int64_t signed_value = element.get<std::int64_t>();
      if (signed_value < 0) {
        return fail<std::vector<std::uint64_t>>(
            invalid(path + ": expected non-negative integers"));
      }
      result.push_back(static_cast<std::uint64_t>(signed_value));
    } else {
      return fail<std::vector<std::uint64_t>>(
          invalid(path + ": expected an array of non-negative integers"));
    }
  }
  return ok(std::move(result));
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

std::string_view dtype_text(DType dtype) {
  switch (dtype) {
  case DType::float32:
    return "float32";
  case DType::float16:
    return "float16";
  case DType::bfloat16:
    return "bfloat16";
  case DType::uint32:
    return "uint32";
  }
  return "uint32";
}

std::optional<TensorRole> role_from_text(std::string_view text) {
  if (text == "packed_affine_weight")
    return TensorRole::packed_affine_weight;
  if (text == "affine_scale")
    return TensorRole::affine_scale;
  if (text == "affine_bias")
    return TensorRole::affine_bias;
  if (text == "norm_weight")
    return TensorRole::norm_weight;
  if (text == "attention_bias")
    return TensorRole::attention_bias;
  return std::nullopt;
}

std::string_view role_text(TensorRole role) {
  switch (role) {
  case TensorRole::packed_affine_weight:
    return "packed_affine_weight";
  case TensorRole::affine_scale:
    return "affine_scale";
  case TensorRole::affine_bias:
    return "affine_bias";
  case TensorRole::norm_weight:
    return "norm_weight";
  case TensorRole::attention_bias:
    return "attention_bias";
  }
  return "norm_weight";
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

Result<std::uint64_t> checked_mul(std::uint64_t left, std::uint64_t right,
                                  const std::string &context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return fail<std::uint64_t>(exhausted(context + ": size overflow"));
  }
  return ok(left * right);
}

Status reject_unknown_fields(const Json &object,
                             std::initializer_list<std::string_view> allowed,
                             const std::string &prefix) {
  for (auto it = object.begin(); it != object.end(); ++it) {
    const auto matches =
        std::any_of(allowed.begin(), allowed.end(),
                    [&it](std::string_view key) { return key == it.key(); });
    if (!matches) {
      return fail<void>(invalid(prefix + ": unknown field " + it.key()));
    }
  }
  return ok();
}

Result<DType> read_dtype(const Json &entry, const std::string &prefix) {
  const Json *value = member(entry, "dtype");
  if (value == nullptr) {
    return fail<DType>(invalid(prefix + ": missing required field dtype"));
  }
  if (!value->is_string()) {
    return fail<DType>(invalid(prefix + ": expected a dtype string"));
  }
  const std::string text = value->get<std::string>();
  const auto dtype = dtype_from_text(text);
  if (!dtype.has_value()) {
    return fail<DType>(
        unsupported(prefix + ": unsupported dtype '" + text + "'"));
  }
  return ok(*dtype);
}

Result<TensorRole> read_role(const Json &entry, const std::string &prefix) {
  const Json *value = member(entry, "role");
  if (value == nullptr) {
    return fail<TensorRole>(invalid(prefix + ": missing required field role"));
  }
  if (!value->is_string()) {
    return fail<TensorRole>(invalid(prefix + ": expected a role string"));
  }
  const std::string text = value->get<std::string>();
  const auto role = role_from_text(text);
  if (!role.has_value()) {
    return fail<TensorRole>(
        unsupported(prefix + ": unsupported role '" + text + "'"));
  }
  return ok(*role);
}

Result<bool> read_quantized(const Json &entry, const std::string &prefix) {
  const Json *value = member(entry, "quantized");
  if (value == nullptr) {
    return fail<bool>(invalid(prefix + ": missing required field quantized"));
  }
  if (!value->is_boolean()) {
    return fail<bool>(invalid(prefix + ": expected a boolean"));
  }
  return ok(value->get<bool>());
}

Result<TensorDecl> parse_tensor_decl(const Json &entry) {
  if (!entry.is_object()) {
    return fail<TensorDecl>(
        invalid("tensor_inventory: expected an object entry"));
  }
  auto name = read_string(entry, "name", "tensor_inventory[].name");
  if (!name) {
    return fail<TensorDecl>(name.error());
  }
  if (name.value().empty()) {
    return fail<TensorDecl>(
        invalid("tensor_inventory[].name: must be non-empty"));
  }
  const std::string prefix = "tensor:" + name.value();
  if (auto status =
          reject_unknown_fields(entry,
                                {"name", "dtype", "shape", "role", "quantized",
                                 "logical_shape", "data_offsets", "shard"},
                                prefix);
      !status) {
    return fail<TensorDecl>(status.error());
  }

  TensorDecl decl;
  decl.name = name.value();

  auto dtype = read_dtype(entry, prefix);
  if (!dtype) {
    return fail<TensorDecl>(dtype.error());
  }
  decl.dtype = dtype.value();

  const Json *shape_value = member(entry, "shape");
  if (shape_value == nullptr) {
    return fail<TensorDecl>(invalid(prefix + ": missing required field shape"));
  }
  auto shape = read_u64_array(*shape_value, prefix + ".shape");
  if (!shape) {
    return fail<TensorDecl>(shape.error());
  }
  if (shape.value().empty()) {
    return fail<TensorDecl>(invalid(prefix + ": shape must be non-empty"));
  }
  decl.shape = std::move(shape.value());

  auto role = read_role(entry, prefix);
  if (!role) {
    return fail<TensorDecl>(role.error());
  }
  decl.role = role.value();

  auto quantized = read_quantized(entry, prefix);
  if (!quantized) {
    return fail<TensorDecl>(quantized.error());
  }
  decl.quantized = quantized.value();

  const Json *logical_shape = member(entry, "logical_shape");
  if (logical_shape != nullptr) {
    auto parsed = read_u64_array(*logical_shape, prefix + ".logical_shape");
    if (!parsed) {
      return fail<TensorDecl>(parsed.error());
    }
    decl.logical_shape = std::move(parsed.value());
  }

  const Json *data_offsets = member(entry, "data_offsets");
  if (data_offsets != nullptr) {
    auto parsed = read_u64_array(*data_offsets, prefix + ".data_offsets");
    if (!parsed) {
      return fail<TensorDecl>(parsed.error());
    }
    if (parsed.value().size() != 2) {
      return fail<TensorDecl>(
          invalid(prefix + ": data_offsets must have exactly two entries"));
    }
    if (parsed.value()[1] < parsed.value()[0]) {
      return fail<TensorDecl>(
          invalid(prefix + ": data_offsets end precedes start"));
    }
    decl.data_offsets = std::move(parsed.value());
  }

  const Json *shard = member(entry, "shard");
  if (shard != nullptr) {
    if (!shard->is_string() || shard->get<std::string>().empty()) {
      return fail<TensorDecl>(
          invalid(prefix + ": shard must be a non-empty string"));
    }
    decl.shard = shard->get<std::string>();
  }

  return ok(std::move(decl));
}

Result<TiedAlias> parse_tied_alias(const Json &entry) {
  if (!entry.is_object()) {
    return fail<TiedAlias>(invalid("tied_aliases: expected object entries"));
  }
  if (auto status =
          reject_unknown_fields(entry, {"alias", "target"}, "tied_aliases");
      !status) {
    return fail<TiedAlias>(status.error());
  }
  auto alias = read_string(entry, "alias", "tied_aliases[].alias");
  if (!alias) {
    return fail<TiedAlias>(alias.error());
  }
  auto target = read_string(entry, "target", "tied_aliases[].target");
  if (!target) {
    return fail<TiedAlias>(target.error());
  }
  if (alias.value().empty() || target.value().empty()) {
    return fail<TiedAlias>(
        invalid("tied_aliases: alias and target must be non-empty"));
  }
  TiedAlias result;
  result.alias = std::move(alias.value());
  result.target = std::move(target.value());
  return ok(std::move(result));
}

} // namespace

Result<TensorIndex> parse_tensor_index(std::string_view manifest_json,
                                       const Limits &limits) {
  auto document = parse_bounded_json(manifest_json, limits);
  if (!document) {
    return fail<TensorIndex>(document.error());
  }
  const Json &root = document.value();
  if (!root.is_object()) {
    return fail<TensorIndex>(invalid("manifest: expected a JSON object"));
  }

  auto schema = read_string(root, "schema", "schema");
  if (!schema) {
    return fail<TensorIndex>(schema.error());
  }
  if (schema.value() != "edgellm.model-manifest/1") {
    return fail<TensorIndex>(
        unsupported("schema: unsupported schema '" + schema.value() + "'"));
  }

  const Json *inventory = member(root, "tensor_inventory");
  if (inventory == nullptr || !inventory->is_array()) {
    return fail<TensorIndex>(invalid("tensor_inventory: expected an array"));
  }
  if (inventory->size() > limits.max_inventory_entries) {
    return fail<TensorIndex>(
        exhausted("tensor_inventory: exceeds max_inventory_entries"));
  }

  TensorIndex index;
  index.tensors.reserve(inventory->size());
  std::unordered_set<std::string> seen;
  for (const Json &entry : *inventory) {
    auto decl = parse_tensor_decl(entry);
    if (!decl) {
      return fail<TensorIndex>(decl.error());
    }
    if (!seen.insert(decl.value().name).second) {
      return fail<TensorIndex>(
          invalid("tensor:" + decl.value().name + ": duplicate tensor"));
    }
    index.tensors.push_back(std::move(decl.value()));
  }

  const Json *tied_aliases = member(root, "tied_aliases");
  if (tied_aliases != nullptr) {
    if (!tied_aliases->is_array()) {
      return fail<TensorIndex>(invalid("tied_aliases: expected an array"));
    }
    index.tied_aliases.reserve(tied_aliases->size());
    for (const Json &entry : *tied_aliases) {
      auto alias = parse_tied_alias(entry);
      if (!alias) {
        return fail<TensorIndex>(alias.error());
      }
      index.tied_aliases.push_back(std::move(alias.value()));
    }
  }

  const Json *files = member(root, "files");
  if (files != nullptr) {
    if (!files->is_array()) {
      return fail<TensorIndex>(invalid("files: expected an array"));
    }
    index.files.reserve(files->size());
    for (const Json &entry : *files) {
      ManifestFile file;
      auto path = read_string(entry, "path", "files[].path");
      if (!path) {
        return fail<TensorIndex>(path.error());
      }
      file.path = path.value();

      const Json *bytes = member(entry, "bytes");
      if (bytes == nullptr ||
          !(bytes->is_number_unsigned() || bytes->is_number_integer())) {
        return fail<TensorIndex>(invalid("files[].bytes: expected an integer"));
      }
      const std::int64_t signed_bytes =
          bytes->is_number_unsigned()
              ? static_cast<std::int64_t>(bytes->get<std::uint64_t>())
              : bytes->get<std::int64_t>();
      if (signed_bytes < 0) {
        return fail<TensorIndex>(
            invalid("files[].bytes: expected a non-negative integer"));
      }
      file.bytes = static_cast<std::uint64_t>(signed_bytes);

      auto sha = read_string(entry, "sha256", "files[].sha256");
      if (!sha) {
        return fail<TensorIndex>(sha.error());
      }
      file.sha256 = sha.value();

      const Json *role = member(entry, "role");
      if (role != nullptr) {
        if (!role->is_string()) {
          return fail<TensorIndex>(invalid("files[].role: expected a string"));
        }
        file.role = role->get<std::string>();
      }
      index.files.push_back(std::move(file));
    }
  }

  const Json *digests = member(root, "digests");
  if (digests != nullptr && digests->is_object()) {
    const Json *weight = member(*digests, "weight_sha256");
    if (weight != nullptr) {
      if (!weight->is_string()) {
        return fail<TensorIndex>(
            invalid("digests.weight_sha256: expected a string"));
      }
      index.weight_sha256 = weight->get<std::string>();
    }
  }

  return ok(std::move(index));
}

Result<WeightManifest> validate_inventory(const ModelSpec &spec,
                                          const TensorIndex &index) {
  const Limits limits{};

  // Overflow before allocation: every declared tensor is sized with checked
  // arithmetic before any semantic comparison uses it.
  for (const TensorDecl &decl : index.tensors) {
    const std::string context = "tensor:" + decl.name;
    std::uint64_t elements = 1;
    for (const std::uint64_t dimension : decl.shape) {
      auto next = checked_mul(elements, dimension, context);
      if (!next) {
        return fail<WeightManifest>(next.error());
      }
      elements = next.value();
    }
    auto bytes = checked_mul(elements, dtype_size(decl.dtype), context);
    if (!bytes) {
      return fail<WeightManifest>(bytes.error());
    }
    if (bytes.value() > limits.max_tensor_bytes) {
      return fail<WeightManifest>(
          exhausted(context + ": exceeds max_tensor_bytes"));
    }
  }

  std::unordered_map<std::string, const TensorDecl *> by_name;
  by_name.reserve(index.tensors.size());
  for (const TensorDecl &decl : index.tensors) {
    if (!by_name.emplace(decl.name, &decl).second) {
      return fail<WeightManifest>(
          invalid("tensor:" + decl.name + ": duplicate tensor"));
    }
  }
  std::unordered_map<std::string, const TensorRequirement *> requirements;
  requirements.reserve(spec.required_tensors.size());
  for (const TensorRequirement &requirement : spec.required_tensors) {
    requirements.emplace(requirement.name, &requirement);
  }

  // The declared name set must match the derived requirement set exactly.
  for (const TensorRequirement &requirement : spec.required_tensors) {
    if (by_name.find(requirement.name) == by_name.end()) {
      return fail<WeightManifest>(
          invalid("tensor:" + requirement.name + ": missing required tensor"));
    }
  }
  for (const TensorDecl &decl : index.tensors) {
    if (requirements.find(decl.name) == requirements.end()) {
      return fail<WeightManifest>(
          invalid("tensor:" + decl.name + ": unexpected tensor"));
    }
  }

  for (const TensorRequirement &requirement : spec.required_tensors) {
    const TensorDecl &decl = *by_name.at(requirement.name);
    const std::string prefix = "tensor:" + requirement.name;
    if (decl.shape != requirement.shape) {
      return fail<WeightManifest>(invalid(prefix + ": shape mismatch"));
    }
    if (requirement.quantized && decl.logical_shape.has_value() &&
        decl.logical_shape.value() != requirement.logical_shape) {
      return fail<WeightManifest>(invalid(prefix + ": logical shape mismatch"));
    }
    if (decl.role != requirement.role) {
      return fail<WeightManifest>(invalid(prefix + ": role mismatch"));
    }
    if (requirement.quantized) {
      if (decl.dtype != spec.quantization.word_dtype) {
        return fail<WeightManifest>(invalid(prefix + ": dtype mismatch"));
      }
    } else if (requirement.role == TensorRole::affine_scale ||
               requirement.role == TensorRole::affine_bias) {
      if (!requirement.dtype.has_value() ||
          decl.dtype != requirement.dtype.value()) {
        return fail<WeightManifest>(invalid(prefix + ": dtype mismatch"));
      }
    } else if (!is_float_dtype(decl.dtype)) {
      return fail<WeightManifest>(
          invalid(prefix + ": dense tensor must have a floating dtype"));
    }
    if (decl.quantized != requirement.quantized) {
      return fail<WeightManifest>(
          invalid(prefix + ": quantized flag mismatch"));
    }
  }

  // Every affine scale or bias needs its packed companion weight.
  for (const TensorDecl &decl : index.tensors) {
    std::string base;
    if (decl.name.ends_with(".scales")) {
      base = decl.name.substr(0, decl.name.size() - 7);
    } else if (decl.name.ends_with(".biases")) {
      base = decl.name.substr(0, decl.name.size() - 7);
    } else {
      continue;
    }
    const std::string packed = base + ".weight";
    if (by_name.find(packed) == by_name.end()) {
      return fail<WeightManifest>(
          invalid("tensor:" + decl.name + ": missing packed weight " + packed));
    }
  }

  // Packed layout: logical width divides into groups and packs into words.
  const std::uint64_t group_size = spec.quantization.group_size;
  const std::uint64_t bits = spec.quantization.bits;
  for (const TensorRequirement &requirement : spec.required_tensors) {
    if (!requirement.quantized) {
      continue;
    }
    const TensorDecl &decl = *by_name.at(requirement.name);
    const std::string prefix = "tensor:" + requirement.name;
    if (requirement.logical_shape.size() != 2 || decl.shape.size() != 2) {
      return fail<WeightManifest>(
          invalid(prefix + ": packed weight must be two-dimensional"));
    }
    const std::uint64_t logical_cols = requirement.logical_shape[1];
    if (group_size == 0 || logical_cols % group_size != 0) {
      return fail<WeightManifest>(
          invalid(prefix + ": logical width is not divisible by group_size"));
    }
    auto bits_total = checked_mul(logical_cols, bits, prefix);
    if (!bits_total) {
      return fail<WeightManifest>(bits_total.error());
    }
    if (decl.shape[1] != bits_total.value() / 32) {
      return fail<WeightManifest>(
          invalid(prefix + ": packed width disagrees with bits and layout"));
    }
  }

  // All unquantized tensors share one dense dtype.
  std::optional<DType> dense_dtype;
  for (const TensorDecl &decl : index.tensors) {
    if (decl.quantized) {
      continue;
    }
    if (!is_float_dtype(decl.dtype)) {
      return fail<WeightManifest>(invalid(
          "tensor:" + decl.name + ": dense tensor must have a floating dtype"));
    }
    if (!dense_dtype.has_value()) {
      dense_dtype = decl.dtype;
    } else if (dense_dtype.value() != decl.dtype) {
      return fail<WeightManifest>(
          invalid("tensor:" + decl.name + ": mixed dense dtype"));
    }
  }

  // Tied identity: the alias set and stored lm_head entries must agree with
  // config.tie_word_embeddings.
  const std::string tied_alias = "lm_head.weight";
  const std::string tied_target = "model.embed_tokens.weight";
  const std::array<std::string, 3> lm_head_tensors = {
      "lm_head.weight", "lm_head.scales", "lm_head.biases"};
  if (spec.tie_word_embeddings) {
    const bool exact = index.tied_aliases.size() == 1 &&
                       index.tied_aliases[0].alias == tied_alias &&
                       index.tied_aliases[0].target == tied_target;
    if (!exact) {
      return fail<WeightManifest>(
          invalid("tied_aliases: expected exactly lm_head.weight -> "
                  "model.embed_tokens.weight"));
    }
    if (by_name.find(tied_target) == by_name.end()) {
      return fail<WeightManifest>(invalid(
          "tied_aliases: target model.embed_tokens.weight is not stored"));
    }
    for (const std::string &name : lm_head_tensors) {
      if (by_name.find(name) != by_name.end()) {
        return fail<WeightManifest>(
            invalid("tensor:" + name + ": tied alias must not be stored"));
      }
    }
  } else {
    if (!index.tied_aliases.empty()) {
      return fail<WeightManifest>(invalid(
          "tied_aliases: must be empty when tie_word_embeddings is false"));
    }
    for (const std::string &name : lm_head_tensors) {
      if (by_name.find(name) == by_name.end()) {
        return fail<WeightManifest>(
            invalid("tensor:" + name + ": required lm_head tensor is missing"));
      }
    }
  }

  WeightManifest manifest;
  manifest.dense_dtype = dense_dtype.value_or(DType::float32);
  manifest.tied_aliases = index.tied_aliases;
  manifest.files = index.files;
  manifest.weight_sha256 = index.weight_sha256;
  manifest.tensors.reserve(index.tensors.size());
  for (const TensorDecl &decl : index.tensors) {
    TensorBinding binding;
    binding.name = decl.name;
    binding.role = decl.role;
    binding.dtype = decl.dtype;
    binding.shape = decl.shape;
    if (decl.logical_shape.has_value()) {
      binding.logical_shape = decl.logical_shape.value();
    } else {
      const TensorRequirement &requirement = *requirements.at(decl.name);
      binding.logical_shape =
          requirement.quantized ? requirement.logical_shape : decl.shape;
    }
    binding.quantized = decl.quantized;
    binding.data_offsets = decl.data_offsets;
    binding.shard = decl.shard;
    manifest.tensors.push_back(std::move(binding));
  }
  std::sort(manifest.tensors.begin(), manifest.tensors.end(),
            [](const TensorBinding &left, const TensorBinding &right) {
              return left.name < right.name;
            });

  // The inventory digest reproduces the M0.03 lock tooling exactly: declared
  // order and only the keys that each entry actually carries.
  Json entries = Json::array();
  for (const TensorDecl &decl : index.tensors) {
    Json entry = Json::object();
    entry["name"] = decl.name;
    entry["dtype"] = std::string(dtype_text(decl.dtype));
    entry["shape"] = Json(decl.shape);
    entry["role"] = std::string(role_text(decl.role));
    entry["quantized"] = decl.quantized;
    if (decl.logical_shape.has_value()) {
      entry["logical_shape"] = Json(decl.logical_shape.value());
    }
    if (decl.data_offsets.has_value()) {
      entry["data_offsets"] = Json(decl.data_offsets.value());
    }
    if (decl.shard.has_value()) {
      entry["shard"] = decl.shard.value();
    }
    entries.push_back(std::move(entry));
  }
  Json aliases = Json::array();
  for (const TiedAlias &alias : index.tied_aliases) {
    aliases.push_back(Json{{"alias", alias.alias}, {"target", alias.target}});
  }
  Json material = Json::object();
  material["tensor_inventory"] = std::move(entries);
  material["tied_aliases"] = std::move(aliases);
  manifest.inventory_digest = "sha256:" + sha256_hex(canonical_json(material));

  Json identity = Json::object();
  identity["identity_schema"] = "edgellm.m1-identity/1";
  identity["config_sha256"] = spec.config_digest;
  identity["quantization_sha256"] = spec.quantization_digest;
  identity["inventory_sha256"] = manifest.inventory_digest;
  manifest.semantic_digest = "sha256:" + sha256_hex(canonical_json(identity));

  return ok(std::move(manifest));
}

} // namespace edgellm
