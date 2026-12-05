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

#include "weights/weight_manifest.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>

#include "model/json.hpp"

namespace edgellm {
namespace {

Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

} // namespace

Result<ValidatedCheckpoint>
reconcile_checkpoint(const WeightManifest &manifest,
                     const std::vector<SafetensorsTensor> &tensors,
                     std::string_view root) {
  std::unordered_map<std::string, const SafetensorsTensor *> by_name;
  by_name.reserve(tensors.size());
  for (const SafetensorsTensor &tensor : tensors) {
    if (!by_name.emplace(tensor.name, &tensor).second) {
      return fail<ValidatedCheckpoint>(
          invalid("tensor:" + tensor.name +
                  ": duplicate physical tensor across shards"));
    }
  }

  std::unordered_map<std::string, const TensorBinding *> binding_by_name;
  binding_by_name.reserve(manifest.tensors.size());
  for (const TensorBinding &binding : manifest.tensors) {
    binding_by_name.emplace(binding.name, &binding);
  }

  // The physical name set must match the stored manifest tensor set exactly.
  for (const TensorBinding &binding : manifest.tensors) {
    if (by_name.find(binding.name) == by_name.end()) {
      return fail<ValidatedCheckpoint>(
          invalid("tensor:" + binding.name + ": missing from shards"));
    }
  }
  for (const SafetensorsTensor &tensor : tensors) {
    if (binding_by_name.find(tensor.name) == binding_by_name.end()) {
      return fail<ValidatedCheckpoint>(
          invalid("tensor:" + tensor.name + ": unexpected tensor"));
    }
  }

  ValidatedCheckpoint checkpoint;
  checkpoint.root = std::string(root);
  checkpoint.tied_aliases = manifest.tied_aliases;
  checkpoint.ranges.reserve(manifest.tensors.size());
  for (const TensorBinding &binding : manifest.tensors) {
    const SafetensorsTensor &tensor = *by_name.at(binding.name);
    const std::string prefix = "tensor:" + binding.name;
    if (tensor.dtype != binding.dtype) {
      return fail<ValidatedCheckpoint>(invalid(prefix + ": dtype mismatch"));
    }
    if (tensor.shape != binding.shape) {
      return fail<ValidatedCheckpoint>(invalid(prefix + ": shape mismatch"));
    }
    if (binding.shard.has_value() && binding.shard.value() != tensor.shard) {
      return fail<ValidatedCheckpoint>(invalid(prefix + ": shard mismatch"));
    }
    if (binding.data_offsets.has_value()) {
      const std::vector<std::uint64_t> &offsets = binding.data_offsets.value();
      if (offsets[0] != tensor.begin || offsets[1] != tensor.end) {
        return fail<ValidatedCheckpoint>(
            invalid(prefix + ": data_offsets mismatch"));
      }
    }

    ValidatedRange range;
    range.name = binding.name;
    range.shard = tensor.shard;
    range.offset = tensor.begin;
    range.length = tensor.end - tensor.begin;
    range.dtype = tensor.dtype;
    range.shape = tensor.shape;
    range.logical_shape = binding.logical_shape;
    checkpoint.ranges.push_back(std::move(range));
  }
  return ok(std::move(checkpoint));
}

Result<void>
reconcile_shard_index(std::string_view index_json,
                      const std::vector<SafetensorsTensor> &tensors,
                      const ReaderLimits &limits) {
  auto document = parse_bounded_json(index_json, limits.json_limits);
  if (!document) {
    return fail<void>(invalid("model.safetensors.index.json: " +
                              std::string(document.error().context())));
  }
  const Json &index = document.value();
  if (!index.is_object()) {
    return fail<void>(
        invalid("model.safetensors.index.json: expected an object"));
  }

  std::unordered_map<std::string, std::string> physical;
  physical.reserve(tensors.size());
  for (const SafetensorsTensor &tensor : tensors) {
    physical[tensor.name] = tensor.shard;
  }

  const auto weight_map_it = index.find("weight_map");
  if (weight_map_it == index.end() || !weight_map_it->is_object()) {
    return fail<void>(
        invalid("model.safetensors.index.json: missing weight_map"));
  }
  const Json &weight_map = *weight_map_it;
  for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
    const std::string name = it.key();
    if (!it.value().is_string()) {
      return fail<void>(
          invalid("model.safetensors.index.json: weight_map value for '" +
                  name + "' is not a string"));
    }
    const std::string indexed = it.value().get<std::string>();
    const auto physical_it = physical.find(name);
    const std::string actual =
        physical_it == physical.end() ? std::string{} : physical_it->second;
    if (actual != indexed) {
      return fail<void>(
          invalid("model.safetensors.index.json: '" + name + "' names '" +
                  indexed + "', physical shard is '" +
                  (actual.empty() ? std::string("(absent)") : actual) + "'"));
    }
  }
  for (const SafetensorsTensor &tensor : tensors) {
    if (!weight_map.contains(tensor.name)) {
      return fail<void>(invalid("model.safetensors.index.json: tensor '" +
                                tensor.name + "' missing from weight_map"));
    }
  }

  const auto metadata_it = index.find("metadata");
  if (metadata_it != index.end() && metadata_it->is_object()) {
    const auto total_it = metadata_it->find("total_size");
    if (total_it != metadata_it->end()) {
      if (!total_it->is_number_integer() && !total_it->is_number_unsigned()) {
        return fail<void>(invalid(
            "model.safetensors.index.json: metadata.total_size is not an "
            "integer"));
      }
      const std::uint64_t declared =
          total_it->is_number_unsigned()
              ? total_it->get<std::uint64_t>()
              : static_cast<std::uint64_t>(total_it->get<std::int64_t>());
      std::uint64_t physical_bytes = 0;
      for (const SafetensorsTensor &tensor : tensors) {
        physical_bytes += tensor.end - tensor.begin;
      }
      if (declared != physical_bytes) {
        return fail<void>(invalid(
            "model.safetensors.index.json: metadata.total_size mismatch"));
      }
    }
  }

  return ok();
}

} // namespace edgellm
