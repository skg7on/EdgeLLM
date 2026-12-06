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

#include "load_tiny.hpp"

#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "model/json.hpp"
#include "model/manifest_parse.hpp"

namespace edgellm::cpuref {

namespace {

using detail::invalid;
using detail::unsupported;

struct Entry {
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::uint64_t offset_bytes = 0;
  std::uint64_t nbytes = 0;
};

std::uint32_t read_u32(std::string_view blob, std::uint64_t offset) {
  const auto byte = [&](std::uint64_t index) {
    return static_cast<std::uint32_t>(
        static_cast<unsigned char>(blob[offset + index]));
  };
  return byte(0) | (byte(1) << 8) | (byte(2) << 16) | (byte(3) << 24);
}

float read_f32(std::string_view blob, std::uint64_t offset) {
  return std::bit_cast<float>(read_u32(blob, offset));
}

std::vector<std::uint32_t> read_words(std::string_view blob,
                                      const Entry& entry) {
  std::vector<std::uint32_t> values(static_cast<std::size_t>(entry.nbytes / 4));
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index] = read_u32(blob, entry.offset_bytes + index * 4);
  }
  return values;
}

std::vector<float> read_floats(std::string_view blob, const Entry& entry) {
  std::vector<float> values(static_cast<std::size_t>(entry.nbytes / 4));
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index] = read_f32(blob, entry.offset_bytes + index * 4);
  }
  return values;
}

std::uint64_t product(const std::vector<std::uint64_t>& shape) {
  std::uint64_t total = 1;
  for (const std::uint64_t dimension : shape) {
    total *= dimension;
  }
  return total;
}

} // namespace

Result<TinyWeights> load_tiny_weights(const ModelSpec& spec,
                                      std::string_view index_json,
                                      std::string_view weight_blob) {
  auto parsed = edgellm::parse_bounded_json(index_json, edgellm::Limits{});
  if (!parsed) {
    return fail<TinyWeights>(parsed.error());
  }
  const Json& root = parsed.value();
  const Json* tensors = detail::member(root, "tensors");
  if (tensors == nullptr || !tensors->is_array()) {
    return fail<TinyWeights>(invalid("index: missing tensors array"));
  }

  std::unordered_map<std::string, Entry> entries;
  for (const auto& tensor : *tensors) {
    const std::string name = tensor.at("name").get<std::string>();
    Entry entry;
    entry.dtype = tensor.at("dtype").get<std::string>();
    entry.shape = tensor.at("shape").get<std::vector<std::uint64_t>>();
    entry.offset_bytes = tensor.at("offset_bytes").get<std::uint64_t>();
    entry.nbytes = tensor.at("nbytes").get<std::uint64_t>();

    if (entry.dtype != "uint32" && entry.dtype != "float32") {
      return fail<TinyWeights>(
          unsupported(name + ": unsupported dtype '" + entry.dtype + "'"));
    }
    if (entry.offset_bytes > weight_blob.size() ||
        entry.nbytes > weight_blob.size() - entry.offset_bytes) {
      return fail<TinyWeights>(
          invalid(name + ": byte range exceeds the weight blob"));
    }
    if (entry.nbytes != product(entry.shape) * 4) {
      return fail<TinyWeights>(
          invalid(name + ": nbytes does not match the declared shape"));
    }
    entries.emplace(name, std::move(entry));
  }

  TinyWeights weights;
  const std::uint32_t values_per_word = 32 / spec.quantization.bits;
  for (const auto& requirement : spec.required_tensors) {
    const auto found = entries.find(requirement.name);
    if (found == entries.end()) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": missing from weights/index.json"));
    }
    const Entry& entry = found->second;
    if (entry.shape != requirement.shape) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": packed shape does not match the recipe"));
    }
    const bool wants_uint32 = requirement.quantized;
    if (entry.dtype != (wants_uint32 ? "uint32" : "float32")) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": dtype does not match the recipe"));
    }

    if (!requirement.quantized) {
      weights.vectors.emplace(requirement.name, read_floats(weight_blob, entry));
      continue;
    }

    const std::string parameter =
        requirement.name.substr(0, requirement.name.size() -
                                       std::string_view(".weight").size());
    const auto scales = entries.find(parameter + ".scales");
    const auto biases = entries.find(parameter + ".biases");
    if (scales == entries.end() || biases == entries.end()) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": missing affine scales/biases"));
    }
    if (requirement.logical_shape.size() != 2 || entry.shape.size() != 2) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": expected a two-dimensional weight"));
    }
    const std::uint64_t rows = requirement.shape[0];
    const std::uint64_t packed_cols = requirement.shape[1];
    const std::uint64_t cols = packed_cols * values_per_word;
    const std::uint64_t groups = cols / spec.quantization.group_size;
    if (requirement.logical_shape[0] != rows ||
        requirement.logical_shape[1] != cols) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": logical shape is inconsistent"));
    }
    if (scales->second.shape != std::vector<std::uint64_t>{rows, groups} ||
        biases->second.shape != std::vector<std::uint64_t>{rows, groups}) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": affine scales/biases shape mismatch"));
    }

    PackedMatrix packed;
    packed.rows = static_cast<std::uint32_t>(rows);
    packed.cols = static_cast<std::uint32_t>(cols);
    packed.group_size = spec.quantization.group_size;
    packed.bits = spec.quantization.bits;
    packed.words = read_words(weight_blob, entry);
    packed.scales = read_floats(weight_blob, scales->second);
    packed.biases = read_floats(weight_blob, biases->second);

    auto dense = affine_unpack(packed);
    if (!dense) {
      return fail<TinyWeights>(dense.error());
    }
    if (dense.value().rows != rows || dense.value().cols != cols) {
      return fail<TinyWeights>(
          invalid(requirement.name + ": unpacked shape mismatch"));
    }
    weights.matrices.emplace(requirement.name, std::move(dense.value()));
  }

  return ok(std::move(weights));
}

} // namespace edgellm::cpuref
