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

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/limits.hpp"
#include "model/spec.hpp"

namespace edgellm {

struct TensorDecl {
  std::string name;
  DType dtype = DType::uint32;
  std::vector<std::uint64_t> shape;
  std::optional<std::vector<std::uint64_t>> logical_shape;
  TensorRole role = TensorRole::norm_weight;
  bool quantized = false;
  std::optional<std::vector<std::uint64_t>> data_offsets;
  std::optional<std::string> shard;
};

struct TiedAlias {
  std::string alias;
  std::string target;
};

struct ManifestFile {
  std::string path;
  std::uint64_t bytes = 0;
  std::string sha256;
  std::string role;
};

struct TensorIndex {
  std::vector<TensorDecl> tensors;
  std::vector<TiedAlias> tied_aliases;
  std::vector<ManifestFile> files;
  std::optional<std::string> weight_sha256;
};

struct TensorBinding {
  std::string name;
  TensorRole role = TensorRole::norm_weight;
  DType dtype = DType::uint32;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint64_t> logical_shape;
  bool quantized = false;
  std::optional<std::vector<std::uint64_t>> data_offsets;
  std::optional<std::string> shard;
};

struct WeightManifest {
  std::vector<TensorBinding> tensors;
  DType dense_dtype = DType::float32;
  std::vector<TiedAlias> tied_aliases;
  std::vector<ManifestFile> files;
  std::optional<std::string> weight_sha256;
  std::string inventory_digest;
  std::string semantic_digest;
};

Result<TensorIndex> parse_tensor_index(std::string_view manifest_json,
                                       const Limits &limits);
Result<WeightManifest> validate_inventory(const ModelSpec &spec,
                                          const TensorIndex &index);

} // namespace edgellm
