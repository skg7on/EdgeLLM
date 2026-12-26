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
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/spec.hpp"
#include "weights/manifest.hpp"
#include "weights/safetensors.hpp"

namespace edgellm {

// One validated physical range. `offset` is byte offset from the start of the
// data section; `length` is the checked byte length; `shape` is the stored
// shape and `logical_shape` the unpacked shape for a quantized tensor.
struct ValidatedRange {
  std::string name;
  std::string shard;
  std::uint64_t offset = 0;
  std::uint64_t length = 0;
  DType dtype = DType::uint32;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint64_t> logical_shape;
};

struct ValidatedCheckpoint {
  std::string root;
  std::vector<ValidatedRange> ranges;
  std::vector<TiedAlias> tied_aliases;
  struct ShardExpectation {
    std::string name;
    std::uint64_t bytes = 0;
    std::string sha256;
    std::uint64_t data_start = 0;
  };
  std::vector<ShardExpectation> shards;
};

// Reconciles parsed physical tensors against the validated manifest: exact
// name-set match, per-tensor shape/dtype/shard/offset agreement, and the
// tied-alias single-charge mapping. Produces one ValidatedRange per stored
// tensor (the tied output is not a separate physical tensor).
Result<ValidatedCheckpoint>
reconcile_checkpoint(const WeightManifest &manifest,
                     const std::vector<SafetensorsTensor> &tensors,
                     std::string_view root);

// Validates a model.safetensors.index.json `weight_map` and
// `metadata.total_size` against the physical name->shard map.
Result<void>
reconcile_shard_index(std::string_view index_json,
                      const std::vector<SafetensorsTensor> &tensors,
                      const ReaderLimits &limits);

} // namespace edgellm
