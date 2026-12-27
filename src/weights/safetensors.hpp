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
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/limits.hpp"
#include "model/spec.hpp"

namespace edgellm {

// Bounds for reading one safetensors container. `json_limits` governs the JSON
// header; `max_header_bytes` caps the 8-byte little-endian header length before
// the header is read; `max_tensor_entries` caps the tensor count per shard.
struct ReaderLimits {
  Limits json_limits;
  std::uint64_t max_header_bytes = 100'000'000;
  std::uint32_t max_tensor_entries = 1u << 16;
};

// One physical tensor parsed from a safetensors header. `begin`/`end` are byte
// offsets relative to the start of the data section (8 + header length).
struct SafetensorsTensor {
  std::string name;
  DType dtype = DType::uint32;
  std::vector<std::uint64_t> shape;
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
  std::string shard;
};

struct SafetensorsHeader {
  std::uint64_t data_start = 0; // == 8 + header length
  std::vector<SafetensorsTensor> tensors;
};

// Parses a complete in-memory safetensors container: the 8-byte little-endian
// header length, the bounded JSON header, and every tensor's dtype/shape/range
// against the data section. Mirrors tools/convert/lock_model.py.
Result<SafetensorsHeader> parse_safetensors(std::span<const std::uint8_t> bytes,
                                            std::string_view shard,
                                            const ReaderLimits &limits);

// Parses only the safetensors JSON header against a separately known data
// section size. The loader uses this with a bounded header read instead of
// materializing a whole shard in memory.
Result<SafetensorsHeader>
parse_safetensors_header(std::span<const std::uint8_t> header_json,
                         std::uint64_t data_size, std::string_view shard,
                         const ReaderLimits &limits);

} // namespace edgellm
