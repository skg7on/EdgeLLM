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

namespace edgellm {

// Limits are checked before containers or allocation-sized products are built.
// The defaults admit every M0.03 locked recipe with room to spare; tests lower
// individual fields to force each rejection path.
struct Limits {
  std::uint64_t max_manifest_bytes = 2u << 20; // 2 MiB
  std::uint32_t max_json_depth = 16;
  std::uint64_t max_json_string_bytes = 64u << 10; // 64 KiB
  std::uint64_t max_json_nodes = 1u << 16;
  std::uint32_t max_layers = 256;
  std::uint32_t max_vocab_size = 1u << 20;
  std::uint32_t max_hidden_size = 1u << 16;
  std::uint32_t max_attention_heads = 1024;
  std::uint32_t max_head_dim = 4096;
  std::uint32_t max_intermediate_size = 1u << 18;
  std::uint32_t max_positions = 1u << 20;
  std::uint32_t max_inventory_entries = 1u << 16;
  std::uint64_t max_tensor_bytes = 1ull << 40; // 1 TiB
};

} // namespace edgellm
