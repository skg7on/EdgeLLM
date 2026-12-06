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

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace edgellm {

class Sha256 {
public:
  Sha256();
  void update(std::span<const std::uint8_t> data);
  std::array<std::uint8_t, 32> finish();

private:
  void transform(std::span<const std::uint8_t, 64> block);

  std::array<std::uint32_t, 8> state_{};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffered_ = 0;
  std::uint64_t total_bits_ = 0;
};

std::string sha256_hex(std::string_view text);

// Lowercase hex encoding of an arbitrary byte buffer (used for streaming file
// hashes where the input is not text).
std::string hex_encode(std::span<const std::uint8_t> bytes);

} // namespace edgellm
