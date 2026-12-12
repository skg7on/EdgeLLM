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
#include <limits>
#include <string>
#include <string_view>

#include <edgellm/types.hpp>

namespace edgellm::detail {

// Overflow-safe size arithmetic shared by the manifest parsers and the MLX
// dense cache. This header is deliberately free of the bounded JSON parser so a
// backend can check a byte product without pulling in nlohmann/json.

inline Error exhausted(std::string context) {
  return Error(StatusCode::resource_exhausted, std::move(context));
}

inline Result<std::uint64_t>
checked_mul(std::uint64_t left, std::uint64_t right, std::string_view context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return fail<std::uint64_t>(
        exhausted(std::string(context) + ": size overflow"));
  }
  return ok(left * right);
}

inline Result<std::uint64_t>
checked_add(std::uint64_t left, std::uint64_t right, std::string_view context) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    return fail<std::uint64_t>(
        exhausted(std::string(context) + ": size overflow"));
  }
  return ok(left + right);
}

} // namespace edgellm::detail
