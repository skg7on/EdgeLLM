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
#include <optional>
#include <string>
#include <string_view>

#include <edgellm/types.hpp>

#include "model/checked_arith.hpp"
#include "model/json.hpp"
#include "model/spec.hpp"

namespace edgellm::detail {

// Shared manifest/recipe parsing helpers. The model-recipe parser (spec.cpp)
// and the weight-inventory parser (weights/manifest.cpp) read the same JSON
// shape, so the field readers, dtype helpers, and error factories are
// single-sourced here rather than copy-pasted per parser. The checked size
// arithmetic lives in checked_arith.hpp so backends can use it without the
// bounded JSON parser.

inline Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

inline Error unsupported(std::string context) {
  return Error(StatusCode::unsupported_capability, std::move(context));
}

// Nullable, non-owning lookup of a member. C++ has no optional<T&>; a raw
// pointer is the least-machinery way to express "present or absent".
inline const Json *member(const Json &object, std::string_view name) {
  if (!object.is_object()) {
    return nullptr;
  }
  const auto it = object.find(std::string(name));
  return it == object.end() ? nullptr : &*it;
}

inline Result<std::string> read_string(const Json &object,
                                       std::string_view name,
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

inline std::optional<DType> dtype_from_text(std::string_view text) {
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

inline bool is_float_dtype(DType dtype) { return dtype != DType::uint32; }

inline std::uint64_t dtype_size(DType dtype) {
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

} // namespace edgellm::detail
