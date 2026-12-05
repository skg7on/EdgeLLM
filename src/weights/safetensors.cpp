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

#include "weights/safetensors.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "model/json.hpp"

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

std::optional<DType> dtype_from_code(std::string_view code) {
  if (code == "F32") {
    return DType::float32;
  }
  if (code == "F16") {
    return DType::float16;
  }
  if (code == "BF16") {
    return DType::bfloat16;
  }
  if (code == "U32") {
    return DType::uint32;
  }
  return std::nullopt;
}

Result<std::uint64_t> checked_mul(std::uint64_t left, std::uint64_t right,
                                  const std::string &context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return fail<std::uint64_t>(exhausted(context + ": size overflow"));
  }
  return ok(left * right);
}

std::uint64_t read_u64_le(const std::uint8_t *pointer) {
  return static_cast<std::uint64_t>(pointer[0]) |
         (static_cast<std::uint64_t>(pointer[1]) << 8) |
         (static_cast<std::uint64_t>(pointer[2]) << 16) |
         (static_cast<std::uint64_t>(pointer[3]) << 24) |
         (static_cast<std::uint64_t>(pointer[4]) << 32) |
         (static_cast<std::uint64_t>(pointer[5]) << 40) |
         (static_cast<std::uint64_t>(pointer[6]) << 48) |
         (static_cast<std::uint64_t>(pointer[7]) << 56);
}

std::optional<std::uint64_t> read_u64(const Json &value) {
  if (value.is_number_unsigned()) {
    return value.get<std::uint64_t>();
  }
  if (value.is_number_integer()) {
    const std::int64_t signed_value = value.get<std::int64_t>();
    if (signed_value >= 0) {
      return static_cast<std::uint64_t>(signed_value);
    }
  }
  return std::nullopt;
}

} // namespace

Result<SafetensorsHeader> parse_safetensors(std::span<const std::uint8_t> bytes,
                                            std::string_view shard,
                                            const ReaderLimits &limits) {
  const std::string prefix = std::string(shard) + ": ";
  if (bytes.size() < 8) {
    return fail<SafetensorsHeader>(
        invalid(prefix + "truncated safetensors header"));
  }

  const std::uint64_t header_len = read_u64_le(bytes.data());
  if (header_len >
      std::min<std::uint64_t>(bytes.size() - 8, limits.max_header_bytes)) {
    return fail<SafetensorsHeader>(
        invalid(prefix + "invalid safetensors header length"));
  }

  const std::uint64_t data_start = 8 + header_len;
  const std::uint64_t data_size = bytes.size() - data_start;
  const std::string_view header_json(
      reinterpret_cast<const char *>(bytes.data() + 8), header_len);

  auto document = parse_bounded_json(header_json, limits.json_limits);
  if (!document) {
    return fail<SafetensorsHeader>(
        invalid(prefix + "invalid safetensors header: " +
                std::string(document.error().context())));
  }
  const Json &header = document.value();
  if (!header.is_object()) {
    return fail<SafetensorsHeader>(
        invalid(prefix + "safetensors header must be a JSON object"));
  }

  std::vector<SafetensorsTensor> tensors;
  tensors.reserve(header.size());
  for (auto it = header.begin(); it != header.end(); ++it) {
    const std::string name = it.key();
    if (name == "__metadata__") {
      continue;
    }
    if (tensors.size() >= limits.max_tensor_entries) {
      return fail<SafetensorsHeader>(exhausted(prefix + "too many tensors"));
    }
    const Json &info = it.value();
    if (!info.is_object()) {
      return fail<SafetensorsHeader>(
          invalid(prefix + "tensor '" + name + "': expected an object"));
    }

    if (!info.contains("dtype") || !info["dtype"].is_string()) {
      return fail<SafetensorsHeader>(
          invalid(prefix + "tensor '" + name + "': missing dtype"));
    }
    const std::string code = info["dtype"].get<std::string>();
    const auto dtype = dtype_from_code(code);
    if (!dtype.has_value()) {
      return fail<SafetensorsHeader>(unsupported(
          prefix + "tensor '" + name + "': unsupported dtype '" + code + "'"));
    }

    if (!info.contains("shape") || !info["shape"].is_array()) {
      return fail<SafetensorsHeader>(
          invalid(prefix + "tensor '" + name + "': missing shape"));
    }
    std::vector<std::uint64_t> shape;
    shape.reserve(info["shape"].size());
    std::uint64_t elements = 1;
    for (const Json &dim : info["shape"]) {
      const auto parsed = read_u64(dim);
      if (!parsed.has_value()) {
        return fail<SafetensorsHeader>(
            invalid(prefix + "tensor '" + name + "': invalid shape"));
      }
      shape.push_back(parsed.value());
      auto next = checked_mul(elements, parsed.value(),
                              prefix + "tensor '" + name + "'");
      if (!next) {
        return fail<SafetensorsHeader>(next.error());
      }
      elements = next.value();
    }

    if (!info.contains("data_offsets") || !info["data_offsets"].is_array() ||
        info["data_offsets"].size() != 2) {
      return fail<SafetensorsHeader>(
          invalid(prefix + "tensor '" + name + "': missing data_offsets"));
    }
    const auto begin = read_u64(info["data_offsets"][0]);
    const auto end = read_u64(info["data_offsets"][1]);
    if (!begin.has_value() || !end.has_value() || begin.value() > end.value() ||
        end.value() > data_size) {
      return fail<SafetensorsHeader>(
          invalid(prefix + "tensor '" + name + "': invalid data offsets"));
    }

    auto byte_len = checked_mul(elements, dtype_size(dtype.value()),
                                prefix + "tensor '" + name + "'");
    if (!byte_len) {
      return fail<SafetensorsHeader>(byte_len.error());
    }
    if (end.value() - begin.value() != byte_len.value()) {
      return fail<SafetensorsHeader>(
          invalid(prefix + "tensor '" + name +
                  "' byte length disagrees with dtype "
                  "and shape"));
    }

    tensors.push_back(SafetensorsTensor{name, dtype.value(), std::move(shape),
                                        begin.value(), end.value(),
                                        std::string(shard)});
  }

  std::sort(tensors.begin(), tensors.end(),
            [](const SafetensorsTensor &left, const SafetensorsTensor &right) {
              return left.begin < right.begin;
            });
  std::uint64_t cursor = 0;
  for (const SafetensorsTensor &tensor : tensors) {
    if (tensor.begin != cursor) {
      return fail<SafetensorsHeader>(invalid(prefix + "tensor '" + tensor.name +
                                             "' has noncontiguous storage"));
    }
    cursor = tensor.end;
  }
  if (cursor != data_size) {
    return fail<SafetensorsHeader>(
        invalid(prefix + "unindexed bytes at end of safetensors payload"));
  }

  SafetensorsHeader result;
  result.data_start = data_start;
  result.tensors = std::move(tensors);
  return ok(std::move(result));
}

} // namespace edgellm
