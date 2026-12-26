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
#include <filesystem>
#include <fstream>
#include <ios>
#include <span>
#include <string>
#include <string_view>

#include <edgellm/types.hpp>

#include "model/checked_arith.hpp"
#include "model/sha256.hpp"

namespace edgellm::detail {

inline Error io_error(std::string context) {
  return Error(StatusCode::io_error, std::move(context));
}

// A manifest/lock path must be a single relative file name inside the model
// root: no separators, no dot segments and no embedded NUL.
inline bool safe_relative_file_name(std::string_view name) {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  return name.find('/') == std::string_view::npos &&
         name.find('\\') == std::string_view::npos &&
         name.find('\0') == std::string_view::npos;
}

// Reads a regular file after checking its length against `max_bytes`; never
// materializes a larger file than the configured limit.
inline Result<std::string> read_bounded_file(const std::filesystem::path &path,
                                             std::uint64_t max_bytes,
                                             std::string_view label) {
  std::error_code error;
  const auto status = std::filesystem::status(path, error);
  if (error || !std::filesystem::exists(status)) {
    return fail<std::string>(io_error("cannot open " + path.string()));
  }
  if (std::filesystem::is_fifo(status)) {
    // Preserve the blocking-read signal contract for manifest files delivered
    // through a FIFO, but never buffer more than the configured bound.
    std::ifstream input(path, std::ios::binary);
    if (!input) {
      return fail<std::string>(io_error("cannot open " + path.string()));
    }
    std::string bytes;
    std::array<char, 64 * 1024> window{};
    while (input) {
      input.read(window.data(), static_cast<std::streamsize>(window.size()));
      const std::streamsize got = input.gcount();
      if (got <= 0) {
        break;
      }
      if (static_cast<std::uint64_t>(got) >
          max_bytes - std::min<std::uint64_t>(max_bytes, bytes.size())) {
        return fail<std::string>(exhausted(
            std::string(label) + " exceeds the configured read limit"));
      }
      bytes.append(window.data(), static_cast<std::size_t>(got));
      if (bytes.size() > max_bytes) {
        return fail<std::string>(exhausted(
            std::string(label) + " exceeds the configured read limit"));
      }
    }
    if (!input.eof()) {
      return fail<std::string>(io_error("cannot read " + path.string()));
    }
    return ok(std::move(bytes));
  }
  if (!std::filesystem::is_regular_file(status)) {
    return fail<std::string>(
        Error(StatusCode::invalid_argument,
              std::string(label) + " is not a regular file"));
  }
  const std::uint64_t size = std::filesystem::file_size(path, error);
  if (error) {
    return fail<std::string>(io_error("cannot stat " + path.string()));
  }
  if (size > max_bytes) {
    return fail<std::string>(
        exhausted(std::string(label) + " exceeds the configured read limit"));
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return fail<std::string>(io_error("cannot open " + path.string()));
  }
  std::string bytes(static_cast<std::size_t>(size), '\0');
  if (size > 0) {
    input.read(bytes.data(), static_cast<std::streamsize>(size));
    if (!input || static_cast<std::uint64_t>(input.gcount()) != size) {
      return fail<std::string>(io_error("cannot read " + path.string()));
    }
  }
  return ok(std::move(bytes));
}

// Streams a file in a fixed-size window, hashing every byte and verifying that
// the total length equals `expected_bytes`. No whole-file buffer is allocated.
inline Result<std::string> hash_file_bounded(const std::filesystem::path &path,
                                             std::uint64_t expected_bytes,
                                             std::string_view label) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return fail<std::string>(io_error("cannot open " + path.string()));
  }
  std::array<char, 64 * 1024> window{};
  Sha256 hasher;
  std::uint64_t total = 0;
  while (input) {
    input.read(window.data(), static_cast<std::streamsize>(window.size()));
    const std::streamsize got = input.gcount();
    if (got <= 0) {
      break;
    }
    if (static_cast<std::uint64_t>(got) > expected_bytes - total) {
      return fail<std::string>(
          Error(StatusCode::invalid_argument,
                std::string(label) + " exceeds its declared length"));
    }
    hasher.update(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t *>(window.data()),
        static_cast<std::size_t>(got)));
    total += static_cast<std::uint64_t>(got);
  }
  if (!input.eof()) {
    return fail<std::string>(io_error("cannot read " + path.string()));
  }
  if (total != expected_bytes) {
    return fail<std::string>(
        Error(StatusCode::invalid_argument,
              std::string(label) + " length changed during verification"));
  }
  return ok("sha256:" + hex_encode(hasher.finish()));
}

} // namespace edgellm::detail
