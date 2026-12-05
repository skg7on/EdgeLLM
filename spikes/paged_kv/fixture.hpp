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

// M0.05 synthetic physical KV fixture.
//
// One layer, one KV head, one query head and a head dimension of four. Each
// physical page holds 16 tokens as K[4] followed by V[4], with a 16-byte
// guard on either side. This header is portable: it contains no MLX or Metal
// dependency so the fixture and the independent dense oracle build with
// EDGELLM_MLX=OFF.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace edgellm::spike::paged_kv {

inline constexpr std::uint32_t kPageSpan = 16;
inline constexpr std::uint32_t kHeadDim = 4;
inline constexpr std::uint32_t kLanesPerToken = 2 * kHeadDim;
inline constexpr std::uint32_t kGuardWords = 4;
inline constexpr std::uint32_t kPayloadWords = kPageSpan * kLanesPerToken;
inline constexpr std::uint32_t kWordsPerStride =
    kGuardWords + kPayloadWords + kGuardWords;
inline constexpr std::size_t kGuardBytes = kGuardWords * sizeof(float);
inline constexpr std::size_t kPayloadBytes = kPayloadWords * sizeof(float);
inline constexpr std::size_t kPageStride =
    kGuardBytes + kPayloadBytes + kGuardBytes;
inline constexpr std::uint32_t kGuardBeforeWord = 0xa5a5a5a5U;
inline constexpr std::uint32_t kGuardAfterWord = 0x5a5a5a5aU;

using PageTable = std::array<std::uint32_t, 3>;

struct TokenKv {
  std::array<float, kHeadDim> k{};
  std::array<float, kHeadDim> v{};
};

struct Fixture {
  std::uint32_t capacity = 0;
  std::vector<std::byte> arena;
  PageTable table_a{2, 5, 1};
  PageTable table_b{2, 5, 7};
  PageTable reversed_a{5, 2, 7};
  PageTable reversed_b{5, 2, 1};
  std::uint32_t valid_len_a_before = 32;
  std::uint32_t valid_len_a_after = 33;
  std::uint32_t valid_len_b = 33;
  std::array<float, kHeadDim> query{0.5F, -0.25F, 0.125F, 0.75F};
  TokenKv append{
      {-0.75F, 0.625F, -0.5F, 0.375F},
      {11.125F, -7.25F, 5.5F, 13.75F},
  };
};

inline TokenKv sentinel(std::uint32_t page, std::uint32_t slot) {
  TokenKv value;
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    value.k[lane] = static_cast<float>(static_cast<double>(page) / 16.0 +
                                       static_cast<double>(slot) / 128.0 +
                                       static_cast<double>(lane) / 32.0);
    value.v[lane] = static_cast<float>(static_cast<double>(page) +
                                       static_cast<double>(slot) / 32.0 +
                                       static_cast<double>(lane) / 128.0);
  }
  return value;
}

inline float load_float(std::span<const std::byte> bytes, std::size_t word) {
  float value = 0.0F;
  std::memcpy(&value, bytes.data() + word * sizeof(float), sizeof(float));
  return value;
}

inline void store_float(std::span<std::byte> bytes, std::size_t word,
                        float value) {
  std::memcpy(bytes.data() + word * sizeof(float), &value, sizeof(float));
}

inline std::uint32_t load_word(std::span<const std::byte> bytes,
                               std::size_t word) {
  std::uint32_t value = 0;
  std::memcpy(&value, bytes.data() + word * sizeof(std::uint32_t),
              sizeof(std::uint32_t));
  return value;
}

inline void store_word(std::span<std::byte> bytes, std::size_t word,
                       std::uint32_t value) {
  std::memcpy(bytes.data() + word * sizeof(std::uint32_t), &value,
              sizeof(std::uint32_t));
}

inline std::size_t page_word_base(std::uint32_t page) {
  return static_cast<std::size_t>(page) * kWordsPerStride;
}

inline std::size_t slot_word_offset(std::uint32_t page, std::uint32_t slot) {
  return page_word_base(page) + kGuardWords + slot * kLanesPerToken;
}

inline std::array<std::size_t, kLanesPerToken>
append_word_offsets(const PageTable &table, std::uint32_t position) {
  const std::uint32_t page = table.at(position / kPageSpan);
  const std::size_t first = slot_word_offset(page, position % kPageSpan);
  std::array<std::size_t, kLanesPerToken> offsets{};
  for (std::uint32_t lane = 0; lane < kLanesPerToken; ++lane) {
    offsets[lane] = first + lane;
  }
  return offsets;
}

inline Fixture build_fixture(std::uint32_t capacity) {
  if (capacity < 8) {
    throw std::invalid_argument("M0.05 fixture needs at least 8 pages");
  }
  Fixture fixture;
  fixture.capacity = capacity;
  fixture.arena.resize(static_cast<std::size_t>(capacity) * kPageStride);
  auto bytes = std::span<std::byte>(fixture.arena);
  for (std::uint32_t page = 0; page < capacity; ++page) {
    const std::size_t base = page_word_base(page);
    for (std::uint32_t word = 0; word < kGuardWords; ++word) {
      store_word(bytes, base + word, kGuardBeforeWord);
      store_word(bytes, base + kGuardWords + kPayloadWords + word,
                 kGuardAfterWord);
    }
    for (std::uint32_t slot = 0; slot < kPageSpan; ++slot) {
      const TokenKv value = sentinel(page, slot);
      const std::size_t first = slot_word_offset(page, slot);
      for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
        store_float(bytes, first + lane, value.k[lane]);
        store_float(bytes, first + kHeadDim + lane, value.v[lane]);
      }
    }
  }
  return fixture;
}

inline std::optional<TokenKv> token_at(const Fixture &fixture,
                                       std::uint32_t page, std::uint32_t slot) {
  if (page >= fixture.capacity || slot >= kPageSpan) {
    return std::nullopt;
  }
  const auto bytes = std::span<const std::byte>(fixture.arena);
  const std::size_t first = slot_word_offset(page, slot);
  TokenKv value;
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    value.k[lane] = load_float(bytes, first + lane);
    value.v[lane] = load_float(bytes, first + kHeadDim + lane);
  }
  return value;
}

// Reads the sentinel mapped by the page table without a committed-length
// check. The native probe uses the same addressing rule; parity is asserted in
// both directions.
inline std::optional<TokenKv> read_physical_slot(const Fixture &fixture,
                                                 const PageTable &table,
                                                 std::uint32_t position) {
  const std::uint32_t logical = position / kPageSpan;
  if (logical >= table.size()) {
    return std::nullopt;
  }
  return token_at(fixture, table[logical], position % kPageSpan);
}

inline std::optional<TokenKv> read_direct(const Fixture &fixture,
                                          const PageTable &table,
                                          std::uint32_t position,
                                          std::uint32_t valid_len) {
  if (position >= valid_len) {
    return std::nullopt;
  }
  return read_physical_slot(fixture, table, position);
}

// Negative control: a plausible but wrong reader that ignores the page table
// and indexes physical storage contiguously. Position 32 yields page 2, not
// A's page 1 or B's page 7.
inline std::optional<TokenKv> read_contiguous(const Fixture &fixture,
                                              std::uint32_t position,
                                              std::uint32_t valid_len) {
  if (position >= valid_len) {
    return std::nullopt;
  }
  return token_at(fixture, position / kPageSpan, position % kPageSpan);
}

inline std::vector<TokenKv> gather_direct(const Fixture &fixture,
                                          const PageTable &table,
                                          std::uint32_t valid_len) {
  std::vector<TokenKv> rows;
  rows.reserve(valid_len);
  for (std::uint32_t position = 0; position < valid_len; ++position) {
    const auto row = read_direct(fixture, table, position, valid_len);
    if (!row.has_value()) {
      throw std::runtime_error("gather_direct: unmapped position");
    }
    rows.push_back(*row);
  }
  return rows;
}

inline std::array<double, kHeadDim>
dense_oracle(std::span<const TokenKv> rows,
             const std::array<float, kHeadDim> &query) {
  std::array<double, kHeadDim> output{};
  if (rows.empty()) {
    return output;
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  std::vector<double> scores(rows.size());
  double maximum = -std::numeric_limits<double>::infinity();
  for (std::size_t row = 0; row < rows.size(); ++row) {
    double dot = 0.0;
    for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
      dot += static_cast<double>(query[lane]) *
             static_cast<double>(rows[row].k[lane]);
    }
    scores[row] = scale * dot;
    maximum = std::max(maximum, scores[row]);
  }
  double denominator = 0.0;
  for (double &score : scores) {
    score = std::exp(score - maximum);
    denominator += score;
  }
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    double weighted = 0.0;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      weighted += scores[row] * static_cast<double>(rows[row].v[lane]);
    }
    output[lane] = weighted / denominator;
  }
  return output;
}

inline std::vector<std::size_t>
changed_words(std::span<const std::byte> before,
              std::span<const std::byte> after) {
  if (before.size() != after.size() || before.size() % sizeof(float) != 0) {
    throw std::invalid_argument("changed_words: incompatible snapshots");
  }
  std::vector<std::size_t> changed;
  for (std::size_t word = 0; word < before.size() / sizeof(float); ++word) {
    if (std::memcmp(before.data() + word * sizeof(float),
                    after.data() + word * sizeof(float), sizeof(float)) != 0) {
      changed.push_back(word);
    }
  }
  return changed;
}

inline bool guards_intact(const Fixture &fixture) {
  const auto bytes = std::span<const std::byte>(fixture.arena);
  for (std::uint32_t page = 0; page < fixture.capacity; ++page) {
    const std::size_t base = page_word_base(page);
    for (std::uint32_t word = 0; word < kGuardWords; ++word) {
      if (load_word(bytes, base + word) != kGuardBeforeWord) {
        return false;
      }
      if (load_word(bytes, base + kGuardWords + kPayloadWords + word) !=
          kGuardAfterWord) {
        return false;
      }
    }
  }
  return true;
}

// Rejects a write before dispatch when the mapped page is out of range or is
// reachable from the sibling table. A private append may only target a page
// the sibling cannot read.
inline std::optional<std::string>
validate_private_slot(const Fixture &fixture, const PageTable &table,
                      const PageTable &sibling, std::uint32_t position) {
  const std::uint32_t logical = position / kPageSpan;
  if (logical >= table.size()) {
    return "logical page " + std::to_string(logical) + " is out of range";
  }
  const std::uint32_t page = table[logical];
  if (page >= fixture.capacity) {
    return "physical page " + std::to_string(page) + " is out of range";
  }
  for (const std::uint32_t shared : sibling) {
    if (shared == page) {
      return "physical page " + std::to_string(page) +
             " is shared with the sibling table";
    }
  }
  return std::nullopt;
}

inline std::optional<std::string> write_private(Fixture &fixture,
                                                const PageTable &table,
                                                const PageTable &sibling,
                                                std::uint32_t position,
                                                const TokenKv &value) {
  if (const auto error =
          validate_private_slot(fixture, table, sibling, position)) {
    return error;
  }
  const std::uint32_t page = table[position / kPageSpan];
  const std::size_t first = slot_word_offset(page, position % kPageSpan);
  auto bytes = std::span<std::byte>(fixture.arena);
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    store_float(bytes, first + lane, value.k[lane]);
    store_float(bytes, first + kHeadDim + lane, value.v[lane]);
  }
  return std::nullopt;
}

} // namespace edgellm::spike::paged_kv
