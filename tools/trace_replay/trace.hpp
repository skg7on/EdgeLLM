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

// Strict versioned public trace schema for deterministic replay. One row is
// one canonical JSON object on one line terminated by LF. Public rows carry
// only ordering, opaque identity, progress, accounting and outcome fields:
// prompts, token IDs, raw namespace keys and pointers are never fields, and
// the decoder rejects unknown versions, extra or missing properties, wrong
// integer types and truncated input.

#pragma once

#include <cstdint>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/sha256.hpp"
#include "trace_replay/transition.hpp"

namespace edgellm::replay {

inline constexpr std::uint32_t kTraceSchemaVersion = 1;
inline constexpr std::size_t kMaxTraceRowBytes = 1U << 16;

[[nodiscard]] std::string_view
transition_kind_name(TransitionKind kind) noexcept;
[[nodiscard]] std::optional<TransitionKind>
transition_kind_from(std::string_view name) noexcept;
[[nodiscard]] std::string_view status_name(StatusCode status) noexcept;
[[nodiscard]] std::optional<StatusCode>
status_from(std::string_view name) noexcept;
[[nodiscard]] std::string_view reason_name(TerminalReason reason) noexcept;
[[nodiscard]] std::optional<TerminalReason>
reason_from(std::string_view name) noexcept;
[[nodiscard]] std::string_view phase_for_kind(TransitionKind kind) noexcept;

// Encodes one row as one canonical JSON line without the trailing LF.
[[nodiscard]] Result<std::string> encode_row(const Transition &row);

// Decodes one line (without LF) strictly. The line must be a complete,
// canonical enough public row with no extra properties.
[[nodiscard]] Result<Transition> decode_row(std::string_view line);

// Parses a complete JSONL document: every row one LF-terminated line with a
// contiguous 1-based sequence and nondecreasing time.
[[nodiscard]] Result<std::vector<Transition>>
parse_jsonl(std::string_view text);

// First difference between two ordered row streams, by sequence and field.
struct RowMismatch {
  bool equal = true;
  std::size_t index = 0;
  std::uint64_t seq = 0;
  std::string field;
};

[[nodiscard]] RowMismatch compare_traces(std::span<const Transition> left,
                                         std::span<const Transition> right);

class TraceSink {
public:
  virtual ~TraceSink() = default;
  [[nodiscard]] virtual Result<void> append(const Transition &row) = 0;
  [[nodiscard]] virtual std::string digest() const { return {}; }
  [[nodiscard]] virtual std::uint64_t dropped() const noexcept { return 0; }
};

class MemorySink final : public TraceSink {
public:
  Result<void> append(const Transition &row) override;
  [[nodiscard]] const std::vector<Transition> &rows() const noexcept {
    return rows_;
  }
  [[nodiscard]] std::vector<std::string> lines() const;
  [[nodiscard]] std::string jsonl() const;
  [[nodiscard]] std::string digest() const override;

private:
  std::vector<Transition> rows_;
};

// Streaming canonical JSONL sink with an incremental SHA-256 digest. A write
// failure or dropped row fails the run.
class JsonlSink final : public TraceSink {
public:
  explicit JsonlSink(std::string path);
  Result<void> append(const Transition &row) override;
  Result<void> close();
  [[nodiscard]] std::string digest() const override;
  [[nodiscard]] std::uint64_t dropped() const noexcept override {
    return dropped_ ? rows_ + 1 : 0;
  }
  [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }
  [[nodiscard]] bool failed() const noexcept { return failed_; }

private:
  std::string path_;
  std::string line_;
  std::ofstream output_;
  Sha256 hash_;
  bool hash_started_ = false;
  std::string digest_;
  std::uint64_t rows_ = 0;
  bool dropped_ = false;
  bool failed_ = false;
  bool closed_ = false;
};

} // namespace edgellm::replay
