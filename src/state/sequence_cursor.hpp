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
#include <vector>

#include <edgellm/types.hpp> // Result, Error, StatusCode, TokenId

namespace edgellm {

// Logical cursor over a single sequence. All fields are counts of token
// positions, not bytes. Invariant: 0 <= committed_kv <= history_len and
// history_len == prompt_len + emitted.
struct Cursor {
  std::uint32_t prompt_len = 0;   // fixed prompt length
  std::uint32_t history_len = 0;  // prompt + emitted/known generated tokens
  std::uint32_t committed_kv = 0; // valid processed prefix (never tentative)
  std::uint32_t emitted = 0;      // generated tokens already committed to
                                  // stream
};

// The logical effect of one completed forward step. The token *content* is
// sampled elsewhere (M1.06); this carries only the counts the cursor advances.
struct CompletedStep {
  std::uint32_t query_count = 0; // input tokens processed (KV committed)
  bool emitted_token = false;    // a new token was sampled and emitted
  bool terminal = false;         // EOS or max-output reached; no further work
};

// Portable single-sequence state: the cursor plus the known prompt tokens for
// replay. It does not own device storage and knows nothing about DenseAppend.
class Sequence {
public:
  static Result<Sequence> from_prompt(std::vector<TokenId> prompt_tokens);

  const Cursor &cursor() const noexcept { return cursor_; }
  const std::vector<TokenId> &prompt_tokens() const noexcept {
    return prompt_tokens_;
  }
  bool terminal() const noexcept { return terminal_; }

  // Bounded generated-token retention. `reserve_generated` sizes the storage
  // exactly once; after that a published generated token is stored without any
  // allocation, which lets the owner install a prepared decision under its
  // lock. `copy_history` returns a slice of the known history, spanning the
  // prompt/generated boundary when needed.
  Result<void> reserve_generated(std::uint32_t capacity);
  [[nodiscard]] std::uint32_t generated_capacity() const noexcept {
    return static_cast<std::uint32_t>(generated_.size());
  }
  Result<void> copy_history(std::uint32_t start, std::uint32_t count,
                            std::vector<TokenId> &out) const;

  // Precondition: the reserved area has room and exactly `cursor_.emitted`
  // tokens are stored. The append happens before the matching cursor commit
  // is published.
  void append_generated(TokenId token) noexcept;

  // A move-only transition bound to its sequence. Preparation validates and
  // captures the next cursor without changing any state; publish() applies it
  // exactly once, without further validation or allocation, under the
  // single-owner contract.
  class PreparedCommit {
  public:
    PreparedCommit(PreparedCommit &&) noexcept;
    PreparedCommit &operator=(PreparedCommit &&) noexcept;
    PreparedCommit(const PreparedCommit &) = delete;
    PreparedCommit &operator=(const PreparedCommit &) = delete;

    void publish() && noexcept;

  private:
    friend class Sequence;
    PreparedCommit(Sequence *sequence, Cursor next_cursor, bool terminal);

    Sequence *sequence_ = nullptr;
    Cursor next_cursor_;
    bool terminal_ = false;
  };

  // Validates and captures the cursor transition without applying it.
  Result<PreparedCommit> prepare_commit(const CompletedStep &step);

  // A terminal-only transition that never touches the cursor. The output cap
  // publishes the last ordinary token through `PreparedCommit` first and then
  // this terminal, so a `CompletedStep` never combines `terminal` with
  // `emitted_token` and the late terminal cannot reinstall a stale cursor.
  class PreparedTerminal {
  public:
    PreparedTerminal(PreparedTerminal &&) noexcept;
    PreparedTerminal &operator=(PreparedTerminal &&) noexcept;
    PreparedTerminal(const PreparedTerminal &) = delete;
    PreparedTerminal &operator=(const PreparedTerminal &) = delete;

    void publish() && noexcept;

  private:
    friend class Sequence;
    explicit PreparedTerminal(Sequence *sequence);

    Sequence *sequence_ = nullptr;
  };

  Result<PreparedTerminal> prepare_terminal();

  // A validated, deferred rewind of the committed prefix. Preparation checks
  // the replay point without changing state; publish applies it with no
  // fallible step. The owner captures this before its final reducer call so a
  // failed transition can never leave the live cursor rewound.
  class PreparedInvalidation {
  public:
    PreparedInvalidation(PreparedInvalidation &&) noexcept;
    PreparedInvalidation &operator=(PreparedInvalidation &&) noexcept;
    PreparedInvalidation(const PreparedInvalidation &) = delete;
    PreparedInvalidation &operator=(const PreparedInvalidation &) = delete;

    void publish() && noexcept;

  private:
    friend class Sequence;
    PreparedInvalidation(Sequence *sequence, std::uint32_t replay_from);

    Sequence *sequence_ = nullptr;
    std::uint32_t replay_from_ = 0;
  };

  Result<PreparedInvalidation> prepare_invalidate_kv(std::uint32_t replay_from);

  // Advances the cursor from a completed step, validating the invariants. This
  // is prepare_commit followed by an immediate publish.
  Result<void> commit(const CompletedStep &step);

  // Marks the physical KV invalid after a failed, unverifiable append: rewinds
  // committed_kv to `replay_from` WITHOUT decreasing emitted/history_len, so
  // replayed history is never re-emitted.
  Result<void> invalidate_kv(std::uint32_t replay_from);

private:
  Cursor cursor_;
  std::vector<TokenId> prompt_tokens_;
  // Fixed-size, exactly `generated_capacity()` elements. Only the first
  // `generated_count_` are live and must equal `cursor_.emitted`.
  std::vector<TokenId> generated_;
  std::uint32_t generated_count_ = 0;
  bool generated_reserved_ = false;
  bool terminal_ = false;
};

} // namespace edgellm
