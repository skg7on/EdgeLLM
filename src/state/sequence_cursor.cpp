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

#include "state/sequence_cursor.hpp"

#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace edgellm {

Result<Sequence> Sequence::from_prompt(std::vector<TokenId> prompt_tokens) {
  if (prompt_tokens.empty()) {
    return fail<Sequence>(
        Error(StatusCode::invalid_argument, "sequence: empty prompt"));
  }
  Sequence seq;
  seq.cursor_.prompt_len = static_cast<std::uint32_t>(prompt_tokens.size());
  seq.cursor_.history_len = seq.cursor_.prompt_len;
  seq.prompt_tokens_ = std::move(prompt_tokens);
  return ok(std::move(seq));
}

Sequence::PreparedCommit::PreparedCommit(Sequence *sequence, Cursor next_cursor,
                                         bool terminal)
    : sequence_(sequence), next_cursor_(next_cursor), terminal_(terminal) {}

Sequence::PreparedCommit::PreparedCommit(PreparedCommit &&other) noexcept
    : sequence_(other.sequence_), next_cursor_(other.next_cursor_),
      terminal_(other.terminal_) {
  other.sequence_ = nullptr;
}

Sequence::PreparedCommit &
Sequence::PreparedCommit::operator=(PreparedCommit &&other) noexcept {
  if (this != &other) {
    sequence_ = other.sequence_;
    next_cursor_ = other.next_cursor_;
    terminal_ = other.terminal_;
    other.sequence_ = nullptr;
  }
  return *this;
}

void Sequence::PreparedCommit::publish() && noexcept {
  if (sequence_ == nullptr) {
    return;
  }
  sequence_->cursor_ = next_cursor_;
  if (terminal_) {
    sequence_->terminal_ = true;
  }
  sequence_ = nullptr;
}

Result<Sequence::PreparedCommit>
Sequence::prepare_commit(const CompletedStep &step) {
  if (terminal_) {
    return fail<PreparedCommit>(Error(StatusCode::invalid_argument,
                                      "sequence: commit after terminal step"));
  }
  if (step.query_count == 0) {
    return fail<PreparedCommit>(
        Error(StatusCode::invalid_argument, "sequence: empty step"));
  }
  const std::uint64_t next_committed =
      static_cast<std::uint64_t>(cursor_.committed_kv) + step.query_count;
  if (next_committed > cursor_.history_len) {
    return fail<PreparedCommit>(Error(StatusCode::invalid_argument,
                                      "sequence: step exceeds known history"));
  }
  if (step.emitted_token && next_committed != cursor_.history_len) {
    return fail<PreparedCommit>(Error(StatusCode::invalid_argument,
                                      "sequence: emit before the frontier"));
  }
  if (step.terminal && step.emitted_token) {
    return fail<PreparedCommit>(Error(StatusCode::invalid_argument,
                                      "sequence: terminal step cannot emit"));
  }

  Cursor next = cursor_;
  next.committed_kv = static_cast<std::uint32_t>(next_committed);
  if (step.emitted_token) {
    ++next.emitted;
    ++next.history_len;
  }
  return ok(PreparedCommit(this, next, step.terminal));
}

Result<void> Sequence::commit(const CompletedStep &step) {
  auto prepared = prepare_commit(step);
  if (!prepared) {
    return prepared.error();
  }
  std::move(prepared.value()).publish();
  return ok();
}

Sequence::PreparedInvalidation::PreparedInvalidation(Sequence *sequence,
                                                     std::uint32_t replay_from)
    : sequence_(sequence), replay_from_(replay_from) {}

Sequence::PreparedInvalidation::PreparedInvalidation(
    PreparedInvalidation &&other) noexcept
    : sequence_(other.sequence_), replay_from_(other.replay_from_) {
  other.sequence_ = nullptr;
}

Sequence::PreparedInvalidation &Sequence::PreparedInvalidation::operator=(
    PreparedInvalidation &&other) noexcept {
  if (this != &other) {
    sequence_ = other.sequence_;
    replay_from_ = other.replay_from_;
    other.sequence_ = nullptr;
  }
  return *this;
}

void Sequence::PreparedInvalidation::publish() && noexcept {
  if (sequence_ == nullptr) {
    return;
  }
  sequence_->cursor_.committed_kv = replay_from_;
  sequence_ = nullptr;
}

Result<Sequence::PreparedInvalidation>
Sequence::prepare_invalidate_kv(std::uint32_t replay_from) {
  if (terminal_) {
    return fail<PreparedInvalidation>(
        Error(StatusCode::invalid_argument,
              "sequence: cannot replay after terminal"));
  }
  if (replay_from > cursor_.committed_kv) {
    return fail<PreparedInvalidation>(
        Error(StatusCode::invalid_argument,
              "sequence: replay point exceeds committed prefix"));
  }
  return ok(PreparedInvalidation(this, replay_from));
}

Result<void> Sequence::invalidate_kv(std::uint32_t replay_from) {
  auto prepared = prepare_invalidate_kv(replay_from);
  if (!prepared) {
    return prepared.error();
  }
  std::move(prepared.value()).publish();
  return ok();
}

Result<void> Sequence::reserve_generated(std::uint32_t capacity) {
  if (generated_reserved_) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "sequence: generated area reserved twice"));
  }
  if (generated_count_ != 0) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "sequence: generated tokens already stored"));
  }
  try {
    generated_.assign(static_cast<std::size_t>(capacity), TokenId{0});
  } catch (const std::bad_alloc &) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "sequence: generated storage"));
  } catch (const std::length_error &) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "sequence: generated storage"));
  }
  generated_reserved_ = true;
  return ok();
}

Result<void> Sequence::copy_history(std::uint32_t start, std::uint32_t count,
                                    std::vector<TokenId> &out) const {
  if (start > cursor_.history_len || count > cursor_.history_len - start) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "sequence: history slice out of bounds"));
  }
  if (cursor_.prompt_len != prompt_tokens_.size() ||
      generated_count_ != cursor_.emitted ||
      cursor_.prompt_len + cursor_.emitted != cursor_.history_len) {
    return fail<void>(Error(StatusCode::internal_invariant,
                            "sequence: history retention mismatch"));
  }
  try {
    out.clear();
    out.reserve(count);
    for (std::uint32_t offset = 0; offset < count; ++offset) {
      const std::uint32_t position = start + offset;
      if (position < cursor_.prompt_len) {
        out.push_back(prompt_tokens_[position]);
      } else {
        out.push_back(generated_[position - cursor_.prompt_len]);
      }
    }
  } catch (const std::bad_alloc &) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "sequence: history slice"));
  } catch (const std::length_error &) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "sequence: history slice"));
  }
  return ok();
}

void Sequence::append_generated(TokenId token) noexcept {
  if (generated_count_ < generated_.size()) {
    generated_[generated_count_] = token;
    ++generated_count_;
  }
}

Sequence::PreparedTerminal::PreparedTerminal(Sequence *sequence)
    : sequence_(sequence) {}

Sequence::PreparedTerminal::PreparedTerminal(PreparedTerminal &&other) noexcept
    : sequence_(other.sequence_) {
  other.sequence_ = nullptr;
}

Sequence::PreparedTerminal &
Sequence::PreparedTerminal::operator=(PreparedTerminal &&other) noexcept {
  if (this != &other) {
    sequence_ = other.sequence_;
    other.sequence_ = nullptr;
  }
  return *this;
}

void Sequence::PreparedTerminal::publish() && noexcept {
  if (sequence_ == nullptr) {
    return;
  }
  sequence_->terminal_ = true;
  sequence_ = nullptr;
}

Result<Sequence::PreparedTerminal> Sequence::prepare_terminal() {
  if (terminal_) {
    return fail<PreparedTerminal>(
        Error(StatusCode::invalid_argument, "sequence: already terminal"));
  }
  return ok(PreparedTerminal(this));
}

} // namespace edgellm
