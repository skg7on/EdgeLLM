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

Result<void> Sequence::invalidate_kv(std::uint32_t replay_from) {
  if (terminal_) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "sequence: cannot replay after terminal"));
  }
  if (replay_from > cursor_.committed_kv) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "sequence: replay point exceeds committed prefix"));
  }
  cursor_.committed_kv = replay_from;
  return ok();
}

} // namespace edgellm
