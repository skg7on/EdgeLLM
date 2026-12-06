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

  // Advances the cursor from a completed step, validating the invariants.
  Result<void> commit(const CompletedStep &step);

  // Marks the physical KV invalid after a failed, unverifiable append: rewinds
  // committed_kv to `replay_from` WITHOUT decreasing emitted/history_len, so
  // replayed history is never re-emitted.
  Result<void> invalidate_kv(std::uint32_t replay_from);

private:
  Cursor cursor_;
  std::vector<TokenId> prompt_tokens_;
  bool terminal_ = false;
};

} // namespace edgellm
