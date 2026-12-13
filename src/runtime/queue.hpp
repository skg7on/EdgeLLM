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
#include <optional>
#include <vector>

#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

// Fixed-capacity token ring plus an independent terminal cell. The mailbox is
// movable; mutex/condition-variable synchronization lives in the enclosing
// control block so the ring itself stays a plain, testable data structure.
// Popping the terminal permanently closes the stream: later pops report
// `invalid_argument`, and no token can be pushed after `finish`.
class Mailbox {
public:
  static Result<Mailbox> from(std::uint32_t capacity);

  // Returns false when the ring is full or the stream is already finished.
  bool try_push(TokenEvent event) noexcept;
  bool can_push() const noexcept { return !finished() && size_ < capacity_; }

  // First terminal wins; a duplicate `finish` returns false.
  bool finish(TerminalEvent event) noexcept;

  // Token first (FIFO), then the terminal once, then `invalid_argument`. A live
  // empty mailbox reports `timeout`.
  Result<Event> try_pop() noexcept;

  std::uint32_t capacity() const noexcept { return capacity_; }
  bool finished() const noexcept { return terminal_.has_value(); }
  bool consumed() const noexcept { return consumed_; }
  bool has_event() const noexcept {
    return size_ > 0 || (terminal_.has_value() && !consumed_);
  }

private:
  explicit Mailbox(std::uint32_t capacity) noexcept;

  std::uint32_t capacity_ = 0;
  std::uint32_t head_ = 0;
  std::uint32_t size_ = 0;
  std::vector<TokenEvent> ring_;
  std::optional<TerminalEvent> terminal_;
  bool consumed_ = false;
};

} // namespace edgellm
