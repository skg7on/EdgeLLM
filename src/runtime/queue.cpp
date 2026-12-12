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

#include "runtime/queue.hpp"

namespace edgellm {

Mailbox::Mailbox(std::uint32_t capacity) noexcept
    : capacity_(capacity), ring_(capacity) {}

Result<Mailbox> Mailbox::from(std::uint32_t capacity) {
  if (capacity == 0) {
    return fail<Mailbox>(
        Error(StatusCode::invalid_argument, "mailbox: zero token capacity"));
  }
  return ok(Mailbox(capacity));
}

bool Mailbox::try_push(TokenEvent event) noexcept {
  if (finished() || size_ == capacity_) {
    return false;
  }
  ring_[(head_ + size_) % capacity_] = event;
  ++size_;
  return true;
}

bool Mailbox::finish(TerminalEvent event) noexcept {
  if (finished()) {
    return false;
  }
  terminal_ = event;
  return true;
}

Result<Event> Mailbox::try_pop() noexcept {
  if (size_ > 0) {
    TokenEvent event = ring_[head_];
    head_ = (head_ + 1) % capacity_;
    --size_;
    return ok(Event(event));
  }
  if (finished()) {
    if (consumed_) {
      return fail<Event>(
          Error(StatusCode::invalid_argument, "mailbox: stream exhausted"));
    }
    consumed_ = true;
    return ok(Event(*terminal_));
  }
  return fail<Event>(Error(StatusCode::timeout, "mailbox: no event ready"));
}

} // namespace edgellm
