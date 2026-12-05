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

#include <cstddef>
#include <cstdint>
#include <span>

#include <edgellm/types.hpp>

namespace edgellm {

// Readiness is not success. A pending step only reports that the mock has not
// reached a terminal state yet.
enum class CompletionState : std::uint8_t { pending = 0, ok = 1, error = 2 };

struct MockEventStep {
  CompletionState state = CompletionState::pending;
  StatusCode operation_status = StatusCode::ok;
  std::uint64_t delay_ns = 0;
};

struct MockEventPoll {
  CompletionState state = CompletionState::pending;
  StatusCode operation_status = StatusCode::ok;
  std::uint64_t delay_ns = 0;
};

// Deterministic script interpreter used by M2.05. The stream owns no steps;
// the caller keeps the step array alive for the stream's lifetime. The last
// scripted step must be terminal; after it, poll() repeats the terminal
// result. A script that ends in pending fails closed with internal_invariant,
// because a consumer polling for a terminal state would otherwise hang.
class MockEventStream {
public:
  explicit MockEventStream(std::span<const MockEventStep> steps) noexcept
      : steps_(steps) {}

  [[nodiscard]] MockEventPoll poll() noexcept {
    if (steps_.empty()) {
      return {CompletionState::error, StatusCode::internal_invariant, 0};
    }
    if (index_ >= steps_.size()) {
      if (last_.state == CompletionState::pending) {
        return {CompletionState::error, StatusCode::internal_invariant, 0};
      }
      return last_;
    }
    const MockEventStep &step = steps_[index_++];
    last_ = {step.state, step.operation_status, step.delay_ns};
    return last_;
  }

  void reset() noexcept {
    index_ = 0;
    last_ = {};
  }

  [[nodiscard]] bool exhausted() const noexcept {
    return index_ >= steps_.size();
  }

private:
  std::span<const MockEventStep> steps_;
  std::size_t index_ = 0;
  MockEventPoll last_{};
};

} // namespace edgellm
