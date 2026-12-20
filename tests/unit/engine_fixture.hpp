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
#include <deque>
#include <memory>
#include <vector>

#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"

namespace edgellm::test {

// A synchronous, deterministic device seam: every dispatched step immediately
// returns a result that samples one token until `max_new_tokens` is reached.
// The step results buffer in a deque so the owner may have several outstanding.
class DeterministicStepSource : public edgellm::StepSource {
public:
  explicit DeterministicStepSource(std::uint32_t max_new) : max_new_(max_new) {}

  Result<void> start(StepTicket ticket) override {
    // Progress is per slot lifetime, not per dispatch: interleaved requests at
    // different slots must not reset each other, while a recycled slot must
    // not inherit its predecessor's count.
    if (progress_.size() <= ticket.key.slot) {
      progress_.resize(ticket.key.slot + 1, SlotProgress{0, 0});
    }
    SlotProgress &progress = progress_[ticket.key.slot];
    if (progress.generation != ticket.key.generation) {
      progress.generation = ticket.key.generation;
      progress.emitted = 0;
    }
    std::uint32_t &emitted = progress.emitted;

    StepResult result;
    result.key = ticket.key;
    result.epoch = ticket.epoch;
    result.processed_count = ticket.query_count;
    if (emitted < max_new_) {
      result.has_token = true;
      result.token = static_cast<TokenId>(100 + ticket.key.slot + emitted);
      ++emitted;
    }
    if (emitted >= max_new_) {
      result.finished = true;
      result.finish_reason = EndReason::max_tokens;
    }
    results_.push_back(result);
    return ok();
  }

  std::optional<StepResult> poll() override {
    if (results_.empty()) {
      return std::nullopt;
    }
    StepResult result = results_.front();
    results_.pop_front();
    return result;
  }

private:
  struct SlotProgress {
    std::uint32_t generation = 0;
    std::uint32_t emitted = 0;
  };

  std::uint32_t max_new_;
  std::vector<SlotProgress> progress_;
  std::deque<StepResult> results_;
};

// Builds an engine bound to a profile and the given clock and step source.
inline Result<std::unique_ptr<Engine>>
build_engine(RawLimits raw, std::shared_ptr<Clock> clock,
             std::unique_ptr<StepSource> source) {
  auto limits = EngineLimits::from(raw);
  if (!limits) {
    return fail<std::unique_ptr<Engine>>(limits.error());
  }
  return EngineAccess::start(std::move(limits.value()), std::move(clock),
                             std::move(source));
}

} // namespace edgellm::test
