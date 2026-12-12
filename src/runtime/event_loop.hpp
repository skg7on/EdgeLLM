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

#include <chrono>
#include <cstdint>
#include <optional>
#include <thread>

#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "runtime/request_table.hpp"

namespace edgellm {

// Monotonic time source. SteadyClock wraps the process clock; ManualClock is
// injected by tests to drive deterministic virtual time.
class Clock {
public:
  virtual ~Clock() = default;
  virtual Deadline now() const = 0;
};

class SteadyClock final : public Clock {
public:
  Deadline now() const override { return std::chrono::steady_clock::now(); }
};

class ManualClock final : public Clock {
public:
  Deadline now() const override { return now_; }
  void advance(std::chrono::nanoseconds delta) noexcept { now_ += delta; }
  void set(Deadline when) noexcept { now_ = when; }

private:
  Deadline now_{};
};

// One dispatch to the device owner. The ticket owns its identity and the
// progress it expects; the backend answers exactly one step.
struct StepTicket {
  RequestKey key{};
  std::uint64_t epoch = 0;
  std::uint32_t prior_kv = 0;
  std::uint32_t query_count = 0;
  std::uint32_t emit_policy = 0;
};

// The answer to one step: a committed delta, an optional sampled token and an
// optional terminal disposition.
struct StepResult {
  RequestKey key{};
  std::uint64_t epoch = 0;
  std::uint32_t processed_count = 0;
  bool has_token = false;
  TokenId token = -1;
  bool finished = false;
  EndReason finish_reason = EndReason::max_tokens;
  StatusCode error = StatusCode::ok;
};

// The device-owner seam. `start` accepts one outstanding step; a bounded
// return cell holds at most one `StepResult` for that ticket.
class StepSource {
public:
  virtual ~StepSource() = default;
  virtual Result<void> start(StepTicket ticket) = 0;
  virtual std::optional<StepResult> poll() = 0;

  // Blocks until a result may be ready or the timeout elapses, used only
  // during the shutdown drain. The default waits the whole slice; asynchronous
  // sources override with a condition variable signalled on completion.
  virtual void wait_ready(std::chrono::milliseconds timeout) {
    std::this_thread::sleep_for(timeout);
  }
};

} // namespace edgellm
