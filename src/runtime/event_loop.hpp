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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>

#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "runtime/request_table.hpp"

namespace edgellm {

// Lifetime-safe owner wake handle. The engine hands one to its clock and step
// source; signalling it sets the owner's persistent work flag and wakes its
// wait. It retains only a weak reference, so a late signal after engine
// destruction is harmless.
class WakeSignal {
public:
  virtual ~WakeSignal() = default;
  virtual void signal() noexcept = 0;
};

// Monotonic time source. SteadyClock wraps the process clock; ManualClock is
// injected by tests to drive deterministic virtual time. Both accept a wake
// signal from the engine so a time advance or an asynchronous completion can
// wake an idle owner instead of relying on a real-time poll.
class Clock {
public:
  virtual ~Clock() = default;
  virtual Deadline now() const = 0;

  // Real time the owner may block before `deadline`. `nullopt` means the clock
  // is externally driven: `now()` only changes when the driver advances it, so
  // the owner must wait for a wake signal rather than for real time to pass.
  virtual std::optional<std::chrono::milliseconds>
  real_delay_until(Deadline deadline) const {
    const Deadline current = now();
    if (deadline <= current) {
      return std::chrono::milliseconds(0);
    }
    auto delay = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - current);
    if (delay.count() == 0) {
      delay = std::chrono::milliseconds(1);
    }
    return delay;
  }

  virtual void set_wake_signal(std::shared_ptr<WakeSignal> signal) {
    (void)signal;
  }
};

class SteadyClock final : public Clock {
public:
  Deadline now() const override { return std::chrono::steady_clock::now(); }
};

class ManualClock final : public Clock {
public:
  Deadline now() const override { return now_.load(std::memory_order_acquire); }

  void advance(std::chrono::nanoseconds delta) noexcept {
    now_.store(now_.load(std::memory_order_relaxed) + delta,
               std::memory_order_release);
    signal_wake();
  }

  void set(Deadline when) noexcept {
    now_.store(when, std::memory_order_release);
    signal_wake();
  }

  std::optional<std::chrono::milliseconds>
  real_delay_until(Deadline) const override {
    return std::nullopt;
  }

  void set_wake_signal(std::shared_ptr<WakeSignal> signal) override {
    wake_ = std::move(signal);
  }

private:
  void signal_wake() noexcept {
    if (wake_) {
      wake_->signal();
    }
  }

  std::atomic<Deadline> now_{};
  std::shared_ptr<WakeSignal> wake_;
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

  // Binds a lifetime-safe owner wake handle. Asynchronous sources publish a
  // result into bounded storage, release their own lock, then signal so an
  // idle owner observes the completion without a shutdown or unrelated
  // command. Synchronous sources may ignore it.
  virtual void set_wake_signal(std::shared_ptr<WakeSignal> signal) {
    (void)signal;
  }

  // Blocks until a result may be ready or the timeout elapses, used only
  // during the shutdown drain. The default waits the whole slice; asynchronous
  // sources override with a condition variable signalled on completion.
  virtual void wait_ready(std::chrono::milliseconds timeout) {
    std::this_thread::sleep_for(timeout);
  }
};

} // namespace edgellm
