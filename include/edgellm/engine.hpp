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
#include <memory>
#include <variant>
#include <vector>

#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

// External request identity. Unique and monotonic across the engine lifetime,
// independent of slot reuse; zero is never a live ID.
using RequestId = std::uint64_t;

// Monotonic deadline, compared against the owner's injected clock.
using Deadline = std::chrono::steady_clock::time_point;

// Provenance of the execution step that produced a published event. `epoch` is
// the per-step dispatch/plan epoch of the ticket or plan that created the
// observation; the cursors are its KV commit range (`prior_kv` ->
// `prior_kv + query_count`). A zero `epoch` means "no producing step": a
// control terminal published before any claim, or a driver-level observation.
// The fields travel with the event itself, so a reader cannot observe the
// identity of a later publication in place of the step that produced it.
struct EventProvenance {
  std::uint64_t epoch = 0;
  std::uint64_t cursor_before = 0;
  std::uint64_t cursor_after = 0;
};

// One emitted token. `position` is zero-based in the complete history, so the
// first generated token is at position == prompt length. `provenance` is
// stamped at publication from the producing step; the default keeps aggregate
// construction source-compatible.
struct TokenEvent {
  RequestId id;
  TokenId token;
  std::uint32_t position;
  EventProvenance provenance{};
};

// Why a request reached a terminal outcome. Distinct from the status code the
// terminal carries: slow_reader maps to `backpressure`, deadline to
// `deadline_exceeded`, and so on.
enum class EndReason : std::uint8_t {
  max_tokens,
  eos,
  stop,
  cancelled,
  deadline,
  slow_reader,
  shutdown,
  failed,
};

// A terminal outcome. Named factories pin the reason-to-status mapping so the
// terminal path never allocates a string or pushes a control message.
class TerminalEvent {
public:
  static TerminalEvent max_tokens(RequestId id) noexcept;
  static TerminalEvent eos(RequestId id) noexcept;
  static TerminalEvent stop(RequestId id) noexcept;
  static TerminalEvent cancelled(RequestId id) noexcept;
  static TerminalEvent deadline(RequestId id) noexcept;
  static TerminalEvent slow_reader(RequestId id) noexcept;
  static TerminalEvent shutdown(RequestId id) noexcept;
  static TerminalEvent failed(RequestId id, StatusCode status) noexcept;

  RequestId id() const noexcept { return id_; }
  EndReason reason() const noexcept { return reason_; }
  StatusCode status() const noexcept { return status_; }
  const EventProvenance &provenance() const noexcept { return provenance_; }

  // Publication stamps the producing step before the mailbox push. Named
  // factories leave the default {0,0,0}, which means "no producing step".
  void set_provenance(EventProvenance provenance) noexcept {
    provenance_ = provenance;
  }

private:
  TerminalEvent(RequestId id, EndReason reason, StatusCode status) noexcept;

  RequestId id_ = 0;
  EndReason reason_ = EndReason::cancelled;
  StatusCode status_ = StatusCode::cancelled;
  EventProvenance provenance_{};
};

// One poll outcome: a token or a terminal. A poll timeout is a failed
// `Result<Event>` carrying `StatusCode::timeout`, never a terminal event.
using Event = std::variant<TokenEvent, TerminalEvent>;

// A validated request. Construction is private: use `RequestSpec::from`, which
// rejects an empty prompt, negative token IDs and history length overflow.
// Vocabulary, configured limits and context are validated at admission.
class RequestSpec {
public:
  static Result<RequestSpec> from(std::vector<TokenId> prompt,
                                  std::uint32_t max_new_tokens,
                                  SamplingOptions sampling,
                                  std::uint64_t isolation_domain,
                                  Deadline deadline, std::uint64_t seed = 0);

  const std::vector<TokenId> &prompt() const noexcept { return prompt_; }
  std::uint32_t max_new_tokens() const noexcept { return max_new_tokens_; }
  const SamplingOptions &sampling() const noexcept { return sampling_; }
  std::uint64_t isolation_domain() const noexcept { return isolation_domain_; }
  Deadline deadline() const noexcept { return deadline_; }
  std::uint64_t seed() const noexcept { return seed_; }

private:
  RequestSpec() = default;

  std::vector<TokenId> prompt_;
  std::uint32_t max_new_tokens_ = 0;
  SamplingOptions sampling_ = SamplingOptions::greedy();
  std::uint64_t isolation_domain_ = 0;
  Deadline deadline_{};
  std::uint64_t seed_ = 0;
};

// Move-only client handle. Each handle has exactly one consumer; moving
// transfers that obligation, and a moved-from handle reports `id() == 0`.
// Dropping a live handle detaches the reader and signals cancellation, while
// the engine retains any submitted device lease until a real fence.
class RequestHandle {
public:
  RequestHandle() = default;
  RequestHandle(RequestHandle &&) noexcept;
  RequestHandle &operator=(RequestHandle &&) noexcept;
  RequestHandle(const RequestHandle &) = delete;
  RequestHandle &operator=(const RequestHandle &) = delete;
  ~RequestHandle();

  RequestId id() const noexcept { return id_; }
  explicit operator bool() const noexcept { return id_ != 0; }
  void reset() noexcept;

private:
  friend class Engine;
  friend class Ingress;
  friend class EngineAccess;

  RequestId id_ = 0;
  std::shared_ptr<struct RequestControl> control_;
};

// Bounded asynchronous engine. One owner thread mutates lifecycle state;
// callers enqueue work through `submit` and observe through `poll`. The engine
// is constructed through the internal `EngineAccess` until M2.06 publishes the
// portable embedding constructor.
class Engine {
public:
  Result<RequestHandle> submit(RequestSpec request);
  Result<Event> poll(RequestHandle &handle, std::chrono::milliseconds timeout);
  void cancel(RequestId id) noexcept;
  Result<void> shutdown(std::chrono::milliseconds timeout);

  ~Engine();
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;

private:
  Engine();
  friend class EngineAccess;

  std::unique_ptr<struct EngineImpl> impl_;
};

} // namespace edgellm
