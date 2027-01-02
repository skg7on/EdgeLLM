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
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

// Key/value cache precision requested for a loaded model. There is no
// implicit conversion: a backend that cannot honor the requested precision
// rejects the load with `unsupported_capability`.
enum class KvPrecision : std::uint8_t { fp32, fp16, bf16 };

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

// Validated engine configuration: one built-in backend identity and the
// application byte limit enforced by the engine ledger. `from` rejects an
// empty or NUL-embedded backend ID and a zero byte limit with
// `invalid_argument`; backend availability is resolved by `Engine::create`.
class EngineConfig {
public:
  static Result<EngineConfig> from(std::string backend_id,
                                   std::uint64_t application_bytes);

  [[nodiscard]] std::string_view backend_id() const noexcept {
    return backend_id_;
  }
  [[nodiscard]] std::uint64_t application_bytes() const noexcept {
    return application_bytes_;
  }

private:
  EngineConfig(std::string backend_id, std::uint64_t application_bytes);

  std::string backend_id_;
  std::uint64_t application_bytes_ = 0;
};

// Validated model configuration: the local snapshot directory and the
// requested KV precision. `from` rejects an empty or NUL-embedded root with
// `invalid_argument`; the directory contents are resolved and verified at
// load time.
class ModelConfig {
public:
  using KvPrecision = edgellm::KvPrecision;

  static Result<ModelConfig> from(std::string root, KvPrecision kv);

  [[nodiscard]] std::string_view root() const noexcept { return root_; }
  [[nodiscard]] edgellm::KvPrecision kv() const noexcept { return kv_; }

private:
  ModelConfig(std::string root, KvPrecision kv);

  std::string root_;
  KvPrecision kv_ = KvPrecision::fp32;
};

// Read-only description of the engine's single loaded model binding. It owns
// its strings and carries no device handle or release obligation; the engine
// owns the binding and its lifetime. The accessors return views into this
// object.
class ModelHandle {
public:
  ModelHandle(const ModelHandle &) = default;
  ModelHandle(ModelHandle &&) noexcept = default;
  ModelHandle &operator=(const ModelHandle &) = default;
  ModelHandle &operator=(ModelHandle &&) noexcept = default;
  ~ModelHandle() = default;

  [[nodiscard]] std::string_view backend_id() const noexcept {
    return backend_id_;
  }
  [[nodiscard]] std::string_view lock_id() const noexcept { return lock_id_; }
  [[nodiscard]] KvPrecision kv() const noexcept { return kv_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::uint32_t max_query() const noexcept { return max_query_; }
  [[nodiscard]] std::uint32_t max_batch() const noexcept { return max_batch_; }

private:
  friend class Engine;
  friend class EngineAccess;

  ModelHandle(std::string backend_id, std::string lock_id, KvPrecision kv,
              std::uint32_t max_context, std::uint32_t max_query,
              std::uint32_t max_batch)
      : backend_id_(std::move(backend_id)), lock_id_(std::move(lock_id)),
        kv_(kv), max_context_(max_context), max_query_(max_query),
        max_batch_(max_batch) {}

  std::string backend_id_;
  std::string lock_id_;
  KvPrecision kv_ = KvPrecision::fp32;
  std::uint32_t max_context_ = 0;
  std::uint32_t max_query_ = 0;
  std::uint32_t max_batch_ = 0;
};

// Bounded asynchronous engine. `Engine::create` validates the backend ID
// against the built-in registration and yields an unloaded engine;
// `load_model` resolves one verified model and binds it to the single owner,
// device worker and memory ledger. The lifecycle is
// `unloaded -> loaded -> closing -> drained`: setup (`create`, `load_model`,
// `shutdown`) is serialized by the caller before the loaded engine is shared.
// Once loaded, `submit`, `poll` and `cancel` follow the M2.01 threading
// contract: each `RequestHandle` has one consumer and dropped handles signal
// cancellation.
class Engine {
public:
  [[nodiscard]] static Result<std::unique_ptr<Engine>>
  create(EngineConfig config);

  [[nodiscard]] Result<ModelHandle> load_model(ModelConfig config);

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
