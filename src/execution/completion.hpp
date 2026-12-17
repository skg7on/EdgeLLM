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
#include <memory>
#include <optional>
#include <utility>
#include <variant>

#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/types.hpp>

#include "runtime/request_table.hpp"

namespace edgellm::execution {

// The RFC §14.2 execution-transaction phase. This is deliberately not the
// request-lifecycle `edgellm::Phase`: one request may be `InFlight` while its
// command transaction is `Quarantined`.
enum class Phase : std::uint8_t {
  Reserved,
  Prepared,
  Submitted,
  Completed,
  Committed,
  Aborted,
  Quarantined,
};

[[nodiscard]] const char *to_string(Phase phase) noexcept;

// A validated device-event identity. Zero is never a live event, so a backend
// that accepted work without producing one leaves the command unproven.
struct EventHandle {
  std::uint64_t value = 0;

  [[nodiscard]] explicit operator bool() const noexcept { return value != 0; }
  friend bool operator==(EventHandle, EventHandle) = default;
};

// One owner observation. Local controls leave `serial` zero; worker
// observations carry the claimed command serial and, after acceptance, the
// bound event. `epoch` is the result's self-reported epoch and is never used
// to prove retirement; only the serial and event bound before submit identify
// the physical command.
enum class ObservationKind : std::uint8_t {
  Prepared,
  Accepted,
  RejectedNoWork,
  Unproven,
  Pending,
  PollTimeout,
  Cancel,
  Deadline,
  Shutdown,
  Fence,
  Commit,
  AbortCompletion,
  DeviceLost,
  Drain,
  TeardownVerified,
};

struct Observation {
  ObservationKind kind = ObservationKind::Pending;
  std::uint64_t serial = 0;
  std::uint64_t epoch = 0;
  EventHandle event{};
};

// The proven outcome of one transactional submit.
//
// `RejectedNoWork` is legal only when the backend returned a documented
// pre-transfer failure, wrote `ELLM_TX_NO_WORK`, and left the event output
// zero. `AcceptedEvent` owns the validated owning event handle and is the only
// outcome that proves a physical command exists. `Unproven` covers a raised
// exception after a possible transfer, a malformed or foreign handle, a
// missing proof, conflicting fields or any outcome the caller cannot classify;
// it never authorizes rollback.
struct RejectedNoWork {};

class AcceptedEvent {
public:
  AcceptedEvent() noexcept = default;
  explicit AcceptedEvent(edgellm::EventHandle event) noexcept
      : event_(std::move(event)) {}
  AcceptedEvent(AcceptedEvent &&) noexcept = default;
  AcceptedEvent &operator=(AcceptedEvent &&) noexcept = default;
  AcceptedEvent(const AcceptedEvent &) = delete;
  AcceptedEvent &operator=(const AcceptedEvent &) = delete;
  ~AcceptedEvent() = default;

  [[nodiscard]] edgellm::EventHandle &event() noexcept { return event_; }
  [[nodiscard]] const edgellm::EventHandle &event() const noexcept {
    return event_;
  }

private:
  edgellm::EventHandle event_;
};

struct Unproven {};

using SubmitOutcome = std::variant<RejectedNoWork, AcceptedEvent, Unproven>;

// Submits one prepared plan through the negotiable ELLM_FEATURE_TRANSACTION
// extension into an empty candidate sequence. The source sequence named by the
// plan is never mutated. `negotiated_features` is the device/model intersection
// from `BackendSession::profile().actual.caps.feature_flags`; an extension the
// table provides but the profile did not negotiate is denied. The raw event
// handle is validated for kind and owner before `OwnedHandle::adopt`, because
// adopt releases a same-owner handle of a known kind when validation fails. The
// function never throws; every ambiguous path becomes `Unproven`.
[[nodiscard]] SubmitOutcome
submit_transaction(std::shared_ptr<BackendDomain> domain,
                   std::uint32_t negotiated_features, ellm_handle plan,
                   ellm_handle candidate) noexcept;

namespace detail {
struct StreamState;
}

class CommandStream;

// One command's RFC §14.2 transaction. A lease is retained from acceptance
// until a matching terminal fence resolves it or verified teardown destroys a
// quarantined context. Pending polls, timeouts and repeated controls never
// release it. The counters expose the resources the owner must keep charged.
class CommandLease {
public:
  CommandLease(CommandLease &&) noexcept = default;
  CommandLease &operator=(CommandLease &&) noexcept = default;
  CommandLease(const CommandLease &) = delete;
  CommandLease &operator=(const CommandLease &) = delete;
  // Fail closed. A lease destroyed before any submit can never own physical
  // work, so it frees its logical claim; a lease that may have transferred work
  // marks the one-command stream abandoned instead of silently leaving a
  // reusable serial. Only an explicit fenced decision or verified teardown may
  // retire accepted work.
  ~CommandLease();

  // Apply one observation. Returns the resulting transaction phase. An
  // observation that names serial zero, a foreign serial, a foreign live
  // event or an out-of-order phase fails closed with a typed error and leaves
  // the transaction unchanged. A delivery for an already resolved command is
  // counted and discarded, never re-adopted.
  Result<Phase> observe(const Observation &observation);

  [[nodiscard]] std::uint64_t serial() const noexcept { return serial_; }
  [[nodiscard]] RequestKey key() const noexcept { return key_; }
  [[nodiscard]] std::uint64_t epoch() const noexcept { return epoch_; }
  [[nodiscard]] Phase phase() const noexcept { return phase_; }
  [[nodiscard]] EventHandle event() const noexcept { return event_; }
  [[nodiscard]] bool resolved() const noexcept { return resolved_; }
  [[nodiscard]] std::uint32_t lease_count() const noexcept {
    return leased_ ? 1U : 0U;
  }
  [[nodiscard]] std::uint32_t release_count() const noexcept {
    return release_count_;
  }
  [[nodiscard]] std::uint32_t terminal_count() const noexcept {
    return terminal_count_;
  }
  [[nodiscard]] std::uint32_t emission_count() const noexcept {
    return emission_count_;
  }
  [[nodiscard]] std::uint32_t duplicate_count() const noexcept {
    return duplicate_count_;
  }
  [[nodiscard]] std::uint64_t retained_charge() const noexcept {
    return retained_charge_;
  }
  [[nodiscard]] std::uint32_t live_roots() const noexcept {
    return live_roots_;
  }
  [[nodiscard]] bool admission_open() const noexcept { return admission_open_; }

private:
  friend class CommandStream;

  CommandLease(std::shared_ptr<detail::StreamState> stream,
               std::uint64_t serial, RequestKey key,
               std::uint64_t epoch) noexcept;

  Result<Phase> on_prepared();
  Result<Phase> on_accepted(const Observation &observation);
  Result<Phase> on_rejected_no_work(const Observation &observation);
  Result<Phase> on_unproven(const Observation &observation);
  Result<Phase> on_pending(const Observation &observation);
  Result<Phase> on_control(ObservationKind kind);
  Result<Phase> on_fence(const Observation &observation);
  Result<Phase> on_commit(const Observation &observation);
  Result<Phase> on_abort_completion(const Observation &observation);
  Result<Phase> on_device_lost(const Observation &observation);
  Result<Phase> on_teardown_verified(const Observation &observation);

  Result<void> check_serial(const Observation &observation) const;
  Result<void> check_fence_identity(const Observation &observation) const;
  Result<void> bind_event(EventHandle event);
  // Resolve the one-command stream slot without counting a physical lease
  // release. Pre-accept abort/rejection takes no lease but must still free the
  // serial so a successor can be claimed.
  void resolve_stream() noexcept;
  void release_lease() noexcept;
  Result<Phase> duplicate();

  std::shared_ptr<detail::StreamState> stream_;
  std::uint64_t serial_ = 0;
  RequestKey key_{};
  std::uint64_t epoch_ = 0;
  EventHandle event_{};
  Phase phase_ = Phase::Reserved;
  bool resolved_ = false;
  bool leased_ = false;
  bool admission_open_ = true;
  std::optional<ObservationKind> control_won_;
  std::uint32_t release_count_ = 0;
  std::uint32_t terminal_count_ = 0;
  std::uint32_t emission_count_ = 0;
  std::uint32_t duplicate_count_ = 0;
  std::uint64_t retained_charge_ = 1;
  std::uint32_t live_roots_ = 1;
};

// The engine's one-command serial stream. Serials start at one, increase by
// one per real claim and never wrap. The contiguous resolved watermark lets a
// retired delivery be recognized and discarded before it can address a live
// successor.
class CommandStream {
public:
  CommandStream();
  CommandStream(CommandStream &&) noexcept = default;
  CommandStream &operator=(CommandStream &&) noexcept = default;
  CommandStream(const CommandStream &) = delete;
  CommandStream &operator=(const CommandStream &) = delete;
  ~CommandStream();

  // Claim the next serial for one real command. A second live claim is
  // denied; an exhausted serial space fails closed instead of wrapping.
  Result<CommandLease> claim(RequestKey key, std::uint64_t epoch);

  [[nodiscard]] std::uint64_t resolved_watermark() const noexcept;
  [[nodiscard]] std::uint64_t next_serial() const noexcept;
  [[nodiscard]] std::size_t live_count() const noexcept;
  [[nodiscard]] bool can_claim(RequestKey key) const noexcept;
  [[nodiscard]] bool is_resolved(std::uint64_t serial) const noexcept;

  // Test seam for wrap injection; production never calls it.
  void set_next_serial_for_test(std::uint64_t serial) noexcept;

private:
  std::shared_ptr<detail::StreamState> state_;
};

} // namespace edgellm::execution
