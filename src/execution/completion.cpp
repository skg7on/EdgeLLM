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

#include "execution/completion.hpp"

#include <limits>
#include <utility>

#include <common/abi_guard.hpp>

namespace edgellm::execution {
namespace detail {

// Shared by the stream and every lease it hands out. Only the owner thread
// mutates it; the counters are ordinary fields, not atomics. The one-command
// stream keeps exactly one live serial, so the state is bounded no matter how
// many commands run: `watermark` names the last contiguously resolved serial
// and `live_serial` (plus its bound event) names the only outstanding one.
struct StreamState {
  std::uint64_t next_serial = 1;
  std::uint64_t watermark = 0;
  std::uint64_t live_serial = 0;
  std::optional<EventHandle> live_event;
  // Set when a lease that may have owned accepted work is destroyed without a
  // resolution. The stream then refuses every successor instead of reusing the
  // serial, so a protocol bug can never dispatch over unretired work.
  bool abandoned = false;
};

} // namespace detail

const char *to_string(Phase phase) noexcept {
  switch (phase) {
  case Phase::Reserved:
    return "Reserved";
  case Phase::Prepared:
    return "Prepared";
  case Phase::Submitted:
    return "Submitted";
  case Phase::Completed:
    return "Completed";
  case Phase::Committed:
    return "Committed";
  case Phase::Aborted:
    return "Aborted";
  case Phase::Quarantined:
    return "Quarantined";
  }
  return "unknown";
}

CommandStream::CommandStream()
    : state_(std::make_shared<detail::StreamState>()) {}

CommandStream::~CommandStream() = default;

Result<CommandLease> CommandStream::claim(RequestKey key, std::uint64_t epoch) {
  if (epoch == 0) {
    return fail<CommandLease>(
        Error(StatusCode::invalid_argument, "completion: zero epoch"));
  }
  if (state_->abandoned) {
    return fail<CommandLease>(
        Error(StatusCode::internal_invariant,
              "completion: stream abandoned by an unresolved lease"));
  }
  if (state_->live_serial != 0) {
    return fail<CommandLease>(Error(StatusCode::resource_exhausted,
                                    "completion: a command is already live"));
  }
  if (state_->next_serial == std::numeric_limits<std::uint64_t>::max()) {
    return fail<CommandLease>(
        Error(StatusCode::resource_exhausted, "completion: serial exhausted"));
  }
  const std::uint64_t serial = state_->next_serial++;
  state_->live_serial = serial;
  state_->live_event.reset();
  return ok(CommandLease(state_, serial, key, epoch));
}

std::uint64_t CommandStream::resolved_watermark() const noexcept {
  return state_->watermark;
}

std::uint64_t CommandStream::next_serial() const noexcept {
  return state_->next_serial;
}

std::size_t CommandStream::live_count() const noexcept {
  return state_->live_serial != 0 ? 1U : 0U;
}

bool CommandStream::can_claim(RequestKey key) const noexcept {
  (void)key; // one live command blocks every claim, including reuse.
  return state_->live_serial == 0;
}

bool CommandStream::is_resolved(std::uint64_t serial) const noexcept {
  // Serials are issued contiguously and only the one live command may be
  // unresolved, so everything at or below the watermark has resolved.
  return serial != 0 && serial <= state_->watermark;
}

void CommandStream::set_next_serial_for_test(std::uint64_t serial) noexcept {
  state_->next_serial = serial;
}

CommandLease::CommandLease(std::shared_ptr<detail::StreamState> stream,
                           std::uint64_t serial, RequestKey key,
                           std::uint64_t epoch) noexcept
    : stream_(std::move(stream)), serial_(serial), key_(key), epoch_(epoch) {}

CommandLease::~CommandLease() {
  if (resolved_ || !stream_) {
    return;
  }
  if (phase_ == Phase::Reserved || phase_ == Phase::Prepared) {
    // No submit was ever attempted, so no physical command can exist. Free the
    // logical claim so the one-command stream can admit a successor.
    resolve_stream();
    return;
  }
  // Submitted/completed/quarantined work may exist and needs a fence or
  // verified teardown. Never silently recycle its serial: block every
  // successor and require the engine to quarantine.
  stream_->abandoned = true;
}

Result<Phase> CommandLease::observe(const Observation &observation) {
  switch (observation.kind) {
  case ObservationKind::Prepared:
    return on_prepared();
  case ObservationKind::Accepted:
    return on_accepted(observation);
  case ObservationKind::RejectedNoWork:
    return on_rejected_no_work(observation);
  case ObservationKind::Unproven:
    return on_unproven(observation);
  case ObservationKind::Pending:
  case ObservationKind::PollTimeout:
    return on_pending(observation);
  case ObservationKind::Cancel:
  case ObservationKind::Deadline:
  case ObservationKind::Shutdown:
    return on_control(observation.kind);
  case ObservationKind::Fence:
    return on_fence(observation);
  case ObservationKind::Commit:
    return on_commit(observation);
  case ObservationKind::AbortCompletion:
    return on_abort_completion(observation);
  case ObservationKind::DeviceLost:
    return on_device_lost(observation);
  case ObservationKind::Drain:
    // An ordinary drain grants no completion proof and never releases.
    return ok(phase_);
  case ObservationKind::TeardownVerified:
    return on_teardown_verified(observation);
  }
  return fail<Phase>(
      Error(StatusCode::internal_invariant, "completion: unknown observation"));
}

Result<Phase> CommandLease::on_prepared() {
  switch (phase_) {
  case Phase::Reserved:
    phase_ = Phase::Prepared;
    return ok(phase_);
  case Phase::Prepared:
    return ok(phase_);
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: prepare out of order"));
  }
}

Result<Phase> CommandLease::on_accepted(const Observation &observation) {
  auto serial = check_serial(observation);
  if (!serial) {
    return fail<Phase>(serial.error());
  }
  if (phase_ != Phase::Prepared) {
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: accept out of order"));
  }
  if (observation.event.value == 0) {
    // The backend may have accepted a write but produced no event. Nothing
    // proves the command's physical identity, so keep the original root, the
    // candidate write, the metadata and the charge, and close admission until
    // verified teardown destroys the context.
    phase_ = Phase::Quarantined;
    leased_ = true;
    admission_open_ = false;
    live_roots_ = 2;
    return ok(phase_);
  }
  // Bind the event to the serial claimed before submit; this is the only
  // identity a later fence may present. The result's epoch is not trusted.
  auto bound = bind_event(observation.event);
  if (!bound) {
    return fail<Phase>(bound.error());
  }
  event_ = observation.event;
  phase_ = Phase::Submitted;
  leased_ = true;
  live_roots_ = 2;
  return ok(phase_);
}

Result<Phase>
CommandLease::on_rejected_no_work(const Observation &observation) {
  auto serial = check_serial(observation);
  if (!serial) {
    return fail<Phase>(serial.error());
  }
  switch (phase_) {
  case Phase::Reserved:
  case Phase::Prepared:
    phase_ = Phase::Aborted;
    resolved_ = true;
    retained_charge_ = 0;
    ++terminal_count_;
    // No physical lease was ever taken, but the claim itself must be freed or
    // the one-command stream wedges and no successor can be admitted.
    resolve_stream();
    return ok(phase_);
  case Phase::Committed:
  case Phase::Aborted:
    return duplicate();
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: rejection out of order"));
  }
}

Result<Phase> CommandLease::on_unproven(const Observation &observation) {
  auto serial = check_serial(observation);
  if (!serial) {
    return fail<Phase>(serial.error());
  }
  switch (phase_) {
  case Phase::Prepared:
  case Phase::Submitted:
  case Phase::Completed:
    phase_ = Phase::Quarantined;
    leased_ = true;
    admission_open_ = false;
    live_roots_ = 2;
    return ok(phase_);
  case Phase::Quarantined:
    return duplicate();
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: unproven out of order"));
  }
}

Result<Phase> CommandLease::on_pending(const Observation &observation) {
  auto serial = check_serial(observation);
  if (!serial) {
    return fail<Phase>(serial.error());
  }
  if (phase_ == Phase::Submitted) {
    return ok(phase_);
  }
  if (phase_ == Phase::Committed || phase_ == Phase::Aborted) {
    return duplicate();
  }
  return fail<Phase>(Error(StatusCode::internal_invariant,
                           "completion: poll without a submitted command"));
}

Result<Phase> CommandLease::on_control(ObservationKind kind) {
  switch (phase_) {
  case Phase::Reserved:
  case Phase::Prepared:
    phase_ = Phase::Aborted;
    resolved_ = true;
    retained_charge_ = 0;
    control_won_ = kind;
    ++terminal_count_;
    // A control that wins before submit aborts without a physical lease, but
    // still releases the logical claim so a successor can be admitted.
    resolve_stream();
    return ok(phase_);
  case Phase::Submitted:
  case Phase::Completed:
  case Phase::Quarantined:
    if (!control_won_) {
      control_won_ = kind;
      ++terminal_count_;
    }
    return ok(phase_);
  case Phase::Committed:
  case Phase::Aborted:
    return ok(phase_);
  }
  return fail<Phase>(
      Error(StatusCode::internal_invariant, "completion: bad control"));
}

Result<Phase> CommandLease::on_fence(const Observation &observation) {
  auto identity = check_fence_identity(observation);
  if (!identity) {
    return fail<Phase>(identity.error());
  }
  switch (phase_) {
  case Phase::Submitted:
    phase_ = Phase::Completed;
    return ok(phase_);
  case Phase::Completed:
    return ok(phase_);
  case Phase::Committed:
  case Phase::Aborted:
    return duplicate();
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: fence out of order"));
  }
}

Result<Phase> CommandLease::on_commit(const Observation &observation) {
  auto identity = check_fence_identity(observation);
  if (!identity) {
    return fail<Phase>(identity.error());
  }
  switch (phase_) {
  case Phase::Completed:
    if (control_won_) {
      phase_ = Phase::Aborted;
      resolved_ = true;
      retained_charge_ = 0;
      live_roots_ = 1;
      release_lease();
      return ok(phase_);
    }
    phase_ = Phase::Committed;
    resolved_ = true;
    retained_charge_ = 0;
    live_roots_ = 1;
    ++terminal_count_;
    ++emission_count_;
    release_lease();
    return ok(phase_);
  case Phase::Committed:
  case Phase::Aborted:
    return duplicate();
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: commit out of order"));
  }
}

Result<Phase>
CommandLease::on_abort_completion(const Observation &observation) {
  auto identity = check_fence_identity(observation);
  if (!identity) {
    return fail<Phase>(identity.error());
  }
  switch (phase_) {
  case Phase::Completed:
    phase_ = Phase::Aborted;
    resolved_ = true;
    retained_charge_ = 0;
    live_roots_ = 1;
    if (!control_won_) {
      ++terminal_count_;
    }
    release_lease();
    return ok(phase_);
  case Phase::Committed:
  case Phase::Aborted:
    return duplicate();
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: fenced abort out of order"));
  }
}

Result<Phase> CommandLease::on_device_lost(const Observation &observation) {
  auto serial = check_serial(observation);
  if (!serial) {
    return fail<Phase>(serial.error());
  }
  switch (phase_) {
  case Phase::Submitted:
  case Phase::Completed:
    phase_ = Phase::Quarantined;
    leased_ = true;
    admission_open_ = false;
    live_roots_ = 2;
    return ok(phase_);
  case Phase::Quarantined:
    return duplicate();
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: device loss out of order"));
  }
}

Result<Phase>
CommandLease::on_teardown_verified(const Observation &observation) {
  if (observation.serial != 0 && observation.serial != serial_) {
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: teardown names a foreign serial"));
  }
  switch (phase_) {
  case Phase::Quarantined:
    phase_ = Phase::Aborted;
    resolved_ = true;
    retained_charge_ = 0;
    live_roots_ = 0;
    if (!control_won_) {
      ++terminal_count_;
    }
    release_lease();
    return ok(phase_);
  case Phase::Committed:
  case Phase::Aborted:
    return duplicate();
  default:
    return fail<Phase>(Error(StatusCode::internal_invariant,
                             "completion: teardown without quarantine"));
  }
}

Result<void> CommandLease::check_serial(const Observation &observation) const {
  if (observation.serial == 0) {
    return fail<void>(
        Error(StatusCode::internal_invariant, "completion: zero serial"));
  }
  if (observation.serial != serial_) {
    return fail<void>(
        Error(StatusCode::internal_invariant, "completion: foreign serial"));
  }
  return ok();
}

Result<void>
CommandLease::check_fence_identity(const Observation &observation) const {
  auto serial = check_serial(observation);
  if (!serial) {
    return serial;
  }
  if (event_.value == 0) {
    return fail<void>(Error(StatusCode::internal_invariant,
                            "completion: fence without a bound event"));
  }
  if (!(observation.event == event_)) {
    return fail<void>(Error(StatusCode::internal_invariant,
                            "completion: foreign live event"));
  }
  return ok();
}

Result<void> CommandLease::bind_event(EventHandle event) {
  if (event.value == 0) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "completion: zero event"));
  }
  detail::StreamState &state = *stream_;
  if (state.live_serial != serial_) {
    return fail<void>(
        Error(StatusCode::internal_invariant, "completion: serial not live"));
  }
  if (state.live_event.has_value() && !(state.live_event.value() == event)) {
    return fail<void>(Error(StatusCode::internal_invariant,
                            "completion: serial rebound to a new event"));
  }
  state.live_event = event;
  return ok();
}

void CommandLease::resolve_stream() noexcept {
  detail::StreamState &state = *stream_;
  if (state.live_serial != serial_) {
    return; // already resolved, or never the live command
  }
  state.live_serial = 0;
  state.live_event.reset();
  // Serials are contiguous, so the watermark advances by exactly one. A gap
  // introduced only by the wrap test seam stops it rather than scanning.
  if (state.watermark != std::numeric_limits<std::uint64_t>::max() &&
      serial_ == state.watermark + 1) {
    state.watermark = serial_;
  }
}

void CommandLease::release_lease() noexcept {
  if (!leased_) {
    return;
  }
  leased_ = false;
  ++release_count_;
  resolve_stream();
}

Result<Phase> CommandLease::duplicate() {
  ++duplicate_count_;
  return ok(phase_);
}

SubmitOutcome submit_transaction(std::shared_ptr<BackendDomain> domain,
                                 std::uint32_t negotiated_features,
                                 ellm_handle plan,
                                 ellm_handle candidate) noexcept {
  if (!domain) {
    return Unproven{};
  }
  const ellm_backend_api &api = domain->api();
  // Never build the extension against a table that cannot interpret it, and
  // never dispatch an extension the session did not negotiate. The table bit
  // alone is not consent: only the device/model intersection authorizes it.
  if (api.submit == nullptr ||
      (api.provided_features & ELLM_FEATURE_TRANSACTION) == 0 ||
      (negotiated_features & ELLM_FEATURE_TRANSACTION) == 0) {
    return Unproven{};
  }

  ellm_tx_submit_desc desc{};
  desc.base.header.abi_version = ELLM_ABI_VERSION;
  desc.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc));
  desc.base.plan = plan;
  ellm_handle raw_event = ELLM_HANDLE_INVALID;
  desc.base.event_out = &raw_event;
  desc.tag = ELLM_TX_SUBMIT;
  desc.reserved = 0;
  desc.candidate = candidate;
  std::uint32_t outcome = ELLM_TX_UNPROVEN;
  desc.outcome_out = &outcome;

  const ellm_status status = guard_thunk([&]() -> ellm_status {
    return api.submit(reinterpret_cast<const ellm_submit_desc *>(&desc));
  });

  const bool zero_event = raw_event == ELLM_HANDLE_INVALID;
  const bool no_work = outcome == ELLM_TX_NO_WORK && zero_event;

  switch (status) {
  case ELLM_STATUS_OK:
    break;
  case ELLM_STATUS_UNSUPPORTED_CAPABILITY:
  case ELLM_STATUS_INVALID_ARGUMENT:
  case ELLM_STATUS_RESOURCE_EXHAUSTED:
  case ELLM_STATUS_BACKPRESSURE:
  case ELLM_STATUS_IO_ERROR:
  case ELLM_STATUS_CANCELLED:
  case ELLM_STATUS_DEADLINE_EXCEEDED:
  case ELLM_STATUS_ABI_MISMATCH:
    // A documented pre-transfer failure may roll back only with the explicit
    // no-work proof and a zero event. Anything else may have transferred.
    return no_work ? SubmitOutcome{RejectedNoWork{}}
                   : SubmitOutcome{Unproven{}};
  default:
    // internal_invariant, device loss and invented statuses are ambiguous: an
    // exception or a partial call may already have transferred the write.
    return Unproven{};
  }

  if (outcome == ELLM_TX_NO_WORK) {
    return zero_event ? SubmitOutcome{RejectedNoWork{}}
                      : SubmitOutcome{Unproven{}};
  }
  if (outcome != ELLM_TX_ACCEPTED) {
    return Unproven{};
  }
  if (zero_event) {
    // Accepted work without an event leaves the physical command unprovable.
    return Unproven{};
  }
  // Validate the raw handle before adopt: adopt releases a same-owner handle of
  // a known kind when its own validation fails, which would destroy a foreign
  // record instead of reporting it.
  if (ellm_handle_kind(raw_event) != ELLM_HANDLE_EVENT ||
      ellm_handle_owner(raw_event) != domain->owner()) {
    return Unproven{};
  }
  auto adopted = edgellm::EventHandle::adopt(std::move(domain), raw_event);
  if (!adopted) {
    return Unproven{};
  }
  return SubmitOutcome{AcceptedEvent(std::move(adopted).value())};
}

} // namespace edgellm::execution
