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

// T-M2-03.protocol: the RFC §14.2 execution transaction.
//
// These scripts drive one engine-local command through reserve -> prepare ->
// accept, then cancellation, deadline or shutdown, repeated controls, a poll
// timeout and a pending poll before the matching terminal fence. The command
// lease, its charge and both dense roots must survive every non-terminal
// observation and be released exactly once. A second script drops the event
// after the backend accepted a write: the ambiguous command must quarantine,
// close admission and retain both roots until verified teardown proves the
// context is destroyed. An ordinary drain never authorizes release.
//
// Time is manual: the script advances a tick at each boundary. Worker
// observations carry a deliberately wrong epoch to prove the lease never
// infers retirement from a result's self-reported epoch.

#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>

#include <edgellm/types.hpp>
#include <execution/completion.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::RequestKey;
using edgellm::StatusCode;
using edgellm::execution::CommandLease;
using edgellm::execution::CommandStream;
using edgellm::execution::EventHandle;
using edgellm::execution::Observation;
using edgellm::execution::ObservationKind;
using edgellm::execution::Phase;

// The transaction phase must stay a distinct type from the request lifecycle
// phase so a request and its command transaction cannot be compared by value.
static_assert(
    !std::is_same_v<edgellm::Phase, edgellm::execution::Phase>,
    "execution::Phase must not alias the request-lifecycle edgellm::Phase");

// Deterministic manual time. The protocol is synchronous in Task 1; the tick
// only orders the boundaries the scripts capture, exactly as the owner will
// stamp worker observations in Task 5.
struct ManualTime {
  std::uint64_t tick = 0;
  std::uint64_t advance() noexcept { return ++tick; }
};

// A worker observation bound to the live command's serial. The epoch is the
// worker's self-report and is intentionally not trusted for proof.
Observation worker(ObservationKind kind, const CommandLease &lease,
                   EventHandle event, std::uint64_t epoch) {
  return Observation{kind, lease.serial(), epoch, event};
}

// Pure control observations are owner-local and name no serial.
Observation control(ObservationKind kind) {
  Observation observation;
  observation.kind = kind;
  return observation;
}

void run_control_then_fence(ObservationKind control_kind,
                            const char *script_name) {
  CommandStream stream;
  const RequestKey key{7, 3};
  const std::uint64_t epoch = 11;
  const EventHandle event{0x5eed};

  ManualTime time;
  auto claimed = stream.claim(key, epoch);
  CHECK(claimed.has_value());
  if (!claimed) {
    return;
  }
  CommandLease lease = std::move(claimed).value();
  CHECK(lease.serial() == 1);
  CHECK(lease.key() == key);
  CHECK(lease.phase() == Phase::Reserved);
  CHECK(lease.lease_count() == 0);
  CHECK(stream.resolved_watermark() == 0);

  time.advance();
  auto prepared = lease.observe(control(ObservationKind::Prepared));
  CHECK(prepared.has_value() && prepared.value() == Phase::Prepared);
  CHECK(lease.lease_count() == 0);

  time.advance();
  auto accepted =
      lease.observe(worker(ObservationKind::Accepted, lease, event, epoch));
  CHECK(accepted.has_value() && accepted.value() == Phase::Submitted);
  CHECK(lease.lease_count() == 1);
  CHECK(lease.retained_charge() == 1);
  CHECK(lease.live_roots() == 2);
  const std::uint64_t charged_at_submit = lease.retained_charge();
  CHECK(charged_at_submit == 1);
  const std::uint32_t emissions_at_submit = lease.emission_count();

  // Cancellation/deadline/shutdown wins the logical outcome immediately, but
  // the physical lease stays held until the fence confirms the write stopped.
  time.advance();
  auto first_control = lease.observe(control(control_kind));
  CHECK(first_control.has_value() && first_control.value() == Phase::Submitted);
  CHECK(lease.terminal_count() == 1);

  time.advance();
  auto second_control = lease.observe(control(control_kind));
  CHECK(second_control.has_value() &&
        second_control.value() == Phase::Submitted);
  CHECK(lease.terminal_count() == 1);

  // Neither a poll timeout nor a pending poll grants completion proof.
  time.advance();
  auto timeout =
      lease.observe(worker(ObservationKind::PollTimeout, lease, event, epoch));
  CHECK(timeout.has_value() && timeout.value() == Phase::Submitted);
  time.advance();
  auto pending =
      lease.observe(worker(ObservationKind::Pending, lease, event, epoch));
  CHECK(pending.has_value() && pending.value() == Phase::Submitted);
  CHECK(lease.lease_count() == 1);
  CHECK(lease.terminal_count() == 1);

  const std::uint32_t leases_before_fence = lease.lease_count();
  const std::uint32_t emitted_delta =
      lease.emission_count() - emissions_at_submit;
  const std::uint64_t charged_before_fence = lease.retained_charge();
  const bool reuse_attempt_denied = !stream.can_claim(key);

  CHECK(leases_before_fence == 1 && emitted_delta == 0);
  CHECK(charged_before_fence == charged_at_submit && reuse_attempt_denied);

  // The matching terminal fence. The worker's epoch is wrong on purpose: only
  // the bound serial and event prove physical identity.
  time.advance();
  auto fenced =
      lease.observe(worker(ObservationKind::Fence, lease, event, epoch + 99));
  CHECK(fenced.has_value() && fenced.value() == Phase::Completed);
  CHECK(lease.lease_count() == 1);

  time.advance();
  auto aborted = lease.observe(
      worker(ObservationKind::AbortCompletion, lease, event, epoch + 99));
  CHECK(aborted.has_value() && aborted.value() == Phase::Aborted);

  const std::uint32_t leases_after_fence = lease.lease_count();
  const std::uint32_t releases = lease.release_count();
  const std::uint32_t terminals = lease.terminal_count();

  CHECK(leases_after_fence == 0 && releases == 1 && terminals == 1);
  CHECK(lease.retained_charge() == 0);
  CHECK(lease.live_roots() == 1);
  CHECK(stream.resolved_watermark() == 1);
  CHECK(stream.is_resolved(1));
  CHECK(stream.can_claim(key));
  (void)script_name;
}

// The success path: a validated fenced result commits exactly one emission
// and one terminal, releasing the lease only after the fence. Repeated
// deliveries are counted and discarded.
void run_success_then_fence() {
  CommandStream stream;
  const RequestKey key{8, 4};
  const std::uint64_t epoch = 12;
  const EventHandle event{0xabc};
  ManualTime time;

  auto claimed = stream.claim(key, epoch);
  CHECK(claimed.has_value());
  if (!claimed) {
    return;
  }
  CommandLease lease = std::move(claimed).value();

  time.advance();
  auto prepared = lease.observe(control(ObservationKind::Prepared));
  CHECK(prepared.has_value() && prepared.value() == Phase::Prepared);

  time.advance();
  auto accepted =
      lease.observe(worker(ObservationKind::Accepted, lease, event, epoch));
  CHECK(accepted.has_value() && accepted.value() == Phase::Submitted);
  CHECK(lease.lease_count() == 1);
  CHECK(lease.emission_count() == 0);

  time.advance();
  auto fenced =
      lease.observe(worker(ObservationKind::Fence, lease, event, epoch));
  CHECK(fenced.has_value() && fenced.value() == Phase::Completed);
  CHECK(lease.lease_count() == 1);
  CHECK(lease.emission_count() == 0);

  time.advance();
  auto committed =
      lease.observe(worker(ObservationKind::Commit, lease, event, epoch));
  CHECK(committed.has_value() && committed.value() == Phase::Committed);
  CHECK(lease.lease_count() == 0);
  CHECK(lease.release_count() == 1);
  CHECK(lease.terminal_count() == 1);
  CHECK(lease.emission_count() == 1);
  CHECK(lease.live_roots() == 1);
  CHECK(lease.retained_charge() == 0);
  CHECK(stream.resolved_watermark() == 1);

  auto duplicate_fence =
      lease.observe(worker(ObservationKind::Fence, lease, event, epoch));
  CHECK(duplicate_fence.has_value() &&
        duplicate_fence.value() == Phase::Committed);
  auto duplicate_commit =
      lease.observe(worker(ObservationKind::Commit, lease, event, epoch));
  CHECK(duplicate_commit.has_value() &&
        duplicate_commit.value() == Phase::Committed);
  CHECK(lease.duplicate_count() == 2);
  CHECK(lease.release_count() == 1);
  CHECK(lease.terminal_count() == 1);
  CHECK(lease.emission_count() == 1);
}

// The backend accepted a write but its event handle was lost. Nothing proves
// the command's physical identity, so it quarantines: admission closes, the
// lease and both roots stay charged, and only verified teardown releases.
void run_accepted_without_event() {
  CommandStream stream;
  const RequestKey key{9, 1};
  const std::uint64_t epoch = 21;
  ManualTime time;

  auto claimed = stream.claim(key, epoch);
  CHECK(claimed.has_value());
  if (!claimed) {
    return;
  }
  CommandLease lease = std::move(claimed).value();

  time.advance();
  auto prepared = lease.observe(control(ObservationKind::Prepared));
  CHECK(prepared.has_value() && prepared.value() == Phase::Prepared);

  time.advance();
  // Accepted with a zero event: the write may exist but cannot be matched.
  auto accepted = lease.observe(
      worker(ObservationKind::Accepted, lease, EventHandle{}, epoch));
  CHECK(accepted.has_value() && accepted.value() == Phase::Quarantined);

  const bool quarantined = lease.phase() == Phase::Quarantined;
  const bool admission_open = lease.admission_open();
  const std::uint32_t live_roots = lease.live_roots();

  CHECK(quarantined && !admission_open && live_roots == 2);
  CHECK(lease.lease_count() == 1);
  CHECK(lease.retained_charge() == 1);

  // An ordinary drain and a shutdown request carry no destruction proof.
  time.advance();
  auto drained = lease.observe(control(ObservationKind::Drain));
  CHECK(drained.has_value() && drained.value() == Phase::Quarantined);
  time.advance();
  auto shutdown = lease.observe(control(ObservationKind::Shutdown));
  CHECK(shutdown.has_value() && shutdown.value() == Phase::Quarantined);
  const bool unverified_drain_released = lease.release_count() != 0;
  CHECK(!unverified_drain_released);
  CHECK(lease.lease_count() == 1);
  CHECK(lease.live_roots() == 2);

  // Verified teardown is the only proof that may release the command.
  time.advance();
  auto torn_down = lease.observe(Observation{
      ObservationKind::TeardownVerified, lease.serial(), epoch, EventHandle{}});
  CHECK(torn_down.has_value() && torn_down.value() == Phase::Aborted);
  const std::uint32_t releases_after_verified_teardown = lease.release_count();
  CHECK(!unverified_drain_released && releases_after_verified_teardown == 1);
  CHECK(lease.lease_count() == 0);
  CHECK(lease.live_roots() == 0);
  CHECK(lease.retained_charge() == 0);
  CHECK(stream.resolved_watermark() == 1);
}

// A serial of zero, a foreign serial (a gap) and a serial rebound to a
// different live event are invariant failures that leave the transaction
// untouched.
void run_serial_invariants() {
  CommandStream stream;
  const RequestKey key{1, 1};
  const EventHandle bound{7};

  auto claimed = stream.claim(key, 1);
  CHECK(claimed.has_value());
  if (!claimed) {
    return;
  }
  CommandLease lease = std::move(claimed).value();
  CHECK(lease.serial() == 1);

  // One live command blocks any second claim.
  auto second = stream.claim(RequestKey{2, 1}, 1);
  CHECK(!second.has_value());
  if (!second) {
    CHECK(second.error().code() == StatusCode::resource_exhausted);
  }

  auto prepared = lease.observe(control(ObservationKind::Prepared));
  CHECK(prepared.has_value() && prepared.value() == Phase::Prepared);

  auto zero_serial = lease.observe(
      Observation{ObservationKind::Accepted, 0, 1, EventHandle{7}});
  CHECK(!zero_serial.has_value());
  if (!zero_serial) {
    CHECK(zero_serial.error().code() == StatusCode::internal_invariant);
  }
  CHECK(lease.phase() == Phase::Prepared);

  auto gap = lease.observe(
      Observation{ObservationKind::Accepted, 99, 1, EventHandle{7}});
  CHECK(!gap.has_value());
  if (!gap) {
    CHECK(gap.error().code() == StatusCode::internal_invariant);
  }
  CHECK(lease.phase() == Phase::Prepared);

  auto accepted =
      lease.observe(worker(ObservationKind::Accepted, lease, bound, 1));
  CHECK(accepted.has_value() && accepted.value() == Phase::Submitted);

  // The same live serial cannot be rebound to a different event.
  auto rebound =
      lease.observe(worker(ObservationKind::Fence, lease, EventHandle{8}, 1));
  CHECK(!rebound.has_value());
  if (!rebound) {
    CHECK(rebound.error().code() == StatusCode::internal_invariant);
  }
  CHECK(lease.phase() == Phase::Submitted);
  CHECK(lease.release_count() == 0);

  // The bound event still identifies the command.
  auto fenced = lease.observe(worker(ObservationKind::Fence, lease, bound, 1));
  CHECK(fenced.has_value() && fenced.value() == Phase::Completed);
}

// A control or a proven rejection before submit takes no physical lease, but
// it must still resolve the logical claim. Otherwise the one-command stream
// wedges: admission stays closed, the serial is never resolved and no
// successor can be claimed.
void run_pre_accept_resolution() {
  const RequestKey key{4, 2};
  const std::uint64_t epoch = 31;
  const ObservationKind controls[] = {ObservationKind::Cancel,
                                      ObservationKind::Deadline,
                                      ObservationKind::Shutdown};

  for (ObservationKind kind : controls) {
    CommandStream stream;
    auto claimed = stream.claim(key, epoch);
    CHECK(claimed.has_value());
    if (!claimed) {
      return;
    }
    CommandLease lease = std::move(claimed).value();
    CHECK(lease.observe(control(ObservationKind::Prepared)).has_value());
    CHECK(lease.phase() == Phase::Prepared);
    CHECK(!stream.can_claim(key));
    CHECK(!stream.is_resolved(lease.serial()));

    auto aborted = lease.observe(control(kind));
    CHECK(aborted.has_value() && aborted.value() == Phase::Aborted);
    CHECK(lease.resolved());
    CHECK(lease.lease_count() == 0);
    CHECK(lease.release_count() == 0); // no physical lease was ever taken
    CHECK(lease.terminal_count() == 1);
    CHECK(stream.can_claim(key));
    CHECK(stream.is_resolved(lease.serial()));
    CHECK(stream.resolved_watermark() == lease.serial());

    // The next command is admitted and takes the next serial.
    auto successor = stream.claim(RequestKey{5, 2}, epoch + 1);
    CHECK(successor.has_value());
    if (successor) {
      CHECK(successor.value().serial() == lease.serial() + 1);
    }
  }

  // A proven no-work rejection before transfer resolves the claim the same
  // way: no physical release, but the stream slot and watermark must advance.
  CommandStream stream;
  auto claimed = stream.claim(key, epoch);
  CHECK(claimed.has_value());
  if (!claimed) {
    return;
  }
  CommandLease lease = std::move(claimed).value();
  CHECK(lease.observe(control(ObservationKind::Prepared)).has_value());
  auto rejected = lease.observe(
      worker(ObservationKind::RejectedNoWork, lease, EventHandle{}, epoch));
  CHECK(rejected.has_value() && rejected.value() == Phase::Aborted);
  CHECK(lease.resolved());
  CHECK(lease.lease_count() == 0);
  CHECK(lease.release_count() == 0);
  CHECK(lease.terminal_count() == 1);
  CHECK(stream.can_claim(key));
  CHECK(stream.is_resolved(lease.serial()));
  CHECK(stream.resolved_watermark() == lease.serial());

  auto successor = stream.claim(RequestKey{6, 2}, epoch + 1);
  CHECK(successor.has_value());
  if (successor) {
    CHECK(successor.value().serial() == lease.serial() + 1);
  }

  // Cancelling at Reserved (before prepare) also resolves the claim.
  CommandStream early;
  auto early_claimed = early.claim(RequestKey{7, 2}, epoch);
  CHECK(early_claimed.has_value());
  if (early_claimed) {
    CommandLease early_lease = std::move(early_claimed).value();
    auto early_abort = early_lease.observe(control(ObservationKind::Cancel));
    CHECK(early_abort.has_value() && early_abort.value() == Phase::Aborted);
    CHECK(early.can_claim(RequestKey{8, 2}));
    CHECK(early.is_resolved(early_lease.serial()));
    CHECK(early.resolved_watermark() == early_lease.serial());
  }
}

// The serial counter never wraps to zero; the last slot fails closed.
void run_serial_wrap() {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  CommandStream stream;
  stream.set_next_serial_for_test(kMax - 1);

  auto claimed = stream.claim(RequestKey{1, 1}, 1);
  CHECK(claimed.has_value());
  if (!claimed) {
    return;
  }
  CHECK(claimed.value().serial() == kMax - 1);
  CHECK(stream.next_serial() == kMax);

  CommandLease lease = std::move(claimed).value();
  CHECK(lease.observe(control(ObservationKind::Prepared)).has_value());
  CHECK(
      lease.observe(worker(ObservationKind::Accepted, lease, EventHandle{1}, 1))
          .has_value());
  CHECK(lease.observe(worker(ObservationKind::Fence, lease, EventHandle{1}, 1))
            .has_value());
  CHECK(lease.observe(worker(ObservationKind::Commit, lease, EventHandle{1}, 1))
            .has_value());
  CHECK(lease.phase() == Phase::Committed);
  CHECK(stream.can_claim(RequestKey{2, 1}));

  auto exhausted = stream.claim(RequestKey{2, 1}, 1);
  CHECK(!exhausted.has_value());
  if (!exhausted) {
    CHECK(exhausted.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(stream.next_serial() == kMax);
}

} // namespace

int main() {
  run_control_then_fence(ObservationKind::Cancel, "cancel");
  run_control_then_fence(ObservationKind::Deadline, "deadline");
  run_control_then_fence(ObservationKind::Shutdown, "shutdown");
  run_success_then_fence();
  run_accepted_without_event();
  run_pre_accept_resolution();
  run_serial_invariants();
  run_serial_wrap();

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}
