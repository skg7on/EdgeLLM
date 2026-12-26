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
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <edgellm/types.hpp>
#include <execution/completion.hpp>

#include "trace_format.hpp"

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

// A lease destroyed without a resolution must not silently free a serial that
// may name accepted work. A pre-submit lease frees its claim; a possibly
// submitted one abandons the whole one-command stream.
void run_lease_destructor_fails_closed() {
  {
    CommandStream pre_submit;
    {
      auto claimed = pre_submit.claim(RequestKey{9, 2}, 1);
      CHECK(claimed.has_value());
      if (claimed) {
        CHECK(claimed.value()
                  .observe(control(ObservationKind::Prepared))
                  .has_value());
        // Destroyed here without a submit or explicit abort.
      }
    }
    {
      auto successor = pre_submit.claim(RequestKey{9, 3}, 1);
      CHECK(successor.has_value());
      if (successor) {
        CHECK(successor.value()
                  .observe(control(ObservationKind::Prepared))
                  .has_value());
        CHECK(successor.value()
                  .observe(worker(ObservationKind::Accepted, successor.value(),
                                  EventHandle{17}, 1))
                  .has_value());
        // Destroyed while possibly submitted: the event is bound and the
        // worker may have written, so the stream must fail closed.
      }
    }
    CHECK(!pre_submit.can_claim(RequestKey{9, 4}));
    CHECK(pre_submit.live_count() == 1);
    auto blocked = pre_submit.claim(RequestKey{9, 4}, 2);
    CHECK(!blocked.has_value());
    if (!blocked) {
      CHECK(blocked.error().code() == StatusCode::internal_invariant);
    }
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

// ---------------------------------------------------------------------------
// T-M2-03.trace: the independent trace validator.
// ---------------------------------------------------------------------------

using TraceRecord = edgellm::test::trace::Record;
using TraceWriter = edgellm::test::trace::Writer;
using edgellm::test::trace::accepts;

// Assigns contiguous observation serials exactly as the writer would, so the
// synthetic replay prefixes and the emitted traces share one interpretation.
std::vector<TraceRecord> sequenced(std::vector<TraceRecord> records) {
  for (std::size_t index = 0; index < records.size(); ++index) {
    records[index].serial = index + 1;
  }
  return records;
}

[[nodiscard]] TraceRecord phase_record(std::uint64_t slot, const char *phase,
                                       std::uint32_t leased,
                                       std::uint64_t resident) {
  TraceRecord record;
  record.slot = slot;
  record.phase = phase;
  record.leased = leased;
  record.resident = resident;
  return record;
}

// The faulty replay prefixes. Each starts with a valid submission and then
// corrupts exactly one invariant.
std::vector<TraceRecord> early_release_trace() {
  return sequenced({
      phase_record(1, "prepared", 0, 1),
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "submitted", 0, 1), // lease dropped while live
      phase_record(1, "committed", 0, 0),
  });
}

std::vector<TraceRecord> double_terminal_trace() {
  std::vector<TraceRecord> records = sequenced({
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "committed", 0, 0),
      phase_record(1, "aborted", 0, 0),
  });
  records[1].terminal_count = 1;
  records[2].terminal_count = 1;
  return records;
}

std::vector<TraceRecord> lost_charge_trace() {
  std::vector<TraceRecord> records = sequenced({
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "quarantined", 1, 0), // resident charge lost
  });
  return records;
}

std::vector<TraceRecord> missing_value_root_trace() {
  std::vector<TraceRecord> records = sequenced({
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "completed", 1, 1),
  });
  records[1].expected_k = 2;
  records[1].available_k = 2;
  records[1].expected_v = 2;
  records[1].available_v = 1; // final V root never submitted
  records[1].submit_sequence = 10;
  records[1].fence_sequence = 11;
  records[1].decision_sequence = 12;
  return records;
}

std::vector<TraceRecord> fenced_abort_trace() {
  std::vector<TraceRecord> records = sequenced({
      phase_record(1, "prepared", 0, 1),
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "completed", 1, 1),
      phase_record(1, "aborted", 0, 0),
  });
  records[2].expected_k = 2;
  records[2].available_k = 2;
  records[2].expected_v = 2;
  records[2].available_v = 2;
  records[2].submit_sequence = 20;
  records[2].fence_sequence = 21;
  records[2].decision_sequence = 22;
  records[3].terminal_count = 1;
  return records;
}

// A native MLX publication row with no observed fence is not admissible.
std::vector<TraceRecord> published_without_fence_trace() {
  std::vector<TraceRecord> records = sequenced({
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "completed", 1, 1),
      phase_record(1, "committed", 0, 0),
  });
  TraceRecord &published = records[2];
  published.path = "mlx";
  published.disposition = "published";
  published.expected_k = 2;
  published.available_k = 2;
  published.expected_v = 2;
  published.available_v = 2;
  published.submit_sequence = 10;
  published.fence_sequence = 0; // missing fence
  published.decision_sequence = 12;
  published.terminal_count = 1;
  return records;
}

// Five verified-teardown rows that still report live backend handles must be
// rejected; teardown proof cannot coexist with unreclaimed children.
std::vector<TraceRecord> verified_teardown_live_handles_trace() {
  std::vector<TraceRecord> records;
  records.push_back(phase_record(1, "submitted", 1, 1));
  records.push_back(phase_record(1, "quarantined", 1, 1));
  for (std::uint64_t slot = 1; slot <= 5; ++slot) {
    TraceRecord row = phase_record(slot, "aborted", 0, 0);
    row.disposition = "verified_teardown";
    row.terminal_count = 1;
    row.live_sequences = 2;
    row.live_plans = 1;
    row.live_events = 1;
    row.live_results = 1;
    row.live_reservations = 1;
    records.push_back(row);
  }
  return sequenced(records);
}

std::vector<TraceRecord> verified_teardown_trace() {
  std::vector<TraceRecord> records = sequenced({
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "quarantined", 1, 1),
      phase_record(1, "aborted", 0, 0),
  });
  records[2].terminal_count = 1;
  return records;
}

// A complete native command: fenced proof, one owner decision, one physical
// retirement, all sharing the same command identity.
std::vector<TraceRecord> native_command_trace() {
  TraceRecord fenced = phase_record(0, "fenced", 0, 0);
  fenced.instance = 4;
  fenced.generation = 1;
  fenced.epoch = 2;
  fenced.produced = 1;
  fenced.path = "mlx";
  fenced.disposition = "fence_proven";
  fenced.cursor_before = 0;
  fenced.cursor_after = 8;
  fenced.submit_sequence = 10;
  fenced.fence_sequence = 11;
  fenced.expected_k = 2;
  fenced.expected_v = 2;
  fenced.available_k = 2;
  fenced.available_v = 2;

  TraceRecord decision = phase_record(0, "committed", 0, 0);
  decision.instance = 4;
  decision.generation = 1;
  decision.epoch = 2;
  decision.produced = 1;
  decision.path = "mlx";
  decision.disposition = "owner_committed";
  decision.cursor_before = 0;
  decision.cursor_after = 8;
  decision.submit_sequence = 10;
  decision.fence_sequence = 11;
  decision.decision_sequence = 12;
  decision.expected_k = 2;
  decision.expected_v = 2;
  decision.available_k = 2;
  decision.available_v = 2;

  TraceRecord retired = phase_record(0, "aborted", 0, 0);
  retired.instance = 4;
  retired.generation = 1;
  retired.epoch = 2;
  retired.produced = 0;
  retired.path = "mlx";
  retired.disposition = "retired";
  retired.cursor_before = 0;
  retired.cursor_after = 8;
  retired.submit_sequence = 10;
  retired.fence_sequence = 11;
  retired.retirement_sequence = 13;
  retired.expected_k = 2;
  retired.expected_v = 2;
  retired.available_k = 2;
  retired.available_v = 2;

  return sequenced({fenced, decision, retired});
}

// An early control terminal observed by the client before the fence is a
// distinct row, never the owner's step decision. The owner may only suppress
// that live step after the fence.
std::vector<TraceRecord> native_early_client_terminal_trace() {
  TraceRecord early = phase_record(0, "aborted", 0, 0);
  early.instance = 4;
  early.generation = 1;
  early.epoch = 2;
  early.produced = 0;
  early.path = "mlx";
  early.disposition = "client_terminal";
  early.cursor_before = 0;
  early.cursor_after = 8;
  early.terminal_count = 1;

  std::vector<TraceRecord> records = native_command_trace();
  records.insert(records.begin(), early);
  // [early, fenced, decision, retired]: the owner's only legal decision is a
  // suppression, never a commit.
  records[2].phase = "aborted";
  records[2].disposition = "owner_suppressed";
  return sequenced(records);
}

// A trace that emits one observation per record and a trace that drops one
// record in the middle are distinguished only by the validator's serial check.
void test_trace_dropped_observation() {
  const std::vector<TraceRecord> complete = sequenced({
      phase_record(1, "prepared", 0, 1),
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "committed", 0, 0),
  });
  std::vector<TraceRecord> dropped = complete;
  dropped.erase(dropped.begin() + 1);
  CHECK(edgellm::test::trace::accepts(complete));
  CHECK(!edgellm::test::trace::accepts(dropped));
}

// Request outcomes are keyed by the admitted request (instance, slot,
// generation) across all epochs, while produced steps are keyed by that plus
// the step epoch. A request may reach one terminal and publish at most one
// token per dense step.
void test_trace_request_outcomes() {
  const auto token_at = [](std::uint64_t instance, std::uint64_t epoch,
                           std::uint64_t before, std::uint64_t after) {
    TraceRecord record = phase_record(1, "committed", 0, 0);
    record.instance = instance;
    record.generation = 1;
    record.epoch = epoch;
    record.produced = 1;
    record.cursor_before = before;
    record.cursor_after = after;
    record.disposition = "token";
    record.terminal_count = 0;
    return record;
  };
  const auto terminal_at = [](std::uint64_t epoch, std::uint64_t before,
                              std::uint64_t after) {
    TraceRecord record = phase_record(1, "committed", 0, 0);
    record.instance = 1;
    record.generation = 1;
    record.epoch = epoch;
    record.produced = 1;
    record.cursor_before = before;
    record.cursor_after = after;
    record.disposition = "max_tokens";
    record.terminal_count = 1;
    return record;
  };
  const std::vector<TraceRecord> base = sequenced({
      token_at(1, 2, 0, 8),
      terminal_at(3, 8, 9),
  });
  CHECK(accepts(base));

  std::vector<TraceRecord> second_terminal = base;
  second_terminal.push_back(terminal_at(4, 9, 10));
  second_terminal = sequenced(second_terminal);

  std::vector<TraceRecord> token_after_terminal = base;
  token_after_terminal.push_back(token_at(1, 4, 9, 10));
  token_after_terminal = sequenced(token_after_terminal);

  const std::vector<TraceRecord> duplicate_token = sequenced({
      token_at(1, 2, 0, 8),
      token_at(1, 2, 0, 8),
      terminal_at(3, 8, 9),
  });

  std::vector<TraceRecord> reused_slot = base;
  reused_slot.push_back(token_at(1, 2, 0, 8));
  reused_slot.back().generation = 2;
  reused_slot = sequenced(reused_slot);

  std::vector<TraceRecord> other_instance = base;
  other_instance.push_back(token_at(2, 2, 0, 8));
  other_instance = sequenced(other_instance);

  const std::vector<TraceRecord> token_then_terminal_same_step = sequenced({
      token_at(1, 2, 0, 8),
      terminal_at(2, 0, 8),
  });

  CHECK(!accepts(std::span<const TraceRecord>{}));
  CHECK(!accepts(second_terminal) && !accepts(token_after_terminal));
  CHECK(!accepts(duplicate_token));
  CHECK(accepts(reused_slot) && accepts(other_instance));
  CHECK(accepts(token_then_terminal_same_step));

  CHECK(edgellm::test::trace::validate(std::span<const TraceRecord>{})
            .reason.find("empty trace") != std::string::npos);
  CHECK(edgellm::test::trace::validate(second_terminal)
            .reason.find("duplicate terminal") != std::string::npos);
  CHECK(edgellm::test::trace::validate(token_after_terminal)
            .reason.find("token after terminal") != std::string::npos);
  CHECK(edgellm::test::trace::validate(duplicate_token)
            .reason.find("duplicate token") != std::string::npos);
}

// A native engine command's fence, owner decision and retirement must share
// one request/epoch identity, submission/fence identities, KV range and
// positive equal root counts. An early aborted client terminal permits only
// suppression of that live step.
void test_native_command_identity() {
  const std::vector<TraceRecord> native_command = native_command_trace();
  CHECK(accepts(native_command));

  std::vector<TraceRecord> wrong_submit = native_command;
  wrong_submit[1].submit_sequence = 9;
  CHECK(!accepts(wrong_submit));
  CHECK(edgellm::test::trace::validate(wrong_submit)
            .reason.find("decision identity") != std::string::npos);

  std::vector<TraceRecord> wrong_fence = native_command;
  wrong_fence[2].fence_sequence = 10;
  wrong_fence[2].submit_sequence = 9;
  CHECK(!accepts(wrong_fence));

  std::vector<TraceRecord> zero_roots = native_command;
  for (TraceRecord &record : zero_roots) {
    record.expected_k = 0;
    record.expected_v = 0;
    record.available_k = 0;
    record.available_v = 0;
  }
  CHECK(!accepts(zero_roots));
  CHECK(
      edgellm::test::trace::validate(zero_roots).reason.find("expected K/V") !=
      std::string::npos);

  std::vector<TraceRecord> orphan_retirement = native_command;
  TraceRecord orphan = orphan_retirement.back();
  orphan.generation = 7;
  orphan_retirement.push_back(orphan);
  orphan_retirement = sequenced(orphan_retirement);
  CHECK(!accepts(orphan_retirement));
  CHECK(edgellm::test::trace::validate(orphan_retirement)
            .reason.find("orphan retirement") != std::string::npos);

  std::vector<TraceRecord> commit_after_cancel =
      native_early_client_terminal_trace();
  commit_after_cancel[2].phase = "committed";
  commit_after_cancel[2].disposition = "owner_committed";
  CHECK(!accepts(commit_after_cancel));
  CHECK(edgellm::test::trace::validate(commit_after_cancel)
            .reason.find("commit after aborted") != std::string::npos);

  CHECK(!accepts(wrong_submit) && !accepts(wrong_fence));
  CHECK(!accepts(zero_roots) && !accepts(orphan_retirement));
  CHECK(!accepts(commit_after_cancel) &&
        accepts(native_early_client_terminal_trace()));
}

void test_trace_negative_controls() {
  const std::vector<TraceRecord> early_release = early_release_trace();
  const std::vector<TraceRecord> double_terminal = double_terminal_trace();
  const std::vector<TraceRecord> lost_charge = lost_charge_trace();
  const std::vector<TraceRecord> missing_value_root =
      missing_value_root_trace();
  const std::vector<TraceRecord> fenced_abort = fenced_abort_trace();
  const std::vector<TraceRecord> verified_teardown = verified_teardown_trace();
  const std::vector<TraceRecord> published_without_fence =
      published_without_fence_trace();
  const std::vector<TraceRecord> verified_with_live =
      verified_teardown_live_handles_trace();
  const std::vector<TraceRecord> native_command = native_command_trace();
  const std::vector<TraceRecord> native_early =
      native_early_client_terminal_trace();

  CHECK(!accepts(early_release) && !accepts(double_terminal));
  CHECK(!accepts(lost_charge) && !accepts(missing_value_root));
  CHECK(!accepts(published_without_fence) && !accepts(verified_with_live));
  CHECK(accepts(fenced_abort) && accepts(verified_teardown));
  CHECK(accepts(native_command) && accepts(native_early));

  // Removing every owner decision row must be rejected: each produced fenced
  // native command requires one decision.
  std::vector<TraceRecord> missing_owner_decision = native_command;
  missing_owner_decision.erase(missing_owner_decision.begin() + 1);
  missing_owner_decision = sequenced(missing_owner_decision);
  CHECK(!accepts(missing_owner_decision));
  CHECK(edgellm::test::trace::validate(missing_owner_decision)
            .reason.find("missing owner decision") != std::string::npos);
  // A duplicate decision for the same command identity is rejected.
  std::vector<TraceRecord> duplicate_owner_decision = native_command;
  TraceRecord extra = duplicate_owner_decision[1];
  duplicate_owner_decision.insert(duplicate_owner_decision.begin() + 2, extra);
  duplicate_owner_decision = sequenced(duplicate_owner_decision);
  CHECK(!accepts(duplicate_owner_decision));
  // A decision sequence before its fence is rejected.
  std::vector<TraceRecord> early_decision = native_command;
  early_decision[1].decision_sequence = 10;
  CHECK(!accepts(sequenced(early_decision)));
  // Retirement must follow the owner decision, not only the fence.
  std::vector<TraceRecord> early_retirement = native_command;
  early_retirement[2].retirement_sequence = 12;
  CHECK(!accepts(sequenced(early_retirement)));
  CHECK(edgellm::test::trace::validate(sequenced(early_retirement))
            .reason.find("retirement before owner decision") !=
        std::string::npos);

  test_trace_dropped_observation();

  // Every control names the invariant it broke, so a future regression cannot
  // pass by rejecting for an unrelated reason.
  CHECK(edgellm::test::trace::validate(early_release).reason.find("early") !=
        std::string::npos);
  CHECK(edgellm::test::trace::validate(double_terminal)
            .reason.find("duplicate terminal") != std::string::npos);
  CHECK(
      edgellm::test::trace::validate(lost_charge).reason.find("lost charge") !=
      std::string::npos);
  CHECK(edgellm::test::trace::validate(missing_value_root)
            .reason.find("missing value root") != std::string::npos);
  CHECK(edgellm::test::trace::validate(published_without_fence)
            .reason.find("published record has no fence") != std::string::npos);
  CHECK(edgellm::test::trace::validate(verified_with_live)
            .reason.find("verified teardown with live handles") !=
        std::string::npos);
}

// A suppression is expected to lack roots and must still be accepted: the
// fence withheld publication rather than claiming an unavailable root.
std::vector<TraceRecord> suppressed_value_root_trace() {
  std::vector<TraceRecord> records = sequenced({
      phase_record(1, "submitted", 1, 1),
      phase_record(1, "aborted", 0, 0),
  });
  records[1].disposition = "suppressed:missing_value_root";
  records[1].expected_k = 2;
  records[1].available_k = 2;
  records[1].expected_v = 2;
  records[1].available_v = 1;
  return records;
}

// The writer must fail qualification when an observation is dropped or the
// record bound is exceeded, even if every record it did write is valid. The
// evidence is read back from the emitted file, so the serial check runs on the
// persisted bytes rather than on the in-memory producer.
void test_trace_writer_bounds(const std::string &path) {
  const std::string written = path + ".written";
  TraceWriter writer(written, 16);
  CHECK(writer.open());
  writer.observe(phase_record(1, "prepared", 0, 1));
  writer.observe(phase_record(1, "submitted", 1, 1));
  CHECK(writer.close());
  CHECK(writer.count() == 2);

  bool read_ok = false;
  std::vector<TraceRecord> persisted =
      edgellm::test::trace::read_jsonl(written, read_ok);
  CHECK(read_ok && persisted.size() == 2);
  CHECK(accepts(persisted));
  if (persisted.size() == 2) {
    CHECK(persisted[0].serial == 1 && persisted[1].serial == 2);
  }
  // Simulate a lost earlier observation: the surviving second record keeps
  // serial 2 at index 0, so the validator rejects the non-contiguous sequence.
  // A post-hoc truncated tail (serials 1..N-1) is not detectable from the
  // record stream alone; the writer's short-write and bound checks cover a
  // dropped write.
  std::vector<TraceRecord> lost_head = persisted;
  if (lost_head.size() == 2) {
    lost_head.erase(lost_head.begin());
  }
  CHECK(!accepts(lost_head));

  TraceWriter bounded(path + ".bounded", 1);
  CHECK(bounded.open());
  bounded.observe(phase_record(1, "prepared", 0, 1));
  bounded.observe(phase_record(1, "submitted", 1, 1));
  bounded.close();
  CHECK(!bounded.ok());
  CHECK(bounded.count() == 1);
  TraceWriter default_bound(path + ".default");
  CHECK(default_bound.limit() == edgellm::test::trace::kMaxRecords);

  // A persisted stream at a parse bound keeps exactly the bounded records and
  // refuses one extra record before insertion; the validator's own bound is
  // the fixed kMaxRecords limit.
  constexpr std::size_t kSmallBound = 4;
  const std::string bound_path = path + ".bound";
  {
    std::ofstream out(bound_path, std::ios::out | std::ios::trunc);
    const std::string middle =
        ",\"instance\":0,\"slot\":0,\"generation\":0,\"epoch\":0,"
        "\"produced\":0,\"phase\":\"\",\"cursor_before\":0,\"cursor_after\":0,"
        "\"leased\":0,\"resident\":0,\"pending\":0,\"disposition\":\"\","
        "\"path\":\"\",\"time_ns\":0,\"live_plans\":0,\"live_events\":0,"
        "\"live_results\":0,\"live_reservations\":0,\"live_sequences\":0,"
        "\"submit_sequence\":0,\"fence_sequence\":0,\"decision_sequence\":0,"
        "\"retirement_sequence\":0,\"expected_k\":0,\"expected_v\":0,"
        "\"available_k\":0,\"available_v\":0,\"terminal_count\":0}\n";
    for (std::size_t index = 0; index < kSmallBound + 1; ++index) {
      out << "{\"serial\":" << (index + 1) << middle;
    }
    CHECK(out.good());
  }
  bool bound_ok = false;
  const std::vector<TraceRecord> bound_records =
      edgellm::test::trace::read_jsonl(bound_path, bound_ok, kSmallBound);
  CHECK(!bound_ok);
  CHECK(bound_records.size() == kSmallBound);
  CHECK(accepts(bound_records));

  std::vector<TraceRecord> at_bound(edgellm::test::trace::kMaxRecords);
  for (std::size_t index = 0; index < at_bound.size(); ++index) {
    at_bound[index].serial = index + 1;
  }
  CHECK(accepts(at_bound));
  std::vector<TraceRecord> oversized(edgellm::test::trace::kMaxRecords + 1);
  for (std::size_t index = 0; index < oversized.size(); ++index) {
    oversized[index].serial = index + 1;
  }
  CHECK(!accepts(oversized));
  CHECK(edgellm::test::trace::validate(oversized).reason.find("record bound") !=
        std::string::npos);

  std::remove(written.c_str());
  std::remove((path + ".bounded").c_str());
  std::remove((path + ".default").c_str());
  std::remove(bound_path.c_str());
}

// The mailbox-overflow shape: a previously published token fills the ring, so
// the next step publishes a `slow_reader` terminal instead of its token. The
// surviving token must be the one the prior step produced (its KV range ends
// where the overflow step begins) and the terminal must name that later step.
// This is content-driven, never keyed on a filename, so it also guards the
// exact serial-38 regression when the emitted evidence is validated.
bool check_overflow_continuity(const std::vector<TraceRecord> &records,
                               std::string &reason) {
  for (const TraceRecord &terminal : records) {
    if (terminal.terminal_count != 1 || terminal.disposition != "slow_reader") {
      continue;
    }
    const TraceRecord *token = nullptr;
    for (const TraceRecord &record : records) {
      if (record.serial < terminal.serial &&
          record.instance == terminal.instance &&
          record.slot == terminal.slot &&
          record.generation == terminal.generation &&
          record.disposition == "token") {
        token = &record;
      }
    }
    if (token == nullptr) {
      reason = "slow_reader terminal has no preceding produced token";
      return false;
    }
    if (token->cursor_after != terminal.cursor_before) {
      reason = "overflow token ends at KV " +
               std::to_string(token->cursor_after) +
               " but the terminal begins at KV " +
               std::to_string(terminal.cursor_before);
      return false;
    }
    if (token->epoch >= terminal.epoch) {
      reason = "overflow token epoch " + std::to_string(token->epoch) +
               " is not older than the terminal epoch " +
               std::to_string(terminal.epoch);
      return false;
    }
    if (terminal.cursor_after < terminal.cursor_before ||
        token->cursor_after < token->cursor_before) {
      reason = "overflow KV range is backwards";
      return false;
    }
  }
  return true;
}

// Pins the canonical mailbox-overflow evidence: serial 38 is the prefill token
// (epoch 2, KV 0 -> 2) and serial 39 the decode-step overflow terminal
// (epoch 3, KV 2 -> 3). Applied only when the trace contains that shape.
void check_overflow_pin(const std::vector<TraceRecord> &records) {
  bool has_overflow = false;
  for (const TraceRecord &record : records) {
    if (record.terminal_count == 1 && record.disposition == "slow_reader") {
      has_overflow = true;
    }
  }
  if (!has_overflow) {
    return;
  }
  const TraceRecord *token = nullptr;
  const TraceRecord *terminal = nullptr;
  for (const TraceRecord &record : records) {
    if (record.serial == 38 && record.disposition == "token") {
      token = &record;
    }
    if (record.serial == 39 && record.terminal_count == 1 &&
        record.disposition == "slow_reader") {
      terminal = &record;
    }
  }
  CHECK(token != nullptr && terminal != nullptr);
  if (token == nullptr || terminal == nullptr) {
    return;
  }
  CHECK(token->produced == 1 && token->epoch == 2);
  CHECK(token->cursor_before == 0 && token->cursor_after == 2);
  CHECK(terminal->produced == 1 && terminal->epoch == 3);
  CHECK(terminal->cursor_before == 2 && terminal->cursor_after == 3);
}

// Registered regression: the pre-fix trace stamped the prefill token with the
// later overflow step's epoch, so a single mutable request-level identity was
// read after the fact. The canonical prefix is accepted and every mislabel is
// rejected by the produced-epoch rules.
void test_trace_produced_epochs() {
  const auto produced_record =
      [](std::uint64_t serial, std::uint64_t epoch, std::uint64_t before,
         std::uint64_t after, const char *disposition, std::uint32_t terminal) {
        TraceRecord record;
        record.serial = serial;
        record.slot = 1;
        record.phase = "committed";
        record.epoch = epoch;
        record.produced = 1;
        record.cursor_before = before;
        record.cursor_after = after;
        record.disposition = disposition;
        record.terminal_count = terminal;
        return record;
      };

  const std::vector<TraceRecord> canonical{
      produced_record(1, 2, 0, 2, "token", 0),
      produced_record(2, 3, 2, 3, "slow_reader", 1),
  };
  std::string reason;
  CHECK(accepts(canonical));
  CHECK(check_overflow_continuity(canonical, reason));

  // The exact pre-fix bug: the token is stamped with the overflow step's epoch
  // and KV range, and the terminal overwrote the identity.
  std::vector<TraceRecord> overwritten = canonical;
  overwritten[0] = produced_record(1, 3, 2, 3, "token", 0);
  CHECK(!accepts(overwritten));
  CHECK(!check_overflow_continuity(overwritten, reason));

  // A token can never name the admission epoch or carry no producing step.
  std::vector<TraceRecord> admission = canonical;
  admission[0] = produced_record(1, 1, 0, 2, "token", 0);
  CHECK(!accepts(admission));
  std::vector<TraceRecord> unproduced = canonical;
  unproduced[0].produced = 0;
  CHECK(!accepts(unproduced));

  // A produced terminal must carry a claimed step epoch.
  std::vector<TraceRecord> control_terminal = canonical;
  control_terminal[1] = produced_record(2, 0, 2, 3, "max_tokens", 1);
  CHECK(!accepts(control_terminal));

  // A step that skips to a newer epoch without continuing the KV is rejected.
  std::vector<TraceRecord> discontinuity = canonical;
  discontinuity[1] = produced_record(2, 4, 1, 2, "max_tokens", 1);
  CHECK(!accepts(discontinuity));
}

// Reads and validates one emitted JSONL trace. Used by the evidence capture to
// prove both the engine and native traces satisfy the project validator.
void test_trace_validate_file(const std::string &path) {
  bool read_ok = false;
  const std::vector<TraceRecord> records =
      edgellm::test::trace::read_jsonl(path, read_ok);
  const edgellm::test::trace::Verdict verdict =
      edgellm::test::trace::validate(records);
  std::string overflow_reason;
  const bool overflow_ok = read_ok && verdict.ok &&
                           check_overflow_continuity(records, overflow_reason);
  const int failures_before = failures;
  if (read_ok && verdict.ok) {
    check_overflow_pin(records);
  }
  const bool accepted =
      read_ok && verdict.ok && overflow_ok && failures == failures_before;
  CHECK(read_ok);
  CHECK(verdict.ok);
  CHECK(overflow_ok);
  std::printf("trace %s: %s (%zu records)\n", path.c_str(),
              accepted ? "accepted" : "REJECTED", records.size());
  if (!verdict.ok) {
    std::fprintf(stderr, "trace %s rejected at record %zu: %s\n", path.c_str(),
                 verdict.record_index, verdict.reason.c_str());
  }
  if (read_ok && verdict.ok && !overflow_ok) {
    std::fprintf(stderr, "trace %s rejected: %s\n", path.c_str(),
                 overflow_reason.c_str());
  }
  if (!accepted) {
    std::fprintf(stderr, "trace %s: produced-epoch regression failed\n",
                 path.c_str());
  }
}

} // namespace

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "trace") {
    test_trace_negative_controls();
    test_trace_request_outcomes();
    test_native_command_identity();
    test_trace_produced_epochs();
    test_trace_writer_bounds("m203-trace-control");
    CHECK(accepts(suppressed_value_root_trace()));
    if (failures != 0) {
      std::fprintf(stderr, "completion_protocol trace: %d failures\n",
                   failures);
      return 1;
    }
    std::printf("completion_protocol trace: pass\n");
    return 0;
  }
  if (mode == "validate") {
    if (argc < 3) {
      std::fprintf(stderr, "usage: %s validate <trace.jsonl> [...]\n", argv[0]);
      return 2;
    }
    for (int index = 2; index < argc; ++index) {
      test_trace_validate_file(argv[index]);
    }
    if (failures != 0) {
      std::fprintf(stderr, "completion_protocol validate: %d failures\n",
                   failures);
      return 1;
    }
    return 0;
  }
  if (!mode.empty()) {
    std::fprintf(stderr, "usage: %s [trace|validate <path> ...]\n", argv[0]);
    return 2;
  }

  run_control_then_fence(ObservationKind::Cancel, "cancel");
  run_control_then_fence(ObservationKind::Deadline, "deadline");
  run_control_then_fence(ObservationKind::Shutdown, "shutdown");
  run_success_then_fence();
  run_accepted_without_event();
  run_pre_accept_resolution();
  run_serial_invariants();
  run_lease_destructor_fails_closed();
  run_serial_wrap();

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}
