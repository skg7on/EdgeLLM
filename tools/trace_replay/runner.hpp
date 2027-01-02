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

// Deterministic replay driver. It owns the virtual event queue, the manual
// clock, the instrumented mock simulation and the trace sink, and releases the
// owner and worker one permit at a time while advancing virtual time only when
// both participants are parked.

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "mock/clock.hpp"
#include "mock/faults.hpp"
#include "trace_replay/invariants.hpp"
#include "trace_replay/profile.hpp"
#include "trace_replay/runner_detail.hpp"
#include "trace_replay/trace.hpp"
#include "trace_replay/transition.hpp"

namespace edgellm::replay {

struct RunOptions {
  // Perturb host scheduling and the global request-ID source between runs
  // without changing the ordered action stream.
  bool perturb_scheduling = false;
  std::uint64_t id_start = 0; // nonzero seeds the global ID source
  unsigned perturb_seed = 0;
  // Optional scripted backend faults for this episode.
  std::vector<mock::FaultRule> faults;
  // Optional end-of-sequence token configured on the session.
  std::optional<TokenId> eos;
  // Test-only seam: emulate a lost active grant visible only on the final
  // drain snapshot, producing an end-only checker violation without changing
  // the observed row stream before drain.
  bool synthetic_drain_leak = false;
};

// In-memory emitted token value delivered to a reader. These values are never
// serialized into public trace rows; tests compare them in memory when
// checking that recovered output matches an uninterrupted run.
struct EmittedTokenRecord {
  std::uint64_t request = 0;
  std::uint64_t position = 0;
  TokenId token = 0;
};

struct RunSummary {
  std::uint64_t actions = 0;
  std::uint64_t scheduled = 0;
  std::uint64_t admissions = 0;
  std::uint64_t rejected = 0;
  std::uint64_t terminals = 0;
  std::uint64_t emitted = 0;
  std::uint64_t ready_releases = 0;
  std::uint64_t stale_timers = 0;
  std::uint64_t dropped = 0;
  std::uint64_t rows = 0;
  std::uint64_t violations = 0;
  std::uint64_t sessions = 1;
  // Seeded input actions classified after dispatch: eligible executed
  // operations, typed rejections, skipped stale/no-op inputs and empty polls
  // that returned no event while a live request was pending (waiting is not an
  // operation). Generated deadlines and internal readiness events are counted
  // separately.
  std::uint64_t input_executed = 0;
  std::uint64_t input_rejected = 0;
  std::uint64_t input_skipped = 0;
  std::uint64_t input_empty_polls = 0;
  std::uint64_t input_attempts = 0;
  std::uint64_t generated_events = 0;
  // Same-tick events processed out of input serial order by class rank.
  std::uint64_t reordered_events = 0;
  // Fault script rules consumed by the instrumented mock.
  std::uint64_t fault_hits = 0;
  // Observed lifecycle bucket counts from real transition rows.
  std::uint64_t submits = 0;
  std::uint64_t reserves = 0;
  std::uint64_t preempts = 0;
  std::uint64_t completes = 0;
  std::uint64_t failures = 0;
  std::uint64_t reclaims = 0;
  std::uint64_t cancels = 0;
  std::uint64_t stops = 0;
  // Stable logical arrival reference to opaque admission ordinal.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> arrival_ordinals;
  // Input action insertion serials in dispatch order, and for every trace row
  // the number of input actions dispatched up to and including the action that
  // produced it. Used to preserve the exact failing input prefix.
  std::vector<std::uint64_t> dispatched_input_serials;
  std::vector<std::uint32_t> row_input_prefix;
  // Delivered token values in memory only, in delivery order.
  std::vector<EmittedTokenRecord> emitted_tokens;
  std::string digest;
  std::optional<Violation> first_violation;
  bool invariants_ok = false;
  bool ok = false;
};

// Runs one deterministic episode from `actions`. A fresh registry, simulation,
// engine, ledger and manual clock are created per run.
[[nodiscard]] Result<RunSummary>
run(const Profile &profile, std::span<const mock::ScheduledAction> actions,
    TraceSink &sink, const RunOptions &options = {});

} // namespace edgellm::replay
