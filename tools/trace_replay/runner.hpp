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
