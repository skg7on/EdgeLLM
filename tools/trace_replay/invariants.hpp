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

// Independent lifecycle invariant checker. It consumes the ordered stream of
// owner decisions, leases, charge settlements and backend lifetimes as they
// happen, derives outstanding obligations from observed operations, and keeps
// the first violation sticky.

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "trace_replay/transition.hpp"

namespace edgellm::replay {

// Why a transition stream is illegal. Each code names one class of lifecycle
// defect; the first detected violation is kept.
enum class Code : std::uint8_t {
  // Ordering and identity.
  non_monotonic_sequence = 0,
  unknown_request,
  unknown_command,
  unknown_allocation,
  unknown_grant,
  invalid_transition,
  // Admission and ledger arithmetic.
  arithmetic_overflow,
  cap_exceeded,
  slot_exhausted,
  duplicate_grant_settlement,
  unsettled_grant,
  // Leases and release proof.
  reclaim_while_leased,
  release_while_leased,
  reclaim_without_proof,
  reclaim_live_charge,
  wrong_proof_identity,
  duplicate_free,
  charge_dropped_on_refused_close,
  lease_underflow,
  fence_missing,
  // Cursor and emission progress.
  duplicate_emitted_position,
  emission_after_terminal,
  cursor_gap,
  cursor_regression,
  // Terminal and lifetime obligations.
  duplicate_terminal,
  missing_terminal,
  surviving_handle,
  slot_reuse_while_live,
  stale_generation,
  outstanding_lease,
};

struct Violation {
  Code code = Code::invalid_transition;
  std::uint64_t seq = 0;
  std::uint64_t request = 0;
  std::uint64_t command = 0;
  std::uint64_t allocation = 0;
};

// Stable lowercase names used by diagnostics and evidence files.
[[nodiscard]] std::string_view code_name(Code code) noexcept;

class Checker {
public:
  struct Limits {
    std::uint64_t cap_bytes = 0;
    std::uint64_t slot_limit = 0;
  };

  explicit Checker(Limits limits) : limits_(limits) {}

  // Checks one row before accepting it. The first violation is sticky: later
  // calls return the same failure without processing further rows.
  [[nodiscard]] std::optional<Violation> observe(const Transition &transition);

  // Checks outstanding obligations at full drain: every accepted request has
  // exactly one terminal, every allocation is closed, every grant is settled,
  // and no lease or charge survives.
  [[nodiscard]] std::optional<Violation> finish() const;

  [[nodiscard]] bool failed() const noexcept { return failure_.has_value(); }
  [[nodiscard]] const std::optional<Violation> &failure() const noexcept {
    return failure_;
  }
  [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }
  [[nodiscard]] std::uint64_t terminals() const noexcept { return terminals_; }
  [[nodiscard]] std::uint64_t emissions() const noexcept { return emissions_; }
  [[nodiscard]] std::uint64_t resident_bytes() const noexcept {
    return resident_;
  }
  [[nodiscard]] std::uint64_t pending_bytes() const noexcept {
    return pending_;
  }
  [[nodiscard]] std::uint64_t retiring_bytes() const noexcept {
    return retiring_;
  }
  [[nodiscard]] std::uint64_t slot_count() const noexcept { return slots_; }
  [[nodiscard]] std::uint64_t lease_count() const noexcept { return leases_; }

private:
  struct RequestState {
    std::uint64_t ordinal = 0;
    std::uint64_t slot = 0;
    std::uint64_t generation = 0;
    bool terminal = false;
    std::uint64_t terminal_epoch = 0;
    CursorState cursor{};
    std::uint64_t emitted = 0;
    std::unordered_set<std::uint64_t> positions;
    std::vector<std::uint64_t> grants;
    std::uint64_t commands = 0;
  };

  struct CommandState {
    std::uint64_t request = 0;
    std::uint64_t epoch = 0;
    std::uint64_t serial = 0;
    std::uint64_t allocation = 0;
    std::uint64_t allocation_generation = 0;
    std::uint64_t device = 0;
    // Claimed is the owner's pre-submit command lease; accepted is the
    // backend's transferred write. Only an accepted command may bind a
    // transferred KV allocation lease.
    bool claimed = false;
    bool bound = false;
    bool accepted = false;
    bool fenced = false;
    bool resolved = false;
    bool completed = false;
  };

  struct GrantState {
    std::uint64_t id = 0;
    std::uint64_t request = 0;
    std::uint64_t epoch = 0;
    std::uint64_t bytes = 0;
    std::uint64_t slots = 0;
    std::uint64_t pending = 0;
    std::uint64_t allocation = 0;
    bool settled = false;
    bool rolled_back = false;
  };

  struct AllocationState {
    std::uint64_t id = 0;
    std::uint64_t generation = 0;
    std::uint64_t device = 0;
    std::uint64_t request = 0;
    std::uint64_t capacity = 0;
    std::uint64_t leases = 0;
    bool resident = false;
    bool retiring = false;
    bool close_refused = false;
    bool freed = false;
    bool teardown_freed = false;
  };

  [[nodiscard]] std::optional<Violation>
  fail(Code code, const Transition &transition, std::uint64_t allocation = 0);
  [[nodiscard]] std::optional<Violation>
  reject(Code code, const Transition &transition, std::uint64_t allocation);

  [[nodiscard]] RequestState *find_request(std::uint64_t ordinal);
  // Requires the row's request to exist and its slot/generation to match the
  // admitted lifetime exactly.
  [[nodiscard]] std::optional<Violation>
  require_request_identity(const Transition &transition, RequestState *&out);
  [[nodiscard]] CommandState *find_command(std::uint64_t request,
                                           std::uint64_t command);
  [[nodiscard]] AllocationState *find_allocation(std::uint64_t id);
  [[nodiscard]] GrantState *find_open_grant(RequestState &request,
                                            std::uint64_t epoch);
  [[nodiscard]] std::optional<Code>
  validate_cursor(const RequestState &request,
                  const CursorState &after) const noexcept;
  void free_allocation(AllocationState &allocation) noexcept;

  Limits limits_;
  std::optional<Violation> failure_;
  std::uint64_t expected_seq_ = 1;
  std::uint64_t rows_ = 0;
  std::uint64_t terminals_ = 0;
  std::uint64_t emissions_ = 0;
  std::uint64_t next_grant_ = 1;
  std::uint64_t pending_ = 0;
  std::uint64_t resident_ = 0;
  std::uint64_t retiring_ = 0;
  std::uint64_t slots_ = 0;
  std::uint64_t leases_ = 0;
  std::uint64_t physical_live_ = 0;
  std::uint64_t physical_peak_ = 0;
  std::unordered_map<std::uint64_t, RequestState> requests_;
  std::map<std::pair<std::uint64_t, std::uint64_t>, CommandState> commands_;
  std::unordered_map<std::uint64_t, GrantState> grants_;
  std::unordered_map<std::uint64_t, AllocationState> allocations_;
  std::unordered_map<std::uint64_t, std::uint64_t> slot_owner_;
  std::unordered_map<std::uint64_t, std::uint64_t> slot_generation_;
  std::unordered_set<std::uint64_t> known_devices_;
  // Snapshot consistency state for engine-derived traces.
  bool has_snapshot_ = false;
  std::uint64_t prev_resident_ = 0;
  std::uint64_t prev_pending_ = 0;
  std::uint64_t prev_retiring_ = 0;
  std::uint64_t prev_slots_ = 0;
  std::uint64_t prev_leases_ = 0;
  std::uint64_t prev_ledger_peak_ = 0;
  bool have_handles_ = false;
  std::array<std::uint64_t, 7> last_handles_{};
  std::uint64_t last_active_grants_ = 0;
  std::uint64_t last_pending_balance_ = 0;
  std::uint64_t last_retiring_balance_ = 0;
  std::uint64_t last_slot_balance_ = 0;
  std::uint64_t last_lease_balance_ = 0;
  std::uint64_t last_physical_live_ = 0;
};

} // namespace edgellm::replay
