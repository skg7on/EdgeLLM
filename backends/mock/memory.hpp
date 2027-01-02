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

// Finite device-local capacity and observation owner for the deterministic
// mock. The mock's M2.04 allocation table remains the physical source of truth
// for allocation identities and change records; this layer enforces the
// checked device cap before any physical growth and keeps an observation
// snapshot alive after the device closes.

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>

#include <edgellm/types.hpp>

#include "mock/faults.hpp"

namespace edgellm::mock {

// Opaque backing identity for one physical allocation. Reusing the identity
// while it is live is an alias and is charged once.
struct BackingId {
  std::uint64_t id = 0;
  std::uint64_t generation = 0;

  [[nodiscard]] bool operator==(const BackingId &) const noexcept = default;
};

// Bounded byte budget with checked arithmetic. `acquire` enforces the cap
// before physical growth; `release` requires a confirmed physical release of a
// live identity. Unknown and duplicate releases are counted and rejected.
class PhysicalBudget {
public:
  explicit PhysicalBudget(std::uint64_t limit_bytes = 0) noexcept;

  [[nodiscard]] Result<void> acquire(BackingId id, std::uint64_t bytes);
  [[nodiscard]] Result<void> release(BackingId id);

  [[nodiscard]] bool live(BackingId id) const noexcept;
  [[nodiscard]] std::uint64_t limit_bytes() const noexcept { return limit_; }
  [[nodiscard]] std::uint64_t live_bytes() const noexcept { return live_; }
  [[nodiscard]] std::uint64_t peak_bytes() const noexcept { return peak_; }
  [[nodiscard]] std::uint64_t live_allocations() const noexcept {
    return live_allocations_;
  }
  [[nodiscard]] std::uint64_t peak_allocations() const noexcept {
    return peak_allocations_;
  }
  [[nodiscard]] std::uint64_t successful_allocations() const noexcept {
    return successful_;
  }
  [[nodiscard]] std::uint64_t refused_allocations() const noexcept {
    return refused_;
  }
  [[nodiscard]] std::uint64_t physical_releases() const noexcept {
    return releases_;
  }
  [[nodiscard]] std::uint64_t refused_releases() const noexcept {
    return refused_releases_;
  }
  [[nodiscard]] std::uint64_t double_releases() const noexcept {
    return double_releases_;
  }
  [[nodiscard]] std::uint64_t alias_charges() const noexcept {
    return aliases_;
  }

private:
  struct Entry {
    std::uint64_t generation = 0;
    std::uint64_t bytes = 0;
    bool live = false;
  };

  std::uint64_t limit_ = 0;
  std::uint64_t live_ = 0;
  std::uint64_t peak_ = 0;
  std::uint64_t live_allocations_ = 0;
  std::uint64_t peak_allocations_ = 0;
  std::uint64_t successful_ = 0;
  std::uint64_t refused_ = 0;
  std::uint64_t releases_ = 0;
  std::uint64_t refused_releases_ = 0;
  std::uint64_t double_releases_ = 0;
  std::uint64_t aliases_ = 0;
  std::map<std::uint64_t, Entry> entries_;
};

struct SimulationLimits {
  // Device-local physical cap enforced at the mock boundary.
  std::uint64_t device_bytes = 0;
};

// Handle slots reported by the mock device: device, model, sequence,
// reservation, plan, event, result.
inline constexpr std::size_t kHandleKindCount = 7;

struct DeviceSnapshot {
  std::uint64_t limit_bytes = 0;
  std::uint64_t live_bytes = 0;
  std::uint64_t peak_bytes = 0;
  std::uint64_t live_allocations = 0;
  std::uint64_t peak_allocations = 0;
  std::uint64_t successful_allocations = 0;
  std::uint64_t refused_allocations = 0;
  std::uint64_t physical_releases = 0;
  std::uint64_t refused_releases = 0;
  std::uint64_t refused_closes = 0;
  std::uint64_t double_releases = 0;
  std::uint64_t alias_charges = 0;
  std::uint64_t fault_hits = 0;
  // Accepted submissions whose event/result lease is still outstanding.
  std::uint64_t active_leases = 0;
  std::array<std::uint64_t, kHandleKindCount> handles_by_kind{};

  [[nodiscard]] bool any_handles() const noexcept {
    for (const std::uint64_t count : handles_by_kind) {
      if (count != 0) {
        return true;
      }
    }
    return false;
  }
};

// External owner of one instrumented mock session's observations, capacity and
// fault script. It is bound on the worker thread before the device opens and
// consumed once by `open_device`; the device keeps a shared reference so the
// snapshot survives device close.
class Simulation {
public:
  [[nodiscard]] static Result<std::shared_ptr<Simulation>>
  from(const SimulationLimits &limits, FaultScript script);

  Simulation(const Simulation &) = delete;
  Simulation &operator=(const Simulation &) = delete;

  [[nodiscard]] DeviceSnapshot snapshot() const;
  [[nodiscard]] SimulationLimits limits() const noexcept { return limits_; }

  // Internal hooks used by the instrumented mock device. Capacity is checked
  // before physical growth; faults are consumed once and counted.
  [[nodiscard]] Result<void> acquire(BackingId id, std::uint64_t bytes);
  [[nodiscard]] Result<void> release(BackingId id);
  [[nodiscard]] bool backing_live(BackingId id) const;
  [[nodiscard]] std::optional<Fault> take(CommandKey key, Phase phase);
  void observe_device(
      std::uint64_t live_bytes, std::uint64_t peak_bytes,
      std::uint64_t live_allocations, std::uint64_t peak_allocations,
      const std::array<std::uint64_t, kHandleKindCount> &handles_by_kind,
      std::uint64_t active_leases) noexcept;
  [[nodiscard]] Result<void> finish_fault_script() const;
  void record_refused_close() noexcept;

  // Stable logical fault identity: bind a request lifetime (slot, generation)
  // to its run-local logical request reference. The mock resolves each command
  // epoch to that logical request plus its per-lifetime step ordinal, so a
  // fault rule never shifts to a successor that reused the physical slot.
  void bind_request(std::uint64_t slot, std::uint64_t generation,
                    std::uint64_t logical_request) noexcept;
  [[nodiscard]] CommandKey resolve_command(std::uint64_t slot,
                                           std::uint64_t generation,
                                           std::uint64_t epoch) noexcept;

private:
  Simulation(const SimulationLimits &limits, FaultScript script);

  mutable std::mutex mutex_;
  SimulationLimits limits_{};
  PhysicalBudget budget_;
  FaultScript script_;
  std::uint64_t fault_hits_ = 0;
  std::uint64_t refused_closes_ = 0;
  DeviceSnapshot observed_{};
  struct RequestProgress {
    std::uint64_t logical_request = 0;
    std::uint64_t last_epoch = 0;
    std::uint64_t step = 0;
  };
  std::map<std::pair<std::uint64_t, std::uint64_t>, RequestProgress>
      request_identities_;
};

// Binds a simulation to the next mock `open_device` call on this thread. The
// fast worker thread that calls the backend owns the binding; ordinary mock
// opens that never encountered a binding stay unchanged. A failed open clears
// the binding.
class ScopedSimulationBinding {
public:
  explicit ScopedSimulationBinding(std::shared_ptr<Simulation> simulation);
  ~ScopedSimulationBinding();
  ScopedSimulationBinding(const ScopedSimulationBinding &) = delete;
  ScopedSimulationBinding &operator=(const ScopedSimulationBinding &) = delete;
  ScopedSimulationBinding(ScopedSimulationBinding &&other) noexcept;
  ScopedSimulationBinding &operator=(ScopedSimulationBinding &&other) noexcept;

private:
  bool active_ = false;
};

namespace detail {
// Installs the thread-local binding consumed by the next `open_device` call on
// this thread. Used by the replay worker-start hook; a failed open clears it.
void bind_thread_simulation(std::shared_ptr<Simulation> simulation) noexcept;
// Consumes the thread-local binding, if any. Called once by `open_device`.
[[nodiscard]] std::optional<std::shared_ptr<Simulation>>
take_bound_simulation() noexcept;
} // namespace detail

} // namespace edgellm::mock
