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

#include "mock/memory.hpp"

#include <limits>

#include "model/checked_arith.hpp"

namespace edgellm::mock {
namespace {

struct ThreadBinding {
  std::shared_ptr<Simulation> simulation;
};
thread_local ThreadBinding g_binding;

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

} // namespace

PhysicalBudget::PhysicalBudget(std::uint64_t limit_bytes) noexcept
    : limit_(limit_bytes) {}

Result<void> PhysicalBudget::acquire(BackingId id, std::uint64_t bytes) {
  if (id.id == 0) {
    ++refused_;
    return fail<void>(invalid("budget: zero backing identity"));
  }
  const auto existing = entries_.find(id.id);
  if (existing != entries_.end() && existing->second.live) {
    if (existing->second.generation != id.generation ||
        existing->second.bytes != bytes) {
      ++refused_;
      return fail<void>(
          invalid("budget: conflicting alias of a live backing identity"));
    }
    // An alias of the same backing storage shares one charge.
    ++aliases_;
    return ok();
  }
  auto sum = ::edgellm::detail::checked_add(live_, bytes, "budget: live bytes");
  if (!sum) {
    ++refused_;
    return fail<void>(sum.error());
  }
  if (sum.value() > limit_) {
    ++refused_;
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "budget: device physical limit exceeded"));
  }
  live_ = sum.value();
  if (live_ > peak_) {
    peak_ = live_;
  }
  ++live_allocations_;
  if (live_allocations_ > peak_allocations_) {
    peak_allocations_ = live_allocations_;
  }
  ++successful_;
  Entry entry;
  entry.generation = id.generation;
  entry.bytes = bytes;
  entry.live = true;
  entries_[id.id] = entry;
  return ok();
}

Result<void> PhysicalBudget::release(BackingId id) {
  const auto found = entries_.find(id.id);
  if (found == entries_.end()) {
    ++refused_releases_;
    return fail<void>(invalid("budget: release of unknown backing identity"));
  }
  Entry &entry = found->second;
  if (!entry.live) {
    ++double_releases_;
    return fail<void>(invalid("budget: duplicate physical release"));
  }
  if (entry.generation != id.generation) {
    ++refused_releases_;
    return fail<void>(invalid("budget: stale backing generation"));
  }
  live_ = entry.bytes <= live_ ? live_ - entry.bytes : 0;
  if (live_allocations_ > 0) {
    --live_allocations_;
  }
  ++releases_;
  entry.live = false;
  return ok();
}

bool PhysicalBudget::live(BackingId id) const noexcept {
  const auto found = entries_.find(id.id);
  return found != entries_.end() && found->second.live &&
         found->second.generation == id.generation;
}

Result<std::shared_ptr<Simulation>>
Simulation::from(const SimulationLimits &limits, FaultScript script) {
  if (limits.device_bytes == 0) {
    return fail<std::shared_ptr<Simulation>>(
        invalid("simulation: zero device limit"));
  }
  return ok(
      std::shared_ptr<Simulation>(new Simulation(limits, std::move(script))));
}

Simulation::Simulation(const SimulationLimits &limits, FaultScript script)
    : limits_(limits), budget_(limits.device_bytes),
      script_(std::move(script)) {
  observed_.limit_bytes = limits.device_bytes;
  observed_.live_bytes = 0;
  observed_.peak_bytes = 0;
  observed_.live_allocations = 0;
  observed_.peak_allocations = 0;
}

DeviceSnapshot Simulation::snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  DeviceSnapshot snapshot = observed_;
  snapshot.limit_bytes = limits_.device_bytes;
  snapshot.live_bytes = budget_.live_bytes();
  snapshot.peak_bytes = budget_.peak_bytes();
  snapshot.live_allocations = budget_.live_allocations();
  snapshot.peak_allocations = budget_.peak_allocations();
  snapshot.successful_allocations = budget_.successful_allocations();
  snapshot.refused_allocations = budget_.refused_allocations();
  snapshot.physical_releases = budget_.physical_releases();
  snapshot.refused_releases = budget_.refused_releases();
  snapshot.double_releases = budget_.double_releases();
  snapshot.alias_charges = budget_.alias_charges();
  snapshot.fault_hits = fault_hits_;
  snapshot.refused_closes = refused_closes_;
  return snapshot;
}

Result<void> Simulation::acquire(BackingId id, std::uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  return budget_.acquire(id, bytes);
}

Result<void> Simulation::release(BackingId id) {
  std::lock_guard<std::mutex> lock(mutex_);
  return budget_.release(id);
}

bool Simulation::backing_live(BackingId id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return budget_.live(id);
}

std::optional<Fault> Simulation::take(CommandKey key, Phase phase) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto fault = script_.take(key, phase);
  if (fault) {
    ++fault_hits_;
  }
  return fault;
}

void Simulation::observe_device(
    std::uint64_t live_bytes, std::uint64_t peak_bytes,
    std::uint64_t live_allocations, std::uint64_t peak_allocations,
    const std::array<std::uint64_t, kHandleKindCount> &handles_by_kind,
    std::uint64_t active_leases) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  observed_.live_bytes = live_bytes;
  observed_.peak_bytes = peak_bytes;
  observed_.live_allocations = live_allocations;
  observed_.peak_allocations = peak_allocations;
  observed_.handles_by_kind = handles_by_kind;
  observed_.active_leases = active_leases;
}

Result<void> Simulation::finish_fault_script() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return script_.finish();
}

void Simulation::bind_request(std::uint64_t slot, std::uint64_t generation,
                              std::uint64_t logical_request) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  RequestProgress &progress = request_identities_[{slot, generation}];
  progress.logical_request = logical_request;
}

CommandKey Simulation::resolve_command(std::uint64_t slot,
                                       std::uint64_t generation,
                                       std::uint64_t epoch) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  RequestProgress &progress = request_identities_[{slot, generation}];
  if (progress.logical_request == 0) {
    progress.logical_request = slot + 1;
  }
  if (epoch != progress.last_epoch) {
    progress.last_epoch = epoch;
    ++progress.step;
  }
  return CommandKey{progress.logical_request, progress.step};
}

void Simulation::record_refused_close() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  ++refused_closes_;
}

ScopedSimulationBinding::ScopedSimulationBinding(
    std::shared_ptr<Simulation> simulation)
    : active_(true) {
  g_binding.simulation = std::move(simulation);
}

ScopedSimulationBinding::~ScopedSimulationBinding() {
  if (active_) {
    g_binding.simulation.reset();
  }
}

ScopedSimulationBinding::ScopedSimulationBinding(
    ScopedSimulationBinding &&other) noexcept
    : active_(other.active_) {
  other.active_ = false;
}

ScopedSimulationBinding &
ScopedSimulationBinding::operator=(ScopedSimulationBinding &&other) noexcept {
  if (this != &other) {
    if (active_) {
      g_binding.simulation.reset();
    }
    active_ = other.active_;
    other.active_ = false;
  }
  return *this;
}

namespace detail {
void bind_thread_simulation(std::shared_ptr<Simulation> simulation) noexcept {
  g_binding.simulation = std::move(simulation);
}

std::optional<std::shared_ptr<Simulation>> take_bound_simulation() noexcept {
  if (!g_binding.simulation) {
    return std::nullopt;
  }
  auto taken = std::move(g_binding.simulation);
  g_binding.simulation.reset();
  return taken;
}
} // namespace detail

} // namespace edgellm::mock
