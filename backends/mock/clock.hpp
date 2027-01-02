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

// Virtual event queue for the deterministic mock. Time is integer nanoseconds
// relative to a fixed origin; events at the same tick are ordered by class rank
// and then insertion serial, so replay never depends on host wake order.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <queue>
#include <string_view>
#include <variant>
#include <vector>

#include <edgellm/types.hpp>

namespace edgellm::mock {

using Tick = std::uint64_t;
inline constexpr Tick kTickOrigin = 0;

// Class rank at one tick: shutdown, cancel/detach, deadline, pressure, device
// readiness, arrival, reader poll. Lower ranks process first.
enum class EventClass : std::uint8_t {
  shutdown = 0,
  cancel_detach = 1,
  deadline = 2,
  pressure = 3,
  device_ready = 4,
  arrival = 5,
  reader_poll = 6,
};

struct ShutdownAction {};

struct CancelAction {
  std::uint64_t request = 0; // admission ordinal when arrival_id is zero
  std::uint64_t generation = 0;
  bool detach = false;
  // Stable logical reference to the seeded arrival; when nonzero it takes
  // precedence over the admission ordinal.
  std::uint64_t arrival_id = 0;
};

struct DeadlineAction {
  std::uint64_t request = 0;
  std::uint64_t generation = 0;
  std::uint64_t arrival_id = 0;
};

struct PressureAction {
  std::uint64_t footprint_bytes = 0;
};

struct DeviceReadyAction {
  std::uint64_t request = 0;
  std::uint64_t step = 0;
  std::uint64_t command = 0;
};

struct ArrivalAction {
  std::uint64_t arrival_id = 0;
  std::uint32_t prompt_len = 0;
  std::uint32_t max_new_tokens = 0;
  // Zero means no deadline. Otherwise the driver schedules a deadline timer at
  // `tick + deadline_delay_ns` for the accepted request.
  std::uint64_t deadline_delay_ns = 0;
  bool low_priority = false;
};

struct ReaderPollAction {
  std::uint64_t request = 0;
  std::uint64_t reader = 0;
  std::uint64_t arrival_id = 0;
};

using Action =
    std::variant<ShutdownAction, CancelAction, DeadlineAction, PressureAction,
                 DeviceReadyAction, ArrivalAction, ReaderPollAction>;

[[nodiscard]] EventClass class_of(const Action &action) noexcept;
[[nodiscard]] std::string_view event_class_name(EventClass value) noexcept;

struct ScheduledAction {
  Tick tick = 0;
  EventClass event_class = EventClass::shutdown;
  std::uint64_t insertion_serial = 0;
  Action action{};
};

// Checked tick addition for a latency or deadline delay. Overflow is rejected
// rather than wrapping into the past.
[[nodiscard]] Result<Tick> add_ticks(Tick now, Tick delta) noexcept;

// True when a deadline/cancel action names the live request/generation pair.
// An expired stale timer is still consumed from the queue; a false result
// means the consumer must not touch the slot that now belongs to someone else.
[[nodiscard]] bool timer_matches(const Action &action, std::uint64_t request,
                                 std::uint64_t generation) noexcept;

// Bounded deterministic event queue. Ordering key is
// (tick, class_rank, insertion_serial). Pushes in the past, pushes at an
// already processed tick behind a processed class and insertion-serial wrap
// fail closed. Expired stale timers are popped normally; consumers compare the
// named request/generation before touching any live slot.
class EventQueue {
public:
  explicit EventQueue(Tick origin = kTickOrigin,
                      std::uint64_t next_serial = 1) noexcept;

  [[nodiscard]] Result<void> push(Tick tick, Action action);
  [[nodiscard]] std::optional<ScheduledAction> pop();
  [[nodiscard]] bool empty() const noexcept { return queue_.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return queue_.size(); }
  [[nodiscard]] Tick origin() const noexcept { return origin_; }
  [[nodiscard]] Tick last_tick() const noexcept { return last_tick_; }

private:
  struct LaterFirst {
    [[nodiscard]] bool operator()(const ScheduledAction &left,
                                  const ScheduledAction &right) const noexcept;
  };

  Tick origin_ = kTickOrigin;
  Tick last_tick_ = kTickOrigin;
  bool popped_any_ = false;
  EventClass last_class_ = EventClass::shutdown;
  std::uint64_t next_serial_ = 1;
  std::priority_queue<ScheduledAction, std::vector<ScheduledAction>, LaterFirst>
      queue_;
};

} // namespace edgellm::mock
