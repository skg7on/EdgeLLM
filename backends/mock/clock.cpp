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

// Deterministic ordering key for equal work: (tick, class_rank,
// insertion_serial). Events at one tick process shutdown, cancel/detach,
// deadline, pressure, device readiness, arrival and reader poll in that order,
// preserving insertion order inside one class.

#include "mock/clock.hpp"

#include <type_traits>
#include <utility>

namespace edgellm::mock {

EventClass class_of(const Action &action) noexcept {
  return std::visit(
      [](const auto &value) noexcept -> EventClass {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, ShutdownAction>) {
          return EventClass::shutdown;
        } else if constexpr (std::is_same_v<T, CancelAction>) {
          return EventClass::cancel_detach;
        } else if constexpr (std::is_same_v<T, DeadlineAction>) {
          return EventClass::deadline;
        } else if constexpr (std::is_same_v<T, PressureAction>) {
          return EventClass::pressure;
        } else if constexpr (std::is_same_v<T, DeviceReadyAction>) {
          return EventClass::device_ready;
        } else if constexpr (std::is_same_v<T, ArrivalAction>) {
          return EventClass::arrival;
        } else {
          return EventClass::reader_poll;
        }
      },
      action);
}

std::string_view event_class_name(EventClass value) noexcept {
  switch (value) {
  case EventClass::shutdown:
    return "shutdown";
  case EventClass::cancel_detach:
    return "cancel_detach";
  case EventClass::deadline:
    return "deadline";
  case EventClass::pressure:
    return "pressure";
  case EventClass::device_ready:
    return "device_ready";
  case EventClass::arrival:
    return "arrival";
  case EventClass::reader_poll:
    return "reader_poll";
  }
  return "unknown";
}

Result<Tick> add_ticks(Tick now, Tick delta) noexcept {
  if (delta > std::numeric_limits<Tick>::max() - now) {
    return fail<Tick>(
        Error(StatusCode::invalid_argument, "clock: tick addition overflow"));
  }
  return ok(now + delta);
}

bool timer_matches(const Action &action, std::uint64_t request,
                   std::uint64_t generation) noexcept {
  if (const auto *deadline = std::get_if<DeadlineAction>(&action)) {
    return deadline->request == request && deadline->generation == generation;
  }
  if (const auto *cancel = std::get_if<CancelAction>(&action)) {
    return cancel->request == request && cancel->generation == generation;
  }
  return false;
}

EventQueue::EventQueue(Tick origin, std::uint64_t next_serial) noexcept
    : origin_(origin), last_tick_(origin), next_serial_(next_serial) {}

bool EventQueue::LaterFirst::operator()(
    const ScheduledAction &left, const ScheduledAction &right) const noexcept {
  if (left.tick != right.tick) {
    return left.tick > right.tick;
  }
  const auto left_rank = static_cast<std::uint8_t>(left.event_class);
  const auto right_rank = static_cast<std::uint8_t>(right.event_class);
  if (left_rank != right_rank) {
    return left_rank > right_rank;
  }
  return left.insertion_serial > right.insertion_serial;
}

Result<void> EventQueue::push(Tick tick, Action action) {
  if (next_serial_ == std::numeric_limits<std::uint64_t>::max()) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "clock: insertion serial wrap"));
  }
  const EventClass event_class = class_of(action);
  if (tick < origin_) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "clock: time before origin"));
  }
  if (popped_any_) {
    if (tick < last_tick_) {
      return fail<void>(
          Error(StatusCode::invalid_argument, "clock: past time"));
    }
    if (tick == last_tick_ && static_cast<std::uint8_t>(event_class) <=
                                  static_cast<std::uint8_t>(last_class_)) {
      return fail<void>(
          Error(StatusCode::invalid_argument,
                "clock: same-tick insertion behind a processed class"));
    }
  }
  ScheduledAction scheduled;
  scheduled.tick = tick;
  scheduled.event_class = event_class;
  scheduled.insertion_serial = next_serial_++;
  scheduled.action = std::move(action);
  queue_.push(std::move(scheduled));
  return ok();
}

std::optional<ScheduledAction> EventQueue::pop() {
  if (queue_.empty()) {
    return std::nullopt;
  }
  ScheduledAction next = queue_.top();
  queue_.pop();
  last_tick_ = next.tick;
  last_class_ = next.event_class;
  popped_any_ = true;
  return next;
}

} // namespace edgellm::mock
