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

// Internal gate state shared between the replay driver and its controller.

#pragma once

#include <cstdint>

#include "mock/clock.hpp"

namespace edgellm::replay {

enum class GateOwner : std::uint8_t {
  starting = 0,
  idle_parked,
  waiting_worker,
  running,
};

enum class GateWorker : std::uint8_t {
  starting = 0,
  idle,
  busy,
  poll_pending,
  running,
};

struct GateState {
  GateOwner owner = GateOwner::starting;
  GateWorker worker = GateWorker::starting;
  bool reply_ready = false;
  bool free_run = false;
  // The command currently parked at a pending poll, if any. `wait_seq` counts
  // entries into the pending-poll gate so a repeated pending poll after one
  // readiness release is distinguishable from the first park.
  bool pending_active = false;
  std::uint64_t pending_wait_seq = 0;
  std::uint64_t pending_slot = 0;
  std::uint64_t pending_generation = 0;
  std::uint64_t pending_epoch = 0;
  std::uint64_t pending_serial = 0;
};

} // namespace edgellm::replay
