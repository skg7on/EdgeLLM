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

#pragma once

#include <mutex>

namespace edgellm::execution {

// Serializes client controls (cancel/detach) against the two decision points
// that can still change a command's outcome: the worker's prepared-to-submit
// transition and the owner's final publication decision. A client control
// records itself under `mutex`; each decision checks live controls under the
// same mutex before committing to transfer or publication. Deadlines are
// checked under the same lock against the injected clock.
struct ControlGate {
  std::mutex mutex;
  bool cancelled = false;
  bool shutdown = false;
};

} // namespace edgellm::execution
