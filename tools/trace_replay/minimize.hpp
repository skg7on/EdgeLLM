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

// Deterministic failure reduction over seeded scenarios. Injection faults are
// synthetic negative controls applied to observed transition streams; they
// never alter the engine or a backend.

#pragma once

#include <string>
#include <string_view>
#include <utility>

#include "trace_replay/generator.hpp"

namespace edgellm::replay {

struct Reproducer {
  Scenario original;
  Scenario minimized;
  FailureSignature signature;
  bool reproduces = false;
  bool predecessor_passes = false;
  bool no_removable_action = false;
  bool reduction_complete = false;
  std::string original_digest;
  std::string minimized_digest;
};

// True when evaluating the scenario with its synthetic injections reproduces
// the exact failure signature (invariant code and phase on the stable logical
// subject, independent of renumbered rows).
[[nodiscard]] bool reproduces_failure(const Scenario &scenario,
                                      const FailureSignature &signature,
                                      std::string *detail = nullptr);

// Removes contiguous action blocks deterministically, then single actions
// until no legal deletion preserves the signature. The minimized input is
// rechecked twice from fresh state; a failure that does not reproduce retains
// the original and marks reduction incomplete.
[[nodiscard]] Result<Reproducer> minimize(const Scenario &scenario,
                                          const FailureSignature &signature);

[[nodiscard]] Result<std::string>
encode_fixture(const Scenario &scenario, const FailureSignature &signature);
[[nodiscard]] Result<std::pair<Scenario, FailureSignature>>
decode_fixture(std::string_view text, const Profile &profile);
[[nodiscard]] Result<std::string>
encode_reproducer(const Reproducer &reproducer);

} // namespace edgellm::replay
