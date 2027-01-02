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

// Versioned qualification profile for deterministic mock replay. Every value
// the replay, cost, memory and fault controls depend on lives in the pinned
// JSON document; unknown fields and unknown versions fail closed.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mock/executor.hpp"
#include "model/json.hpp"

namespace edgellm::replay {

struct Profile {
  std::uint32_t schema = 0;
  std::uint32_t profile_version = 0;

  // Engine admission limits (mirrors RawLimits and the mock's fixed shape).
  std::uint32_t slots = 0;
  std::uint32_t ingress_count = 0;
  std::uint64_t ingress_bytes = 0;
  std::uint32_t mailbox_tokens = 0;
  std::uint32_t max_prompt_tokens = 0;
  std::uint64_t max_prompt_bytes = 0;
  std::uint32_t max_new_tokens = 0;
  std::uint32_t context = 0;
  std::uint32_t query_limit = 0;
  std::uint32_t vocab_size = 0;
  bool greedy = true;
  std::uint64_t seed = 0;

  // Deterministic latency coefficients in integer nanoseconds.
  mock::Costs costs{};

  // Separate application (owner ledger) and device (mock physical) limits.
  std::uint64_t application_bytes = 0;
  std::uint64_t device_bytes = 0;
  std::uint64_t slot_limit = 0;

  // Seeded qualification campaign configuration.
  std::uint32_t generator_version = 0;
  std::vector<std::uint64_t> campaign_seeds;
  std::uint64_t actions_per_seed = 0;
  std::uint64_t nightly_actions = 0;

  // Concurrent shutdown stress limits and round count.
  std::uint64_t stress_application_bytes = 0;
  std::uint64_t stress_device_bytes = 0;
  std::uint32_t stress_rounds = 0;

  // SHA-256 of the canonical profile document, pinned by reproducer fixtures
  // so replay/minimize reject a changed profile (costs, limits, seeds).
  std::string digest;

  [[nodiscard]] static Result<Profile> from(const Json &document);
};

} // namespace edgellm::replay
