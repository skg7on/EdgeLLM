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

// Programmable fault script for the deterministic mock. Rules are keyed by a
// stable scenario request ordinal, step ordinal and command phase, consume
// exactly once when the matching command reaches that phase, and report any
// mandatory rule that was never consumed.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

namespace edgellm::mock {

enum class Phase : std::uint8_t {
  estimate = 0,
  reserve,
  prepare,
  submit,
  poll,
  read_result,
  release,
  teardown,
};

[[nodiscard]] std::string_view phase_name(Phase phase) noexcept;
[[nodiscard]] std::optional<Phase> phase_from(const std::string_view name);

enum class Fault : std::uint8_t {
  none = 0,
  oom,
  failed_prepare,
  submit_no_work,
  delayed_ready,
  poll_timeout,
  cancelled,
  partial_write,
  bad_processed_count,
  bad_generation,
  bad_epoch,
  lost_event,
  device_lost,
  failed_teardown,
  refused_close,
};

[[nodiscard]] std::string_view fault_name(Fault fault) noexcept;
[[nodiscard]] std::optional<Fault> fault_from(std::string_view name);

// Stable scenario identity: request ordinal 0 and step ordinal 0 are wildcards.
struct CommandKey {
  std::uint64_t request = 0;
  std::uint64_t step = 0;

  [[nodiscard]] bool operator==(const CommandKey &) const noexcept = default;
};

struct FaultRule {
  CommandKey key{};
  Phase phase = Phase::estimate;
  Fault fault = Fault::none;
  bool mandatory = true;
};

class FaultScript {
public:
  // Validates every rule: known fault, no duplicate (request, step, phase) key
  // and no ambiguous overlap between a wildcard and an exact rule for one
  // phase.
  [[nodiscard]] static Result<FaultScript>
  from(std::span<const FaultRule> rules);

  [[nodiscard]] std::size_t size() const noexcept { return rules_.size(); }
  [[nodiscard]] std::size_t consumed() const noexcept { return consumed_; }

  // Returns and consumes the one fault matching `key` at `phase`, or nullopt.
  // A rule is consumed once; later calls never repeat it.
  [[nodiscard]] std::optional<Fault> take(CommandKey key, Phase phase);

  // Fails when a mandatory rule was never consumed by its command.
  [[nodiscard]] Result<void> finish() const;

private:
  struct Rule {
    CommandKey key{};
    Phase phase = Phase::estimate;
    Fault fault = Fault::none;
    bool mandatory = true;
    bool consumed = false;
  };

  std::vector<Rule> rules_;
  std::size_t consumed_ = 0;
};

} // namespace edgellm::mock
