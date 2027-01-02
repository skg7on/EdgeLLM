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

// Seeded scenario generator and qualification campaign driver. The generator
// uses std::mt19937_64 with explicit unsigned rejection sampling, one fixed
// draw order and versioned golden vectors; a scenario stores explicit
// timestamped actions with stable logical arrival references.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mock/clock.hpp"
#include "mock/faults.hpp"
#include "trace_replay/invariants.hpp"
#include "trace_replay/profile.hpp"

namespace edgellm::replay {

using mock::FaultRule;
using mock::ScheduledAction;
using mock::Tick;

inline constexpr std::uint32_t kGeneratorVersion = 1;
inline constexpr std::uint64_t kQualificationActionFloor = 100000;
inline constexpr std::uint64_t kQualificationActionsPerSeed = 25000;
inline constexpr std::uint64_t kNightlyActionsPerSeed = 100000;
inline constexpr std::array<std::uint64_t, 4> kQualificationSeeds = {
    1801, 2003, 2004, 2005};

struct GoldenVector {
  std::uint32_t version = kGeneratorVersion;
  std::uint64_t seed = 1801;
  std::array<std::uint64_t, 4> raw = {
      782646172520601793ULL, 15207840420004813078ULL, 11747251645877641191ULL,
      12170485623919180046ULL};
  std::array<std::uint32_t, 8> bounds = {7, 16, 4, 2, 8, 260, 3, 5};
  std::array<std::uint32_t, 8> bounded = {5, 6, 3, 0, 7, 135, 1, 0};
};
inline constexpr GoldenVector kGeneratorGolden{};

class Rng {
public:
  explicit Rng(std::uint64_t seed) noexcept : engine_(seed) {}

  [[nodiscard]] std::uint64_t next() noexcept { return engine_(); }

  // Unbiased bounded draw by rejecting values below 2^64 mod bound.
  [[nodiscard]] std::uint32_t bounded(std::uint32_t bound) noexcept {
    if (bound <= 1) {
      return 0;
    }
    const std::uint64_t threshold =
        (std::uint64_t{0} - static_cast<std::uint64_t>(bound)) % bound;
    while (true) {
      const std::uint64_t value = engine_();
      if (value >= threshold) {
        return static_cast<std::uint32_t>(value % bound);
      }
    }
  }

private:
  std::mt19937_64 engine_;
};

enum class InjectionKind : std::uint8_t {
  illegal_reclaim = 0,
  duplicate_terminal = 1,
};

// Reproducible comparison recipe for a trace divergence: the second pass
// applies this deterministic perturbation to each episode input before
// executing it. A failure fixture serializes the recipe so `replay` and
// `minimize` reproduce the observed comparison through the CLI.
enum class SecondPassTransform : std::uint8_t {
  none = 0,
  shutdown_shift_1ns = 1,
  first_arrival_shift_1ns = 2,
};

// A synthetic negative-control fault applied to an episode's observation
// stream while checking it. It never alters the engine or backend.
struct Injection {
  std::uint64_t arrival_id = 0;
  InjectionKind kind = InjectionKind::illegal_reclaim;
};

struct Episode {
  std::vector<mock::ScheduledAction> actions;
  std::vector<mock::FaultRule> faults;
  std::optional<TokenId> eos;
};

struct Scenario {
  Profile profile{};
  std::uint32_t generator_version = kGeneratorVersion;
  std::uint64_t seed = 0;
  std::uint64_t requested_actions = 0;
  std::vector<Episode> episodes;
  std::vector<Injection> injections;
  // Reproducible second-pass comparison recipe carried by failure fixtures.
  SecondPassTransform second_pass_transform = SecondPassTransform::none;
  // Test-only seam: emulate a backend/ledger defect that leaves one active
  // grant visible only on the final drain snapshot, so end-only checker
  // violations can be exercised end to end through fixtures and the CLI.
  bool synthetic_drain_leak = false;
};

struct FailureSignature {
  Code code = Code::invalid_transition;
  std::string phase;
  std::uint64_t target_arrival = 0;
  std::string differing_field;

  [[nodiscard]] bool
  operator==(const FailureSignature &) const noexcept = default;
};

[[nodiscard]] std::string code_text(Code code);
[[nodiscard]] std::optional<Code> code_from(std::string_view text);

[[nodiscard]] Result<Scenario> generate(const Profile &profile,
                                        std::uint64_t seed, std::size_t count);

// Canonical input bytes for deterministic regeneration comparison.
[[nodiscard]] Result<std::string> encode_scenario(const Scenario &scenario);
[[nodiscard]] Result<Scenario> decode_scenario(std::string_view text,
                                               const Profile &profile);

// Versioned golden vector check for the generator RNG.
[[nodiscard]] bool golden_vector_matches() noexcept;

[[nodiscard]] bool qualifies(std::uint64_t executed_actions) noexcept;

struct Coverage {
  std::uint64_t submit = 0;
  std::uint64_t reserve = 0;
  std::uint64_t preempt = 0;
  std::uint64_t complete = 0;
  std::uint64_t fail = 0;
  std::uint64_t reclaim = 0;
  std::uint64_t cancel = 0;
  std::uint64_t stop = 0;
  std::uint64_t delayed_faults = 0;
  std::uint64_t reordered = 0;
  std::uint64_t stale = 0;

  void add(const Coverage &other) noexcept;
};

[[nodiscard]] bool coverage_complete(const Coverage &coverage) noexcept;

struct SeedResult {
  std::uint64_t seed = 0;
  std::uint64_t executed_actions = 0;
  std::uint64_t second_pass_actions = 0;
  std::uint64_t attempts = 0;
  std::uint64_t rejected = 0;
  std::uint64_t skipped = 0;
  std::uint64_t empty_polls = 0;
  std::uint64_t generated_events = 0;
  std::uint64_t episodes = 0;
  std::string input_digest;
  std::string input_digest_second;
  std::string trace_digest;
  std::string trace_digest_second;
  bool inputs_equal = false;
  bool traces_equal = false;
  bool ok = false;
  std::uint64_t dropped = 0;
  std::uint64_t violations = 0;
  Coverage coverage;
};

struct CampaignResult {
  std::vector<SeedResult> seeds;
  Coverage coverage;
  std::uint64_t distinct_actions = 0;
  bool qualifies = false;
  bool ok = false;
  std::string failure_detail;
  // Retained failure information: the original episode prefix and the
  // observed failure signature (invariant or first differing trace field),
  // plus the fixture path written under the results directory.
  FailureSignature failure;
  Scenario failure_scenario;
  std::string failure_fixture;
  bool failure_preserved = false;
};

struct CampaignOptions {
  // Test-only seam: emulate a nondeterministic second pass by applying a
  // deterministic transform from `second_pass_from_episode` onward so the
  // divergence preservation and reduction path can be exercised without
  // modifying production code.
  SecondPassTransform second_pass_transform = SecondPassTransform::none;
  std::uint32_t second_pass_from_episode = 0;
  // Test-only seam: run each episode with `Scenario::synthetic_drain_leak` so
  // a checker violation detected only at full drain is preserved, replayed
  // and minimized exactly like an observed backend defect.
  bool synthetic_drain_leak = false;
};

[[nodiscard]] std::string_view
transform_name(SecondPassTransform transform) noexcept;
[[nodiscard]] std::optional<SecondPassTransform>
transform_from(std::string_view name) noexcept;
// Applies the deterministic comparison perturbation to one episode input.
[[nodiscard]] Episode
apply_second_pass_transform(const Episode &episode,
                            SecondPassTransform transform);

// Runs each seed twice from independent generator state, generating fresh
// bounded episodes until the seed reaches the eligible-operation floor. Each
// episode trace streams to a temporary file under `temp_dir`; only digests and
// counters survive for passing episodes. A failure preserves the episode
// input prefix, trace prefix and failure fixture for offline minimization.
[[nodiscard]] Result<CampaignResult>
run_campaign(const Profile &profile, std::span<const std::uint64_t> seeds,
             std::size_t actions_per_seed, const std::string &temp_dir,
             const CampaignOptions &options = {});

} // namespace edgellm::replay
