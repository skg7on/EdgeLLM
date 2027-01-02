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

// Uninstalled trace replay CLI:
//   edgellm_trace_replay qualify --profile P --out DIR [--nightly-seed S]
//   edgellm_trace_replay replay --profile P --input FIXTURE
//   edgellm_trace_replay minimize --profile P --input FIXTURE --out FILE
// Exit 0 clean, 1 observed invariant violation or mismatch, 2 invalid input or
// infrastructure failure.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/limits.hpp"
#include "trace_replay/generator.hpp"
#include "trace_replay/minimize.hpp"
#include "trace_replay/profile.hpp"
#include "trace_replay/runner.hpp"
#include "trace_replay/trace.hpp"

namespace {

using edgellm::Json;
using namespace edgellm::replay;

std::string read_text(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  std::ostringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

bool write_text(const std::string &path, const std::string &text) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) {
    return false;
  }
  output.write(text.data(), static_cast<std::streamsize>(text.size()));
  return static_cast<bool>(output);
}

bool load_profile(const std::string &path, Profile &profile) {
  const std::string text = read_text(path);
  auto parsed = edgellm::parse_bounded_json(text, edgellm::Limits{});
  if (!parsed) {
    return false;
  }
  auto loaded = Profile::from(parsed.value());
  if (!loaded) {
    return false;
  }
  profile = loaded.value();
  return true;
}

std::string option_value(int argc, char **argv, std::string_view name) {
  for (int index = 1; index + 1 < argc; ++index) {
    if (std::string_view(argv[index]) == name) {
      return argv[index + 1];
    }
  }
  return {};
}

int run_qualify(int argc, char **argv) {
  const std::string profile_path = option_value(argc, argv, "--profile");
  const std::string out_dir = option_value(argc, argv, "--out");
  if (profile_path.empty() || out_dir.empty()) {
    std::fprintf(stderr, "qualify: --profile and --out are required\n");
    return 2;
  }
  Profile profile;
  if (!load_profile(profile_path, profile)) {
    std::fprintf(stderr, "qualify: invalid profile\n");
    return 2;
  }
  auto fixed = run_campaign(profile, kQualificationSeeds,
                            kQualificationActionsPerSeed, out_dir);
  if (!fixed) {
    std::fprintf(stderr, "qualify: campaign error: %s\n",
                 std::string(fixed.error().context()).c_str());
    return 2;
  }
  CampaignResult combined = std::move(fixed).value();
  const std::string nightly = option_value(argc, argv, "--nightly-seed");
  if (!nightly.empty()) {
    const std::uint64_t nightly_seed = std::stoull(nightly);
    const std::array<std::uint64_t, 1> seeds = {nightly_seed};
    auto extra = run_campaign(profile, seeds, kNightlyActionsPerSeed, out_dir);
    if (!extra) {
      std::fprintf(stderr, "qualify: nightly error\n");
      return 2;
    }
    for (SeedResult &seed : extra.value().seeds) {
      combined.seeds.push_back(std::move(seed));
    }
    combined.coverage.add(extra.value().coverage);
    combined.distinct_actions += extra.value().distinct_actions;
    combined.qualifies = qualifies(combined.distinct_actions);
    combined.ok = combined.ok && extra.value().ok;
  }
  Json document = Json::object();
  document["generator_version"] = kGeneratorVersion;
  document["distinct_actions"] =
      static_cast<std::uint64_t>(combined.distinct_actions);
  std::uint64_t total_attempts = 0;
  std::uint64_t total_rejected = 0;
  std::uint64_t total_skipped = 0;
  std::uint64_t total_empty_polls = 0;
  std::uint64_t total_generated = 0;
  for (const SeedResult &seed : combined.seeds) {
    total_attempts += seed.attempts;
    total_rejected += seed.rejected;
    total_skipped += seed.skipped;
    total_empty_polls += seed.empty_polls;
    total_generated += seed.generated_events;
  }
  document["attempts"] = total_attempts;
  document["rejected"] = total_rejected;
  document["skipped"] = total_skipped;
  document["empty_polls"] = total_empty_polls;
  document["generated_events"] = total_generated;
  document["qualifies"] = combined.qualifies;
  document["ok"] = combined.ok;
  document["failure_detail"] = combined.failure_detail;
  Json seeds = Json::array();
  for (const SeedResult &seed : combined.seeds) {
    Json entry = Json::object();
    entry["seed"] = seed.seed;
    entry["executed_actions"] = seed.executed_actions;
    entry["second_pass_actions"] = seed.second_pass_actions;
    entry["attempts"] = seed.attempts;
    entry["rejected"] = seed.rejected;
    entry["skipped"] = seed.skipped;
    entry["empty_polls"] = seed.empty_polls;
    entry["generated_events"] = seed.generated_events;
    entry["episodes"] = seed.episodes;
    entry["input_digest"] = seed.input_digest;
    entry["input_digest_second"] = seed.input_digest_second;
    entry["trace_digest"] = seed.trace_digest;
    entry["trace_digest_second"] = seed.trace_digest_second;
    entry["inputs_equal"] = seed.inputs_equal;
    entry["traces_equal"] = seed.traces_equal;
    entry["ok"] = seed.ok;
    entry["dropped"] = seed.dropped;
    entry["violations"] = seed.violations;
    Json buckets = Json::object();
    buckets["submit"] = seed.coverage.submit;
    buckets["reserve"] = seed.coverage.reserve;
    buckets["preempt"] = seed.coverage.preempt;
    buckets["complete"] = seed.coverage.complete;
    buckets["fail"] = seed.coverage.fail;
    buckets["reclaim"] = seed.coverage.reclaim;
    buckets["cancel"] = seed.coverage.cancel;
    buckets["stop"] = seed.coverage.stop;
    buckets["delayed_faults"] = seed.coverage.delayed_faults;
    buckets["reordered"] = seed.coverage.reordered;
    buckets["stale"] = seed.coverage.stale;
    entry["coverage"] = std::move(buckets);
    seeds.push_back(std::move(entry));
  }
  document["seeds"] = std::move(seeds);
  Json aggregate = Json::object();
  aggregate["submit"] = combined.coverage.submit;
  aggregate["reserve"] = combined.coverage.reserve;
  aggregate["preempt"] = combined.coverage.preempt;
  aggregate["complete"] = combined.coverage.complete;
  aggregate["fail"] = combined.coverage.fail;
  aggregate["reclaim"] = combined.coverage.reclaim;
  aggregate["cancel"] = combined.coverage.cancel;
  aggregate["stop"] = combined.coverage.stop;
  aggregate["delayed_faults"] = combined.coverage.delayed_faults;
  aggregate["reordered"] = combined.coverage.reordered;
  aggregate["stale"] = combined.coverage.stale;
  document["coverage"] = std::move(aggregate);
  if (!write_text(out_dir + "/qualification.json",
                  edgellm::canonical_json(document))) {
    std::fprintf(stderr, "qualify: cannot write summary\n");
    return 2;
  }
  std::printf("qualify: distinct_actions=%llu qualifies=%d ok=%d\n",
              static_cast<unsigned long long>(combined.distinct_actions),
              combined.qualifies ? 1 : 0, combined.ok ? 1 : 0);
  return combined.ok ? 0 : 1;
}

int run_replay(int argc, char **argv) {
  const std::string profile_path = option_value(argc, argv, "--profile");
  const std::string input_path = option_value(argc, argv, "--input");
  if (profile_path.empty() || input_path.empty()) {
    std::fprintf(stderr, "replay: --profile and --input are required\n");
    return 2;
  }
  Profile profile;
  if (!load_profile(profile_path, profile)) {
    std::fprintf(stderr, "replay: invalid profile\n");
    return 2;
  }
  auto fixture = decode_fixture(read_text(input_path), profile);
  if (!fixture) {
    std::fprintf(stderr, "replay: invalid fixture\n");
    return 2;
  }
  const Scenario &scenario = fixture.value().first;
  const FailureSignature &signature = fixture.value().second;
  const bool failure_bound =
      !scenario.injections.empty() || !signature.differing_field.empty() ||
      !signature.phase.empty() || signature.target_arrival != 0 ||
      signature.code != Code::invalid_transition;
  if (failure_bound) {
    std::string detail;
    ReproductionStatus status = ReproductionStatus::clean;
    const bool reproduced =
        reproduces_failure(scenario, signature, &detail, &status);
    std::printf("replay: failure_reproduced=%d detail=%s\n", reproduced ? 1 : 0,
                detail.c_str());
    switch (status) {
    case ReproductionStatus::reproduced:
    case ReproductionStatus::observed_violation:
      return 1;
    case ReproductionStatus::clean:
      return 0;
    case ReproductionStatus::invalid_input:
    case ReproductionStatus::execution_error:
      return 2;
    }
    return 2;
  }
  for (const Episode &episode : scenario.episodes) {
    RunOptions options;
    options.faults = episode.faults;
    options.eos = episode.eos;
    MemorySink sink;
    auto summary = run(profile, episode.actions, sink, options);
    if (!summary) {
      std::fprintf(stderr, "replay: run error\n");
      return 2;
    }
    std::printf("replay: rows=%llu digest=%s ok=%d\n",
                static_cast<unsigned long long>(sink.rows().size()),
                sink.digest().c_str(), summary.value().ok ? 1 : 0);
    if (!summary.value().ok) {
      return 1;
    }
  }
  return 0;
}

int run_minimize(int argc, char **argv) {
  const std::string profile_path = option_value(argc, argv, "--profile");
  const std::string input_path = option_value(argc, argv, "--input");
  const std::string out_path = option_value(argc, argv, "--out");
  if (profile_path.empty() || input_path.empty() || out_path.empty()) {
    std::fprintf(stderr,
                 "minimize: --profile, --input and --out are required\n");
    return 2;
  }
  Profile profile;
  if (!load_profile(profile_path, profile)) {
    std::fprintf(stderr, "minimize: invalid profile\n");
    return 2;
  }
  auto fixture = decode_fixture(read_text(input_path), profile);
  if (!fixture) {
    std::fprintf(stderr, "minimize: invalid fixture\n");
    return 2;
  }
  auto reduced = minimize(fixture.value().first, fixture.value().second);
  if (!reduced) {
    std::fprintf(stderr, "minimize: reduction error\n");
    return 2;
  }
  auto encoded = encode_reproducer(reduced.value());
  if (!encoded || !write_text(out_path, encoded.value())) {
    std::fprintf(stderr, "minimize: cannot write output\n");
    return 2;
  }
  // A successful reduction exits 0 only if the serialized output written to
  // disk decodes and reproduces the original failure. Invalid output or an
  // execution error is an infrastructure failure (exit 2); a valid output
  // that does not reproduce the original failure is a mismatch (exit 1).
  std::string detail;
  const auto written_text = read_text(out_path);
  auto decoded = decode_fixture(written_text, profile);
  if (!decoded) {
    std::fprintf(stderr, "minimize: minimized output does not decode\n");
    return 2;
  }
  ReproductionStatus status = ReproductionStatus::clean;
  bool decoded_reproduces = reproduces_failure(
      decoded.value().first, decoded.value().second, &detail, &status);
  if (status == ReproductionStatus::invalid_input ||
      status == ReproductionStatus::execution_error) {
    std::fprintf(stderr, "minimize: minimized output replay error: %s\n",
                 detail.c_str());
    return 2;
  }
  if (!(decoded.value().second == reduced.value().signature)) {
    decoded_reproduces = false;
    detail = "signature mismatch";
  }
  const bool verified =
      reduced.value().reduction_complete && decoded_reproduces;
  std::printf("minimize: actions=%zu reproduces=%d complete=%d\n",
              reduced.value().minimized.episodes.empty()
                  ? 0
                  : reduced.value().minimized.episodes.front().actions.size(),
              reduced.value().reproduces ? 1 : 0,
              reduced.value().reduction_complete ? 1 : 0);
  return verified ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: edgellm_trace_replay "
                         "qualify|replay|minimize ...\n");
    return 2;
  }
  const std::string_view mode = argv[1];
  if (mode == "qualify") {
    return run_qualify(argc, argv);
  }
  if (mode == "replay") {
    return run_replay(argc, argv);
  }
  if (mode == "minimize") {
    return run_minimize(argc, argv);
  }
  std::fprintf(stderr, "unknown mode: %.*s\n", static_cast<int>(mode.size()),
               mode.data());
  return 2;
}
