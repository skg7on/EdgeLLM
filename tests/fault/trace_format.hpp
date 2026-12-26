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

// Bounded JSONL transaction traces shared by the M2.03 drivers and the
// independent trace validator.
//
// One record is one observation, never a model input. Prompt contents, token
// IDs and isolation keys are deliberately absent: the schema carries only the
// command identity, transaction phase, charge/lease accounting, per-kind handle
// counts and, for the native path, submission/fence ordering and root counts.
// A writer assigns a contiguous observation serial and stamps the monotonic
// clock itself, so a dropped observation or a non-monotonic sequence is
// detectable. The validator below is a pure function of the records, so the
// negative controls feed faults through exactly the code that inspects a real
// trace.

#pragma once

#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace edgellm::test::trace {

inline constexpr std::size_t kMaxRecords = 1U << 16;

struct Record {
  // Monotonic observation serial assigned by the writer; 1-based and contiguous.
  std::uint64_t serial = 0;
  // Engine instance. The mock driver aggregates the whole matrix (many
  // independent engines) into one file, so the physical slot alone is not
  // unique; `instance` names the engine whose table assigned it.
  std::uint64_t instance = 0;
  // Command identity. `slot`/`generation` are the real RequestKey and
  // `generation` advances when a slot is reused. `epoch` is the per-step
  // dispatch/plan epoch, the same meaning the native MLX observation carries.
  std::uint64_t slot = 0;
  std::uint64_t generation = 0;
  std::uint64_t epoch = 0;
  // 1 when the observation was produced by a claimed execution step and
  // therefore carries that step's epoch and KV range. 0 for a control,
  // pre-dispatch or direct-API row, where `epoch` is the current dispatch epoch
  // (possibly 0) and "no producing step" is the only legal reading.
  std::uint32_t produced = 0;
  // Transaction phase label: reserved/prepared/submitted/completed/committed/
  // aborted/quarantined.
  std::string phase;
  std::uint64_t cursor_before = 0;
  std::uint64_t cursor_after = 0;
  // Charge and retention accounting. `pending` is the engine driver's queued
  // request count (a pending-admission gauge), not pending reservation bytes;
  // reservation bytes are reported by the M2.04 ledger.
  std::uint32_t leased = 0;
  std::uint64_t resident = 0;
  std::uint64_t pending = 0;
  // Driver disposition label (token, terminal reason, clean, fault).
  std::string disposition;
  // Device or driver path that produced this observation.
  std::string path;
  std::uint64_t time_ns = 0;
  // Per-kind backend handle counts.
  std::uint32_t live_plans = 0;
  std::uint32_t live_events = 0;
  std::uint32_t live_results = 0;
  std::uint32_t live_reservations = 0;
  std::uint32_t live_sequences = 0;
  // Native submission/fence/decision/retirement ordering. Fence proof,
  // owner commit or suppression, and physical retirement are distinct.
  std::uint64_t submit_sequence = 0;
  std::uint64_t fence_sequence = 0;
  std::uint64_t decision_sequence = 0;
  std::uint64_t retirement_sequence = 0;
  // Independently counted expected and observed root availability.
  std::uint32_t expected_k = 0;
  std::uint32_t expected_v = 0;
  std::uint32_t available_k = 0;
  std::uint32_t available_v = 0;
  // Terminals observed for this request; a second record with a nonzero count
  // for the same slot is a duplicate terminal.
  std::uint32_t terminal_count = 0;
};

// A validation failure names the record and the invariant it broke.
struct Verdict {
  bool ok = true;
  std::size_t record_index = 0;
  std::string reason;

  explicit operator bool() const noexcept { return ok; }
};

namespace detail {

inline bool is_live_phase(const std::string &phase) noexcept {
  return phase == "submitted" || phase == "completed" || phase == "quarantined";
}

inline bool is_terminal_phase(const std::string &phase) noexcept {
  return phase == "committed" || phase == "aborted";
}

} // namespace detail

// Validate a complete trace independently of the device path that produced it.
// The rules are intentionally state-light so the same checker applies to a
// synthetic replay prefix and a real driver trace:
//  - observation serials are contiguous from one (no dropped observations);
//  - a live command holds its lease, and a quarantined command holds both its
//    lease and its resident charge;
//  - a command reaches at most one terminal, and no record reports more than
//    one terminal for its slot;
//  - every fence that reports expected roots has every root available;
//  - a submission precedes its fence, which precedes the owner decision;
//  - every native produced fenced command has exactly one owner decision and
//    one retirement, ordered fence -> decision -> retirement by command
//    identity.
inline Verdict validate(std::span<const Record> records) {
  Verdict verdict;
  if (records.empty()) {
    verdict.ok = false;
    verdict.record_index = 0;
    verdict.reason = "empty trace";
    return verdict;
  }
  if (records.size() > kMaxRecords) {
    verdict.ok = false;
    verdict.record_index = kMaxRecords;
    verdict.reason =
        "trace exceeds the record bound of " + std::to_string(kMaxRecords);
    return verdict;
  }
  struct RequestOutcome {
    std::array<std::uint64_t, 3> key{};
    bool terminal_seen = false;
  };
  std::vector<RequestOutcome> requests;
  // A dense step emits at most one token row; two token rows for the same
  // request and epoch duplicate the same step's output.
  std::vector<std::array<std::uint64_t, 4>> token_steps;
  // The last produced observation of each request, used to prove that a
  // produced row carries the step that actually produced it: at most one epoch
  // per KV range, contiguous KV when the epoch advances, and a restart only
  // from the beginning of the history.
  struct ProducedStep {
    std::array<std::uint64_t, 3> command{};
    std::uint64_t epoch = 0;
    std::uint64_t cursor_before = 0;
    std::uint64_t cursor_after = 0;
  };
  std::vector<ProducedStep> produced_steps;
  struct MlxFencedStep {
    std::array<std::uint64_t, 4> key{};
    std::uint64_t submit_sequence = 0;
    std::uint64_t fence_sequence = 0;
    std::size_t index = 0;
    std::uint64_t cursor_before = 0;
    std::uint64_t cursor_after = 0;
    std::uint32_t expected_k = 0;
    std::uint32_t expected_v = 0;
    std::uint32_t available_k = 0;
    std::uint32_t available_v = 0;
  };
  struct MlxDecisionRow {
    std::array<std::uint64_t, 4> key{};
    std::uint64_t submit_sequence = 0;
    std::uint64_t fence_sequence = 0;
    std::uint64_t decision_sequence = 0;
    std::size_t index = 0;
    std::uint64_t cursor_before = 0;
    std::uint64_t cursor_after = 0;
    std::uint32_t expected_k = 0;
    std::uint32_t expected_v = 0;
    std::uint32_t available_k = 0;
    std::uint32_t available_v = 0;
  };
  struct MlxRetirementRow {
    std::array<std::uint64_t, 4> key{};
    std::uint64_t submit_sequence = 0;
    std::uint64_t fence_sequence = 0;
    std::uint64_t retirement_sequence = 0;
    std::size_t index = 0;
    std::uint64_t cursor_before = 0;
    std::uint64_t cursor_after = 0;
    std::uint32_t expected_k = 0;
    std::uint32_t expected_v = 0;
    std::uint32_t available_k = 0;
    std::uint32_t available_v = 0;
  };
  std::vector<MlxFencedStep> mlx_fenced_steps;
  std::vector<MlxDecisionRow> mlx_decisions;
  std::vector<MlxRetirementRow> mlx_retirements;
  // An aborted, unproduced client terminal before the fence permits only
  // suppression of that live step.
  std::vector<std::array<std::uint64_t, 4>> aborted_client_terminals;
  for (std::size_t index = 0; index < records.size(); ++index) {
    const Record &record = records[index];
    const auto fail = [&](std::string reason) {
      verdict.ok = false;
      verdict.record_index = index;
      verdict.reason = std::move(reason);
      return verdict;
    };
    if (record.serial != index + 1) {
      return fail("observation serial " + std::to_string(record.serial) +
                  " is not contiguous at index " + std::to_string(index));
    }
    // A produced observation names the claimed step that created it. Epoch 0
    // is reserved for "no producing step"; the admission epoch 1 never labels
    // a produced output.
    const bool token_row = record.disposition == "token";
    if (token_row && record.produced == 0) {
      return fail("token row claims no producing step");
    }
    const std::array<std::uint64_t, 3> request_key{record.instance, record.slot,
                                                   record.generation};
    auto request_outcome = [&]() -> RequestOutcome & {
      for (RequestOutcome &seen : requests) {
        if (seen.key == request_key) {
          return seen;
        }
      }
      requests.push_back(RequestOutcome{request_key, false});
      return requests.back();
    };
    const std::array<std::uint64_t, 4> command_key{
        record.instance, record.slot, record.generation, record.epoch};
    if (token_row && request_outcome().terminal_seen) {
      return fail("token after terminal: instance " +
                  std::to_string(record.instance) + " slot " +
                  std::to_string(record.slot) + " generation " +
                  std::to_string(record.generation) +
                  " emitted a token after its terminal");
    }
    if (token_row && record.produced != 0) {
      for (const auto &seen : token_steps) {
        if (seen == command_key) {
          return fail("duplicate token: instance " +
                      std::to_string(record.instance) + " slot " +
                      std::to_string(record.slot) + " generation " +
                      std::to_string(record.generation) + " epoch " +
                      std::to_string(record.epoch) +
                      " emitted a second token for the dense step");
        }
      }
      token_steps.push_back(command_key);
    }
    const bool aborted_client_terminal =
        record.path == "mlx" && record.disposition == "client_terminal" &&
        record.phase == "aborted" && record.produced == 0;
    if (aborted_client_terminal) {
      aborted_client_terminals.push_back(command_key);
    } else {
      for (const auto &seen : aborted_client_terminals) {
        if (seen == command_key && (record.disposition == "token" ||
                                    record.disposition == "owner_committed")) {
          return fail(record.disposition == "owner_committed"
                          ? "commit after aborted client terminal"
                          : "token after aborted client terminal");
        }
      }
    }
    if (record.produced != 0) {
      if (record.epoch < 2) {
        return fail("produced observation names step epoch " +
                    std::to_string(record.epoch) + ", not a claimed step");
      }
      if (record.cursor_after < record.cursor_before) {
        return fail("produced observation has a backwards KV range " +
                    std::to_string(record.cursor_before) + " -> " +
                    std::to_string(record.cursor_after));
      }
      const std::array<std::uint64_t, 3> command{record.instance, record.slot,
                                                 record.generation};
      ProducedStep *previous = nullptr;
      for (auto &seen : produced_steps) {
        if (seen.command == command) {
          previous = &seen;
          break;
        }
      }
      if (previous == nullptr) {
        // The first produced step of a request begins at the admitted prefix.
        if (record.cursor_before != 0) {
          return fail("first produced step starts at KV " +
                      std::to_string(record.cursor_before) +
                      ", not the admitted prefix 0");
        }
        produced_steps.push_back(ProducedStep{
            command, record.epoch, record.cursor_before, record.cursor_after});
      } else {
        if (record.epoch < previous->epoch) {
          return fail("produced step epoch " + std::to_string(record.epoch) +
                      " is older than an observed epoch " +
                      std::to_string(previous->epoch));
        }
        if (record.epoch == previous->epoch) {
          // Two observations for one step share the step's exact KV range.
          if (record.cursor_before != previous->cursor_before ||
              record.cursor_after != previous->cursor_after) {
            return fail("produced step epoch " + std::to_string(record.epoch) +
                        " mixes KV ranges " +
                        std::to_string(record.cursor_before) + " -> " +
                        std::to_string(record.cursor_after) + " and " +
                        std::to_string(previous->cursor_before) + " -> " +
                        std::to_string(previous->cursor_after));
          }
        } else if (record.cursor_before != 0 &&
                   record.cursor_before != previous->cursor_after) {
          // A later step continues the committed KV, unless a replay restarts
          // from the beginning of the retained history.
          return fail("produced step epoch " + std::to_string(record.epoch) +
                      " starts at KV " + std::to_string(record.cursor_before) +
                      ", not at the previous commit " +
                      std::to_string(previous->cursor_after));
        }
        previous->epoch = record.epoch;
        previous->cursor_before = record.cursor_before;
        previous->cursor_after = record.cursor_after;
      }
    }
    if (detail::is_live_phase(record.phase) && record.leased == 0) {
      return fail("early release: phase " + record.phase +
                  " observed with no retained lease");
    }
    if (record.phase == "quarantined" && record.resident == 0) {
      return fail("lost charge: quarantined command retains no resident bytes");
    }
    if (record.available_v > record.expected_v ||
        record.available_k > record.expected_k) {
      return fail("root availability exceeds the expected root count");
    }
    // A suppression is expected to lack roots: it proves the fence withheld
    // publication. A record that claims availability but omits a root is the
    // failure the missing-V control exercises.
    const bool suppression = record.disposition.rfind("suppressed", 0) == 0;
    if (record.expected_v != 0 && record.available_v < record.expected_v &&
        !suppression) {
      return fail("missing value root: available_v " +
                  std::to_string(record.available_v) + " of " +
                  std::to_string(record.expected_v));
    }
    if (record.expected_k != 0 && record.available_k < record.expected_k &&
        !suppression) {
      return fail("missing key root: available_k " +
                  std::to_string(record.available_k) + " of " +
                  std::to_string(record.expected_k));
    }
    if (record.submit_sequence != 0 && record.fence_sequence != 0 &&
        record.fence_sequence <= record.submit_sequence) {
      return fail("fence order: fence did not follow submission");
    }
    if (record.fence_sequence != 0 && record.retirement_sequence != 0 &&
        record.retirement_sequence <= record.fence_sequence) {
      return fail("retirement order: roots retired before the fence");
    }
    // A native decision row claims the owner acted on a fenced destination.
    // Without both a submission and a real fence, publication or suppression
    // has no physical proof.
    const bool mlx_decision =
        record.path == "mlx" && (record.disposition == "published" ||
                                 record.disposition.rfind("owner_", 0) == 0);
    if (mlx_decision &&
        (record.submit_sequence == 0 || record.fence_sequence == 0)) {
      return fail("published record has no fence");
    }
    // Verified teardown and clean rows attest to physical reclamation, so no
    // transient backend handle may remain live.
    if (record.disposition == "verified_teardown" ||
        record.disposition == "clean") {
      if (record.live_plans != 0 || record.live_events != 0 ||
          record.live_results != 0 || record.live_reservations != 0 ||
          record.live_sequences != 0) {
        return fail("verified teardown with live handles");
      }
      if (record.disposition == "verified_teardown" &&
          (record.leased != 0 || record.resident != 0)) {
        return fail("verified teardown retains lease or charge");
      }
    }
    if (record.fence_sequence != 0 && record.decision_sequence != 0 &&
        record.decision_sequence <= record.fence_sequence) {
      return fail("fence order: owner decided before the observed fence");
    }
    if (record.path == "mlx" && record.produced != 0 &&
        record.phase == "fenced" && record.disposition == "fence_proven") {
      if (record.submit_sequence == 0 || record.fence_sequence == 0) {
        return fail("fenced record has no submission/fence proof");
      }
      if (record.expected_k == 0 || record.expected_v == 0 ||
          record.expected_k != record.expected_v) {
        return fail("fenced command has non-positive or unequal expected K/V "
                    "layer counts");
      }
      if (record.available_k != record.expected_k ||
          record.available_v != record.expected_v) {
        return fail("fenced command withheld a root");
      }
      for (const auto &seen : mlx_fenced_steps) {
        if (seen.key == command_key) {
          return fail("duplicate fence for one native command");
        }
      }
      mlx_fenced_steps.push_back(MlxFencedStep{
          command_key, record.submit_sequence, record.fence_sequence, index,
          record.cursor_before, record.cursor_after, record.expected_k,
          record.expected_v, record.available_k, record.available_v});
    }
    const bool mlx_owner_decision =
        record.path == "mlx" && (record.disposition == "owner_committed" ||
                                 record.disposition == "owner_suppressed");
    if (mlx_owner_decision) {
      if (record.produced == 0) {
        return fail("owner decision claims no producing step");
      }
      if (record.decision_sequence == 0) {
        return fail("owner decision has no decision sequence");
      }
      if (record.submit_sequence == 0 || record.fence_sequence == 0) {
        return fail("owner decision has no fence");
      }
      for (const auto &seen : mlx_decisions) {
        if (seen.key == command_key) {
          return fail("duplicate owner decision for one native command");
        }
      }
      mlx_decisions.push_back(MlxDecisionRow{
          command_key, record.submit_sequence, record.fence_sequence,
          record.decision_sequence, index, record.cursor_before,
          record.cursor_after, record.expected_k, record.expected_v,
          record.available_k, record.available_v});
    }
    if (record.path == "mlx" && record.phase == "aborted" &&
        record.disposition == "retired") {
      if (record.retirement_sequence == 0) {
        return fail("retired record has no retirement sequence");
      }
      mlx_retirements.push_back(MlxRetirementRow{
          command_key, record.submit_sequence, record.fence_sequence,
          record.retirement_sequence, index, record.cursor_before,
          record.cursor_after, record.expected_k, record.expected_v,
          record.available_k, record.available_v});
    }
    if (record.terminal_count > 1) {
      return fail("duplicate terminal: one record reports " +
                  std::to_string(record.terminal_count) + " terminals");
    }
    if (record.terminal_count == 1) {
      RequestOutcome &outcome = request_outcome();
      if (outcome.terminal_seen) {
        return fail(
            "duplicate terminal: instance " + std::to_string(record.instance) +
            " slot " + std::to_string(record.slot) + " generation " +
            std::to_string(record.generation) + " epoch " +
            std::to_string(record.epoch) + " reached a second terminal");
      }
      outcome.terminal_seen = true;
    }
  }
  const auto fail_post = [&](std::size_t index, std::string reason) {
    verdict.ok = false;
    verdict.record_index = index;
    verdict.reason = std::move(reason);
    return verdict;
  };
  // Every owner decision names a fenced produced command, and matches its
  // identity, submission, KV range and root counts. An engine-step retirement
  // must name a fenced produced command too; epoch-zero direct-fence rows stay
  // separate.
  for (const MlxRetirementRow &retirement : mlx_retirements) {
    if (retirement.key[3] == 0) {
      continue; // direct-fence cleanup row
    }
    const MlxFencedStep *fenced = nullptr;
    for (const MlxFencedStep &candidate : mlx_fenced_steps) {
      if (candidate.key == retirement.key) {
        fenced = &candidate;
        break;
      }
    }
    if (fenced == nullptr) {
      return fail_post(retirement.index,
                       "orphan retirement for an engine step");
    }
    if (retirement.submit_sequence != fenced->submit_sequence ||
        retirement.fence_sequence != fenced->fence_sequence ||
        retirement.submit_sequence == 0 || retirement.fence_sequence == 0) {
      return fail_post(retirement.index,
                       "retirement identity does not match its command");
    }
    if (retirement.cursor_before != fenced->cursor_before ||
        retirement.cursor_after != fenced->cursor_after) {
      return fail_post(retirement.index,
                       "retirement KV range does not match its command");
    }
    if (retirement.expected_k != fenced->expected_k ||
        retirement.expected_v != fenced->expected_v ||
        retirement.available_k != fenced->available_k ||
        retirement.available_v != fenced->available_v) {
      return fail_post(retirement.index,
                       "retirement root counts do not match its command");
    }
  }
  for (const MlxDecisionRow &decision : mlx_decisions) {
    const MlxFencedStep *fenced = nullptr;
    for (const MlxFencedStep &candidate : mlx_fenced_steps) {
      if (candidate.key == decision.key) {
        fenced = &candidate;
        break;
      }
    }
    if (fenced == nullptr) {
      return fail_post(decision.index, "owner decision has no fenced command");
    }
    if (decision.submit_sequence != fenced->submit_sequence ||
        decision.fence_sequence != fenced->fence_sequence) {
      return fail_post(decision.index,
                       "owner decision identity does not match command");
    }
    if (decision.decision_sequence <= fenced->fence_sequence) {
      return fail_post(decision.index,
                       "owner decision did not follow its command fence");
    }
    if (decision.cursor_before != fenced->cursor_before ||
        decision.cursor_after != fenced->cursor_after) {
      return fail_post(decision.index,
                       "owner decision KV range does not match command");
    }
    if (decision.expected_k != fenced->expected_k ||
        decision.expected_v != fenced->expected_v ||
        decision.available_k != fenced->available_k ||
        decision.available_v != fenced->available_v) {
      return fail_post(decision.index,
                       "owner decision root counts do not match command");
    }
  }
  // Every produced fenced command has exactly one owner decision and one
  // physical retirement, in fence -> decision -> retirement order.
  for (const MlxFencedStep &fenced : mlx_fenced_steps) {
    const MlxDecisionRow *decision = nullptr;
    for (const MlxDecisionRow &candidate : mlx_decisions) {
      if (candidate.key == fenced.key) {
        decision = &candidate;
        break;
      }
    }
    if (decision == nullptr) {
      return fail_post(fenced.index,
                       "missing owner decision for fenced command");
    }
    const MlxRetirementRow *retirement = nullptr;
    std::size_t retirement_count = 0;
    for (const MlxRetirementRow &candidate : mlx_retirements) {
      if (candidate.key != fenced.key) {
        continue;
      }
      ++retirement_count;
      retirement = &candidate;
    }
    if (retirement == nullptr) {
      return fail_post(fenced.index, "missing retirement for fenced command");
    }
    if (retirement_count > 1) {
      return fail_post(retirement->index,
                       "duplicate retirement for one native command");
    }
    if (retirement->retirement_sequence <= fenced.fence_sequence) {
      return fail_post(retirement->index,
                       "retirement order: roots retired before the fence");
    }
    if (retirement->retirement_sequence <= decision->decision_sequence) {
      return fail_post(retirement->index, "retirement before owner decision");
    }
  }
  verdict.ok = true;
  return verdict;
}

inline bool accepts(std::span<const Record> records) {
  return validate(records).ok;
}

namespace detail {

inline std::optional<std::string_view> json_string(std::string_view line,
                                                   std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\":\"";
  const auto pos = line.find(needle);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  const auto begin = pos + needle.size();
  const auto end = line.find('"', begin);
  if (end == std::string_view::npos) {
    return std::nullopt;
  }
  return line.substr(begin, end - begin);
}

inline std::optional<std::uint64_t> json_u64(std::string_view line,
                                             std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\":";
  const auto pos = line.find(needle);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  std::size_t begin = pos + needle.size();
  std::size_t end = begin;
  while (end < line.size() &&
         std::isdigit(static_cast<unsigned char>(line[end])) != 0) {
    ++end;
  }
  if (end == begin) {
    return std::nullopt;
  }
  std::uint64_t value = 0;
  for (std::size_t index = begin; index < end; ++index) {
    value = value * 10 + static_cast<std::uint64_t>(line[index] - '0');
  }
  return value;
}

} // namespace detail

// Parses one writer-emitted JSONL line. Returns nullopt when any required field
// is absent or malformed, so read_jsonl can report a dropped/truncated record.
// The scanner is single-pass so bounded reads at kMaxRecords stay linear.
inline std::optional<Record> parse_line(std::string_view line) {
  if (line.size() < 2 || line.front() != '{' || line.back() != '}') {
    return std::nullopt;
  }
  Record record;
  std::uint32_t seen = 0;
  std::size_t pos = 1;
  const std::size_t end = line.size() - 1;
  const auto read_string = [&](std::string_view &out) -> bool {
    if (pos >= end || line[pos] != '"') {
      return false;
    }
    ++pos;
    const std::size_t close = line.find('"', pos);
    if (close == std::string_view::npos || close > end) {
      return false;
    }
    out = line.substr(pos, close - pos);
    pos = close + 1;
    return true;
  };
  const auto read_u64 = [&](std::uint64_t &out) -> bool {
    if (pos >= end ||
        std::isdigit(static_cast<unsigned char>(line[pos])) == 0) {
      return false;
    }
    std::uint64_t value = 0;
    while (pos < end &&
           std::isdigit(static_cast<unsigned char>(line[pos])) != 0) {
      const std::uint64_t digit = static_cast<std::uint64_t>(line[pos] - '0');
      if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) {
        return false;
      }
      value = value * 10 + digit;
      ++pos;
    }
    out = value;
    return true;
  };
  const auto mark = [&](std::uint32_t bit) -> bool {
    const std::uint32_t mask = 1U << bit;
    if ((seen & mask) != 0) {
      return false;
    }
    seen |= mask;
    return true;
  };
  while (pos < end) {
    std::string_view key;
    if (!read_string(key) || pos >= end || line[pos] != ':') {
      return std::nullopt;
    }
    ++pos;
    if (pos < end && line[pos] == '"') {
      std::string_view text;
      if (!read_string(text)) {
        return std::nullopt;
      }
      if (key == "phase") {
        if (!mark(6)) {
          return std::nullopt;
        }
        record.phase = std::string(text);
      } else if (key == "disposition") {
        if (!mark(7)) {
          return std::nullopt;
        }
        record.disposition = std::string(text);
      } else if (key == "path") {
        if (!mark(8)) {
          return std::nullopt;
        }
        record.path = std::string(text);
      }
    } else {
      std::uint64_t value = 0;
      if (!read_u64(value)) {
        return std::nullopt;
      }
      if (key == "serial") {
        if (!mark(0)) {
          return std::nullopt;
        }
        record.serial = value;
      } else if (key == "instance") {
        if (!mark(1)) {
          return std::nullopt;
        }
        record.instance = value;
      } else if (key == "slot") {
        if (!mark(2)) {
          return std::nullopt;
        }
        record.slot = value;
      } else if (key == "generation") {
        if (!mark(3)) {
          return std::nullopt;
        }
        record.generation = value;
      } else if (key == "epoch") {
        if (!mark(4)) {
          return std::nullopt;
        }
        record.epoch = value;
      } else if (key == "produced") {
        if (!mark(5)) {
          return std::nullopt;
        }
        record.produced = static_cast<std::uint32_t>(value);
      } else if (key == "cursor_before") {
        if (!mark(9)) {
          return std::nullopt;
        }
        record.cursor_before = value;
      } else if (key == "cursor_after") {
        if (!mark(10)) {
          return std::nullopt;
        }
        record.cursor_after = value;
      } else if (key == "leased") {
        if (!mark(11)) {
          return std::nullopt;
        }
        record.leased = static_cast<std::uint32_t>(value);
      } else if (key == "resident") {
        if (!mark(12)) {
          return std::nullopt;
        }
        record.resident = value;
      } else if (key == "pending") {
        if (!mark(13)) {
          return std::nullopt;
        }
        record.pending = value;
      } else if (key == "time_ns") {
        if (!mark(14)) {
          return std::nullopt;
        }
        record.time_ns = value;
      } else if (key == "live_plans") {
        if (!mark(15)) {
          return std::nullopt;
        }
        record.live_plans = static_cast<std::uint32_t>(value);
      } else if (key == "live_events") {
        if (!mark(16)) {
          return std::nullopt;
        }
        record.live_events = static_cast<std::uint32_t>(value);
      } else if (key == "live_results") {
        if (!mark(17)) {
          return std::nullopt;
        }
        record.live_results = static_cast<std::uint32_t>(value);
      } else if (key == "live_reservations") {
        if (!mark(18)) {
          return std::nullopt;
        }
        record.live_reservations = static_cast<std::uint32_t>(value);
      } else if (key == "live_sequences") {
        if (!mark(19)) {
          return std::nullopt;
        }
        record.live_sequences = static_cast<std::uint32_t>(value);
      } else if (key == "submit_sequence") {
        if (!mark(20)) {
          return std::nullopt;
        }
        record.submit_sequence = value;
      } else if (key == "fence_sequence") {
        if (!mark(21)) {
          return std::nullopt;
        }
        record.fence_sequence = value;
      } else if (key == "decision_sequence") {
        if (!mark(22)) {
          return std::nullopt;
        }
        record.decision_sequence = value;
      } else if (key == "retirement_sequence") {
        if (!mark(23)) {
          return std::nullopt;
        }
        record.retirement_sequence = value;
      } else if (key == "expected_k") {
        if (!mark(24)) {
          return std::nullopt;
        }
        record.expected_k = static_cast<std::uint32_t>(value);
      } else if (key == "expected_v") {
        if (!mark(25)) {
          return std::nullopt;
        }
        record.expected_v = static_cast<std::uint32_t>(value);
      } else if (key == "available_k") {
        if (!mark(26)) {
          return std::nullopt;
        }
        record.available_k = static_cast<std::uint32_t>(value);
      } else if (key == "available_v") {
        if (!mark(27)) {
          return std::nullopt;
        }
        record.available_v = static_cast<std::uint32_t>(value);
      } else if (key == "terminal_count") {
        if (!mark(28)) {
          return std::nullopt;
        }
        record.terminal_count = static_cast<std::uint32_t>(value);
      }
    }
    if (pos < end) {
      if (line[pos] != ',') {
        return std::nullopt;
      }
      ++pos;
    }
  }
  constexpr std::uint32_t kAllFields = (1U << 29) - 1U;
  if (seen != kAllFields) {
    return std::nullopt;
  }
  return record;
}

// Reads a whole JSONL file. `ok` is false on an unreadable file or any malformed
// line, so a dropped or truncated observation cannot be silently ignored.
// At most `limit` records (kMaxRecords by default) are kept; an extra line
// fails the read before insertion.
inline std::vector<Record> read_jsonl(const std::string &path, bool &ok,
                                      std::size_t limit = kMaxRecords) {
  std::vector<Record> records;
  std::ifstream input(path);
  ok = input.is_open();
  if (!ok) {
    return records;
  }
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    auto record = parse_line(line);
    if (!record) {
      ok = false;
      return records;
    }
    if (records.size() >= limit) {
      ok = false;
      return records;
    }
    records.push_back(std::move(*record));
  }
  if (input.bad()) {
    ok = false;
  }
  return records;
}

// Append-only JSONL writer. It owns the monotonically increasing observation
// serial, refuses to exceed the record bound and records any short or failed
// write so qualification can fail on a dropped observation.
class Writer {
public:
  explicit Writer(std::string path, std::size_t limit = kMaxRecords)
      : path_(std::move(path)), limit_(limit) {}

  Writer(const Writer &) = delete;
  Writer &operator=(const Writer &) = delete;
  ~Writer() { close(); }

  [[nodiscard]] bool open() {
    out_.open(path_, std::ios::out | std::ios::trunc);
    ok_ = out_.is_open();
    return ok_;
  }

  [[nodiscard]] bool ok() const noexcept { return ok_; }
  [[nodiscard]] std::size_t count() const noexcept { return count_; }
  [[nodiscard]] std::size_t limit() const noexcept { return limit_; }
  [[nodiscard]] const std::string &path() const noexcept { return path_; }

  void observe(Record record) {
    if (!ok_) {
      return;
    }
    if (count_ >= limit_) {
      ok_ = false;
      return;
    }
    record.serial = count_ + 1;
    if (record.time_ns == 0) {
      record.time_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count());
    }
    out_ << to_json(record) << '\n';
    if (!out_) {
      ok_ = false;
      return;
    }
    ++count_;
  }

  bool close() {
    if (out_.is_open()) {
      out_.flush();
      if (!out_) {
        ok_ = false;
      }
      out_.close();
    }
    return ok_;
  }

private:
  [[nodiscard]] static std::string to_json(const Record &record) {
    std::string out;
    out.reserve(512);
    out += "{\"serial\":" + std::to_string(record.serial);
    out += ",\"instance\":" + std::to_string(record.instance);
    out += ",\"slot\":" + std::to_string(record.slot);
    out += ",\"generation\":" + std::to_string(record.generation);
    out += ",\"epoch\":" + std::to_string(record.epoch);
    out += ",\"produced\":" + std::to_string(record.produced);
    out += ",\"phase\":\"" + record.phase + "\"";
    out += ",\"cursor_before\":" + std::to_string(record.cursor_before);
    out += ",\"cursor_after\":" + std::to_string(record.cursor_after);
    out += ",\"leased\":" + std::to_string(record.leased);
    out += ",\"resident\":" + std::to_string(record.resident);
    out += ",\"pending\":" + std::to_string(record.pending);
    out += ",\"disposition\":\"" + record.disposition + "\"";
    out += ",\"path\":\"" + record.path + "\"";
    out += ",\"time_ns\":" + std::to_string(record.time_ns);
    out += ",\"live_plans\":" + std::to_string(record.live_plans);
    out += ",\"live_events\":" + std::to_string(record.live_events);
    out += ",\"live_results\":" + std::to_string(record.live_results);
    out += ",\"live_reservations\":" + std::to_string(record.live_reservations);
    out += ",\"live_sequences\":" + std::to_string(record.live_sequences);
    out += ",\"submit_sequence\":" + std::to_string(record.submit_sequence);
    out += ",\"fence_sequence\":" + std::to_string(record.fence_sequence);
    out += ",\"decision_sequence\":" + std::to_string(record.decision_sequence);
    out += ",\"retirement_sequence\":" +
           std::to_string(record.retirement_sequence);
    out += ",\"expected_k\":" + std::to_string(record.expected_k);
    out += ",\"expected_v\":" + std::to_string(record.expected_v);
    out += ",\"available_k\":" + std::to_string(record.available_k);
    out += ",\"available_v\":" + std::to_string(record.available_v);
    out += ",\"terminal_count\":" + std::to_string(record.terminal_count);
    out += '}';
    return out;
  }

  std::string path_;
  std::size_t limit_ = kMaxRecords;
  std::size_t count_ = 0;
  bool ok_ = false;
  std::ofstream out_;
};

} // namespace edgellm::test::trace
