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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace edgellm::test::trace {

inline constexpr std::size_t kMaxRecords = 1U << 16;

struct Record {
  // Monotonic observation serial assigned by the writer; 1-based and contiguous.
  std::uint64_t serial = 0;
  // Command identity. `generation` distinguishes steps of one request.
  std::uint64_t slot = 0;
  std::uint64_t generation = 0;
  std::uint64_t epoch = 0;
  // Transaction phase label: reserved/prepared/submitted/completed/committed/
  // aborted/quarantined.
  std::string phase;
  std::uint64_t cursor_before = 0;
  std::uint64_t cursor_after = 0;
  // Charge and retention accounting.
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
  // Native submission/fence/decision ordering.
  std::uint64_t submit_sequence = 0;
  std::uint64_t fence_sequence = 0;
  std::uint64_t decision_sequence = 0;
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
//  - a submission precedes its fence, which precedes the owner decision.
inline Verdict validate(std::span<const Record> records) {
  Verdict verdict;
  std::vector<std::uint64_t> terminal_slots;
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
    if (record.expected_v != 0 && record.available_v < record.expected_v) {
      return fail("missing value root: available_v " +
                  std::to_string(record.available_v) + " of " +
                  std::to_string(record.expected_v));
    }
    if (record.expected_k != 0 && record.available_k < record.expected_k) {
      return fail("missing key root: available_k " +
                  std::to_string(record.available_k) + " of " +
                  std::to_string(record.expected_k));
    }
    if (record.submit_sequence != 0 && record.fence_sequence != 0 &&
        record.fence_sequence <= record.submit_sequence) {
      return fail("fence order: fence did not follow submission");
    }
    if (record.fence_sequence != 0 && record.decision_sequence != 0 &&
        record.decision_sequence < record.fence_sequence) {
      return fail("fence order: owner decided before the observed fence");
    }
    if (record.terminal_count > 1) {
      return fail("duplicate terminal: one record reports " +
                  std::to_string(record.terminal_count) + " terminals");
    }
    if (record.terminal_count == 1 && detail::is_terminal_phase(record.phase)) {
      for (const std::uint64_t slot : terminal_slots) {
        if (slot == record.slot) {
          return fail("duplicate terminal: slot " + std::to_string(slot) +
                      " reached a second terminal");
        }
      }
      terminal_slots.push_back(record.slot);
    }
  }
  verdict.ok = true;
  return verdict;
}

inline bool accepts(std::span<const Record> records) {
  return validate(records).ok;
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
    out += ",\"slot\":" + std::to_string(record.slot);
    out += ",\"generation\":" + std::to_string(record.generation);
    out += ",\"epoch\":" + std::to_string(record.epoch);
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
