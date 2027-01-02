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

#include "trace_replay/trace.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/limits.hpp"

namespace edgellm::replay {
namespace {

using edgellm::Json;

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

[[nodiscard]] Json nullable_u64(std::uint64_t value) {
  if (value == 0) {
    return Json(nullptr);
  }
  return Json(value);
}

[[nodiscard]] Json nullable_signed(std::int64_t value) { return Json(value); }

[[nodiscard]] Json cursor_json(const CursorState &cursor) {
  Json object = Json::object();
  object["prompt_len"] = cursor.prompt_len;
  object["history_len"] = cursor.history_len;
  object["committed_kv"] = cursor.committed_kv;
  object["emitted"] = cursor.emitted;
  return object;
}

[[nodiscard]] bool is_known_status(StatusCode status) noexcept {
  switch (status) {
  case StatusCode::ok:
  case StatusCode::pending:
  case StatusCode::timeout:
  case StatusCode::invalid_argument:
  case StatusCode::unsupported_capability:
  case StatusCode::resource_exhausted:
  case StatusCode::cancelled:
  case StatusCode::deadline_exceeded:
  case StatusCode::device_lost:
  case StatusCode::internal_invariant:
  case StatusCode::io_error:
  case StatusCode::abi_mismatch:
  case StatusCode::backpressure:
    return true;
  }
  return false;
}

[[nodiscard]] Result<void>
expect_exact_keys(const Json &object,
                  std::initializer_list<std::string_view> keys,
                  const std::string &path) {
  if (!object.is_object()) {
    return fail<void>(invalid(path + ": expected an object"));
  }
  if (object.size() != keys.size()) {
    return fail<void>(invalid(path + ": wrong property count"));
  }
  for (const auto &[key, value] : object.items()) {
    (void)value;
    bool known = false;
    for (const std::string_view candidate : keys) {
      if (key == candidate) {
        known = true;
        break;
      }
    }
    if (!known) {
      return fail<void>(invalid(path + ": extra property " + key));
    }
  }
  for (const std::string_view key : keys) {
    if (!object.contains(std::string(key))) {
      return fail<void>(
          invalid(path + ": missing property " + std::string(key)));
    }
  }
  return ok();
}

[[nodiscard]] Result<std::uint64_t>
read_u64(const Json &object, std::string_view key, const std::string &path) {
  const auto it = object.find(std::string(key));
  if (it == object.end()) {
    return fail<std::uint64_t>(
        invalid(path + "." + std::string(key) + ": missing property"));
  }
  if (it->is_number_unsigned()) {
    return ok(it->get<std::uint64_t>());
  }
  if (it->is_number_integer()) {
    const auto value = it->get<std::int64_t>();
    if (value >= 0) {
      return ok(static_cast<std::uint64_t>(value));
    }
  }
  return fail<std::uint64_t>(
      invalid(path + "." + std::string(key) + ": expected an exact integer"));
}

[[nodiscard]] Result<std::uint64_t> read_nullable_u64(const Json &object,
                                                      std::string_view key,
                                                      const std::string &path) {
  const auto it = object.find(std::string(key));
  if (it == object.end()) {
    return fail<std::uint64_t>(
        invalid(path + "." + std::string(key) + ": missing property"));
  }
  if (it->is_null()) {
    return ok<std::uint64_t>(0);
  }
  return read_u64(object, key, path);
}

[[nodiscard]] Result<std::int64_t>
read_nullable_signed(const Json &object, std::string_view key,
                     const std::string &path) {
  const auto it = object.find(std::string(key));
  if (it == object.end() || it->is_null()) {
    return ok<std::int64_t>(0);
  }
  if (it->is_number_unsigned()) {
    const auto value = it->get<std::uint64_t>();
    if (value >
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      return fail<std::int64_t>(
          invalid(path + "." + std::string(key) + ": out of range"));
    }
    return ok(static_cast<std::int64_t>(value));
  }
  if (it->is_number_integer()) {
    return ok(it->get<std::int64_t>());
  }
  return fail<std::int64_t>(
      invalid(path + "." + std::string(key) + ": expected an exact integer"));
}

[[nodiscard]] Result<std::optional<CursorState>>
read_nullable_cursor(const Json &object, std::string_view key,
                     const std::string &path) {
  const auto it = object.find(std::string(key));
  if (it == object.end()) {
    return fail<std::optional<CursorState>>(
        invalid(path + "." + std::string(key) + ": missing property"));
  }
  if (it->is_null()) {
    return ok(std::optional<CursorState>{});
  }
  if (auto keys = expect_exact_keys(
          *it, {"prompt_len", "history_len", "committed_kv", "emitted"},
          path + "." + std::string(key));
      !keys) {
    return fail<std::optional<CursorState>>(keys.error());
  }
  const std::string base = path + "." + std::string(key);
  CursorState cursor;
  auto prompt = read_u64(*it, "prompt_len", base);
  auto history = read_u64(*it, "history_len", base);
  auto committed = read_u64(*it, "committed_kv", base);
  auto emitted = read_u64(*it, "emitted", base);
  if (!prompt || !history || !committed || !emitted) {
    return fail<std::optional<CursorState>>(invalid(base + ": invalid value"));
  }
  cursor.prompt_len = prompt.value();
  cursor.history_len = history.value();
  cursor.committed_kv = committed.value();
  cursor.emitted = emitted.value();
  return ok(std::optional<CursorState>{cursor});
}

[[nodiscard]] Json encoding_for_row(const Transition &row) {
  const TransitionKind kind = row.kind;
  Json document = Json::object();
  document["schema"] = kTraceSchemaVersion;
  document["seq"] = row.seq;
  document["time_ns"] = row.time_ns;
  document["action"] = nullable_u64(row.action);
  document["kind"] = transition_kind_name(kind);
  document["phase"] = phase_for_kind(kind);
  document["path"] = "mock";
  document["status"] = status_name(row.status);
  document["allocation_class"] =
      kind == TransitionKind::allocate
          ? Json(static_cast<std::uint64_t>(row.allocation_class))
          : Json(nullptr);
  document["capacity_bytes"] = nullable_u64(row.capacity_bytes);
  document["bytes"] = nullable_u64(row.bytes);
  document["slots"] = nullable_u64(row.slots);

  Json identity = Json::object();
  const bool has_identity = row.request != 0;
  identity["request"] = nullable_u64(row.request);
  identity["slot"] = has_identity
                         ? Json(row.slot)
                         : (kind == TransitionKind::admit && row.slot == 0
                                ? Json(0)
                                : nullable_u64(row.slot));
  identity["generation"] = nullable_u64(row.generation);
  identity["epoch"] = nullable_u64(row.epoch);
  identity["command"] = nullable_u64(row.command);
  identity["allocation"] = nullable_u64(row.allocation);
  identity["allocation_generation"] =
      row.allocation == 0 ? Json(nullptr) : Json(row.allocation_generation);
  identity["device"] = nullable_u64(row.device);
  const bool lease_kind =
      kind == TransitionKind::lease_acquire || kind == TransitionKind::fence ||
      kind == TransitionKind::complete || kind == TransitionKind::release_lease;
  identity["lease"] =
      lease_kind && row.command != 0 ? Json(row.command) : Json(nullptr);
  document["identity"] = std::move(identity);

  Json progress = Json::object();
  const bool has_before =
      kind == TransitionKind::progress || kind == TransitionKind::emit;
  const bool has_after = has_before || kind == TransitionKind::admit;
  progress["before"] =
      has_before ? cursor_json(row.cursor_before) : Json(nullptr);
  progress["after"] = has_after ? cursor_json(row.cursor_after) : Json(nullptr);
  const bool progress_kind =
      kind == TransitionKind::progress || kind == TransitionKind::emit;
  progress["query_len"] =
      progress_kind && row.query_len != 0 ? Json(row.query_len) : Json(nullptr);
  progress["context_len"] = progress_kind && row.context_len != 0
                                ? Json(row.context_len)
                                : Json(nullptr);
  progress["batch"] =
      progress_kind && row.batch != 0 ? Json(row.batch) : Json(nullptr);
  progress["dtype"] = progress_kind ? Json("f32") : Json(nullptr);
  progress["page_count"] = progress_kind ? Json(0) : Json(nullptr);
  progress["predicted_ns"] =
      (progress_kind || kind == TransitionKind::device_ready) &&
              row.predicted_ns != 0
          ? Json(row.predicted_ns)
          : Json(nullptr);
  progress["actual_ns"] =
      (progress_kind || kind == TransitionKind::device_ready)
          ? Json(row.actual_ns)
          : Json(nullptr);
  document["progress"] = std::move(progress);

  if (kind == TransitionKind::snapshot) {
    Json accounting = Json::object();
    Json deltas = Json::object();
    deltas["resident"] = nullable_signed(row.resident_delta);
    deltas["pending"] = nullable_signed(row.pending_delta);
    deltas["retiring"] = nullable_signed(row.retiring_delta);
    deltas["slots"] = nullable_signed(row.slot_delta);
    deltas["leases"] = nullable_signed(row.lease_delta);
    accounting["deltas"] = std::move(deltas);
    Json balances = Json::object();
    balances["resident"] = row.resident_balance;
    balances["pending"] = row.pending_balance;
    balances["retiring"] = row.retiring_balance;
    balances["slots"] = row.slot_balance;
    balances["leases"] = row.lease_balance;
    balances["peak"] = row.ledger_peak;
    balances["active_grants"] = row.active_grants;
    Json classes = Json::array();
    for (const std::uint64_t value : row.class_resident) {
      classes.push_back(value);
    }
    balances["class_resident"] = std::move(classes);
    accounting["balances"] = std::move(balances);
    Json limits = Json::object();
    limits["cap_bytes"] = row.cap_bytes;
    limits["slot_limit"] = row.slot_limit_bytes;
    accounting["limits"] = std::move(limits);
    Json physical = Json::object();
    physical["live_bytes"] = row.physical_live;
    physical["peak_bytes"] = row.physical_peak;
    physical["limit_bytes"] = row.physical_limit;
    accounting["physical"] = std::move(physical);
    Json handles = Json::object();
    const std::array<std::string_view, 7> names = {
        "device", "model", "sequence", "reservation",
        "plan",   "event", "result"};
    for (std::size_t index = 0; index < names.size(); ++index) {
      handles[std::string(names[index])] = row.handles[index];
    }
    accounting["handles_by_kind"] = std::move(handles);
    document["accounting"] = std::move(accounting);
  } else {
    document["accounting"] = nullptr;
  }

  Json outcome = Json::object();
  outcome["submit_proof"] =
      kind == TransitionKind::submit_proof
          ? Json("accepted")
          : (kind == TransitionKind::arrival_rejected ? Json("rejected_no_work")
                                                      : Json(nullptr));
  const bool status_kind = kind == TransitionKind::fence ||
                           kind == TransitionKind::complete ||
                           kind == TransitionKind::publish_terminal ||
                           kind == TransitionKind::reclaim ||
                           kind == TransitionKind::physical_close ||
                           kind == TransitionKind::refused_close ||
                           kind == TransitionKind::teardown_destroyed;
  outcome["completion_status"] =
      status_kind ? Json(std::string(status_name(row.status))) : Json(nullptr);
  outcome["disposition"] = kind == TransitionKind::complete
                               ? Json(row.committed ? "replaced" : "preserved")
                               : Json(nullptr);
  outcome["owner_decision"] =
      kind == TransitionKind::complete
          ? Json(row.committed ? "committed" : "aborted")
          : Json(nullptr);
  outcome["emitted_position"] =
      kind == TransitionKind::emit ? Json(row.position) : Json(nullptr);
  outcome["terminal_reason"] = row.reason != TerminalReason::none
                                   ? Json(std::string(reason_name(row.reason)))
                                   : Json(nullptr);
  outcome["physical_release_acknowledgement"] =
      kind == TransitionKind::reclaim
          ? Json("reclaim")
          : (kind == TransitionKind::physical_close
                 ? Json("physical_release")
                 : (kind == TransitionKind::teardown_destroyed
                        ? Json("context_destroyed")
                        : Json(nullptr)));
  outcome["fence_identity"] =
      (kind == TransitionKind::fence || kind == TransitionKind::complete) &&
              row.epoch != 0
          ? Json(row.epoch)
          : Json(nullptr);
  Json proof = Json::object();
  proof["fenced"] = (row.proof & proof_fenced) != 0;
  proof["proven_no_work"] = (row.proof & proof_proven_no_work) != 0;
  proof["physical_release"] = (row.proof & proof_physical_release) != 0;
  proof["context_destroyed"] = (row.proof & proof_context_destroyed) != 0;
  proof["device"] = nullable_u64(row.proof_device);
  proof["allocation"] = nullable_u64(row.proof_allocation);
  proof["generation"] = nullable_u64(row.proof_generation);
  outcome["proof"] = std::move(proof);
  document["outcome"] = std::move(outcome);
  return document;
}

[[nodiscard]] Result<void> decode_accounting(const Json &accounting,
                                             Transition &row) {
  if (auto keys = expect_exact_keys(
          accounting,
          {"deltas", "balances", "limits", "physical", "handles_by_kind"},
          "row.accounting");
      !keys) {
    return keys;
  }
  const Json &deltas = accounting.at("deltas");
  if (auto keys = expect_exact_keys(
          deltas, {"resident", "pending", "retiring", "slots", "leases"},
          "row.accounting.deltas");
      !keys) {
    return keys;
  }
  auto read_signed = [&](const Json &object, std::string_view key,
                         const std::string &path,
                         std::int64_t &out) -> Result<void> {
    auto value = read_nullable_signed(object, key, path);
    if (!value) {
      return fail<void>(value.error());
    }
    out = value.value();
    return ok();
  };
  if (auto status = read_signed(deltas, "resident", "row.accounting.deltas",
                                row.resident_delta);
      !status) {
    return status;
  }
  if (auto status = read_signed(deltas, "pending", "row.accounting.deltas",
                                row.pending_delta);
      !status) {
    return status;
  }
  if (auto status = read_signed(deltas, "retiring", "row.accounting.deltas",
                                row.retiring_delta);
      !status) {
    return status;
  }
  if (auto status =
          read_signed(deltas, "slots", "row.accounting.deltas", row.slot_delta);
      !status) {
    return status;
  }
  if (auto status = read_signed(deltas, "leases", "row.accounting.deltas",
                                row.lease_delta);
      !status) {
    return status;
  }
  const Json &balances = accounting.at("balances");
  if (auto keys = expect_exact_keys(balances,
                                    {"resident", "pending", "retiring", "slots",
                                     "leases", "peak", "active_grants",
                                     "class_resident"},
                                    "row.accounting.balances");
      !keys) {
    return keys;
  }
  auto read_u64_into = [&](const Json &object, std::string_view key,
                           const std::string &path,
                           std::uint64_t &out) -> Result<void> {
    auto value = read_u64(object, key, path);
    if (!value) {
      return fail<void>(value.error());
    }
    out = value.value();
    return ok();
  };
  const std::string base = "row.accounting.balances";
  if (auto status =
          read_u64_into(balances, "resident", base, row.resident_balance);
      !status) {
    return status;
  }
  if (auto status =
          read_u64_into(balances, "pending", base, row.pending_balance);
      !status) {
    return status;
  }
  if (auto status =
          read_u64_into(balances, "retiring", base, row.retiring_balance);
      !status) {
    return status;
  }
  if (auto status = read_u64_into(balances, "slots", base, row.slot_balance);
      !status) {
    return status;
  }
  if (auto status = read_u64_into(balances, "leases", base, row.lease_balance);
      !status) {
    return status;
  }
  if (auto status = read_u64_into(balances, "peak", base, row.ledger_peak);
      !status) {
    return status;
  }
  if (auto status =
          read_u64_into(balances, "active_grants", base, row.active_grants);
      !status) {
    return status;
  }
  const Json &classes = balances.at("class_resident");
  if (!classes.is_array() || classes.size() != row.class_resident.size()) {
    return fail<void>(invalid(base + ".class_resident: expected 5 integers"));
  }
  for (std::size_t index = 0; index < row.class_resident.size(); ++index) {
    if (!classes[index].is_number_unsigned() &&
        !(classes[index].is_number_integer() &&
          classes[index].get<std::int64_t>() >= 0)) {
      return fail<void>(invalid(base + ".class_resident: invalid value"));
    }
    row.class_resident[index] =
        classes[index].is_number_unsigned()
            ? classes[index].get<std::uint64_t>()
            : static_cast<std::uint64_t>(classes[index].get<std::int64_t>());
  }
  const Json &limits = accounting.at("limits");
  if (auto keys = expect_exact_keys(limits, {"cap_bytes", "slot_limit"},
                                    "row.accounting.limits");
      !keys) {
    return keys;
  }
  if (auto status = read_u64_into(limits, "cap_bytes", "row.accounting.limits",
                                  row.cap_bytes);
      !status) {
    return status;
  }
  if (auto status = read_u64_into(limits, "slot_limit", "row.accounting.limits",
                                  row.slot_limit_bytes);
      !status) {
    return status;
  }
  const Json &physical = accounting.at("physical");
  if (auto keys = expect_exact_keys(physical,
                                    {"live_bytes", "peak_bytes", "limit_bytes"},
                                    "row.accounting.physical");
      !keys) {
    return keys;
  }
  if (auto status = read_u64_into(physical, "live_bytes",
                                  "row.accounting.physical", row.physical_live);
      !status) {
    return status;
  }
  if (auto status = read_u64_into(physical, "peak_bytes",
                                  "row.accounting.physical", row.physical_peak);
      !status) {
    return status;
  }
  if (auto status =
          read_u64_into(physical, "limit_bytes", "row.accounting.physical",
                        row.physical_limit);
      !status) {
    return status;
  }
  const Json &handles = accounting.at("handles_by_kind");
  if (auto keys = expect_exact_keys(handles,
                                    {"device", "model", "sequence",
                                     "reservation", "plan", "event", "result"},
                                    "row.accounting.handles_by_kind");
      !keys) {
    return keys;
  }
  const std::array<std::string_view, 7> names = {
      "device", "model", "sequence", "reservation", "plan", "event", "result"};
  for (std::size_t index = 0; index < names.size(); ++index) {
    if (auto status =
            read_u64_into(handles, names[index],
                          "row.accounting.handles_by_kind", row.handles[index]);
        !status) {
      return status;
    }
  }
  return ok();
}

} // namespace

std::string_view transition_kind_name(TransitionKind kind) noexcept {
  switch (kind) {
  case TransitionKind::admit:
    return "admit";
  case TransitionKind::reserve:
    return "reserve";
  case TransitionKind::submit_accepted:
    return "submit_accepted";
  case TransitionKind::cancel:
    return "cancel";
  case TransitionKind::deadline:
    return "deadline";
  case TransitionKind::preempt:
    return "preempt";
  case TransitionKind::stop:
    return "stop";
  case TransitionKind::progress:
    return "progress";
  case TransitionKind::emit:
    return "emit";
  case TransitionKind::publish_terminal:
    return "publish_terminal";
  case TransitionKind::deliver:
    return "deliver";
  case TransitionKind::fence:
    return "fence";
  case TransitionKind::complete:
    return "complete";
  case TransitionKind::discard:
    return "discard";
  case TransitionKind::reclaim:
    return "reclaim";
  case TransitionKind::rollback_no_work:
    return "rollback_no_work";
  case TransitionKind::teardown_destroyed:
    return "teardown_destroyed";
  case TransitionKind::physical_close:
    return "physical_close";
  case TransitionKind::refused_close:
    return "refused_close";
  case TransitionKind::release_lease:
    return "release_lease";
  case TransitionKind::settle_grant:
    return "settle_grant";
  case TransitionKind::allocate:
    return "allocate";
  case TransitionKind::lease_acquire:
    return "lease_acquire";
  case TransitionKind::submit_proof:
    return "submit_proof";
  case TransitionKind::snapshot:
    return "snapshot";
  case TransitionKind::detach:
    return "detach";
  case TransitionKind::arrival_rejected:
    return "arrival_rejected";
  case TransitionKind::pressure:
    return "pressure";
  case TransitionKind::device_ready:
    return "device_ready";
  }
  return "unknown";
}

std::optional<TransitionKind>
transition_kind_from(std::string_view name) noexcept {
  constexpr TransitionKind kAll[] = {TransitionKind::admit,
                                     TransitionKind::reserve,
                                     TransitionKind::submit_accepted,
                                     TransitionKind::cancel,
                                     TransitionKind::deadline,
                                     TransitionKind::preempt,
                                     TransitionKind::stop,
                                     TransitionKind::progress,
                                     TransitionKind::emit,
                                     TransitionKind::publish_terminal,
                                     TransitionKind::deliver,
                                     TransitionKind::fence,
                                     TransitionKind::complete,
                                     TransitionKind::discard,
                                     TransitionKind::reclaim,
                                     TransitionKind::rollback_no_work,
                                     TransitionKind::teardown_destroyed,
                                     TransitionKind::physical_close,
                                     TransitionKind::refused_close,
                                     TransitionKind::release_lease,
                                     TransitionKind::settle_grant,
                                     TransitionKind::allocate,
                                     TransitionKind::lease_acquire,
                                     TransitionKind::submit_proof,
                                     TransitionKind::snapshot,
                                     TransitionKind::detach,
                                     TransitionKind::arrival_rejected,
                                     TransitionKind::pressure,
                                     TransitionKind::device_ready};
  for (const TransitionKind kind : kAll) {
    if (transition_kind_name(kind) == name) {
      return kind;
    }
  }
  return std::nullopt;
}

std::string_view status_name(StatusCode status) noexcept {
  switch (status) {
  case StatusCode::ok:
    return "ok";
  case StatusCode::pending:
    return "pending";
  case StatusCode::timeout:
    return "timeout";
  case StatusCode::invalid_argument:
    return "invalid_argument";
  case StatusCode::unsupported_capability:
    return "unsupported_capability";
  case StatusCode::resource_exhausted:
    return "resource_exhausted";
  case StatusCode::cancelled:
    return "cancelled";
  case StatusCode::deadline_exceeded:
    return "deadline_exceeded";
  case StatusCode::device_lost:
    return "device_lost";
  case StatusCode::internal_invariant:
    return "internal_invariant";
  case StatusCode::io_error:
    return "io_error";
  case StatusCode::abi_mismatch:
    return "abi_mismatch";
  case StatusCode::backpressure:
    return "backpressure";
  }
  return "unknown";
}

std::optional<StatusCode> status_from(std::string_view name) noexcept {
  constexpr StatusCode kAll[] = {StatusCode::ok,
                                 StatusCode::pending,
                                 StatusCode::timeout,
                                 StatusCode::invalid_argument,
                                 StatusCode::unsupported_capability,
                                 StatusCode::resource_exhausted,
                                 StatusCode::cancelled,
                                 StatusCode::deadline_exceeded,
                                 StatusCode::device_lost,
                                 StatusCode::internal_invariant,
                                 StatusCode::io_error,
                                 StatusCode::abi_mismatch,
                                 StatusCode::backpressure};
  for (const StatusCode status : kAll) {
    if (status_name(status) == name) {
      return status;
    }
  }
  return std::nullopt;
}

std::string_view reason_name(TerminalReason reason) noexcept {
  switch (reason) {
  case TerminalReason::none:
    return "none";
  case TerminalReason::max_tokens:
    return "max_tokens";
  case TerminalReason::eos:
    return "eos";
  case TerminalReason::stop:
    return "stop";
  case TerminalReason::cancelled:
    return "cancelled";
  case TerminalReason::deadline:
    return "deadline";
  case TerminalReason::slow_reader:
    return "slow_reader";
  case TerminalReason::shutdown:
    return "shutdown";
  case TerminalReason::failed:
    return "failed";
  }
  return "unknown";
}

std::optional<TerminalReason> reason_from(std::string_view name) noexcept {
  constexpr TerminalReason kAll[] = {
      TerminalReason::none,        TerminalReason::max_tokens,
      TerminalReason::eos,         TerminalReason::stop,
      TerminalReason::cancelled,   TerminalReason::deadline,
      TerminalReason::slow_reader, TerminalReason::shutdown,
      TerminalReason::failed};
  for (const TerminalReason reason : kAll) {
    if (reason_name(reason) == name) {
      return reason;
    }
  }
  return std::nullopt;
}

std::string_view phase_for_kind(TransitionKind kind) noexcept {
  switch (kind) {
  case TransitionKind::admit:
  case TransitionKind::arrival_rejected:
    return "admission";
  case TransitionKind::reserve:
    return "reserve";
  case TransitionKind::submit_accepted:
    return "submit";
  case TransitionKind::cancel:
    return "cancel";
  case TransitionKind::deadline:
    return "deadline";
  case TransitionKind::preempt:
    return "preempt";
  case TransitionKind::stop:
    return "stop";
  case TransitionKind::progress:
    return "progress";
  case TransitionKind::emit:
  case TransitionKind::publish_terminal:
    return "publication";
  case TransitionKind::deliver:
    return "delivery";
  case TransitionKind::fence:
    return "fence";
  case TransitionKind::complete:
    return "decision";
  case TransitionKind::discard:
    return "retire";
  case TransitionKind::reclaim:
    return "reclaim";
  case TransitionKind::rollback_no_work:
    return "rollback";
  case TransitionKind::teardown_destroyed:
    return "teardown";
  case TransitionKind::physical_close:
  case TransitionKind::refused_close:
  case TransitionKind::release_lease:
    return "release";
  case TransitionKind::settle_grant:
    return "settle";
  case TransitionKind::allocate:
    return "allocation";
  case TransitionKind::lease_acquire:
    return "lease";
  case TransitionKind::submit_proof:
    return "submit";
  case TransitionKind::snapshot:
    return "snapshot";
  case TransitionKind::detach:
    return "detach";
  case TransitionKind::pressure:
    return "pressure";
  case TransitionKind::device_ready:
    return "device_ready";
  }
  return "unknown";
}

Result<std::string> encode_row(const Transition &row) {
  if (!is_known_status(row.status)) {
    return fail<std::string>(invalid("trace: unknown status"));
  }
  return ok(canonical_json(encoding_for_row(row)));
}

Result<Transition> decode_row(std::string_view line) {
  if (line.size() > kMaxTraceRowBytes) {
    return fail<Transition>(invalid("trace: row exceeds byte bound"));
  }
  Limits limits;
  limits.max_manifest_bytes = kMaxTraceRowBytes;
  auto parsed = parse_bounded_json(line, limits);
  if (!parsed) {
    return fail<Transition>(parsed.error());
  }
  const Json &document = parsed.value();
  if (auto keys = expect_exact_keys(
          document,
          {"schema", "seq", "time_ns", "action", "kind", "phase", "path",
           "status", "identity", "progress", "accounting", "outcome",
           "allocation_class", "capacity_bytes", "bytes", "slots"},
          "row");
      !keys) {
    return fail<Transition>(keys.error());
  }
  {
    auto schema = read_u64(document, "schema", "row");
    if (!schema || schema.value() != kTraceSchemaVersion) {
      return fail<Transition>(invalid("trace: unknown schema version"));
    }
  }
  Transition row;
  {
    auto seq = read_u64(document, "seq", "row");
    auto time = read_u64(document, "time_ns", "row");
    auto action = read_nullable_u64(document, "action", "row");
    if (!seq || !time || !action) {
      return fail<Transition>(invalid("trace: invalid ordering field"));
    }
    row.seq = seq.value();
    row.time_ns = time.value();
    row.action = action.value();
  }
  {
    const auto it = document.find("kind");
    if (it == document.end() || !it->is_string()) {
      return fail<Transition>(invalid("trace: invalid kind"));
    }
    const auto kind = transition_kind_from(it->get<std::string>());
    if (!kind) {
      return fail<Transition>(invalid("trace: unknown kind"));
    }
    row.kind = kind.value();
  }
  {
    const auto phase = document.find("phase");
    const auto path = document.find("path");
    if (phase == document.end() || !phase->is_string() ||
        phase->get<std::string>() != phase_for_kind(row.kind) ||
        path == document.end() || !path->is_string() ||
        path->get<std::string>() != "mock") {
      return fail<Transition>(invalid("trace: phase or path mismatch"));
    }
  }
  {
    const auto status = document.find("status");
    if (status == document.end() || !status->is_string()) {
      return fail<Transition>(invalid("trace: invalid status"));
    }
    const auto code = status_from(status->get<std::string>());
    if (!code) {
      return fail<Transition>(invalid("trace: unknown status"));
    }
    row.status = code.value();
  }
  {
    const auto it = document.find("allocation_class");
    if (it == document.end()) {
      return fail<Transition>(invalid("trace: missing allocation class"));
    }
    if (!it->is_null()) {
      auto value = read_u64(document, "allocation_class", "row");
      if (!value || value.value() > 4) {
        return fail<Transition>(invalid("trace: invalid allocation class"));
      }
      row.allocation_class = static_cast<std::uint8_t>(value.value());
    }
  }
  {
    auto capacity = read_nullable_u64(document, "capacity_bytes", "row");
    auto bytes = read_nullable_u64(document, "bytes", "row");
    auto slots = read_nullable_u64(document, "slots", "row");
    if (!capacity || !bytes || !slots) {
      return fail<Transition>(invalid("trace: invalid row amounts"));
    }
    row.capacity_bytes = capacity.value();
    row.bytes = bytes.value();
    row.slots = slots.value();
  }

  {
    const Json &identity = document.at("identity");
    if (auto keys = expect_exact_keys(
            identity,
            {"request", "slot", "generation", "epoch", "command", "allocation",
             "allocation_generation", "device", "lease"},
            "row.identity");
        !keys) {
      return fail<Transition>(keys.error());
    }
    auto read_field = [&](std::string_view key, std::uint64_t &out,
                          bool nullable) -> Result<void> {
      auto value = nullable ? read_nullable_u64(identity, key, "row.identity")
                            : read_u64(identity, key, "row.identity");
      if (!value) {
        return fail<void>(value.error());
      }
      out = value.value();
      return ok();
    };
    if (auto status = read_field("request", row.request, true); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_field("slot", row.slot, true); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_field("generation", row.generation, true); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_field("epoch", row.epoch, true); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_field("command", row.command, true); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_field("allocation", row.allocation, true); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_field("allocation_generation",
                                 row.allocation_generation, true);
        !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_field("device", row.device, true); !status) {
      return fail<Transition>(status.error());
    }
    const auto lease = identity.find("lease");
    if (lease == identity.end() ||
        (!lease->is_null() &&
         !(lease->is_number_unsigned() ||
           (lease->is_number_integer() && lease->get<std::int64_t>() >= 0)))) {
      return fail<Transition>(invalid("trace: invalid identity lease"));
    }
  }

  {
    const Json &progress = document.at("progress");
    if (auto keys = expect_exact_keys(
            progress,
            {"before", "after", "query_len", "context_len", "batch", "dtype",
             "page_count", "predicted_ns", "actual_ns"},
            "row.progress");
        !keys) {
      return fail<Transition>(keys.error());
    }
    auto before = read_nullable_cursor(progress, "before", "row.progress");
    auto after = read_nullable_cursor(progress, "after", "row.progress");
    if (!before || !after) {
      return fail<Transition>(invalid("trace: invalid cursor"));
    }
    if (before.value()) {
      row.cursor_before = before.value().value();
    }
    if (after.value()) {
      row.cursor_after = after.value().value();
    }
    auto read_optional = [&](std::string_view key, std::uint64_t &out,
                             bool allow_signed_zero) -> Result<void> {
      auto value = read_nullable_u64(progress, key, "row.progress");
      if (!value) {
        return fail<void>(value.error());
      }
      (void)allow_signed_zero;
      out = value.value();
      return ok();
    };
    if (auto status = read_optional("query_len", row.query_len, false);
        !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_optional("context_len", row.context_len, false);
        !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_optional("batch", row.batch, false); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_optional("predicted_ns", row.predicted_ns, false);
        !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_optional("actual_ns", row.actual_ns, false);
        !status) {
      return fail<Transition>(status.error());
    }
    const auto dtype = progress.find("dtype");
    if (dtype == progress.end() ||
        (!dtype->is_null() &&
         (!dtype->is_string() || dtype->get<std::string>() != "f32"))) {
      return fail<Transition>(invalid("trace: invalid dtype"));
    }
    const auto pages = progress.find("page_count");
    if (pages == progress.end() || (!pages->is_null())) {
      if (pages != progress.end() && !pages->is_null()) {
        auto value = read_u64(progress, "page_count", "row.progress");
        if (!value || value.value() != 0) {
          return fail<Transition>(invalid("trace: invalid page count"));
        }
      }
      if (pages == progress.end()) {
        return fail<Transition>(invalid("trace: missing page count"));
      }
    }
  }

  {
    const Json &accounting = document.at("accounting");
    if (!accounting.is_null()) {
      if (row.kind != TransitionKind::snapshot) {
        return fail<Transition>(
            invalid("trace: accounting present on non-snapshot row"));
      }
      if (auto status = decode_accounting(accounting, row); !status) {
        return fail<Transition>(status.error());
      }
    } else if (row.kind == TransitionKind::snapshot) {
      return fail<Transition>(invalid("trace: snapshot row lacks accounting"));
    }
  }

  {
    const Json &outcome = document.at("outcome");
    if (auto keys = expect_exact_keys(
            outcome,
            {"submit_proof", "completion_status", "disposition",
             "owner_decision", "emitted_position", "terminal_reason",
             "physical_release_acknowledgement", "fence_identity", "proof"},
            "row.outcome");
        !keys) {
      return fail<Transition>(keys.error());
    }
    const auto status_field = outcome.find("completion_status");
    if (status_field == outcome.end()) {
      return fail<Transition>(invalid("trace: missing completion status"));
    }
    if (!status_field->is_null()) {
      if (!status_field->is_string()) {
        return fail<Transition>(invalid("trace: invalid completion status"));
      }
      const auto code = status_from(status_field->get<std::string>());
      if (!code) {
        return fail<Transition>(invalid("trace: unknown completion status"));
      }
      row.status = code.value();
    }
    const auto reason = outcome.find("terminal_reason");
    if (reason == outcome.end()) {
      return fail<Transition>(invalid("trace: missing terminal reason"));
    }
    if (!reason->is_null()) {
      if (!reason->is_string()) {
        return fail<Transition>(invalid("trace: invalid terminal reason"));
      }
      const auto parsed_reason = reason_from(reason->get<std::string>());
      if (!parsed_reason) {
        return fail<Transition>(invalid("trace: unknown terminal reason"));
      }
      row.reason = parsed_reason.value();
    }
    const auto decision = outcome.find("owner_decision");
    if (decision == outcome.end()) {
      return fail<Transition>(invalid("trace: missing owner decision"));
    }
    if (!decision->is_null()) {
      if (!decision->is_string()) {
        return fail<Transition>(invalid("trace: invalid owner decision"));
      }
      const std::string value = decision->get<std::string>();
      if (value == "committed") {
        row.committed = true;
      } else if (value == "aborted") {
        row.committed = false;
      } else {
        return fail<Transition>(invalid("trace: unknown owner decision"));
      }
    }
    const auto position = outcome.find("emitted_position");
    if (position == outcome.end()) {
      return fail<Transition>(invalid("trace: missing emitted position"));
    }
    if (!position->is_null()) {
      auto value =
          read_nullable_u64(outcome, "emitted_position", "row.outcome");
      if (!value) {
        return fail<Transition>(invalid("trace: invalid emitted position"));
      }
      row.position = value.value();
    }
    const auto fence = outcome.find("fence_identity");
    if (fence == outcome.end()) {
      return fail<Transition>(invalid("trace: missing fence identity"));
    }
    if (!fence->is_null()) {
      auto value = read_nullable_u64(outcome, "fence_identity", "row.outcome");
      if (!value) {
        return fail<Transition>(invalid("trace: invalid fence identity"));
      }
      row.epoch = value.value();
    }
    const auto proof_it = outcome.find("proof");
    if (proof_it == outcome.end()) {
      return fail<Transition>(invalid("trace: missing proof"));
    }
    if (auto keys = expect_exact_keys(*proof_it,
                                      {"fenced", "proven_no_work",
                                       "physical_release", "context_destroyed",
                                       "device", "allocation", "generation"},
                                      "row.outcome.proof");
        !keys) {
      return fail<Transition>(keys.error());
    }
    const Json &proof = *proof_it;
    auto read_flag = [&](std::string_view key, bool &out) -> Result<void> {
      const auto it = proof.find(std::string(key));
      if (it == proof.end() || !it->is_boolean()) {
        return fail<void>(
            invalid("trace: invalid proof flag " + std::string(key)));
      }
      out = it->get<bool>();
      return ok();
    };
    row.proof = proof_none;
    bool fenced = false;
    bool proven_no_work = false;
    bool physical_release = false;
    bool context_destroyed = false;
    if (auto status = read_flag("fenced", fenced); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_flag("proven_no_work", proven_no_work); !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_flag("physical_release", physical_release);
        !status) {
      return fail<Transition>(status.error());
    }
    if (auto status = read_flag("context_destroyed", context_destroyed);
        !status) {
      return fail<Transition>(status.error());
    }
    if (fenced) {
      row.proof |= proof_fenced;
    }
    if (proven_no_work) {
      row.proof |= proof_proven_no_work;
    }
    if (physical_release) {
      row.proof |= proof_physical_release;
    }
    if (context_destroyed) {
      row.proof |= proof_context_destroyed;
    }
    auto device = read_nullable_u64(proof, "device", "row.outcome.proof");
    auto allocation =
        read_nullable_u64(proof, "allocation", "row.outcome.proof");
    auto generation =
        read_nullable_u64(proof, "generation", "row.outcome.proof");
    if (!device || !allocation || !generation) {
      return fail<Transition>(invalid("trace: invalid proof identity"));
    }
    row.proof_device = device.value();
    row.proof_allocation = allocation.value();
    row.proof_generation = generation.value();
  }
  return ok(std::move(row));
}

Result<std::vector<Transition>> parse_jsonl(std::string_view text) {
  std::vector<Transition> rows;
  if (!text.empty() && text.back() != '\n') {
    return fail<std::vector<Transition>>(
        invalid("trace: truncated final record"));
  }
  std::size_t offset = 0;
  std::uint64_t expected_seq = 1;
  std::uint64_t previous_time = 0;
  while (offset < text.size()) {
    const std::size_t newline = text.find('\n', offset);
    if (newline == std::string_view::npos) {
      return fail<std::vector<Transition>>(
          invalid("trace: truncated final record"));
    }
    const std::string_view line = text.substr(offset, newline - offset);
    auto decoded = decode_row(line);
    if (!decoded) {
      return fail<std::vector<Transition>>(decoded.error());
    }
    if (decoded.value().seq != expected_seq) {
      return fail<std::vector<Transition>>(
          invalid("trace: non-contiguous sequence"));
    }
    if (decoded.value().time_ns < previous_time) {
      return fail<std::vector<Transition>>(
          invalid("trace: non-monotonic time"));
    }
    previous_time = decoded.value().time_ns;
    ++expected_seq;
    rows.push_back(std::move(decoded).value());
    offset = newline + 1;
  }
  if (rows.empty()) {
    return fail<std::vector<Transition>>(invalid("trace: empty trace"));
  }
  return ok(std::move(rows));
}

namespace {

[[nodiscard]] std::string first_json_difference(const Json &left,
                                                const Json &right,
                                                const std::string &prefix) {
  if (left == right) {
    return {};
  }
  if (left.is_object() && right.is_object()) {
    std::vector<std::string> keys;
    for (const auto &[key, value] : left.items()) {
      (void)value;
      keys.push_back(key);
    }
    for (const auto &[key, value] : right.items()) {
      (void)value;
      if (!left.contains(key)) {
        keys.push_back(key);
      }
    }
    std::sort(keys.begin(), keys.end());
    for (const std::string &key : keys) {
      const std::string path = prefix.empty() ? key : prefix + "." + key;
      if (!left.contains(key) || !right.contains(key)) {
        return path;
      }
      if (left.at(key) != right.at(key)) {
        return first_json_difference(left.at(key), right.at(key), path);
      }
    }
    return prefix;
  }
  if (left.is_array() && right.is_array()) {
    const std::size_t count = std::min(left.size(), right.size());
    for (std::size_t index = 0; index < count; ++index) {
      if (left[index] != right[index]) {
        return first_json_difference(left[index], right[index],
                                     prefix + "." + std::to_string(index));
      }
    }
    return prefix + ".length";
  }
  return prefix;
}

} // namespace

RowMismatch compare_traces(std::span<const Transition> left,
                           std::span<const Transition> right) {
  RowMismatch mismatch;
  const std::size_t count = std::min(left.size(), right.size());
  for (std::size_t index = 0; index < count; ++index) {
    auto left_text = encode_row(left[index]);
    auto right_text = encode_row(right[index]);
    if (!left_text || !right_text) {
      mismatch.equal = false;
      mismatch.index = index;
      mismatch.seq = index + 1;
      mismatch.field = "encode";
      return mismatch;
    }
    if (left_text.value() == right_text.value()) {
      continue;
    }
    mismatch.equal = false;
    mismatch.index = index;
    mismatch.seq = index + 1;
    const Json left_json = Json::parse(left_text.value());
    const Json right_json = Json::parse(right_text.value());
    mismatch.field = first_json_difference(left_json, right_json, "");
    return mismatch;
  }
  if (left.size() != right.size()) {
    mismatch.equal = false;
    mismatch.index = count;
    mismatch.seq = count + 1;
    mismatch.field = "row_count";
  }
  return mismatch;
}

Result<void> MemorySink::append(const Transition &row) {
  if (rows_.size() >= (1U << 20)) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "trace: sink capacity exceeded"));
  }
  rows_.push_back(row);
  return ok();
}

std::vector<std::string> MemorySink::lines() const {
  std::vector<std::string> out;
  out.reserve(rows_.size());
  for (const Transition &row : rows_) {
    auto encoded = encode_row(row);
    out.push_back(encoded ? encoded.value() : std::string());
  }
  return out;
}

std::string MemorySink::jsonl() const {
  std::string out;
  for (const std::string &line : lines()) {
    out += line;
    out += '\n';
  }
  return out;
}

std::string MemorySink::digest() const { return sha256_hex(jsonl()); }

JsonlSink::JsonlSink(std::string path) : path_(std::move(path)) {
  output_.open(path_, std::ios::binary | std::ios::trunc);
  if (!output_) {
    failed_ = true;
  }
}

Result<void> JsonlSink::append(const Transition &row) {
  if (failed_ || closed_) {
    dropped_ = true;
    return fail<void>(Error(StatusCode::io_error, "trace: sink unavailable"));
  }
  auto encoded = encode_row(row);
  if (!encoded) {
    failed_ = true;
    return fail<void>(encoded.error());
  }
  const std::string line = encoded.value() + "\n";
  if (line.size() > kMaxTraceRowBytes) {
    failed_ = true;
    dropped_ = true;
    return fail<void>(
        Error(StatusCode::resource_exhausted, "trace: row too large"));
  }
  output_.write(line.data(), static_cast<std::streamsize>(line.size()));
  if (!output_) {
    failed_ = true;
    dropped_ = true;
    return fail<void>(Error(StatusCode::io_error, "trace: write failed"));
  }
  hash_.update(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t *>(line.data()), line.size()));
  hash_started_ = true;
  ++rows_;
  return ok();
}

std::string JsonlSink::digest() const {
  if (closed_) {
    return digest_;
  }
  Sha256 copy = hash_;
  const auto finished = copy.finish();
  return hex_encode(finished);
}

Result<void> JsonlSink::close() {
  if (closed_) {
    return ok();
  }
  closed_ = true;
  output_.flush();
  if (!output_) {
    failed_ = true;
    return fail<void>(Error(StatusCode::io_error, "trace: flush failed"));
  }
  if (hash_started_) {
    const auto digest = hash_.finish();
    digest_ = hex_encode(digest);
  } else {
    digest_ = sha256_hex("");
  }
  output_.close();
  return ok();
}

} // namespace edgellm::replay
