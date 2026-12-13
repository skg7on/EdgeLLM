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

#include "execution/descriptors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#include <common/abi_guard.hpp>
#include <model/checked_arith.hpp>

namespace edgellm {
namespace {

// Number of physical padding slots behind every caller-visible output buffer.
// A backend that ignores `capacity` writes into the padding and is caught
// without ever touching memory outside the allocation.
constexpr std::size_t kCanarySlots = 8;

// Defensive ceiling for one selection buffer. The profile carries no
// vocabulary size, so a backend could otherwise name a uint32 count that
// drives a multi-gigabyte allocation. Real vocabularies are orders of
// magnitude smaller; a larger count is treated as a resource failure.
constexpr std::uint32_t kMaxSelectedElements = 1u << 24;

constexpr std::uint32_t kFloatCanaryBits = 0x7fc00001u; // quiet NaN payload
constexpr std::int32_t kTokenCanary = 0x5a5a5a5a;

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

[[nodiscard]] Error unsupported(std::string context) {
  return Error(StatusCode::unsupported_capability, std::move(context));
}

[[nodiscard]] Error invariant(std::string context) {
  return Error(StatusCode::internal_invariant, std::move(context));
}

// Overflow-safe containment. The end-offset form `offset + length <= count`
// wraps for `{UINT64_MAX, 2}` and wrongly accepts it against a small buffer.
// `length <= count - offset` is only evaluated after proving `offset <= count`,
// so the subtraction cannot underflow.
[[nodiscard]] bool range_in_bounds(const ellm_range &range,
                                   std::uint64_t count) noexcept {
  return range.offset <= count && range.length <= count - range.offset;
}

[[nodiscard]] bool known_selection(std::uint32_t mode) noexcept {
  return mode == ELLM_SELECTION_NONE || mode == ELLM_SELECTION_LOGITS ||
         mode == ELLM_SELECTION_TOKEN;
}

[[nodiscard]] bool known_disposition(std::uint32_t disposition) noexcept {
  return disposition == ELLM_STATE_PRESERVED ||
         disposition == ELLM_STATE_REPLACED ||
         disposition == ELLM_STATE_INVALID;
}

template <typename T>
[[nodiscard]] Result<void> ensure_allocatable(std::uint64_t count) {
  constexpr std::uint64_t kMaxElements = static_cast<std::uint64_t>(
      std::numeric_limits<std::size_t>::max() / sizeof(T));
  if (count > kMaxElements) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "element count exceeds addressable size"));
  }
  return ok();
}

// Copies exactly `count` elements into plan-owned storage. The caller has
// already validated that `source` is non-null whenever `count` is nonzero.
template <typename T>
[[nodiscard]] Result<std::vector<T>>
copy_elements(const T *source, std::uint64_t count, const char *context) {
  if (count == 0) {
    return ok(std::vector<T>{});
  }
  if (auto fit = ensure_allocatable<T>(count); !fit) {
    return fail<std::vector<T>>(fit.error());
  }
  try {
    return ok(std::vector<T>(source, source + static_cast<std::size_t>(count)));
  } catch (const std::bad_alloc &) {
    return fail<std::vector<T>>(Error(StatusCode::resource_exhausted, context));
  } catch (const std::length_error &) {
    return fail<std::vector<T>>(Error(StatusCode::resource_exhausted, context));
  }
}

[[nodiscard]] ellm_result_item row_canary() noexcept {
  ellm_result_item item{};
  item.request.slot = 0xdeadbeefu;
  item.request.generation = 0xcafef00du;
  item.epoch = 0x0123456789abcdefULL;
  item.processed_count = 0xa5a5a5a5u;
  item.state_disposition = 0xa5a5a5a5u;
  item.selected.offset = 0xdeadbeefcafef00dULL;
  item.selected.length = 0x0f0f0f0f0f0f0f0fULL;
  item.selected_data = 0xa5a5a5a5a5a5a5a5ULL;
  item.selected_count = 0x5a5a5a5au;
  item.reserved = 0xa5a5a5a5u;
  return item;
}

[[nodiscard]] bool is_row_canary(const ellm_result_item &item) noexcept {
  const ellm_result_item expected = row_canary();
  return item.request.slot == expected.request.slot &&
         item.request.generation == expected.request.generation &&
         item.epoch == expected.epoch &&
         item.processed_count == expected.processed_count &&
         item.state_disposition == expected.state_disposition &&
         item.selected.offset == expected.selected.offset &&
         item.selected.length == expected.selected.length &&
         item.selected_data == expected.selected_data &&
         item.selected_count == expected.selected_count &&
         item.reserved == expected.reserved;
}

} // namespace

Result<CheckedBatch> CheckedBatch::from(const BackendSession &session,
                                        const ellm_batch_desc &batch) {
  // Share the profile-level checks, including the negotiated exact batch and
  // query shapes, so the two entry points cannot drift. This also fails closed
  // on a moved-from session before the domain is dereferenced.
  if (auto valid = session.validate_batch(batch); !valid) {
    return fail<CheckedBatch>(valid.error());
  }

  const BackendDomain &domain = session.domain();
  const ellm_model_caps &caps = session.profile().actual.caps;

  if (session.model() == ELLM_HANDLE_INVALID) {
    return fail<CheckedBatch>(invariant("session has no model"));
  }
  if (ellm_check_header(&batch.header,
                        static_cast<std::uint32_t>(sizeof(ellm_batch_desc))) !=
      ELLM_STATUS_OK) {
    return fail<CheckedBatch>(invalid("batch header"));
  }
  if (batch.model != session.model()) {
    return fail<CheckedBatch>(invalid("batch model is not the session model"));
  }
  if (auto valid = domain.validate(batch.model, HandleKind::model); !valid) {
    return fail<CheckedBatch>(valid.error());
  }
  if (batch.mode != caps.state_mode) {
    return fail<CheckedBatch>(invalid("batch mode"));
  }
  if (batch.layout_id != caps.layout_id) {
    return fail<CheckedBatch>(invalid("batch layout"));
  }
  if (batch.item_count == 0) {
    return fail<CheckedBatch>(invalid("batch has no items"));
  }
  if (batch.item_count > caps.max_batch) {
    return fail<CheckedBatch>(unsupported("batch exceeds the profile"));
  }
  if (batch.items == nullptr) {
    return fail<CheckedBatch>(invalid("batch items pointer is null"));
  }

  // A pointer is required exactly when its count is nonzero. A zero count is
  // an empty array and carries no data.
  if (batch.token_count != 0 && batch.tokens == nullptr) {
    return fail<CheckedBatch>(invalid("token pointer is null"));
  }
  if (batch.position_count != 0 && batch.positions == nullptr) {
    return fail<CheckedBatch>(invalid("position pointer is null"));
  }
  if (batch.page_count != 0 && batch.page_ids == nullptr) {
    return fail<CheckedBatch>(invalid("page pointer is null"));
  }
  if (batch.slot_count != 0 && batch.write_slots == nullptr) {
    return fail<CheckedBatch>(invalid("write slot pointer is null"));
  }

  // The proposed dense layout has no physical paging: both flattened page
  // arrays must be empty.
  if (batch.layout_id == ELLM_LAYOUT_DENSE &&
      (batch.page_count != 0 || batch.slot_count != 0)) {
    return fail<CheckedBatch>(invalid("dense batch carries page data"));
  }

  // Bound every flattened element count before any allocation. The total
  // query token count cannot exceed items * query ceiling.
  auto token_bound =
      detail::checked_mul(batch.item_count, caps.max_query, "token bound");
  if (!token_bound) {
    return fail<CheckedBatch>(token_bound.error());
  }
  if (batch.token_count > token_bound.value()) {
    return fail<CheckedBatch>(invalid("token count exceeds the batch bound"));
  }
  auto position_bound =
      detail::checked_mul(batch.item_count, caps.max_query, "position bound");
  if (!position_bound) {
    return fail<CheckedBatch>(position_bound.error());
  }
  if (batch.position_count > position_bound.value()) {
    return fail<CheckedBatch>(
        invalid("position count exceeds the batch bound"));
  }

  std::vector<std::uint64_t> keys;
  try {
    keys.reserve(static_cast<std::size_t>(batch.item_count));
  } catch (const std::bad_alloc &) {
    return fail<CheckedBatch>(
        Error(StatusCode::resource_exhausted, "batch key allocation"));
  } catch (const std::length_error &) {
    return fail<CheckedBatch>(
        Error(StatusCode::resource_exhausted, "batch key allocation"));
  }

  for (std::uint64_t index = 0; index < batch.item_count; ++index) {
    const ellm_batch_item &item = batch.items[index];
    if (item.query_count == 0) {
      return fail<CheckedBatch>(invalid("item has no query tokens"));
    }
    if (item.query_count > caps.max_query) {
      return fail<CheckedBatch>(unsupported("query exceeds the profile"));
    }
    if (item.prior_kv > caps.max_context) {
      return fail<CheckedBatch>(unsupported("prior kv exceeds the context"));
    }
    if (item.query_count > caps.max_context - item.prior_kv) {
      return fail<CheckedBatch>(unsupported("query does not fit the context"));
    }
    if (item.emit_policy == ELLM_EMIT_GREEDY_VERIFY) {
      return fail<CheckedBatch>(unsupported("greedy verify is M6-only"));
    }
    if (item.emit_policy != ELLM_EMIT_NONE &&
        item.emit_policy != ELLM_EMIT_NEXT_TOKEN) {
      return fail<CheckedBatch>(invalid("unknown emit policy"));
    }
    if (item.reserved != 0) {
      return fail<CheckedBatch>(invalid("item reserved field is nonzero"));
    }
    if (item.token_range.length != item.query_count) {
      return fail<CheckedBatch>(invalid("token range length mismatch"));
    }
    if (item.position_range.length != item.query_count) {
      return fail<CheckedBatch>(invalid("position range length mismatch"));
    }
    if (!range_in_bounds(item.token_range, batch.token_count)) {
      return fail<CheckedBatch>(invalid("token range out of bounds"));
    }
    if (!range_in_bounds(item.position_range, batch.position_count)) {
      return fail<CheckedBatch>(invalid("position range out of bounds"));
    }
    if (!range_in_bounds(item.page_range, batch.page_count)) {
      return fail<CheckedBatch>(invalid("page range out of bounds"));
    }
    if (!range_in_bounds(item.write_slot_range, batch.slot_count)) {
      return fail<CheckedBatch>(invalid("write slot range out of bounds"));
    }
    if (batch.layout_id == ELLM_LAYOUT_DENSE &&
        (item.page_range.length != 0 || item.write_slot_range.length != 0)) {
      return fail<CheckedBatch>(invalid("dense item carries page data"));
    }

    // Positions inside one item are contiguous and ascending by one. The
    // range check above proves every read stays inside the flattened array.
    const std::uint32_t base = batch.positions[item.position_range.offset];
    for (std::uint32_t step = 0; step < item.query_count; ++step) {
      const std::uint64_t expected =
          static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(step);
      if (batch.positions[item.position_range.offset + step] != expected) {
        return fail<CheckedBatch>(invalid("positions are not contiguous"));
      }
    }

    if (auto valid = domain.validate(item.sequence_state, HandleKind::sequence);
        !valid) {
      return fail<CheckedBatch>(valid.error());
    }

    keys.push_back((static_cast<std::uint64_t>(item.request.slot) << 32) |
                   static_cast<std::uint64_t>(item.request.generation));
  }

  std::sort(keys.begin(), keys.end());
  if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) {
    return fail<CheckedBatch>(invalid("duplicate request key"));
  }

  // Every check has passed. Copy only now, so the caller may overwrite or
  // destroy its arrays as soon as this function returns.
  auto items_copy = copy_elements(batch.items, batch.item_count, "batch items");
  if (!items_copy) {
    return fail<CheckedBatch>(items_copy.error());
  }
  auto tokens_copy =
      copy_elements(batch.tokens, batch.token_count, "batch tokens");
  if (!tokens_copy) {
    return fail<CheckedBatch>(tokens_copy.error());
  }
  auto positions_copy =
      copy_elements(batch.positions, batch.position_count, "batch positions");
  if (!positions_copy) {
    return fail<CheckedBatch>(positions_copy.error());
  }
  auto pages_copy =
      copy_elements(batch.page_ids, batch.page_count, "batch pages");
  if (!pages_copy) {
    return fail<CheckedBatch>(pages_copy.error());
  }
  auto slots_copy =
      copy_elements(batch.write_slots, batch.slot_count, "batch write slots");
  if (!slots_copy) {
    return fail<CheckedBatch>(slots_copy.error());
  }

  CheckedBatch checked;
  checked.model_ = batch.model;
  checked.layout_id_ = batch.layout_id;
  checked.mode_ = batch.mode;
  checked.items_ = std::move(items_copy).value();
  checked.tokens_ = std::move(tokens_copy).value();
  checked.positions_ = std::move(positions_copy).value();
  checked.page_ids_ = std::move(pages_copy).value();
  checked.write_slots_ = std::move(slots_copy).value();
  return ok(std::move(checked));
}

Result<ExecutionResult> ExecutionResult::from(const BackendSession &session,
                                              const ResultHandle &result,
                                              const CheckedBatch &batch) {
  const BackendDomain &domain = session.domain();
  const ellm_model_caps &caps = session.profile().actual.caps;

  if (result.get() == ELLM_HANDLE_INVALID) {
    return fail<ExecutionResult>(invalid("result handle is zero"));
  }
  if (auto valid = domain.validate(result.get(), HandleKind::result); !valid) {
    return fail<ExecutionResult>(valid.error());
  }

  // An adopted-but-unread transfer supplies the status; a result already read
  // supplies it from the recently-read ring until that entry is evicted.
  ellm_status operation_status = ELLM_STATUS_OK;
  bool known_transfer = false;
  for (const BackendSession::TransferRecord &record : session.transfers_) {
    if (record.adopted && record.result == result.get()) {
      operation_status = record.operation_status;
      known_transfer = true;
      break;
    }
  }
  if (!known_transfer) {
    if (const BackendSession::ReadRecord *read =
            session.find_read_record(result.get());
        read != nullptr) {
      operation_status = read->operation_status;
      known_transfer = true;
    }
  }
  if (!known_transfer) {
    return fail<ExecutionResult>(
        invalid("result was not adopted by this session"));
  }

  const std::size_t capacity = batch.items().size();
  if (capacity == 0) {
    return fail<ExecutionResult>(invariant("batch has no items"));
  }
  if (capacity > std::numeric_limits<std::uint32_t>::max()) {
    return fail<ExecutionResult>(
        invariant("batch exceeds the result capacity"));
  }

  // Physical buffer: one caller-visible row per batch item plus padding that
  // a backend must never touch. `item_capacity` still reports only the real
  // rows, so an excess count and a physical overrun are distinct defects.
  std::vector<ellm_result_item> rows;
  try {
    rows.assign(capacity + kCanarySlots, row_canary());
  } catch (const std::bad_alloc &) {
    return fail<ExecutionResult>(
        Error(StatusCode::resource_exhausted, "result row allocation"));
  } catch (const std::length_error &) {
    return fail<ExecutionResult>(
        Error(StatusCode::resource_exhausted, "result row allocation"));
  }

  ellm_result_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_result_desc));
  desc.model = batch.model();
  desc.selection_mode = ELLM_SELECTION_NONE;
  desc.item_capacity = static_cast<std::uint32_t>(capacity);
  desc.items = rows.data();
  desc.item_count = 0;

  ellm_read_result_desc read{};
  read.header.abi_version = ELLM_ABI_VERSION;
  read.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_read_result_desc));
  read.result = result.get();
  read.items_out = &desc;

  const ellm_status read_status = guard_thunk(
      [&]() -> ellm_status { return domain.api().read_result(&read); });
  if (read_status != ELLM_STATUS_OK) {
    return fail<ExecutionResult>(
        Error(to_status_code(read_status), "read_result dispatch failed"));
  }

  if (ellm_check_header(&desc.header,
                        static_cast<std::uint32_t>(sizeof(ellm_result_desc))) !=
      ELLM_STATUS_OK) {
    return fail<ExecutionResult>(invariant("result descriptor header"));
  }
  // `item_capacity` is written by the backend, so it cannot bound the count
  // by itself: a response could inflate both fields together. The locally
  // known caller buffer size is the only trustworthy bound.
  if (desc.item_count > capacity) {
    return fail<ExecutionResult>(
        invariant("result row count exceeds capacity"));
  }
  if (!known_selection(desc.selection_mode)) {
    return fail<ExecutionResult>(invariant("unknown selection mode"));
  }
  for (std::size_t index = capacity; index < capacity + kCanarySlots; ++index) {
    if (!is_row_canary(rows[index])) {
      return fail<ExecutionResult>(invariant("result row canary overwritten"));
    }
  }

  std::vector<Item> items;
  std::vector<bool> matched;
  std::vector<std::size_t> row_item;
  try {
    items.resize(capacity);
    matched.assign(capacity, false);
    row_item.assign(static_cast<std::size_t>(desc.item_count), capacity);
  } catch (const std::bad_alloc &) {
    return fail<ExecutionResult>(
        Error(StatusCode::resource_exhausted, "result item allocation"));
  } catch (const std::length_error &) {
    return fail<ExecutionResult>(
        Error(StatusCode::resource_exhausted, "result item allocation"));
  }
  const std::span<const ellm_batch_item> batch_items = batch.items();

  for (std::uint64_t row_index = 0; row_index < desc.item_count; ++row_index) {
    const ellm_result_item &row = rows[static_cast<std::size_t>(row_index)];
    if (row.reserved != 0) {
      return fail<ExecutionResult>(invariant("result row reserved field"));
    }

    std::size_t match = capacity;
    for (std::size_t index = 0; index < capacity; ++index) {
      const ellm_batch_item &candidate = batch_items[index];
      if (candidate.request.slot == row.request.slot &&
          candidate.request.generation == row.request.generation &&
          candidate.epoch == row.epoch) {
        match = index;
        break;
      }
    }
    if (match == capacity) {
      return fail<ExecutionResult>(
          invariant("result row does not match a batch item"));
    }
    if (matched[match]) {
      return fail<ExecutionResult>(invariant("duplicate result row"));
    }
    matched[match] = true;

    const ellm_batch_item &batch_item = batch_items[match];
    if (operation_status == ELLM_STATUS_OK) {
      if (row.processed_count != batch_item.query_count) {
        return fail<ExecutionResult>(
            invariant("processed count does not match a successful query"));
      }
    } else if (row.processed_count > batch_item.query_count) {
      return fail<ExecutionResult>(
          invariant("processed count exceeds the query on failure"));
    }
    if (!known_disposition(row.state_disposition)) {
      return fail<ExecutionResult>(invariant("unknown state disposition"));
    }
    if (operation_status == ELLM_STATUS_OK &&
        row.state_disposition == ELLM_STATE_INVALID) {
      return fail<ExecutionResult>(
          invariant("invalid state reported on success"));
    }

    Item &item = items[match];
    item.request = row.request;
    item.epoch = row.epoch;
    item.processed_count = row.processed_count;
    item.state_disposition = row.state_disposition;
    row_item[static_cast<std::size_t>(row_index)] = match;
  }

  if (desc.item_count != capacity) {
    return fail<ExecutionResult>(invariant("result is missing rows"));
  }

  // Selections are copied only for a successful operation. An operation error
  // preserves the rows' disposition and processed counts but emits nothing:
  // every item keeps the default NONE selection with no logits or token.
  if (operation_status != ELLM_STATUS_OK) {
    ExecutionResult output;
    output.items_ = std::move(items);
    output.operation_status_ = operation_status;
    return ok(std::move(output));
  }

  // Selections are validated and copied row by row, after the row schema is
  // known to be well formed and one-to-one with the batch.
  for (std::uint64_t row_index = 0; row_index < desc.item_count; ++row_index) {
    const ellm_result_item &row = rows[static_cast<std::size_t>(row_index)];
    Item &item = items[row_item[static_cast<std::size_t>(row_index)]];

    // The emission policy the caller requested must match what the backend
    // published. A NEXT_TOKEN step needs a usable selection; a NONE step must
    // not carry one.
    const ellm_batch_item &batch_item =
        batch_items[row_item[static_cast<std::size_t>(row_index)]];
    if (batch_item.emit_policy == ELLM_EMIT_NONE) {
      if (desc.selection_mode != ELLM_SELECTION_NONE) {
        return fail<ExecutionResult>(
            invariant("selection on a no-emission step"));
      }
    } else {
      if (desc.selection_mode == ELLM_SELECTION_NONE) {
        return fail<ExecutionResult>(
            invariant("missing output on an emitting step"));
      }
      if (desc.selection_mode == ELLM_SELECTION_LOGITS &&
          row.selected_count < 1) {
        return fail<ExecutionResult>(
            invariant("empty logits on an emitting step"));
      }
      if (desc.selection_mode == ELLM_SELECTION_TOKEN &&
          row.selected_count != 1) {
        return fail<ExecutionResult>(
            invariant("bad token count on an emitting step"));
      }
    }

    if (desc.selection_mode == ELLM_SELECTION_NONE) {
      if (row.selected.length != 0 || row.selected_count != 0) {
        return fail<ExecutionResult>(
            invariant("selection present without a selection mode"));
      }
      item.selection_mode = ELLM_SELECTION_NONE;
      item.token = -1;
      continue;
    }

    if (row.selected_data == ELLM_HANDLE_INVALID) {
      return fail<ExecutionResult>(invariant("selection handle is zero"));
    }
    if (auto valid = domain.validate(row.selected_data, HandleKind::result);
        !valid) {
      return fail<ExecutionResult>(
          invariant("selection handle belongs to another scope"));
    }
    if (row.selected.offset >
        std::numeric_limits<std::uint64_t>::max() - row.selected.length) {
      return fail<ExecutionResult>(invariant("selection range overflows"));
    }

    if (desc.selection_mode == ELLM_SELECTION_LOGITS) {
      if (row.selected.length != row.selected_count || row.selected_count < 1) {
        return fail<ExecutionResult>(invariant("invalid logits selection"));
      }
      if (row.selected_count > kMaxSelectedElements) {
        return fail<ExecutionResult>(
            Error(StatusCode::resource_exhausted,
                  "logits selection exceeds the element ceiling"));
      }
      std::vector<float> buffer;
      try {
        buffer.assign(row.selected_count + kCanarySlots,
                      std::bit_cast<float>(kFloatCanaryBits));
      } catch (const std::bad_alloc &) {
        return fail<ExecutionResult>(
            Error(StatusCode::resource_exhausted, "logits buffer allocation"));
      } catch (const std::length_error &) {
        return fail<ExecutionResult>(
            Error(StatusCode::resource_exhausted, "logits buffer allocation"));
      }
      ellm_read_selection_desc selection{};
      selection.header.abi_version = ELLM_ABI_VERSION;
      selection.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_read_selection_desc));
      selection.result = row.selected_data;
      selection.selection_mode = ELLM_SELECTION_LOGITS;
      selection.range = row.selected;
      selection.logits = buffer.data();
      selection.tokens = nullptr;
      selection.capacity = row.selected_count;
      std::uint64_t written = 0;
      selection.written_out = &written;

      const ellm_status status = guard_thunk([&]() -> ellm_status {
        return domain.api().read_selection(&selection);
      });
      if (status != ELLM_STATUS_OK) {
        return fail<ExecutionResult>(
            Error(to_status_code(status), "read_selection dispatch failed"));
      }
      if (written != row.selected_count) {
        return fail<ExecutionResult>(
            invariant("logits selection count mismatch"));
      }
      for (std::size_t index = row.selected_count;
           index < static_cast<std::size_t>(row.selected_count) + kCanarySlots;
           ++index) {
        if (std::bit_cast<std::uint32_t>(buffer[index]) != kFloatCanaryBits) {
          return fail<ExecutionResult>(
              invariant("logits selection canary overwritten"));
        }
      }
      buffer.resize(row.selected_count);
      item.logits = std::move(buffer);
      item.selection_mode = ELLM_SELECTION_LOGITS;
      item.token = -1;
      continue;
    }

    if (desc.selection_mode == ELLM_SELECTION_TOKEN) {
      if ((caps.feature_flags & ELLM_FEATURE_DEVICE_SAMPLING) == 0) {
        return fail<ExecutionResult>(
            invariant("token selection without negotiated device sampling"));
      }
      if (row.selected.length != 1 || row.selected_count != 1) {
        return fail<ExecutionResult>(invariant("invalid token selection"));
      }
      std::array<std::int32_t, 1 + kCanarySlots> buffer{};
      buffer.fill(kTokenCanary);
      ellm_read_selection_desc selection{};
      selection.header.abi_version = ELLM_ABI_VERSION;
      selection.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_read_selection_desc));
      selection.result = row.selected_data;
      selection.selection_mode = ELLM_SELECTION_TOKEN;
      selection.range = row.selected;
      selection.logits = nullptr;
      selection.tokens = buffer.data();
      selection.capacity = 1;
      std::uint64_t written = 0;
      selection.written_out = &written;

      const ellm_status status = guard_thunk([&]() -> ellm_status {
        return domain.api().read_selection(&selection);
      });
      if (status != ELLM_STATUS_OK) {
        return fail<ExecutionResult>(
            Error(to_status_code(status), "read_selection dispatch failed"));
      }
      if (written != 1) {
        return fail<ExecutionResult>(
            invariant("token selection count mismatch"));
      }
      for (std::size_t index = 1; index < 1 + kCanarySlots; ++index) {
        if (buffer[index] != kTokenCanary) {
          return fail<ExecutionResult>(
              invariant("token selection canary overwritten"));
        }
      }
      if (buffer[0] < 0) {
        return fail<ExecutionResult>(invariant("token selection is negative"));
      }
      item.token = buffer[0];
      item.selection_mode = ELLM_SELECTION_TOKEN;
      continue;
    }

    return fail<ExecutionResult>(invariant("unknown selection mode"));
  }

  ExecutionResult output;
  output.items_ = std::move(items);
  output.operation_status_ = operation_status;
  return ok(std::move(output));
}

Result<void> BackendSession::record_transfer(ellm_handle event,
                                             std::uint32_t completion_state,
                                             ellm_status operation_status,
                                             ellm_handle result) noexcept {
  for (TransferRecord &record : transfers_) {
    if (record.event == event) {
      record.completion_state = completion_state;
      record.operation_status = operation_status;
      record.result = result;
      return ok();
    }
  }
  if (transfers_.size() >= kMaxTransferRecords) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "transfer table full"));
  }
  try {
    transfers_.push_back(TransferRecord{event, result, completion_state,
                                        operation_status, false});
  } catch (const std::bad_alloc &) {
    return fail<void>(Error(StatusCode::resource_exhausted, "transfer record"));
  } catch (...) {
    return fail<void>(Error(StatusCode::internal_invariant, "transfer record"));
  }
  return ok();
}

BackendSession::TransferRecord *
BackendSession::find_transfer(ellm_handle event) noexcept {
  for (TransferRecord &record : transfers_) {
    if (record.event == event) {
      return &record;
    }
  }
  return nullptr;
}

const BackendSession::ReadRecord *
BackendSession::find_read_record(ellm_handle result) const noexcept {
  for (std::size_t index = 0; index < read_size_; ++index) {
    if (read_records_[index].result == result) {
      return &read_records_[index];
    }
  }
  return nullptr;
}

void BackendSession::retire_transfer(ellm_handle result) const noexcept {
  const auto found = std::find_if(transfers_.begin(), transfers_.end(),
                                  [result](const TransferRecord &record) {
                                    return record.result == result;
                                  });
  if (found == transfers_.end()) {
    return;
  }
  read_records_[read_head_] = ReadRecord{result, found->operation_status};
  read_head_ = (read_head_ + 1) % kMaxReadRecords;
  if (read_size_ < kMaxReadRecords) {
    ++read_size_;
  }
  transfers_.erase(found);
}

Result<ellm_completion>
BackendSession::poll(Event &event, std::uint64_t timeout_ns) noexcept {
  if (!domain_) {
    return fail<ellm_completion>(
        Error(StatusCode::internal_invariant, "session moved"));
  }
  if (event.get() == ELLM_HANDLE_INVALID) {
    return fail<ellm_completion>(
        Error(StatusCode::invalid_argument, "event is zero"));
  }
  if (auto valid = domain_->validate(event.get(), HandleKind::event); !valid) {
    return fail<ellm_completion>(valid.error());
  }
  if (domain_->api().poll == nullptr) {
    return fail<ellm_completion>(
        Error(StatusCode::internal_invariant, "poll is absent"));
  }

  ellm_completion completion{};
  completion.header.abi_version = ELLM_ABI_VERSION;
  completion.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_completion));

  ellm_poll_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_poll_desc));
  desc.event = event.get();
  desc.timeout_ns = timeout_ns;
  desc.completion_out = &completion;

  const ellm_status status =
      guard_thunk([&]() -> ellm_status { return domain_->api().poll(&desc); });
  switch (status) {
  case ELLM_STATUS_OK:
  case ELLM_STATUS_PENDING:
  case ELLM_STATUS_TIMEOUT:
    break;
  default:
    return fail<ellm_completion>(Error(to_status_code(status), "poll failed"));
  }

  if (ellm_check_header(&completion.header,
                        static_cast<std::uint32_t>(sizeof(ellm_completion))) !=
      ELLM_STATUS_OK) {
    return fail<ellm_completion>(
        Error(StatusCode::internal_invariant, "completion hdr"));
  }

  switch (completion.completion_state) {
  case ELLM_COMPLETION_PENDING:
    // Pending grants no result and no release; every other field is ignored.
    // It still binds this event to the polling progress.
    if (auto recorded = record_transfer(event.get(), ELLM_COMPLETION_PENDING,
                                        ELLM_STATUS_OK, ELLM_HANDLE_INVALID);
        !recorded) {
      return fail<ellm_completion>(recorded.error());
    }
    return ok(completion);
  case ELLM_COMPLETION_OK:
    if (completion.result == ELLM_HANDLE_INVALID) {
      return fail<ellm_completion>(
          Error(StatusCode::internal_invariant, "missing result"));
    }
    if (auto valid = domain_->validate(completion.result, HandleKind::result);
        !valid) {
      return fail<ellm_completion>(
          Error(StatusCode::internal_invariant, "result scope"));
    }
    if (normalize_status(completion.operation_status) !=
        completion.operation_status) {
      return fail<ellm_completion>(
          Error(StatusCode::internal_invariant, "bad completion"));
    }
    // Bind the raw result to the event that produced it. Replacing this
    // event's prior record keeps repeated terminal polls stable.
    if (auto recorded =
            record_transfer(event.get(), ELLM_COMPLETION_OK,
                            completion.operation_status, completion.result);
        !recorded) {
      return fail<ellm_completion>(recorded.error());
    }
    return ok(completion);
  case ELLM_COMPLETION_ERROR:
    if (normalize_status(completion.operation_status) !=
        completion.operation_status) {
      return fail<ellm_completion>(
          Error(StatusCode::internal_invariant, "bad completion"));
    }
    // A completed error may carry no result; nothing is adopted.
    if (auto recorded =
            record_transfer(event.get(), ELLM_COMPLETION_ERROR,
                            completion.operation_status, ELLM_HANDLE_INVALID);
        !recorded) {
      return fail<ellm_completion>(recorded.error());
    }
    return ok(completion);
  default:
    return fail<ellm_completion>(
        Error(StatusCode::internal_invariant, "bad state"));
  }
}

Result<ResultHandle>
BackendSession::adopt_result(Event &event,
                             const ellm_completion &completion) noexcept {
  if (!domain_) {
    return fail<ResultHandle>(
        Error(StatusCode::internal_invariant, "session moved"));
  }
  if (event.get() == ELLM_HANDLE_INVALID) {
    return fail<ResultHandle>(
        Error(StatusCode::invalid_argument, "event is zero"));
  }
  if (auto valid = domain_->validate(event.get(), HandleKind::event); !valid) {
    return fail<ResultHandle>(valid.error());
  }
  if (completion.completion_state != ELLM_COMPLETION_OK) {
    return fail<ResultHandle>(
        Error(StatusCode::invalid_argument, "not terminal ok"));
  }
  if (completion.result == ELLM_HANDLE_INVALID) {
    return fail<ResultHandle>(
        Error(StatusCode::invalid_argument, "result is zero"));
  }
  if (normalize_status(completion.operation_status) !=
      completion.operation_status) {
    return fail<ResultHandle>(
        Error(StatusCode::internal_invariant, "bad completion"));
  }

  // A raw result that has already been read is spent even though its event
  // record was retired; a second adoption would mint a duplicate owner.
  if (find_read_record(completion.result) != nullptr) {
    return fail<ResultHandle>(
        Error(StatusCode::invalid_argument, "already adopted"));
  }

  // The completion must be the terminal OK value this event produced. A
  // completion from another event names a different raw result and is
  // rejected rather than becoming a second owner of that result.
  TransferRecord *record = find_transfer(event.get());
  if (record == nullptr) {
    return fail<ResultHandle>(
        Error(StatusCode::invalid_argument,
              "completion was not produced by this event"));
  }
  if (record->completion_state != ELLM_COMPLETION_OK) {
    return fail<ResultHandle>(
        Error(StatusCode::invalid_argument, "event is not terminal ok"));
  }
  if (record->result != completion.result) {
    return fail<ResultHandle>(Error(StatusCode::invalid_argument,
                                    "completion belongs to another event"));
  }
  if (record->adopted) {
    return fail<ResultHandle>(
        Error(StatusCode::invalid_argument, "already adopted"));
  }

  auto adopted = ResultHandle::adopt(domain_, completion.result);
  if (!adopted) {
    return fail<ResultHandle>(adopted.error());
  }
  record->adopted = true;
  return ok(std::move(adopted).value());
}

Result<ExecutionResult>
BackendSession::read_result(const ResultHandle &result,
                            const CheckedBatch &batch) const {
  auto output = ExecutionResult::from(*this, result, batch);
  if (output) {
    // Retire the event record only after a successful read, so sequential
    // generation does not accumulate transfer state. A repeated read is
    // served from the recently-read ring for its bounded lifetime.
    retire_transfer(result.get());
  }
  return output;
}

} // namespace edgellm
