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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/cpp_adapter.hpp>

// Lifetime-tied transfer state for one BackendSession. A terminal poll records
// the raw result bound to its event; adoption marks it spent. The record lives
// until both the event and the result handles have been released, so repeated
// polling of a read event can never mint a second owner no matter how many
// later results are read. No-result records are reclaimed when their event is
// released, which keeps sequential terminal errors from exhausting the table.
//
// This header is core-private: it is not reachable from the portable public
// include path.

namespace edgellm::detail {

class TransferStore {
public:
  struct Record {
    ellm_handle event = ELLM_HANDLE_INVALID;
    ellm_handle result = ELLM_HANDLE_INVALID;
    std::uint32_t completion_state = ELLM_COMPLETION_PENDING;
    ellm_status operation_status = ELLM_STATUS_OK;
    bool adopted = false;
    bool event_released = false;
    bool result_released = false;
  };

  enum class Upsert {
    updated,
    inserted,
    full,
    no_memory,
  };

  static constexpr std::size_t kMaxLiveRecords = 1024;

  TransferStore() = default;
  TransferStore(const TransferStore &) = delete;
  TransferStore &operator=(const TransferStore &) = delete;

  // Records a poll result for `event`, replacing any prior record in place.
  // The adopted and release flags survive the replacement.
  [[nodiscard]] Upsert upsert(ellm_handle event, std::uint32_t completion_state,
                              ellm_status operation_status,
                              ellm_handle result) noexcept {
    for (Record &record : records_) {
      if (record.event == event) {
        record.completion_state = completion_state;
        record.operation_status = operation_status;
        record.result = result;
        return Upsert::updated;
      }
    }
    if (records_.size() >= kMaxLiveRecords) {
      return Upsert::full;
    }
    try {
      records_.push_back(
          Record{event, result, completion_state, operation_status});
    } catch (const std::bad_alloc &) {
      return Upsert::no_memory;
    } catch (...) {
      return Upsert::no_memory;
    }
    return Upsert::inserted;
  }

  [[nodiscard]] Record *find_event(ellm_handle event) noexcept {
    for (Record &record : records_) {
      if (record.event == event) {
        return &record;
      }
    }
    return nullptr;
  }

  [[nodiscard]] const Record *find_event(ellm_handle event) const noexcept {
    for (const Record &record : records_) {
      if (record.event == event) {
        return &record;
      }
    }
    return nullptr;
  }

  // The adopted-but-live binding for a raw result, if any. The record persists
  // until both its event and result handles are released.
  [[nodiscard]] const Record *
  find_adopted_result(ellm_handle result) const noexcept {
    for (const Record &record : records_) {
      if (record.adopted && record.result == result) {
        return &record;
      }
    }
    return nullptr;
  }

  void mark_event_released(ellm_handle event) noexcept {
    for (auto it = records_.begin(); it != records_.end();) {
      if (it->event != event) {
        ++it;
        continue;
      }
      it->event_released = true;
      if (it->result == ELLM_HANDLE_INVALID || it->result_released) {
        it = records_.erase(it);
      }
      return;
    }
  }

  void mark_result_released(ellm_handle result) noexcept {
    if (result == ELLM_HANDLE_INVALID) {
      return;
    }
    for (auto it = records_.begin(); it != records_.end(); ++it) {
      if (it->result != result) {
        continue;
      }
      it->result_released = true;
      if (it->event_released) {
        it = records_.erase(it);
      }
      return;
    }
  }

  [[nodiscard]] std::size_t live_count() const noexcept {
    return records_.size();
  }

private:
  std::vector<Record> records_;
};

// Marks the store's event or result binding released when the owning handle is
// actually closed. It holds only a weak reference, so a destroyed session or
// store makes the callback a no-op.
class TransferObserver final : public HandleReleaseObserver {
public:
  enum class Kind { event, result };

  TransferObserver(std::weak_ptr<TransferStore> store, ellm_handle handle,
                   Kind kind) noexcept
      : store_(std::move(store)), handle_(handle), kind_(kind) {}

  void released() noexcept override {
    if (const std::shared_ptr<TransferStore> store = store_.lock()) {
      if (kind_ == Kind::event) {
        store->mark_event_released(handle_);
      } else {
        store->mark_result_released(handle_);
      }
    }
  }

private:
  std::weak_ptr<TransferStore> store_;
  ellm_handle handle_ = ELLM_HANDLE_INVALID;
  Kind kind_ = Kind::event;
};

} // namespace edgellm::detail
