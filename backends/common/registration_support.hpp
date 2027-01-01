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
#include <fstream>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include <common/abi_guard.hpp>
#include <edgellm/types.hpp>

// Helpers shared by the built-in backend registration translation units. They
// stay backend-side: the portable core never depends on this header.

namespace edgellm::backend {

// Rejects a null descriptor and a mismatched header before invoking the body,
// then converts every C++ escape into an ellm_status. A body that returns a
// typed backend status is normalized exactly like a hand-written thunk.
template <typename Desc, typename Body>
ellm_status guarded_thunk(const Desc *desc, Body &&body) noexcept {
  return guard_thunk([&]() -> ellm_status {
    if (desc == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (ellm_check_header(&desc->header, static_cast<std::uint32_t>(
                                             sizeof(Desc))) != ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    return std::invoke(std::forward<Body>(body));
  });
}

// Publishes a fixed row array through the count/capacity protocol used by
// probe and model_caps. A null count or a null profile buffer with a nonzero
// capacity is rejected; a too-small capacity reports the required count with
// resource_exhausted so the bounded collector can retry once.
template <typename Row>
ellm_status write_rows(const Row *source, std::size_t count, Row *out,
                       std::uint64_t capacity, std::uint64_t *count_out) {
  if (count_out == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (capacity != 0 && out == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (capacity < count) {
    *count_out = count;
    return count == 0 ? ELLM_STATUS_OK : ELLM_STATUS_RESOURCE_EXHAUSTED;
  }
  for (std::size_t index = 0; index < count; ++index) {
    out[index] = source[index];
  }
  *count_out = count;
  return ELLM_STATUS_OK;
}

// Copies a sized ABI byte view into an owning string. A null pointer with a
// nonzero size is rejected by the caller before this is reached.
inline std::string sized_string(const char *data, std::uint64_t size) {
  if (data == nullptr || size == 0) {
    return std::string{};
  }
  return std::string(data, static_cast<std::size_t>(size));
}

// How an operation descriptor relates to the ELLM_FEATURE_TRANSACTION record
// that extends it. `absent` means the base record is unextended, `invalid`
// means the caller declared an extended size but the tail is malformed, and
// `present` means the extension was validated and may be read.
enum class TxRecordStatus {
  absent,
  invalid,
  present,
};

static_assert(offsetof(ellm_tx_submit_desc, base) == 0,
              "transaction submit base must be the first member");
static_assert(offsetof(ellm_tx_teardown_desc, base) == 0,
              "transaction teardown base must be the first member");

// An extended call declares the full record size in the base header. The
// pointer a backend receives names the first member, so casting back to the
// enclosing record is valid once the declared size covers it.
inline TxRecordStatus tx_submit_status(const ellm_submit_desc *desc) noexcept {
  if (desc == nullptr ||
      desc->header.struct_size <
          static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc))) {
    return TxRecordStatus::absent;
  }
  const auto *tx = reinterpret_cast<const ellm_tx_submit_desc *>(desc);
  if (tx->tag != ELLM_TX_SUBMIT || tx->reserved != 0 ||
      tx->outcome_out == nullptr) {
    return TxRecordStatus::invalid;
  }
  return TxRecordStatus::present;
}

inline TxRecordStatus tx_teardown_status(const ellm_drain_desc *desc) noexcept {
  if (desc == nullptr ||
      desc->header.struct_size <
          static_cast<std::uint32_t>(sizeof(ellm_tx_teardown_desc))) {
    return TxRecordStatus::absent;
  }
  const auto *tx = reinterpret_cast<const ellm_tx_teardown_desc *>(desc);
  if (tx->tag != ELLM_TX_TEARDOWN || tx->reserved != 0 ||
      tx->destroyed_out == nullptr) {
    return TxRecordStatus::invalid;
  }
  return TxRecordStatus::present;
}

inline const ellm_tx_submit_desc *
tx_submit_of(const ellm_submit_desc *desc) noexcept {
  return reinterpret_cast<const ellm_tx_submit_desc *>(desc);
}

inline const ellm_tx_teardown_desc *
tx_teardown_of(const ellm_drain_desc *desc) noexcept {
  return reinterpret_cast<const ellm_tx_teardown_desc *>(desc);
}

// A string returned by read_whole_file is pre-sized to the exact file length;
// the standard library may still round the allocation's capacity (plus its
// terminator) beyond the logical size. A load quote reserves this slack per
// staged input so the quoted temporary peak covers the real backing storage.
inline constexpr std::uint64_t kReadBufferCapacitySlack = 64;

// Reads a whole regular file into memory with a bounded, pre-sized read: the
// length is known before allocation, no growth factor applies, and a short or
// failed read reports an error instead of returning a truncated buffer.
inline Result<std::string> read_whole_file(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    return fail<std::string>(
        Error(StatusCode::io_error, "cannot open " + path));
  }
  const std::streampos end = input.tellg();
  if (end < 0) {
    return fail<std::string>(
        Error(StatusCode::io_error, "cannot stat " + path));
  }
  const auto size = static_cast<std::uint64_t>(end);
  if (size > static_cast<std::uint64_t>(
                 std::numeric_limits<std::streamsize>::max()) ||
      size >
          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    return fail<std::string>(
        Error(StatusCode::resource_exhausted, "file too large " + path));
  }
  input.seekg(0, std::ios::beg);
  if (!input) {
    return fail<std::string>(
        Error(StatusCode::io_error, "cannot seek " + path));
  }
  try {
    std::string bytes(static_cast<std::size_t>(size), '\0');
    if (size != 0) {
      input.read(bytes.data(), static_cast<std::streamsize>(size));
      if (input.gcount() != static_cast<std::streamsize>(size)) {
        return fail<std::string>(
            Error(StatusCode::io_error, "cannot read " + path));
      }
    }
    return ok(std::move(bytes));
  } catch (const std::bad_alloc &) {
    return fail<std::string>(
        Error(StatusCode::resource_exhausted, "cannot read " + path));
  } catch (const std::length_error &) {
    return fail<std::string>(
        Error(StatusCode::resource_exhausted, "cannot read " + path));
  }
}

// Returns the byte size of a regular file without materializing its contents,
// so a load quote can account for simultaneous staging inputs.
inline Result<std::uint64_t> file_size(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    return fail<std::uint64_t>(
        Error(StatusCode::io_error, "cannot open " + path));
  }
  const std::streampos size = input.tellg();
  if (size < 0) {
    return fail<std::uint64_t>(
        Error(StatusCode::io_error, "cannot stat " + path));
  }
  return ok(static_cast<std::uint64_t>(size));
}

} // namespace edgellm::backend
