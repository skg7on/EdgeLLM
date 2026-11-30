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

// Draft backend ABI for EdgeLLM.
//
// This header is the C boundary between the portable core and every backend.
// It must compile as strict C11, contain fixed-width types only, and never
// expose C++ STL objects, exceptions, RTTI, or compiler-specific packing.
// The layout is versioned; M0.06 locks the complete descriptor set and M6
// freezes the public v1 ABI.

#ifndef EDGELLM_BACKEND_ABI_H_
#define EDGELLM_BACKEND_ABI_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ELLM_ABI_MAJOR 1u
#define ELLM_ABI_MINOR 0u
#define ELLM_ABI_VERSION                                                       \
  ((uint32_t)((((uint32_t)(ELLM_ABI_MAJOR)) << 16) |                           \
              (uint32_t)(ELLM_ABI_MINOR)))

// Fixed-width status values. Negative values are failures; zero is success;
// positive values are non-terminal notifications such as pending or timeout.
// Poll status and completion status are deliberately distinct.
typedef int32_t ellm_status;

enum {
  ELLM_STATUS_OK = 0,
  ELLM_STATUS_PENDING = 1,
  ELLM_STATUS_TIMEOUT = 2,
  ELLM_STATUS_INVALID_ARGUMENT = -1,
  ELLM_STATUS_UNSUPPORTED_CAPABILITY = -2,
  ELLM_STATUS_RESOURCE_EXHAUSTED = -3,
  ELLM_STATUS_CANCELLED = -4,
  ELLM_STATUS_DEADLINE_EXCEEDED = -5,
  ELLM_STATUS_DEVICE_LOST = -6,
  ELLM_STATUS_INTERNAL_INVARIANT = -7,
  ELLM_STATUS_IO_ERROR = -8,
  ELLM_STATUS_ABI_MISMATCH = -9
};

// State is a tagged alternative. A backend must advertise only the modes it
// passes tests for; dense and paged state are not interchangeable mid-session.
enum {
  ELLM_STATE_MODE_UNSPECIFIED = 0,
  ELLM_STATE_MODE_DENSE = 1,
  ELLM_STATE_MODE_PAGED = 2,
  ELLM_STATE_MODE_OPAQUE = 3
};

// Emission policy carried by an immutable batch item.
enum {
  ELLM_EMIT_NONE = 0,
  ELLM_EMIT_NEXT_TOKEN = 1,
  ELLM_EMIT_GREEDY_VERIFY = 2
};

// Completion state reported by a polled event. Readiness is not success.
enum {
  ELLM_COMPLETION_PENDING = 0,
  ELLM_COMPLETION_OK = 1,
  ELLM_COMPLETION_ERROR = 2
};

typedef uint64_t ellm_handle;

// Every versioned structure starts with this header. `struct_size` is the
// caller's full structure size; a backend must reject an incompatible major
// version and must not write past the reported size.
typedef struct ellm_header {
  uint32_t abi_version;
  uint32_t struct_size;
} ellm_header;

typedef struct ellm_request_key {
  uint32_t slot;
  uint32_t generation;
} ellm_request_key;

typedef struct ellm_range {
  uint64_t offset;
  uint64_t length;
} ellm_range;

// Device/SDK capabilities intersected with the model-specific execution
// profile. Feature bits are added as separate negotiated features.
typedef struct ellm_model_caps {
  ellm_header header;
  uint32_t state_mode;
  uint32_t layout_id;
  uint32_t dtype;
  uint32_t max_batch;
  uint32_t max_context;
  uint32_t max_query;
  uint32_t page_span;
  uint32_t feature_flags;
  uint64_t device_memory_limit;
} ellm_model_caps;

// One item of an immutable execution batch. The plan owns this metadata until
// a real completion fence; no backend array appears in the core.
typedef struct ellm_batch_item {
  ellm_request_key request;
  uint64_t epoch;
  uint32_t prior_kv;
  uint32_t query_count;
  uint32_t emit_policy;
  uint32_t reserved;
  ellm_range token_range;
  ellm_range position_range;
  ellm_range page_range;
  ellm_range write_slot_range;
  ellm_handle sequence_state;
} ellm_batch_item;

// Flattened query tokens, positions, page IDs, write slots, and per-item
// metadata for one submitted execution.
typedef struct ellm_batch_desc {
  ellm_header header;
  ellm_handle model;
  uint32_t layout_id;
  uint32_t mode;
  const ellm_batch_item *items;
  uint64_t item_count;
  const int32_t *tokens;
  uint64_t token_count;
  const uint32_t *positions;
  uint64_t position_count;
  const uint32_t *page_ids;
  uint64_t page_count;
  const uint32_t *write_slots;
  uint64_t slot_count;
} ellm_batch_desc;

// Conservative incremental memory estimate for admission. A shared arena is
// charged once; logical occupancy is not charged again as bytes.
typedef struct ellm_memory_estimate {
  ellm_header header;
  uint64_t resident_delta;
  uint64_t temporary_peak;
  uint64_t slots;
  uint64_t margin;
} ellm_memory_estimate;

// Poll result. `operation_status` is meaningful only after a completed state.
typedef struct ellm_completion {
  ellm_header header;
  uint32_t completion_state;
  int32_t operation_status;
  ellm_handle result;
} ellm_completion;

// Initializer for the leading header of any versioned structure. Remaining
// members must be zero-initialized by the caller.
#define ELLM_ABI_HEADER_INIT(type) {ELLM_ABI_VERSION, (uint32_t)sizeof(type)}

#ifdef __cplusplus
} // extern "C"
#endif

#endif // EDGELLM_BACKEND_ABI_H_
