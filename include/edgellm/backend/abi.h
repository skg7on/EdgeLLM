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

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ELLM_ABI_MAJOR 1u
#define ELLM_ABI_MINOR 1u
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
  ELLM_STATUS_ABI_MISMATCH = -9,
  ELLM_STATUS_BACKPRESSURE = -10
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

// Negotiated execution features. Device/SDK capabilities intersect with the
// model-specific execution profile; a required feature that is absent fails
// closed.
enum {
  ELLM_FEATURE_DENSE = 1u << 0,
  ELLM_FEATURE_PAGED = 1u << 1,
  ELLM_FEATURE_OPAQUE = 1u << 2,
  ELLM_FEATURE_RAGGED_BATCH = 1u << 3,
  ELLM_FEATURE_SNAPSHOT = 1u << 4,
  ELLM_FEATURE_DEVICE_SAMPLING = 1u << 5,
  ELLM_FEATURE_PREFIX_SHARING = 1u << 6
};

// Result selection and state disposition. A preserved state is still valid;
// a replaced state has a new committed prefix; an invalid state must replay.
enum {
  ELLM_SELECTION_NONE = 0,
  ELLM_SELECTION_LOGITS = 1,
  ELLM_SELECTION_TOKEN = 2
};

enum {
  ELLM_STATE_PRESERVED = 0,
  ELLM_STATE_REPLACED = 1,
  ELLM_STATE_INVALID = 2
};

// Completion state reported by a polled event. Readiness is not success.
enum {
  ELLM_COMPLETION_PENDING = 0,
  ELLM_COMPLETION_OK = 1,
  ELLM_COMPLETION_ERROR = 2
};

typedef uint64_t ellm_handle;

#define ELLM_HANDLE_INVALID ((ellm_handle)0)

// Handle kinds. Zero is never a valid handle, so a zeroed descriptor cannot
// name a live object.
enum {
  ELLM_HANDLE_NONE = 0,
  ELLM_HANDLE_DEVICE = 1,
  ELLM_HANDLE_MODEL = 2,
  ELLM_HANDLE_ARENA = 3,
  ELLM_HANDLE_SEQUENCE = 4,
  ELLM_HANDLE_RESERVATION = 5,
  ELLM_HANDLE_PLAN = 6,
  ELLM_HANDLE_EVENT = 7,
  ELLM_HANDLE_RESULT = 8
};

// Layout: [kind:4][owner:8][generation:20][index:32]. The owner scopes the
// handle to one device/model/arena; the generation rejects stale handles.
#define ELLM_HANDLE_KIND_BITS 4u
#define ELLM_HANDLE_OWNER_BITS 8u
#define ELLM_HANDLE_GENERATION_BITS 20u
#define ELLM_HANDLE_INDEX_BITS 32u

static inline ellm_handle ellm_handle_make(uint32_t kind, uint32_t owner,
                                           uint32_t generation,
                                           uint32_t index) {
  if (kind == ELLM_HANDLE_NONE || kind >= (1u << ELLM_HANDLE_KIND_BITS) ||
      owner >= (1u << ELLM_HANDLE_OWNER_BITS) ||
      generation >= (1u << ELLM_HANDLE_GENERATION_BITS)) {
    return ELLM_HANDLE_INVALID;
  }
  return ((ellm_handle)kind << 60) | ((ellm_handle)owner << 52) |
         ((ellm_handle)generation << 32) | (ellm_handle)index;
}

static inline uint32_t ellm_handle_kind(ellm_handle handle) {
  return (uint32_t)((handle >> 60) & 0xfu);
}

static inline uint32_t ellm_handle_owner(ellm_handle handle) {
  return (uint32_t)((handle >> 52) & 0xffu);
}

static inline uint32_t ellm_handle_generation(ellm_handle handle) {
  return (uint32_t)((handle >> 32) & 0xfffffu);
}

static inline uint32_t ellm_handle_index(ellm_handle handle) {
  return (uint32_t)(handle & 0xffffffffu);
}

// Every versioned structure starts with this header. `struct_size` is the
// caller's full structure size; a backend must reject an incompatible major
// version and must not write past the reported size.
typedef struct ellm_header {
  uint32_t abi_version;
  uint32_t struct_size;
} ellm_header;

// Validate a versioned descriptor. The caller passes the full size it
// allocated. A newer minor version with a larger structure is accepted; a
// smaller structure or a different major version is an ABI mismatch.
static inline ellm_status ellm_check_header(const ellm_header *header,
                                            uint32_t expected_size) {
  if (header == NULL) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if ((header->abi_version >> 16) != ELLM_ABI_MAJOR) {
    return ELLM_STATUS_ABI_MISMATCH;
  }
  if (header->struct_size < expected_size) {
    return ELLM_STATUS_ABI_MISMATCH;
  }
  return ELLM_STATUS_OK;
}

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

// Typed operation descriptors. Every descriptor starts with a header and
// every output pointer is caller-allocated. These are tentative: M2 owns the
// implementation and the complete function table; M6 freezes the public v1
// offsets.
typedef struct ellm_estimate_desc {
  ellm_header header;
  ellm_handle model;
  const ellm_batch_desc *batch;
  ellm_memory_estimate *estimate_out;
} ellm_estimate_desc;

typedef struct ellm_prepare_desc {
  ellm_header header;
  ellm_handle model;
  ellm_handle reservation;
  const ellm_batch_desc *batch;
  uint64_t epoch;
  ellm_handle *plan_out;
} ellm_prepare_desc;

typedef struct ellm_submit_desc {
  ellm_header header;
  ellm_handle plan;
  ellm_handle *event_out;
} ellm_submit_desc;

typedef struct ellm_poll_desc {
  ellm_header header;
  ellm_handle event;
  uint64_t timeout_ns;
  ellm_completion *completion_out;
} ellm_poll_desc;

typedef struct ellm_result_item {
  ellm_request_key request;
  uint64_t epoch;
  uint32_t processed_count;
  uint32_t state_disposition;
  ellm_range selected;
  ellm_handle selected_data;
  uint32_t selected_count;
  uint32_t reserved;
} ellm_result_item;

typedef struct ellm_result_desc {
  ellm_header header;
  ellm_handle model;
  uint32_t selection_mode;
  uint32_t item_capacity;
  ellm_result_item *items;
  uint64_t item_count;
} ellm_result_desc;

typedef struct ellm_release_desc {
  ellm_header header;
  ellm_handle handle;
  uint32_t kind;
  uint32_t flags;
} ellm_release_desc;

// Deterministic mock event script. A pending step is observed first; a
// terminal step is repeated on later polls. The operation status is
// meaningful only when completion_state is COMPLETION_OK or ERROR.
typedef struct ellm_mock_event_step {
  uint32_t completion_state;
  int32_t operation_status;
  uint64_t delay_ns;
} ellm_mock_event_step;

typedef struct ellm_mock_event_script {
  ellm_header header;
  const ellm_mock_event_step *steps;
  uint64_t step_count;
} ellm_mock_event_script;

// Initializer for the leading header of any versioned structure. Remaining
// members must be zero-initialized by the caller.
#define ELLM_ABI_HEADER_INIT(type) {ELLM_ABI_VERSION, (uint32_t)sizeof(type)}

#ifdef __cplusplus
} // extern "C"
#endif

#endif // EDGELLM_BACKEND_ABI_H_
