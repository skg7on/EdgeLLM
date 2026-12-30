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
  ELLM_FEATURE_PREFIX_SHARING = 1u << 6,
  ELLM_FEATURE_COPY = 1u << 7,
  ELLM_FEATURE_ROLLBACK = 1u << 8,
  // Extends the existing submit and drain operations with the sized
  // transaction records below. It adds no dispatch-table slot, so a table
  // advertises it in `provided_features` only when it accepts the extended
  // descriptors.
  ELLM_FEATURE_TRANSACTION = 1u << 9,
  // Extends the existing telemetry operation with the sized memory-report
  // queries below (load quote, ordered allocation changes and samples). It
  // reuses the telemetry slot without changing any existing record or offset.
  ELLM_FEATURE_MEMORY_REPORT = 1u << 10
};

// Element dtypes advertised by a model profile. A value the core does not
// recognize is not silently treated as FP32 or dequantized.
enum {
  ELLM_DTYPE_UNSPECIFIED = 0,
  ELLM_DTYPE_F32 = 1,
  ELLM_DTYPE_F16 = 2,
  ELLM_DTYPE_BF16 = 3,
  ELLM_DTYPE_Q4_AFFINE = 4
};

// Physical state layout advertised by a model profile. Dense, paged and
// opaque layouts are distinct negotiated capabilities.
enum {
  ELLM_LAYOUT_UNSPECIFIED = 0,
  ELLM_LAYOUT_DENSE = 1,
  ELLM_LAYOUT_PAGED = 2,
  ELLM_LAYOUT_OPAQUE = 3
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

// ---------------------------------------------------------------------------
// M2.02 draft dispatch table. ABI 1.1; every structure is header-first and
// every output pointer is caller-provided. M6 freezes the public offsets.
// ---------------------------------------------------------------------------

// One selectable execution profile. `caps` carries its own header and must be
// validated too. `exact_batch`/`exact_query` pin a fixed shape; zero means
// "any value up to the caps ceiling". `vocab_size` is the model vocabulary the
// backend will emit for this row and must be positive; a result selection is
// validated against it. These two trailing fields are the 1.1 draft extension
// before the M6 freeze.
typedef struct ellm_profile_row {
  ellm_header header;
  ellm_model_caps caps;
  uint32_t exact_batch;
  uint32_t exact_query;
  uint32_t vocab_size;
  uint32_t reserved;
} ellm_profile_row;

typedef struct ellm_open_device_desc {
  ellm_header header;
  uint32_t device_ordinal;
  uint32_t reserved;
  ellm_handle *device_out;
} ellm_open_device_desc;

typedef struct ellm_probe_desc {
  ellm_header header;
  ellm_handle device;
  ellm_model_caps *profiles; /* capacity rows */
  uint64_t capacity;
  uint64_t *count_out; /* required count; > capacity => resource_exhausted */
} ellm_probe_desc;

// A sized model reference. Paths are byte views, not NUL-terminated strings.
typedef struct ellm_model_source {
  ellm_header header;
  const char *manifest_path;
  uint64_t manifest_path_size;
  const char *fixture_path;
  uint64_t fixture_path_size;
} ellm_model_source;

typedef struct ellm_load_model_desc {
  ellm_header header;
  ellm_handle device;
  const ellm_model_source *source;
  ellm_handle *model_out;
} ellm_load_model_desc;

typedef struct ellm_model_caps_desc {
  ellm_header header;
  ellm_handle model;
  ellm_profile_row *profiles; /* capacity rows */
  uint64_t capacity;
  uint64_t *count_out;
} ellm_model_caps_desc;

typedef struct ellm_create_sequence_desc {
  ellm_header header;
  ellm_handle model;
  const ellm_profile_row *profile;
  ellm_handle *sequence_out;
} ellm_create_sequence_desc;

typedef struct ellm_reserve_desc {
  ellm_header header;
  ellm_handle model;
  const ellm_batch_desc *batch;
  const ellm_memory_estimate *estimate;
  ellm_handle *reservation_out;
} ellm_reserve_desc;

typedef struct ellm_read_result_desc {
  ellm_header header;
  ellm_handle result;
  ellm_result_desc *items_out;
} ellm_read_result_desc;

// Reads one selected range. Exactly one of `logits`/`tokens` is used, chosen
// by `selection_mode`; `capacity` is in elements and `written_out` reports the
// count actually copied.
typedef struct ellm_read_selection_desc {
  ellm_header header;
  ellm_handle result;
  uint32_t selection_mode;
  uint32_t reserved;
  ellm_range range;
  float *logits;
  int32_t *tokens;
  uint64_t capacity;
  uint64_t *written_out;
} ellm_read_selection_desc;

typedef struct ellm_telemetry {
  ellm_header header;
  uint64_t live_devices;
  uint64_t live_models;
  uint64_t live_sequences;
  uint64_t live_reservations;
  uint64_t live_plans;
  uint64_t live_events;
  uint64_t live_results;
  uint64_t resident_bytes;
  uint64_t peak_bytes;
} ellm_telemetry;

typedef struct ellm_telemetry_desc {
  ellm_header header;
  ellm_handle device;
  ellm_telemetry *telemetry_out;
} ellm_telemetry_desc;

typedef struct ellm_drain_desc {
  ellm_header header;
  ellm_handle device;
  uint64_t timeout_ns;
} ellm_drain_desc;

// ---------------------------------------------------------------------------
// ELLM_FEATURE_TRANSACTION extension records. These extend the existing
// `submit` and `drain` operations without adding a dispatch-table slot. A
// caller passes the address of the first member (`base`) and declares the
// full record size in `base.header.struct_size`. A backend validates the size,
// the tag, the reserved word and every output pointer before reading the
// extension, so an unextended caller can never be mistaken for an extended
// one.
// ---------------------------------------------------------------------------

enum { ELLM_TX_SUBMIT = 1, ELLM_TX_TEARDOWN = 2 };

// Outcome reported by an extended submit. `ELLM_TX_UNPROVEN` is the safe
// default: a backend that never writes the output leaves the caller unable to
// roll back. `ELLM_TX_NO_WORK` proves that no physical work was transferred.
enum { ELLM_TX_UNPROVEN = 0, ELLM_TX_NO_WORK = 1, ELLM_TX_ACCEPTED = 2 };

// Extended submit. `candidate` must be an empty, distinct sequence of the same
// model that receives the new dense state; the plan's source sequence is never
// mutated. `outcome_out` must be non-null and is written with one of the
// `ELLM_TX_*` outcome values.
typedef struct ellm_tx_submit_desc {
  ellm_submit_desc base;
  uint32_t tag;          /* ELLM_TX_SUBMIT */
  uint32_t reserved;     /* zero */
  ellm_handle candidate; /* empty, distinct, same model */
  uint32_t *outcome_out; /* ELLM_TX_UNPROVEN by default */
} ellm_tx_submit_desc;

// Extended drain. A plain `ellm_drain_desc` stays nondestructive. The explicit
// teardown request reports in `destroyed_out` when the context destruction is
// proven; a backend must not report it for an ordinary drain.
typedef struct ellm_tx_teardown_desc {
  ellm_drain_desc base;
  uint32_t tag;            /* ELLM_TX_TEARDOWN */
  uint32_t reserved;       /* zero */
  uint32_t *destroyed_out; /* zero until destruction is proven */
} ellm_tx_teardown_desc;

// ---------------------------------------------------------------------------
// ELLM_FEATURE_MEMORY_REPORT extension. Reuses the existing telemetry dispatch
// slot: the caller passes the address of `base` (an ellm_telemetry_desc) and
// declares the full ellm_memory_report_desc size in base.header.struct_size.
// A legacy telemetry call declares only sizeof(ellm_telemetry_desc) and keeps
// the ordinary telemetry operation. A declared size between the two is a
// malformed partial extension and is rejected.
// ---------------------------------------------------------------------------

// Memory-report query kinds carried in `ellm_memory_report_desc.tag`.
enum {
  ELLM_MEMORY_REPORT_QUOTE_LOAD = 1,
  ELLM_MEMORY_REPORT_CHANGES = 2,
  ELLM_MEMORY_REPORT_SAMPLE = 3
};

// Ordered change-record kinds reported by the `changes` query.
enum {
  ELLM_MEMORY_CHANGE_ALLOCATION = 1,
  ELLM_MEMORY_CHANGE_ALIAS = 2,
  ELLM_MEMORY_CHANGE_RETAIN = 3,
  ELLM_MEMORY_CHANGE_RETIRE = 4,
  ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE = 5
};

// Allocation classes shared with the core ledger (W/K/X/H/A).
enum {
  ELLM_MEMORY_CLASS_WEIGHTS = 0,
  ELLM_MEMORY_CLASS_KV = 1,
  ELLM_MEMORY_CLASS_EXECUTION = 2,
  ELLM_MEMORY_CLASS_HOST = 3,
  ELLM_MEMORY_CLASS_ALLOCATOR_RETAINED = 4
};

// Availability bits for ellm_memory_sample. An unavailable observation keeps
// its flag clear and its value zero and is never fabricated from an aggregate
// counter.
enum {
  ELLM_MEMORY_SAMPLE_ACTIVE = 1u << 0,
  ELLM_MEMORY_SAMPLE_CACHE = 1u << 1,
  ELLM_MEMORY_SAMPLE_PEAK = 1u << 2,
  ELLM_MEMORY_SAMPLE_OWNED_DEVICE = 1u << 3,
  ELLM_MEMORY_SAMPLE_RETAINED = 1u << 4,
  ELLM_MEMORY_SAMPLE_RESERVED_ENVELOPE = 1u << 5,
  ELLM_MEMORY_SAMPLE_PROCESS_FOOTPRINT = 1u << 6,
  ELLM_MEMORY_SAMPLE_PRESSURE = 1u << 7,
  ELLM_MEMORY_SAMPLE_SWAP = 1u << 8
};

// One ordered allocation-lifecycle fact. `serial` is strictly increasing per
// device lifetime. The backing identity `(domain, arena, index, generation)`
// names the physical storage so aliases and mapped slices share one charge;
// `subject` is the handle that owned the action and `subject_serial` its load
// or step serial. `reserved` must be zero.
typedef struct ellm_memory_change {
  uint64_t serial;
  uint64_t device_lifetime;
  ellm_handle subject;
  uint64_t subject_serial;
  uint64_t domain;
  uint64_t arena;
  uint64_t index;
  uint64_t generation;
  uint64_t capacity_bytes;
  uint32_t kind;
  uint32_t class_id;
  uint32_t reserved;
} ellm_memory_change;

// One observation sample with per-reading availability. Unavailable values are
// zero and their availability bits are clear.
typedef struct ellm_memory_sample {
  ellm_header header;
  uint64_t device_lifetime;
  uint64_t serial;
  uint32_t available;
  uint32_t pressure_level;
  uint64_t active_bytes;
  uint64_t cache_bytes;
  uint64_t peak_bytes;
  uint64_t owned_device_bytes;
  uint64_t retained_bytes;
  uint64_t reserved_bytes;
  uint64_t process_footprint_bytes;
  uint64_t swap_bytes;
} ellm_memory_sample;

typedef struct ellm_memory_report_desc {
  ellm_telemetry_desc base;
  uint32_t tag;                       /* ELLM_MEMORY_REPORT_* */
  uint32_t reserved;                  /* zero */
  const ellm_model_source *source;    /* quote_load input */
  ellm_memory_estimate *estimate_out; /* quote_load output */
  uint64_t acknowledged_serial;       /* changes input */
  ellm_memory_change *changes;        /* changes output buffer */
  uint64_t change_capacity;           /* changes output capacity */
  uint64_t *change_count_out;         /* changes output count */
  ellm_memory_sample *sample_out;     /* sample output */
} ellm_memory_report_desc;

// Optional extension descriptors. Their dispatch slots are present only when
// the corresponding feature bit is advertised and lies inside struct_size.
typedef struct ellm_snapshot_desc {
  ellm_header header;
  ellm_handle sequence;
  ellm_handle *snapshot_out;
} ellm_snapshot_desc;

typedef struct ellm_share_desc {
  ellm_header header;
  ellm_handle snapshot;
  uint64_t token_count;
  ellm_handle *sequence_out;
} ellm_share_desc;

typedef struct ellm_copy_desc {
  ellm_header header;
  ellm_handle source;
  ellm_handle *copy_out;
} ellm_copy_desc;

typedef struct ellm_rollback_desc {
  ellm_header header;
  ellm_handle sequence;
  uint64_t committed_kv;
} ellm_rollback_desc;

typedef struct ellm_device_sampling_desc {
  ellm_header header;
  ellm_handle model;
  ellm_handle *sampler_out;
} ellm_device_sampling_desc;

// The complete backend dispatch table. Each entry returns `ellm_status` and
// takes a pointer to a const, header-first operation descriptor. The first
// fifteen slots are required; the trailing optional slots are present only
// within `header.struct_size` and only when their feature bit is advertised.
typedef struct ellm_backend_api {
  ellm_header header;
  uint32_t provided_features;
  uint32_t reserved;
  ellm_status (*open_device)(const ellm_open_device_desc *);
  ellm_status (*probe)(const ellm_probe_desc *);
  ellm_status (*load_model)(const ellm_load_model_desc *);
  ellm_status (*model_caps)(const ellm_model_caps_desc *);
  ellm_status (*create_sequence)(const ellm_create_sequence_desc *);
  ellm_status (*reserve)(const ellm_reserve_desc *);
  ellm_status (*estimate)(const ellm_estimate_desc *);
  ellm_status (*prepare)(const ellm_prepare_desc *);
  ellm_status (*submit)(const ellm_submit_desc *);
  ellm_status (*poll)(const ellm_poll_desc *);
  ellm_status (*read_result)(const ellm_read_result_desc *);
  ellm_status (*read_selection)(const ellm_read_selection_desc *);
  ellm_status (*release)(const ellm_release_desc *);
  ellm_status (*telemetry)(const ellm_telemetry_desc *);
  ellm_status (*drain)(const ellm_drain_desc *);
  /* optional trailing slots; present only within header.struct_size */
  ellm_status (*snapshot)(const ellm_snapshot_desc *);
  ellm_status (*share)(const ellm_share_desc *);
  ellm_status (*copy)(const ellm_copy_desc *);
  ellm_status (*rollback)(const ellm_rollback_desc *);
  ellm_status (*device_sampling)(const ellm_device_sampling_desc *);
} ellm_backend_api;

// Byte size of the required prefix, measured to the first optional slot. A
// table whose header reports less than this is truncated and must be rejected.
#define ELLM_BACKEND_API_V1_REQUIRED_SIZE                                      \
  ((uint32_t)offsetof(ellm_backend_api, snapshot))

// Initializer for the leading header of any versioned structure. Remaining
// members must be zero-initialized by the caller.
#define ELLM_ABI_HEADER_INIT(type) {ELLM_ABI_VERSION, (uint32_t)sizeof(type)}

#ifdef __cplusplus
} // extern "C"
#endif

#endif // EDGELLM_BACKEND_ABI_H_
