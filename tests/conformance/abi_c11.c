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

// T-M0-01: the backend ABI header must compile as strict C11 and expose a
// stable, fixed-width layout on ARM64.

#include <stddef.h>
#include <stdint.h>

#include <edgellm/backend/abi.h>

_Static_assert(ELLM_ABI_VERSION == ((uint32_t)0x00010001u),
               "unexpected ABI version");
_Static_assert(sizeof(ellm_header) == 8, "ellm_header layout");
_Static_assert(sizeof(ellm_request_key) == 8, "ellm_request_key layout");
_Static_assert(sizeof(ellm_range) == 16, "ellm_range layout");
_Static_assert(sizeof(ellm_model_caps) == 48, "ellm_model_caps layout");
_Static_assert(sizeof(ellm_batch_item) == 104, "ellm_batch_item layout");
_Static_assert(sizeof(ellm_batch_desc) == 104, "ellm_batch_desc layout");
_Static_assert(sizeof(ellm_memory_estimate) == 40,
               "ellm_memory_estimate layout");
_Static_assert(sizeof(ellm_completion) == 24, "ellm_completion layout");
_Static_assert(offsetof(ellm_model_caps, header) == 0, "header must be first");
_Static_assert(offsetof(ellm_batch_item, request) == 0,
               "request must be first");
_Static_assert(offsetof(ellm_batch_desc, header) == 0, "header must be first");

#if defined(EDGELLM_M2_ABI_TABLE)
// T-M2-02.abi_c11: the complete draft dispatch table keeps the same fixed,
// header-first LP64 layout. These asserts are compiled only for the M2 target;
// the M0 smoke build above stays byte-identical.

_Static_assert(ELLM_DTYPE_Q4_AFFINE == 4, "dtype constants shifted");
_Static_assert(ELLM_LAYOUT_OPAQUE == 3, "layout constants shifted");
_Static_assert((uint32_t)ELLM_FEATURE_COPY == (1u << 7), "copy feature bit");
_Static_assert((uint32_t)ELLM_FEATURE_ROLLBACK == (1u << 8),
               "rollback feature bit");
_Static_assert((uint32_t)ELLM_FEATURE_TRANSACTION == (1u << 9),
               "transaction feature bit");
_Static_assert((uint32_t)ELLM_TX_SUBMIT == 1, "tx submit tag");
_Static_assert((uint32_t)ELLM_TX_TEARDOWN == 2, "tx teardown tag");
_Static_assert((uint32_t)ELLM_TX_UNPROVEN == 0, "tx unproven outcome");
_Static_assert((uint32_t)ELLM_TX_NO_WORK == 1, "tx no-work outcome");
_Static_assert((uint32_t)ELLM_TX_ACCEPTED == 2, "tx accepted outcome");
_Static_assert(sizeof(ellm_tx_submit_desc) == 48, "ellm_tx_submit_desc layout");
_Static_assert(sizeof(ellm_tx_teardown_desc) == 40,
               "ellm_tx_teardown_desc layout");
_Static_assert((uint32_t)ELLM_FEATURE_MEMORY_REPORT == (1u << 10),
               "memory report feature bit");
_Static_assert((uint32_t)ELLM_MEMORY_REPORT_QUOTE_LOAD == 1, "quote load tag");
_Static_assert((uint32_t)ELLM_MEMORY_REPORT_CHANGES == 2, "changes tag");
_Static_assert((uint32_t)ELLM_MEMORY_REPORT_SAMPLE == 3, "sample tag");
_Static_assert((uint32_t)ELLM_MEMORY_CHANGE_ALLOCATION == 1, "allocation kind");
_Static_assert((uint32_t)ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE == 5,
               "physical release kind");
_Static_assert((uint32_t)ELLM_MEMORY_CLASS_ALLOCATOR_RETAINED == 4,
               "allocator retained class");
_Static_assert(sizeof(ellm_memory_change) == 88, "ellm_memory_change layout");
_Static_assert(offsetof(ellm_memory_change, serial) == 0, "change serial");
_Static_assert(offsetof(ellm_memory_change, device_lifetime) == 8,
               "change device lifetime");
_Static_assert(offsetof(ellm_memory_change, subject) == 16, "change subject");
_Static_assert(offsetof(ellm_memory_change, subject_serial) == 24,
               "change subject serial");
_Static_assert(offsetof(ellm_memory_change, generation) == 56,
               "change generation");
_Static_assert(offsetof(ellm_memory_change, capacity_bytes) == 64,
               "change capacity");
_Static_assert(offsetof(ellm_memory_change, kind) == 72, "change kind");
_Static_assert(offsetof(ellm_memory_change, reserved) == 80, "change reserved");
_Static_assert(sizeof(ellm_memory_sample) == 96, "ellm_memory_sample layout");
_Static_assert(offsetof(ellm_memory_sample, available) == 24,
               "sample available offset");
_Static_assert(sizeof(ellm_memory_report_desc) == 88,
               "ellm_memory_report_desc layout");
_Static_assert(offsetof(ellm_memory_report_desc, base) == 0,
               "memory report base must be first");
_Static_assert(offsetof(ellm_memory_report_desc, tag) == 24,
               "memory report tag offset");
_Static_assert(offsetof(ellm_memory_report_desc, reserved) == 28,
               "memory report reserved offset");
_Static_assert(offsetof(ellm_memory_report_desc, source) == 32,
               "memory report source offset");
_Static_assert(offsetof(ellm_memory_report_desc, estimate_out) == 40,
               "memory report estimate offset");
_Static_assert(offsetof(ellm_memory_report_desc, acknowledged_serial) == 48,
               "memory report acknowledged offset");
_Static_assert(offsetof(ellm_memory_report_desc, changes) == 56,
               "memory report changes offset");
_Static_assert(offsetof(ellm_memory_report_desc, change_capacity) == 64,
               "memory report capacity offset");
_Static_assert(offsetof(ellm_memory_report_desc, change_count_out) == 72,
               "memory report count offset");
_Static_assert(offsetof(ellm_memory_report_desc, sample_out) == 80,
               "memory report sample offset");
_Static_assert(offsetof(ellm_tx_submit_desc, base) == 0,
               "tx submit base must be first");
_Static_assert(offsetof(ellm_tx_submit_desc, tag) == 24,
               "tx submit tag offset");
_Static_assert(offsetof(ellm_tx_submit_desc, reserved) == 28,
               "tx submit reserved offset");
_Static_assert(offsetof(ellm_tx_submit_desc, candidate) == 32,
               "tx submit candidate offset");
_Static_assert(offsetof(ellm_tx_submit_desc, outcome_out) == 40,
               "tx submit outcome offset");
_Static_assert(offsetof(ellm_tx_teardown_desc, base) == 0,
               "tx teardown base must be first");
_Static_assert(offsetof(ellm_tx_teardown_desc, tag) == 24,
               "tx teardown tag offset");
_Static_assert(offsetof(ellm_tx_teardown_desc, destroyed_out) == 32,
               "tx teardown destroyed offset");

_Static_assert(sizeof(ellm_profile_row) == 72, "ellm_profile_row layout");
_Static_assert(sizeof(ellm_open_device_desc) == 24,
               "ellm_open_device_desc layout");
_Static_assert(sizeof(ellm_probe_desc) == 40, "ellm_probe_desc layout");
_Static_assert(sizeof(ellm_model_source) == 40, "ellm_model_source layout");
_Static_assert(sizeof(ellm_load_model_desc) == 32,
               "ellm_load_model_desc layout");
_Static_assert(sizeof(ellm_model_caps_desc) == 40,
               "ellm_model_caps_desc layout");
_Static_assert(sizeof(ellm_create_sequence_desc) == 32,
               "ellm_create_sequence_desc layout");
_Static_assert(sizeof(ellm_reserve_desc) == 40, "ellm_reserve_desc layout");
_Static_assert(sizeof(ellm_read_result_desc) == 24,
               "ellm_read_result_desc layout");
_Static_assert(sizeof(ellm_read_selection_desc) == 72,
               "ellm_read_selection_desc layout");
_Static_assert(sizeof(ellm_telemetry) == 80, "ellm_telemetry layout");
_Static_assert(sizeof(ellm_telemetry_desc) == 24, "ellm_telemetry_desc layout");
_Static_assert(sizeof(ellm_drain_desc) == 24, "ellm_drain_desc layout");
_Static_assert(sizeof(ellm_snapshot_desc) == 24, "ellm_snapshot_desc layout");
_Static_assert(sizeof(ellm_share_desc) == 32, "ellm_share_desc layout");
_Static_assert(sizeof(ellm_copy_desc) == 24, "ellm_copy_desc layout");
_Static_assert(sizeof(ellm_rollback_desc) == 24, "ellm_rollback_desc layout");
_Static_assert(sizeof(ellm_device_sampling_desc) == 24,
               "ellm_device_sampling_desc layout");
_Static_assert(sizeof(ellm_backend_api) == 176, "ellm_backend_api layout");
_Static_assert(ELLM_BACKEND_API_V1_REQUIRED_SIZE == 136,
               "required dispatch prefix size");

_Static_assert(offsetof(ellm_profile_row, header) == 0,
               "profile row header must be first");
_Static_assert(offsetof(ellm_profile_row, caps) == 8, "profile caps offset");
_Static_assert(offsetof(ellm_profile_row, exact_batch) == 56,
               "exact batch offset");
_Static_assert(offsetof(ellm_profile_row, exact_query) == 60,
               "exact query offset");
_Static_assert(offsetof(ellm_profile_row, vocab_size) == 64,
               "vocab size offset");
_Static_assert(offsetof(ellm_profile_row, reserved) == 68,
               "profile row reserved offset");
_Static_assert(offsetof(ellm_backend_api, header) == 0,
               "table header must be first");
_Static_assert(offsetof(ellm_backend_api, provided_features) == 8,
               "provided features offset");
_Static_assert(offsetof(ellm_backend_api, open_device) == 16,
               "open_device offset");
_Static_assert(offsetof(ellm_backend_api, probe) == 24, "probe offset");
_Static_assert(offsetof(ellm_backend_api, drain) == 128, "drain offset");
_Static_assert(offsetof(ellm_backend_api, snapshot) ==
                   ELLM_BACKEND_API_V1_REQUIRED_SIZE,
               "required prefix ends at the first optional slot");
_Static_assert(offsetof(ellm_backend_api, device_sampling) == 168,
               "last optional slot offset");

#define ELLM_DEFINE_CALLBACK(name, descriptor_type)                            \
  static ellm_status name(const descriptor_type *desc) {                       \
    return desc == NULL ? ELLM_STATUS_INVALID_ARGUMENT : ELLM_STATUS_OK;       \
  }

ELLM_DEFINE_CALLBACK(cb_open_device, ellm_open_device_desc)
ELLM_DEFINE_CALLBACK(cb_probe, ellm_probe_desc)
ELLM_DEFINE_CALLBACK(cb_load_model, ellm_load_model_desc)
ELLM_DEFINE_CALLBACK(cb_model_caps, ellm_model_caps_desc)
ELLM_DEFINE_CALLBACK(cb_create_sequence, ellm_create_sequence_desc)
ELLM_DEFINE_CALLBACK(cb_reserve, ellm_reserve_desc)
ELLM_DEFINE_CALLBACK(cb_estimate, ellm_estimate_desc)
ELLM_DEFINE_CALLBACK(cb_prepare, ellm_prepare_desc)
ELLM_DEFINE_CALLBACK(cb_submit, ellm_submit_desc)
ELLM_DEFINE_CALLBACK(cb_poll, ellm_poll_desc)
ELLM_DEFINE_CALLBACK(cb_read_result, ellm_read_result_desc)
ELLM_DEFINE_CALLBACK(cb_read_selection, ellm_read_selection_desc)
ELLM_DEFINE_CALLBACK(cb_release, ellm_release_desc)
ELLM_DEFINE_CALLBACK(cb_telemetry, ellm_telemetry_desc)
ELLM_DEFINE_CALLBACK(cb_drain, ellm_drain_desc)

#undef ELLM_DEFINE_CALLBACK
#endif /* EDGELLM_M2_ABI_TABLE */

int main(void) {
  ellm_header header = ELLM_ABI_HEADER_INIT(ellm_header);
  ellm_batch_desc batch = {0};
  ellm_memory_estimate estimate = {0};
  ellm_completion completion = {0};

  batch.header.abi_version = ELLM_ABI_VERSION;
  batch.header.struct_size = (uint32_t)sizeof(batch);
  estimate.header.abi_version = ELLM_ABI_VERSION;
  estimate.header.struct_size = (uint32_t)sizeof(estimate);
  completion.header.abi_version = ELLM_ABI_VERSION;
  completion.header.struct_size = (uint32_t)sizeof(completion);

  if (header.abi_version != ELLM_ABI_VERSION) {
    return 1;
  }
  if (header.struct_size != (uint32_t)sizeof(header)) {
    return 7;
  }
  if (batch.header.abi_version != ELLM_ABI_VERSION) {
    return 1;
  }
  if (batch.header.struct_size != (uint32_t)sizeof(batch)) {
    return 2;
  }
  if (estimate.header.struct_size != (uint32_t)sizeof(estimate)) {
    return 3;
  }
  if (completion.header.struct_size != (uint32_t)sizeof(completion)) {
    return 4;
  }
  if (completion.completion_state != ELLM_COMPLETION_PENDING) {
    return 5;
  }
  if (ELLM_STATUS_OK != 0 || ELLM_STATUS_DEVICE_LOST >= 0) {
    return 6;
  }

#if defined(EDGELLM_M2_ABI_TABLE)
  ellm_backend_api table = {0};
  table.header.abi_version = ELLM_ABI_VERSION;
  table.header.struct_size = (uint32_t)sizeof(table);
  table.provided_features = 0;
  table.open_device = cb_open_device;
  table.probe = cb_probe;
  table.load_model = cb_load_model;
  table.model_caps = cb_model_caps;
  table.create_sequence = cb_create_sequence;
  table.reserve = cb_reserve;
  table.estimate = cb_estimate;
  table.prepare = cb_prepare;
  table.submit = cb_submit;
  table.poll = cb_poll;
  table.read_result = cb_read_result;
  table.read_selection = cb_read_selection;
  table.release = cb_release;
  table.telemetry = cb_telemetry;
  table.drain = cb_drain;

  if (ellm_check_header(&table.header, ELLM_BACKEND_API_V1_REQUIRED_SIZE) !=
      ELLM_STATUS_OK) {
    return 21;
  }
  if (table.snapshot != NULL || table.device_sampling != NULL) {
    return 22;
  }

  ellm_open_device_desc open_device = {0};
  if (table.open_device(&open_device) != ELLM_STATUS_OK) {
    return 23;
  }
  ellm_probe_desc probe = {0};
  if (table.probe(&probe) != ELLM_STATUS_OK) {
    return 24;
  }
  ellm_load_model_desc load_model = {0};
  if (table.load_model(&load_model) != ELLM_STATUS_OK) {
    return 25;
  }
  ellm_model_caps_desc model_caps = {0};
  if (table.model_caps(&model_caps) != ELLM_STATUS_OK) {
    return 26;
  }
  ellm_create_sequence_desc create_sequence = {0};
  if (table.create_sequence(&create_sequence) != ELLM_STATUS_OK) {
    return 27;
  }
  ellm_reserve_desc reserve = {0};
  if (table.reserve(&reserve) != ELLM_STATUS_OK) {
    return 28;
  }
  ellm_estimate_desc estimate_desc = {0};
  if (table.estimate(&estimate_desc) != ELLM_STATUS_OK) {
    return 29;
  }
  ellm_prepare_desc prepare = {0};
  if (table.prepare(&prepare) != ELLM_STATUS_OK) {
    return 30;
  }
  ellm_submit_desc submit = {0};
  if (table.submit(&submit) != ELLM_STATUS_OK) {
    return 31;
  }
  ellm_poll_desc poll = {0};
  if (table.poll(&poll) != ELLM_STATUS_OK) {
    return 32;
  }
  ellm_read_result_desc read_result = {0};
  if (table.read_result(&read_result) != ELLM_STATUS_OK) {
    return 33;
  }
  ellm_read_selection_desc read_selection = {0};
  if (table.read_selection(&read_selection) != ELLM_STATUS_OK) {
    return 34;
  }
  ellm_release_desc release = {0};
  if (table.release(&release) != ELLM_STATUS_OK) {
    return 35;
  }
  ellm_telemetry_desc telemetry = {0};
  if (table.telemetry(&telemetry) != ELLM_STATUS_OK) {
    return 36;
  }
  ellm_drain_desc drain = {0};
  if (table.drain(&drain) != ELLM_STATUS_OK) {
    return 37;
  }
  if (table.open_device(NULL) != ELLM_STATUS_INVALID_ARGUMENT) {
    return 38;
  }

  /* The transaction extension passes the base member's address, declares the
     full record size, defaults its outputs to zero and is rejected when the
     declared size is truncated to the base record. */
  {
    ellm_tx_submit_desc submit_tx = {0};
    submit_tx.base.header.abi_version = ELLM_ABI_VERSION;
    submit_tx.base.header.struct_size = (uint32_t)sizeof(ellm_tx_submit_desc);
    submit_tx.tag = ELLM_TX_SUBMIT;
    if ((void *)&submit_tx != (void *)&submit_tx.base) {
      return 40;
    }
    if (submit_tx.outcome_out != NULL ||
        submit_tx.candidate != ELLM_HANDLE_INVALID) {
      return 41;
    }
    if (ellm_check_header(&submit_tx.base.header,
                          (uint32_t)sizeof(ellm_tx_submit_desc)) !=
        ELLM_STATUS_OK) {
      return 42;
    }
    submit_tx.base.header.struct_size = (uint32_t)sizeof(ellm_submit_desc);
    if (ellm_check_header(&submit_tx.base.header,
                          (uint32_t)sizeof(ellm_tx_submit_desc)) !=
        ELLM_STATUS_ABI_MISMATCH) {
      return 43;
    }
    submit_tx.base.header.struct_size = (uint32_t)sizeof(ellm_tx_submit_desc);
    if (table.submit(&submit_tx.base) != ELLM_STATUS_OK) {
      return 44;
    }
  }

  {
    ellm_tx_teardown_desc teardown_tx = {0};
    teardown_tx.base.header.abi_version = ELLM_ABI_VERSION;
    teardown_tx.base.header.struct_size =
        (uint32_t)sizeof(ellm_tx_teardown_desc);
    teardown_tx.tag = ELLM_TX_TEARDOWN;
    if ((void *)&teardown_tx != (void *)&teardown_tx.base) {
      return 45;
    }
    if (teardown_tx.destroyed_out != NULL) {
      return 46;
    }
    teardown_tx.base.header.struct_size = (uint32_t)sizeof(ellm_drain_desc);
    if (ellm_check_header(&teardown_tx.base.header,
                          (uint32_t)sizeof(ellm_tx_teardown_desc)) !=
        ELLM_STATUS_ABI_MISMATCH) {
      return 47;
    }
  }

  /* No call may write outside the declared record: guard bytes around an
     extended submit stay untouched. */
  {
    struct {
      unsigned char before[8];
      ellm_tx_submit_desc record;
      unsigned char after[8];
    } guarded;
    uint32_t outcome = ELLM_TX_UNPROVEN;
    for (int i = 0; i < 8; ++i) {
      guarded.before[i] = 0xA5;
      guarded.after[i] = 0xA5;
    }
    guarded.record.base.header.abi_version = ELLM_ABI_VERSION;
    guarded.record.base.header.struct_size =
        (uint32_t)sizeof(ellm_tx_submit_desc);
    guarded.record.tag = ELLM_TX_SUBMIT;
    guarded.record.outcome_out = &outcome;
    if (table.submit(&guarded.record.base) != ELLM_STATUS_OK) {
      return 48;
    }
    for (int i = 0; i < 8; ++i) {
      if (guarded.before[i] != 0xA5 || guarded.after[i] != 0xA5) {
        return 49;
      }
    }
  }
#endif /* EDGELLM_M2_ABI_TABLE */

  return 0;
}
