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

// T-M0-06.abi_c11: the M0.06 draft descriptors compile as strict C11 and
// expose fixed, versioned layouts on LP64 ARM64.

#include <stddef.h>
#include <stdint.h>

#include <edgellm/backend/abi.h>

_Static_assert(ELLM_ABI_VERSION == ((uint32_t)0x00010001u),
               "unexpected ABI version");
_Static_assert(ELLM_STATUS_BACKPRESSURE == -10, "backpressure status");
_Static_assert(ELLM_STATUS_OK == 0, "success status");
_Static_assert(ELLM_STATUS_PENDING > 0, "pending is not a failure");
_Static_assert(ELLM_STATUS_ABI_MISMATCH < 0, "ABI mismatch is a failure");

_Static_assert(sizeof(ellm_estimate_desc) == 32, "ellm_estimate_desc layout");
_Static_assert(sizeof(ellm_prepare_desc) == 48, "ellm_prepare_desc layout");
_Static_assert(sizeof(ellm_submit_desc) == 24, "ellm_submit_desc layout");
_Static_assert(sizeof(ellm_poll_desc) == 32, "ellm_poll_desc layout");
_Static_assert(sizeof(ellm_result_item) == 56, "ellm_result_item layout");
_Static_assert(sizeof(ellm_result_desc) == 40, "ellm_result_desc layout");
_Static_assert(sizeof(ellm_release_desc) == 24, "ellm_release_desc layout");
_Static_assert(sizeof(ellm_mock_event_step) == 16,
               "ellm_mock_event_step layout");
_Static_assert(sizeof(ellm_mock_event_script) == 24,
               "ellm_mock_event_script layout");

_Static_assert(offsetof(ellm_estimate_desc, header) == 0,
               "estimate header must be first");
_Static_assert(offsetof(ellm_prepare_desc, header) == 0,
               "prepare header must be first");
_Static_assert(offsetof(ellm_submit_desc, header) == 0,
               "submit header must be first");
_Static_assert(offsetof(ellm_poll_desc, header) == 0,
               "poll header must be first");
_Static_assert(offsetof(ellm_result_desc, header) == 0,
               "result header must be first");
_Static_assert(offsetof(ellm_release_desc, header) == 0,
               "release header must be first");
_Static_assert(offsetof(ellm_mock_event_script, header) == 0,
               "mock script header must be first");

static void init_header(ellm_header *header, uint32_t size) {
  header->abi_version = ELLM_ABI_VERSION;
  header->struct_size = size;
}

int main(void) {
  const ellm_handle model = ellm_handle_make(ELLM_HANDLE_MODEL, 3u, 9u, 42u);
  if (model == ELLM_HANDLE_INVALID) {
    return 1;
  }
  if (ellm_handle_kind(model) != ELLM_HANDLE_MODEL) {
    return 2;
  }
  if (ellm_handle_owner(model) != 3u) {
    return 3;
  }
  if (ellm_handle_generation(model) != 9u) {
    return 4;
  }
  if (ellm_handle_index(model) != 42u) {
    return 5;
  }
  if (ellm_handle_make(ELLM_HANDLE_NONE, 0u, 0u, 0u) != ELLM_HANDLE_INVALID) {
    return 6;
  }
  if (ellm_handle_make(16u, 0u, 0u, 0u) != ELLM_HANDLE_INVALID) {
    return 7;
  }
  if (ellm_handle_make(ELLM_HANDLE_MODEL, 256u, 0u, 0u) !=
      ELLM_HANDLE_INVALID) {
    return 8;
  }
  if (ellm_handle_make(ELLM_HANDLE_MODEL, 0u, (1u << 20), 0u) !=
      ELLM_HANDLE_INVALID) {
    return 9;
  }

  ellm_header header;
  init_header(&header, (uint32_t)sizeof(header));
  if (ellm_check_header(&header, (uint32_t)sizeof(header)) != ELLM_STATUS_OK) {
    return 10;
  }
  ellm_header bad = header;
  bad.abi_version = ((uint32_t)2u << 16);
  if (ellm_check_header(&bad, (uint32_t)sizeof(bad)) !=
      ELLM_STATUS_ABI_MISMATCH) {
    return 11;
  }
  bad = header;
  bad.struct_size = 4u;
  if (ellm_check_header(&bad, (uint32_t)sizeof(bad)) !=
      ELLM_STATUS_ABI_MISMATCH) {
    return 12;
  }
  if (ellm_check_header(NULL, (uint32_t)sizeof(header)) !=
      ELLM_STATUS_INVALID_ARGUMENT) {
    return 13;
  }

  ellm_estimate_desc estimate = {0};
  init_header(&estimate.header, (uint32_t)sizeof(estimate));
  if (ellm_check_header(&estimate.header, (uint32_t)sizeof(estimate)) !=
      ELLM_STATUS_OK) {
    return 14;
  }

  ellm_prepare_desc prepare = {0};
  init_header(&prepare.header, (uint32_t)sizeof(prepare));
  if (ellm_check_header(&prepare.header, (uint32_t)sizeof(prepare)) !=
      ELLM_STATUS_OK) {
    return 15;
  }

  ellm_submit_desc submit = {0};
  init_header(&submit.header, (uint32_t)sizeof(submit));
  if (ellm_check_header(&submit.header, (uint32_t)sizeof(submit)) !=
      ELLM_STATUS_OK) {
    return 16;
  }

  ellm_poll_desc poll = {0};
  init_header(&poll.header, (uint32_t)sizeof(poll));
  if (ellm_check_header(&poll.header, (uint32_t)sizeof(poll)) !=
      ELLM_STATUS_OK) {
    return 17;
  }

  ellm_result_desc result = {0};
  init_header(&result.header, (uint32_t)sizeof(result));
  if (ellm_check_header(&result.header, (uint32_t)sizeof(result)) !=
      ELLM_STATUS_OK) {
    return 18;
  }

  ellm_release_desc release = {0};
  init_header(&release.header, (uint32_t)sizeof(release));
  if (ellm_check_header(&release.header, (uint32_t)sizeof(release)) !=
      ELLM_STATUS_OK) {
    return 19;
  }

  ellm_mock_event_script script = {0};
  init_header(&script.header, (uint32_t)sizeof(script));
  if (ellm_check_header(&script.header, (uint32_t)sizeof(script)) !=
      ELLM_STATUS_OK) {
    return 20;
  }

  return 0;
}
