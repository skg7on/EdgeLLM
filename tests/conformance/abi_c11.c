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
  return 0;
}
