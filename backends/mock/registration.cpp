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

#include <edgellm/backend/registry.hpp>

namespace edgellm {
namespace {

// Task 6 replaces these typed stubs with the deterministic mock execution
// path. Until then every operation is an explicit, typed unsupported seam; the
// table is complete so registration never advertises a missing mandatory slot.
template <typename Descriptor>
ellm_status unsupported(const Descriptor *) noexcept {
  return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
}

ellm_backend_api mock_api() noexcept {
  return ellm_backend_api{
      .header = {ELLM_ABI_VERSION,
                 static_cast<uint32_t>(sizeof(ellm_backend_api))},
      .provided_features = 0,
      .reserved = 0,
      .open_device = unsupported<ellm_open_device_desc>,
      .probe = unsupported<ellm_probe_desc>,
      .load_model = unsupported<ellm_load_model_desc>,
      .model_caps = unsupported<ellm_model_caps_desc>,
      .create_sequence = unsupported<ellm_create_sequence_desc>,
      .reserve = unsupported<ellm_reserve_desc>,
      .estimate = unsupported<ellm_estimate_desc>,
      .prepare = unsupported<ellm_prepare_desc>,
      .submit = unsupported<ellm_submit_desc>,
      .poll = unsupported<ellm_poll_desc>,
      .read_result = unsupported<ellm_read_result_desc>,
      .read_selection = unsupported<ellm_read_selection_desc>,
      .release = unsupported<ellm_release_desc>,
      .telemetry = unsupported<ellm_telemetry_desc>,
      .drain = unsupported<ellm_drain_desc>,
      .snapshot = nullptr,
      .share = nullptr,
      .copy = nullptr,
      .rollback = nullptr,
      .device_sampling = nullptr,
  };
}

} // namespace

Result<void> register_mock(BackendRegistry &registry) {
  return registry.add(
      BackendDescriptor{.id = "mock", .device = "cpu", .api = mock_api()});
}

} // namespace edgellm
