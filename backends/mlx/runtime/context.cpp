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

#include "context.hpp"

namespace edgellm::mlx_backend {

MlxContext::MlxContext() {
  mlx::core::Device gpu(mlx::core::Device::gpu, 0);
  mlx::core::set_default_device(gpu);
}

void MlxContext::submit(const std::vector<mlx::core::array>& roots) {
  if (!roots.empty()) {
    mlx::core::async_eval(roots);
  }
}

void MlxContext::synchronize() { mlx::core::synchronize(); }

bool MlxContext::available(const std::vector<mlx::core::array>& roots) {
  for (const mlx::core::array& root : roots) {
    if (!root.is_available()) {
      return false;
    }
  }
  return true;
}

} // namespace edgellm::mlx_backend
