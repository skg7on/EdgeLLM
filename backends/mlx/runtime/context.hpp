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

#include <vector>

#include <mlx/mlx.h>

namespace edgellm::mlx_backend {

// Owns the MLX device for the single-request path and the M0-validated
// completion adapter: `async_eval` enqueue + `synchronize` + per-root
// availability. Enqueue return is not completion; a root is complete only once
// `synchronize()` has run and `is_available()` reports true.
class MlxContext {
public:
  MlxContext();

  void submit(const std::vector<mlx::core::array>& roots);
  void synchronize();
  static bool available(const std::vector<mlx::core::array>& roots);
};

} // namespace edgellm::mlx_backend
