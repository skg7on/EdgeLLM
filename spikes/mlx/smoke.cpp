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

// M0.01 installed native MLX smoke.
//
// Materializes a known scalar on the GPU from an installed prefix. This is a
// bootstrap check only: M0.02 owns operator coverage, completion semantics,
// and allocator behavior.

#include <edgellm/version.hpp>

#include <mlx/mlx.h>

#include <cstdio>
#include <iostream>

int main() {
  using mlx::core::array;
  using mlx::core::Device;

  const Device gpu(Device::DeviceType::gpu, 0);
  if (!mlx::core::is_available(gpu)) {
    std::fprintf(stderr, "error: the MLX GPU device is unavailable\n");
    return 1;
  }

  mlx::core::set_default_device(gpu);
  array a({2.0f});
  array b({3.0f});
  array sum = mlx::core::add(a, b);
  mlx::core::eval(sum);
  const float result = sum.item<float>();

  std::cout << "edgellm-mlx-smoke " << edgellm::version_string() << '\n';
  std::cout << "backend=mlx device=gpu\n";
  std::cout << "materialized: 2 + 3 == 5\n";
  std::cout << "result=" << result << '\n';
  return result == 5.0f ? 0 : 2;
}
