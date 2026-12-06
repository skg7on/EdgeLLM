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

// T-M1-04.golden: lowers the dense Qwen2.5 forward pass to native MLX ops and
// compares the selected logits and candidate cache roots against the frozen
// tiny-gqa oracle. Task 1 pins the contracts and the empty-input error path;
// later tasks fill in the forward and the full per-stage comparison.

#include <cstdio>
#include <string>

#include <mlx/mlx.h>

#include "model/decoder.hpp"
#include "runtime/context.hpp"
#include "test_support.hpp"

int main() {
  edgellm::mlx_backend::MlxContext context;

  const std::string manifest =
      edgellm::test::read_file("fixtures/manifests/tiny-gqa.json");
  auto spec = edgellm::parse_model_spec(manifest, edgellm::Limits{});
  if (!spec) {
    std::fprintf(stderr, "FAIL: parse_model_spec: %s\n",
                 std::string(spec.error().context()).c_str());
    return 1;
  }

  // MlxModel has no default constructor (mlx::core::array is not default
  // constructible); aggregate-initialize a dummy model. forward_dense rejects
  // the empty input before touching the model.
  mlx::core::array dummy = mlx::core::zeros({1}, mlx::core::float32);
  edgellm::mlx_backend::MlxModel model{spec.value(), dummy, false, {}, dummy};
  edgellm::mlx_backend::MlxPast past;
  edgellm::mlx_backend::StepInput input; // empty token_ids
  auto step = edgellm::mlx_backend::forward_dense(model, past, input);
  CHECK(!step);
  if (step) {
    std::fprintf(stderr, "FAIL: empty input must be rejected\n");
    return 1;
  }
  CHECK(step.error().code() == edgellm::StatusCode::invalid_argument);

  if (edgellm::test::failures == 0) {
    std::printf("mlx_decoder: pass\n");
    return 0;
  }
  std::fprintf(stderr, "mlx_decoder: %d failures\n", edgellm::test::failures);
  return 1;
}
