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

#include <string_view>

#include "decoder.hpp"

namespace edgellm::cpuref {

// Loads dequantized tiny weights from a `weights/index.json` document and the
// raw little-endian `weights/tensors.bin` blob, validated against the
// ModelSpec's required tensors and quantization recipe. Returns typed errors
// naming the offending tensor.
Result<TinyWeights> load_tiny_weights(const ModelSpec &spec,
                                      std::string_view index_json,
                                      std::string_view weight_blob);

} // namespace edgellm::cpuref
