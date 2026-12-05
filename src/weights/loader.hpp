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

#include <string>

#include <edgellm/types.hpp>

#include "weights/manifest.hpp"
#include "weights/safetensors.hpp"
#include "weights/weight_manifest.hpp"

namespace edgellm {

// A local model directory containing safetensors shards and, optionally, a
// model.safetensors.index.json.
struct ModelRoot {
  std::string path;
};

// Opens and validates a checkpoint without binding weights: enumerates
// *.safetensors shards beneath the root, verifies each locked sha256 and the
// aggregate weight_sha256, validates the shard index, and reconciles the
// physical tensors against the manifest. Nothing is published by this call.
Result<ValidatedCheckpoint> open_checkpoint(const ModelRoot &root,
                                            const WeightManifest &manifest,
                                            const ReaderLimits &limits);

} // namespace edgellm
