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

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/limits.hpp"
#include "model/spec.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"
#include "weights/weight_manifest.hpp"

namespace edgellm {

// One compile-time embedded Qwen acquisition lock. The generated translation
// unit supplies the checked-in locks; tests may inject small locks.
struct EmbeddedLockView {
  std::string_view name;
  std::string_view json;
};

std::span<const EmbeddedLockView> builtin_qwen_locks();

// A resolved local model recipe: the parsed model spec, validated weight
// inventory, pre-allocation checkpoint validation and the locked text
// identities. Tokenizer files are not opened here.
struct LocalRecipe {
  ModelSpec spec;
  WeightManifest manifest;
  ValidatedCheckpoint checkpoint;
  bool tiny = false;

  std::string lock_id;
  std::string revision;
  std::string config_file_sha256;
  std::string config_semantic_digest;

  // Expected text identities from the lock; verified by the tokenizer loader.
  std::string tokenizer_digest;
  std::string template_sha256;
  std::string vocab_sha256;
  std::string merges_sha256;
  std::string tokenizer_revision;
  std::vector<ManifestFile> tokenizer_files;
  std::vector<TokenId> ordered_stop_ids;
};

// Resolves the tiny verified manifest layout or one of the embedded pinned
// Qwen snapshots. Qwen selection is by the bounded config.json bytes and their
// recorded SHA-256, never by directory name or config strings.
Result<LocalRecipe> resolve_local_recipe(const ModelRoot &root,
                                         const Limits &limits);

Result<LocalRecipe>
resolve_local_recipe(const ModelRoot &root, const Limits &limits,
                     std::span<const EmbeddedLockView> registry);

} // namespace edgellm
