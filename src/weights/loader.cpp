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

#include "weights/loader.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/sha256.hpp"

namespace edgellm {
namespace {

namespace fs = std::filesystem;

Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

Error io_error(std::string context) {
  return Error(StatusCode::io_error, std::move(context));
}

std::string read_whole_file(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

} // namespace

Result<ValidatedCheckpoint> open_checkpoint(const ModelRoot &root,
                                            const WeightManifest &manifest,
                                            const ReaderLimits &limits) {
  const fs::path root_path(root.path);
  if (!fs::is_directory(root_path)) {
    return fail<ValidatedCheckpoint>(
        io_error("model root is not a directory: " + root.path));
  }

  std::vector<std::string> shards;
  for (fs::directory_iterator it(root_path); it != fs::directory_iterator();
       ++it) {
    if (it->path().extension() != ".safetensors") {
      continue;
    }
    if (!it->is_regular_file()) {
      return fail<ValidatedCheckpoint>(invalid("shard " +
                                               it->path().filename().string() +
                                               " is not a regular file"));
    }
    shards.push_back(it->path().filename().string());
  }
  std::sort(shards.begin(), shards.end());
  if (shards.empty()) {
    return fail<ValidatedCheckpoint>(
        invalid("no safetensors shards under model root"));
  }

  std::unordered_map<std::string, const ManifestFile *> files_by_path;
  for (const ManifestFile &file : manifest.files) {
    files_by_path.emplace(file.path, &file);
  }

  std::vector<SafetensorsTensor> tensors;
  for (const std::string &shard : shards) {
    const fs::path shard_path = root_path / shard;
    const std::string bytes = read_whole_file(shard_path);
    if (bytes.empty() && !fs::is_regular_file(shard_path)) {
      return fail<ValidatedCheckpoint>(io_error("cannot read shard " + shard));
    }

    const auto file_it = files_by_path.find(shard);
    if (file_it == files_by_path.end() || file_it->second->role != "shard") {
      return fail<ValidatedCheckpoint>(
          invalid("shard " + shard + " has no locked manifest file entry"));
    }
    const std::string computed =
        "sha256:" + sha256_hex(std::string_view(bytes.data(), bytes.size()));
    if (file_it->second->sha256 != computed) {
      return fail<ValidatedCheckpoint>(invalid("shard " + shard +
                                               " hash "
                                               "mismatch"));
    }

    auto parsed = parse_safetensors(
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()),
        shard, limits);
    if (!parsed) {
      return fail<ValidatedCheckpoint>(parsed.error());
    }
    tensors.insert(tensors.end(), parsed.value().tensors.begin(),
                   parsed.value().tensors.end());
  }

  const fs::path index_path = root_path / "model.safetensors.index.json";
  if (fs::exists(index_path)) {
    if (!fs::is_regular_file(index_path)) {
      return fail<ValidatedCheckpoint>(
          invalid("model.safetensors.index.json is not a regular file"));
    }
    const std::string index_json = read_whole_file(index_path);
    const auto file_it = files_by_path.find("model.safetensors.index.json");
    if (file_it != files_by_path.end()) {
      const std::string computed =
          "sha256:" +
          sha256_hex(std::string_view(index_json.data(), index_json.size()));
      if (file_it->second->sha256 != computed) {
        return fail<ValidatedCheckpoint>(
            invalid("model.safetensors.index.json hash mismatch"));
      }
    }
    auto reconciled = reconcile_shard_index(index_json, tensors, limits);
    if (!reconciled) {
      return fail<ValidatedCheckpoint>(reconciled.error());
    }
  }

  if (manifest.weight_sha256.has_value()) {
    Json shard_files = Json::array();
    for (const ManifestFile &file : manifest.files) {
      if (file.role != "shard") {
        continue;
      }
      shard_files.push_back(Json{
          {"path", file.path}, {"bytes", file.bytes}, {"sha256", file.sha256}});
    }
    const std::string computed =
        "sha256:" + sha256_hex(canonical_json(shard_files));
    if (computed != manifest.weight_sha256.value()) {
      return fail<ValidatedCheckpoint>(invalid("weight_sha256 mismatch"));
    }
  }

  return reconcile_checkpoint(manifest, tensors, root.path);
}

} // namespace edgellm
