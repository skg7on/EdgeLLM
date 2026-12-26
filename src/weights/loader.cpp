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
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/file_io.hpp"
#include "model/manifest_parse.hpp"
#include "model/sha256.hpp"

namespace edgellm {
using namespace detail;

namespace {

namespace fs = std::filesystem;

std::uint64_t read_u64_le(const std::uint8_t *bytes) {
  std::uint64_t value = 0;
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    value |= static_cast<std::uint64_t>(bytes[index]) << (8 * index);
  }
  return value;
}

} // namespace

Result<ValidatedCheckpoint> open_checkpoint(const ModelRoot &root,
                                            const WeightManifest &manifest,
                                            const ReaderLimits &limits) {
  const fs::path root_path(root.path);
  std::error_code error;
  if (!fs::is_directory(root_path, error) || error) {
    return fail<ValidatedCheckpoint>(
        io_error("model root is not a directory: " + root.path));
  }

  // Manifest paths are relative names inside the root; reject escaping and
  // duplicate entries before touching any file.
  std::unordered_map<std::string, const ManifestFile *> files_by_path;
  std::vector<std::string> locked_shards;
  for (const ManifestFile &file : manifest.files) {
    if (!safe_relative_file_name(file.path)) {
      return fail<ValidatedCheckpoint>(
          invalid("manifest file path is not a safe relative name: " +
                  file.path));
    }
    if (!files_by_path.emplace(file.path, &file).second) {
      return fail<ValidatedCheckpoint>(
          invalid("duplicate manifest file entry: " + file.path));
    }
    if (file.path.ends_with(".safetensors") && file.role != "shard") {
      return fail<ValidatedCheckpoint>(
          invalid("safetensors file has a non-shard role: " + file.path));
    }
    if (file.role == "shard") {
      if (!file.path.ends_with(".safetensors")) {
        return fail<ValidatedCheckpoint>(
            invalid("locked shard is not a safetensors file: " + file.path));
      }
      locked_shards.push_back(file.path);
    }
  }
  std::ranges::sort(locked_shards);

  std::vector<std::string> disk_shards;
  for (fs::directory_iterator it(root_path, error), end;
       !error && it != end; it.increment(error)) {
    const fs::path &path = it->path();
    if (path.extension() != ".safetensors") {
      continue;
    }
    if (!it->is_regular_file(error) || error) {
      return fail<ValidatedCheckpoint>(
          invalid("shard " + path.filename().string() +
                  " is not a regular file"));
    }
    disk_shards.push_back(path.filename().string());
  }
  if (error) {
    return fail<ValidatedCheckpoint>(
        io_error("cannot enumerate model root: " + root.path));
  }
  std::ranges::sort(disk_shards);

  if (disk_shards.empty()) {
    return fail<ValidatedCheckpoint>(
        invalid("no safetensors shards under model root"));
  }
  for (const std::string &shard : locked_shards) {
    if (!std::ranges::binary_search(disk_shards, shard)) {
      return fail<ValidatedCheckpoint>(
          invalid("missing locked shard " + shard));
    }
  }
  for (const std::string &shard : disk_shards) {
    if (!std::ranges::binary_search(locked_shards, shard)) {
      return fail<ValidatedCheckpoint>(
          invalid("shard " + shard + " has no locked manifest file entry"));
    }
  }

  ValidatedCheckpoint checkpoint;
  checkpoint.root = root.path;
  checkpoint.tied_aliases = manifest.tied_aliases;
  std::vector<SafetensorsTensor> tensors;

  for (const std::string &shard : locked_shards) {
    const ManifestFile &file = *files_by_path.at(shard);
    const fs::path shard_path = root_path / shard;
    const std::uint64_t actual_size = fs::file_size(shard_path, error);
    if (error) {
      return fail<ValidatedCheckpoint>(
          io_error("cannot stat shard " + shard));
    }
    if (actual_size != file.bytes) {
      return fail<ValidatedCheckpoint>(
          invalid("shard " + shard + " size mismatch"));
    }

    std::ifstream input(shard_path, std::ios::binary);
    if (!input) {
      return fail<ValidatedCheckpoint>(
          io_error("cannot open shard " + shard));
    }
    std::array<std::uint8_t, 8> prefix{};
    input.read(reinterpret_cast<char *>(prefix.data()),
               static_cast<std::streamsize>(prefix.size()));
    if (input.gcount() != static_cast<std::streamsize>(prefix.size())) {
      return fail<ValidatedCheckpoint>(
          invalid(shard + ": truncated safetensors header"));
    }
    const std::uint64_t header_len = read_u64_le(prefix.data());
    if (header_len > limits.max_header_bytes ||
        header_len > file.bytes - prefix.size() ||
        header_len > limits.json_limits.max_manifest_bytes) {
      return fail<ValidatedCheckpoint>(
          invalid(shard + ": invalid safetensors header length"));
    }
    std::string header(static_cast<std::size_t>(header_len), '\0');
    if (header_len > 0) {
      input.read(header.data(), static_cast<std::streamsize>(header_len));
      if (static_cast<std::uint64_t>(input.gcount()) != header_len) {
        return fail<ValidatedCheckpoint>(
            invalid(shard + ": truncated safetensors header"));
      }
    }
    const std::uint64_t data_start = prefix.size() + header_len;
    auto parsed = parse_safetensors_header(
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t *>(header.data()),
            header.size()),
        file.bytes - data_start, shard, limits);
    if (!parsed) {
      return fail<ValidatedCheckpoint>(parsed.error());
    }

    auto computed = hash_file_bounded(shard_path, file.bytes, shard);
    if (!computed) {
      return fail<ValidatedCheckpoint>(computed.error());
    }
    if (computed.value() != file.sha256) {
      return fail<ValidatedCheckpoint>(
          invalid("shard " + shard + " hash mismatch"));
    }
    checkpoint.shards.push_back(ValidatedCheckpoint::ShardExpectation{
        shard, file.bytes, file.sha256, data_start});
    tensors.insert(tensors.end(), parsed.value().tensors.begin(),
                   parsed.value().tensors.end());
  }

  const ManifestFile *index_entry = nullptr;
  for (const ManifestFile &file : manifest.files) {
    if (file.role != "shard_index") {
      continue;
    }
    if (index_entry != nullptr) {
      return fail<ValidatedCheckpoint>(
          invalid("multiple shard index entries in manifest"));
    }
    if (file.path != "model.safetensors.index.json") {
      return fail<ValidatedCheckpoint>(
          invalid("unsupported shard index path: " + file.path));
    }
    index_entry = &file;
  }
  const fs::path index_path = root_path / "model.safetensors.index.json";
  const bool index_exists = fs::exists(index_path, error);
  if (error) {
    return fail<ValidatedCheckpoint>(
        io_error("cannot inspect model.safetensors.index.json"));
  }
  if (index_exists && index_entry == nullptr) {
    return fail<ValidatedCheckpoint>(
        invalid("model.safetensors.index.json has no locked manifest file "
                "entry"));
  }
  if (!index_exists && index_entry != nullptr) {
    return fail<ValidatedCheckpoint>(
        invalid("missing locked file model.safetensors.index.json"));
  }
  if (index_entry != nullptr) {
    auto index_json = read_bounded_file(
        index_path, limits.json_limits.max_manifest_bytes,
        "model.safetensors.index.json");
    if (!index_json) {
      return fail<ValidatedCheckpoint>(index_json.error());
    }
    if (static_cast<std::uint64_t>(index_json.value().size()) !=
        index_entry->bytes) {
      return fail<ValidatedCheckpoint>(
          invalid("model.safetensors.index.json size mismatch"));
    }
    const std::string computed =
        "sha256:" + sha256_hex(index_json.value());
    if (computed != index_entry->sha256) {
      return fail<ValidatedCheckpoint>(
          invalid("model.safetensors.index.json hash mismatch"));
    }
    auto reconciled = reconcile_shard_index(index_json.value(), tensors, limits);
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

  auto reconciled = reconcile_checkpoint(manifest, tensors, root.path);
  if (!reconciled) {
    return fail<ValidatedCheckpoint>(reconciled.error());
  }
  reconciled.value().shards = std::move(checkpoint.shards);
  return reconciled;
}

} // namespace edgellm
