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

#include "model/local_recipe.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/file_io.hpp"
#include "model/json.hpp"
#include "model/manifest_parse.hpp"
#include "model/sha256.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"

namespace edgellm {
using namespace detail;

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kTinyConfigDigest =
    "sha256:853aa8f1ffb119aa6ae47a37ab297ff4d035a94eef83898141e46bf7d2d40bbb";
constexpr std::string_view kTinyTokenizerDigest =
    "sha256:ac34141bac924f27db46e36089073d4152617ccd18e7ef131ea87d7c88b6c1ad";

constexpr std::array<std::string_view, 6> kRequiredTokenizerFiles = {
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
};

struct ConfigFileIdentity {
  std::string sha256;
  std::uint64_t bytes = 0;
};

Result<ConfigFileIdentity> read_config_file_identity(const Json &root,
                                                     const Limits &limits) {
  const Json *files = member(root, "files");
  if (files == nullptr || !files->is_array()) {
    return fail<ConfigFileIdentity>(
        invalid("lock.files: expected an array"));
  }
  bool found = false;
  ConfigFileIdentity identity;
  for (const Json &entry : *files) {
    if (!entry.is_object()) {
      return fail<ConfigFileIdentity>(
          invalid("lock.files[]: expected an object"));
    }
    auto path = read_string(entry, "path", "lock.files[].path");
    if (!path) {
      return fail<ConfigFileIdentity>(path.error());
    }
    if (!safe_relative_file_name(path.value())) {
      return fail<ConfigFileIdentity>(
          invalid("lock.files[].path: unsafe relative name"));
    }
    auto role_value = member(entry, "role");
    if (role_value != nullptr && !role_value->is_string()) {
      return fail<ConfigFileIdentity>(
          invalid("lock.files[].role: expected a string"));
    }
    const std::string role =
        role_value == nullptr ? std::string() : role_value->get<std::string>();
    if (path.value() != "config.json" || role != "config") {
      continue;
    }
    if (found) {
      return fail<ConfigFileIdentity>(
          invalid("lock.files: duplicate config.json entry"));
    }
    auto sha = read_string(entry, "sha256", "lock.files[].sha256");
    if (!sha) {
      return fail<ConfigFileIdentity>(sha.error());
    }
    const Json *bytes = member(entry, "bytes");
    if (bytes == nullptr ||
        !(bytes->is_number_unsigned() || bytes->is_number_integer())) {
      return fail<ConfigFileIdentity>(
          invalid("lock.files[].bytes: expected an integer"));
    }
    const std::int64_t signed_bytes =
        bytes->is_number_unsigned()
            ? static_cast<std::int64_t>(bytes->get<std::uint64_t>())
            : bytes->get<std::int64_t>();
    if (signed_bytes < 0) {
      return fail<ConfigFileIdentity>(
          invalid("lock.files[].bytes: expected a non-negative integer"));
    }
    if (sha.value().size() != 71 || !sha.value().starts_with("sha256:")) {
      return fail<ConfigFileIdentity>(
          invalid("lock.files[].sha256: expected a sha256 digest"));
    }
    identity.sha256 = sha.value();
    identity.bytes = static_cast<std::uint64_t>(signed_bytes);
    found = true;
  }
  if (!found) {
    return fail<ConfigFileIdentity>(
        invalid("lock.files: missing config.json entry"));
  }
  (void)limits;
  return ok(std::move(identity));
}

Result<std::string> read_required_string(const Json &object,
                                         std::string_view name,
                                         const std::string &path) {
  auto value = read_string(object, name, path);
  if (!value) {
    return value;
  }
  if (value.value().empty()) {
    return fail<std::string>(invalid(path + ": expected a non-empty string"));
  }
  return value;
}

Result<std::vector<TokenId>> read_stop_ids(const Json &tokenizer,
                                           std::uint32_t vocab_size) {
  const Json *ids = member(tokenizer, "ordered_stop_ids");
  if (ids == nullptr || !ids->is_array() || ids->empty()) {
    return fail<std::vector<TokenId>>(
        invalid("lock.tokenizer.ordered_stop_ids: expected a nonempty array"));
  }
  std::vector<TokenId> result;
  result.reserve(ids->size());
  for (const Json &value : *ids) {
    std::int64_t raw = -1;
    if (value.is_number_unsigned()) {
      const std::uint64_t unsigned_raw = value.get<std::uint64_t>();
      if (unsigned_raw > static_cast<std::uint64_t>(0x7FFFFFFF)) {
        return fail<std::vector<TokenId>>(
            invalid("lock.tokenizer.ordered_stop_ids: id out of range"));
      }
      raw = static_cast<std::int64_t>(unsigned_raw);
    } else if (value.is_number_integer()) {
      raw = value.get<std::int64_t>();
    } else {
      return fail<std::vector<TokenId>>(
          invalid("lock.tokenizer.ordered_stop_ids: expected integers"));
    }
    if (raw < 0 || static_cast<std::uint64_t>(raw) >= vocab_size) {
      return fail<std::vector<TokenId>>(
          invalid("lock.tokenizer.ordered_stop_ids: id out of vocabulary"));
    }
    result.push_back(static_cast<TokenId>(raw));
  }
  return ok(std::move(result));
}

Result<void> add_optional_digest_check(const Json &root,
                                       std::string_view digest_field,
                                       const std::string &expected) {
  const Json *digests = member(root, "digests");
  if (digests == nullptr || !digests->is_object()) {
    return fail<void>(invalid("lock.digests: expected an object"));
  }
  auto actual = read_required_string(
      *digests, digest_field,
      "lock.digests." + std::string(digest_field));
  if (!actual) {
    return fail<void>(actual.error());
  }
  if (actual.value() != expected) {
    return fail<void>(
        invalid("lock.digests." + std::string(digest_field) +
                ": disagrees with the parsed recipe"));
  }
  return ok();
}

Result<void> validate_lock_quantization_digest(const Json &lock) {
  const Json *quantization = member(lock, "quantization");
  const Json *inventory = member(lock, "tensor_inventory");
  const Json *tied = member(lock, "tied_aliases");
  if (quantization == nullptr || !quantization->is_object()) {
    return fail<void>(invalid("lock.quantization: expected an object"));
  }
  if (inventory == nullptr || !inventory->is_array()) {
    return fail<void>(
        invalid("lock.tensor_inventory: expected an array"));
  }
  if (tied == nullptr || !tied->is_array()) {
    return fail<void>(invalid("lock.tied_aliases: expected an array"));
  }
  Json bindings = Json::array();
  for (const Json &entry : *inventory) {
    if (!entry.is_object()) {
      return fail<void>(
          invalid("lock.tensor_inventory[]: expected an object"));
    }
    auto role = read_required_string(entry, "role",
                                     "lock.tensor_inventory[].role");
    if (!role) {
      return fail<void>(role.error());
    }
    if (role.value() == "norm_weight") {
      continue;
    }
    Json binding = Json::object();
    for (const std::string_view field :
         {"name", "role", "dtype", "shape", "logical_shape"}) {
      const Json *value = member(entry, field);
      if (value == nullptr) {
        return fail<void>(invalid(
            "lock.tensor_inventory[]: missing field " +
            std::string(field)));
      }
      binding[std::string(field)] = *value;
    }
    bindings.push_back(std::move(binding));
  }
  Json material = Json::object();
  material["quantization"] = *quantization;
  material["bindings"] = std::move(bindings);
  material["tied_aliases"] = *tied;
  const std::string computed =
      "sha256:" + sha256_hex(canonical_json(material));
  auto expected = add_optional_digest_check(lock, "quantization_sha256",
                                            computed);
  if (!expected) {
    return expected;
  }
  return ok();
}

Result<LocalRecipe>
parse_qwen_lock(const EmbeddedLockView &entry, const std::string &config_sha,
                std::uint64_t config_bytes, const ModelRoot &root,
                const Limits &limits, bool manifest_present) {
  if (entry.json.empty()) {
    return fail<LocalRecipe>(invalid("model: empty embedded recipe lock"));
  }
  auto spec_result = parse_model_spec(entry.json, limits);
  if (!spec_result) {
    return fail<LocalRecipe>(spec_result.error());
  }
  auto index_result = parse_tensor_index(entry.json, limits);
  if (!index_result) {
    return fail<LocalRecipe>(index_result.error());
  }
  auto manifest_result =
      validate_inventory(spec_result.value(), index_result.value());
  if (!manifest_result) {
    return fail<LocalRecipe>(manifest_result.error());
  }
  auto document = parse_bounded_json(entry.json, limits);
  if (!document) {
    return fail<LocalRecipe>(document.error());
  }
  const Json &lock = document.value();
  if (!lock.is_object()) {
    return fail<LocalRecipe>(
        invalid("model: embedded recipe lock must be an object"));
  }

  LocalRecipe recipe;
  recipe.spec = std::move(spec_result.value());
  recipe.manifest = std::move(manifest_result.value());

  auto id = read_required_string(lock, "id", "lock.id");
  if (!id) {
    return fail<LocalRecipe>(id.error());
  }
  recipe.lock_id = std::move(id.value());

  const Json *revision = member(lock, "revision");
  if (revision == nullptr || !revision->is_object()) {
    return fail<LocalRecipe>(
        invalid("lock.revision: expected an object"));
  }
  auto commit = read_required_string(*revision, "resolved_commit",
                                     "lock.revision.resolved_commit");
  if (!commit) {
    return fail<LocalRecipe>(commit.error());
  }
  recipe.revision = std::move(commit.value());

  auto config_identity = read_config_file_identity(lock, limits);
  if (!config_identity) {
    return fail<LocalRecipe>(config_identity.error());
  }
  if (config_identity.value().sha256 != config_sha) {
    return fail<LocalRecipe>(
        invalid("model: config file digest disagrees with the lock"));
  }
  if (config_identity.value().bytes != config_bytes) {
    return fail<LocalRecipe>(
        invalid("model: config file length disagrees with the lock"));
  }
  recipe.config_file_sha256 = config_sha;
  recipe.config_semantic_digest = recipe.spec.config_digest;

  auto config_digest = add_optional_digest_check(
      lock, "config_sha256", recipe.spec.config_digest);
  if (!config_digest) {
    return fail<LocalRecipe>(config_digest.error());
  }
  auto quantization_digest = validate_lock_quantization_digest(lock);
  if (!quantization_digest) {
    return fail<LocalRecipe>(quantization_digest.error());
  }
  auto inventory_digest = add_optional_digest_check(
      lock, "inventory_sha256", recipe.manifest.inventory_digest);
  if (!inventory_digest) {
    return fail<LocalRecipe>(inventory_digest.error());
  }

  const Json *digests = member(lock, "digests");
  if (digests != nullptr && digests->is_object()) {
    const Json *manifest_digest = member(*digests, "manifest_sha256");
    if (manifest_digest != nullptr) {
      if (!manifest_digest->is_string()) {
        return fail<LocalRecipe>(
            invalid("lock.digests.manifest_sha256: expected a string"));
      }
      Json copied = lock;
      copied["digests"].erase("manifest_sha256");
      const std::string computed =
          "sha256:" + sha256_hex(canonical_json(copied));
      if (computed != manifest_digest->get<std::string>()) {
        return fail<LocalRecipe>(
            invalid("lock.digests.manifest_sha256: lock identity mismatch"));
      }
    }
  }

  const Json *tokenizer = member(lock, "tokenizer");
  if (tokenizer == nullptr || !tokenizer->is_object()) {
    return fail<LocalRecipe>(
        invalid("lock.tokenizer: expected an object"));
  }
  auto kind = read_required_string(*tokenizer, "kind", "lock.tokenizer.kind");
  if (!kind) {
    return fail<LocalRecipe>(kind.error());
  }
  if (kind.value() != "hf-byte-level-bpe") {
    return fail<LocalRecipe>(unsupported(
        "lock.tokenizer.kind: unsupported tokenizer '" + kind.value() + "'"));
  }
  auto tokenizer_digest = read_required_string(*tokenizer, "digest",
                                               "lock.tokenizer.digest");
  if (!tokenizer_digest) {
    return fail<LocalRecipe>(tokenizer_digest.error());
  }
  recipe.tokenizer_digest = std::move(tokenizer_digest.value());
  auto vocab_sha = read_required_string(*tokenizer, "vocab_sha256",
                                        "lock.tokenizer.vocab_sha256");
  if (!vocab_sha) {
    return fail<LocalRecipe>(vocab_sha.error());
  }
  recipe.vocab_sha256 = std::move(vocab_sha.value());
  auto merges_sha = read_required_string(*tokenizer, "merges_sha256",
                                         "lock.tokenizer.merges_sha256");
  if (!merges_sha) {
    return fail<LocalRecipe>(merges_sha.error());
  }
  recipe.merges_sha256 = std::move(merges_sha.value());
  auto tokenizer_revision = read_required_string(
      *tokenizer, "revision", "lock.tokenizer.revision");
  if (!tokenizer_revision) {
    return fail<LocalRecipe>(tokenizer_revision.error());
  }
  recipe.tokenizer_revision = std::move(tokenizer_revision.value());
  if (recipe.tokenizer_revision != recipe.revision) {
    return fail<LocalRecipe>(
        invalid("lock.tokenizer.revision: disagrees with the model revision"));
  }

  const Json *template_object = member(*tokenizer, "template");
  if (template_object == nullptr || !template_object->is_object()) {
    return fail<LocalRecipe>(
        invalid("lock.tokenizer.template: expected an object"));
  }
  auto template_sha = read_required_string(
      *template_object, "sha256", "lock.tokenizer.template.sha256");
  if (!template_sha) {
    return fail<LocalRecipe>(template_sha.error());
  }
  recipe.template_sha256 = std::move(template_sha.value());

  auto stops = read_stop_ids(*tokenizer, recipe.spec.vocab_size);
  if (!stops) {
    return fail<LocalRecipe>(stops.error());
  }
  recipe.ordered_stop_ids = std::move(stops.value());
  if (recipe.spec.special_tokens.eos.has_value()) {
    const TokenId eos = recipe.spec.special_tokens.eos.value();
    bool listed = false;
    for (const TokenId stop : recipe.ordered_stop_ids) {
      if (stop == eos) {
        listed = true;
        break;
      }
    }
    if (!listed) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.ordered_stop_ids: missing effective EOS"));
    }
  }

  const Json *tokenizer_files = member(*tokenizer, "files");
  if (tokenizer_files == nullptr || !tokenizer_files->is_array()) {
    return fail<LocalRecipe>(
        invalid("lock.tokenizer.files: expected an array"));
  }
  const Json *lock_files = member(lock, "files");
  std::unordered_map<std::string, const Json *> lock_files_by_path;
  if (lock_files != nullptr && lock_files->is_array()) {
    for (const Json &file : *lock_files) {
      if (!file.is_object()) {
        continue;
      }
      const Json *path = member(file, "path");
      if (path != nullptr && path->is_string()) {
        lock_files_by_path.emplace(path->get<std::string>(), &file);
      }
    }
  }
  for (const Json &entry_json : *tokenizer_files) {
    if (!entry_json.is_object()) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.files[]: expected an object"));
    }
    ManifestFile file;
    auto path = read_required_string(entry_json, "path",
                                     "lock.tokenizer.files[].path");
    if (!path) {
      return fail<LocalRecipe>(path.error());
    }
    if (!safe_relative_file_name(path.value())) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.files[].path: unsafe relative name"));
    }
    file.path = path.value();
    auto sha = read_required_string(entry_json, "sha256",
                                    "lock.tokenizer.files[].sha256");
    if (!sha) {
      return fail<LocalRecipe>(sha.error());
    }
    file.sha256 = sha.value();
    const Json *bytes = member(entry_json, "bytes");
    if (bytes == nullptr ||
        !(bytes->is_number_unsigned() || bytes->is_number_integer())) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.files[].bytes: expected an integer"));
    }
    const std::int64_t signed_bytes =
        bytes->is_number_unsigned()
            ? static_cast<std::int64_t>(bytes->get<std::uint64_t>())
            : bytes->get<std::int64_t>();
    if (signed_bytes < 0) {
      return fail<LocalRecipe>(invalid(
          "lock.tokenizer.files[].bytes: expected a non-negative integer"));
    }
    file.bytes = static_cast<std::uint64_t>(signed_bytes);
    auto role = read_required_string(entry_json, "role",
                                     "lock.tokenizer.files[].role");
    if (!role) {
      return fail<LocalRecipe>(role.error());
    }
    file.role = role.value();
    const auto lock_it = lock_files_by_path.find(file.path);
    if (lock_it == lock_files_by_path.end()) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.files: file is not in the snapshot lock: " +
                  file.path));
    }
    const Json &lock_file = *lock_it->second;
    auto lock_sha = read_required_string(lock_file, "sha256",
                                         "lock.files[].sha256");
    const Json *lock_bytes = member(lock_file, "bytes");
    if (!lock_sha || lock_sha.value() != file.sha256 ||
        lock_bytes == nullptr ||
        !(lock_bytes->is_number_unsigned() ||
          lock_bytes->is_number_integer())) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.files: disagrees with lock.files for " +
                  file.path));
    }
    const std::uint64_t locked_bytes =
        lock_bytes->is_number_unsigned()
            ? lock_bytes->get<std::uint64_t>()
            : static_cast<std::uint64_t>(lock_bytes->get<std::int64_t>());
    if (locked_bytes != file.bytes) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.files: length disagrees with lock.files "
                  "for " + file.path));
    }
    recipe.tokenizer_files.push_back(std::move(file));
  }
  for (const std::string_view required : kRequiredTokenizerFiles) {
    std::size_t count = 0;
    for (const ManifestFile &file : recipe.tokenizer_files) {
      if (file.path == required) {
        ++count;
      }
    }
    if (count != 1) {
      return fail<LocalRecipe>(
          invalid("lock.tokenizer.files: expected exactly one locked " +
                  std::string(required)));
    }
  }

  if (manifest_present) {
    // A contradictory local manifest beside a matching config.json must fail
    // before execution even though resolution selected the embedded lock.
    const fs::path manifest_path = fs::path(root.path) / "manifest.json";
    auto manifest_text = read_bounded_file(
        manifest_path, limits.max_manifest_bytes, "manifest.json");
    if (!manifest_text) {
      return fail<LocalRecipe>(manifest_text.error());
    }
    auto local_spec = parse_model_spec(manifest_text.value(), limits);
    if (!local_spec) {
      return fail<LocalRecipe>(invalid(
          "model: conflicting local manifest: " +
          std::string(local_spec.error().context())));
    }
    if (local_spec.value().architecture != recipe.spec.architecture ||
        local_spec.value().config_digest != recipe.spec.config_digest ||
        local_spec.value().quantization_digest !=
            recipe.spec.quantization_digest) {
      return fail<LocalRecipe>(
          invalid("model: conflicting local manifest"));
    }
    auto local_index = parse_tensor_index(manifest_text.value(), limits);
    if (!local_index) {
      return fail<LocalRecipe>(invalid(
          "model: conflicting local manifest: " +
          std::string(local_index.error().context())));
    }
    auto local_manifest =
        validate_inventory(local_spec.value(), local_index.value());
    if (!local_manifest ||
        local_manifest.value().semantic_digest !=
            recipe.manifest.semantic_digest) {
      return fail<LocalRecipe>(
          invalid("model: conflicting local manifest"));
    }
  }

  ReaderLimits reader;
  reader.json_limits = limits;
  auto checkpoint = open_checkpoint(root, recipe.manifest, reader);
  if (!checkpoint) {
    return fail<LocalRecipe>(checkpoint.error());
  }
  recipe.checkpoint = std::move(checkpoint.value());
  return ok(std::move(recipe));
}

Result<LocalRecipe> resolve_tiny(const ModelRoot &root,
                                 std::string_view manifest_text,
                                 const Limits &limits) {
  auto spec_result = parse_model_spec(manifest_text, limits);
  if (!spec_result) {
    return fail<LocalRecipe>(spec_result.error());
  }
  if (spec_result.value().architecture != Architecture::tiny_gqa) {
    return fail<LocalRecipe>(Error(StatusCode::unsupported_capability,
                                   "model: unverified architecture"));
  }
  if (spec_result.value().config_digest != kTinyConfigDigest) {
    return fail<LocalRecipe>(Error(StatusCode::unsupported_capability,
                                   "model: unverified config digest"));
  }
  LocalRecipe recipe;
  recipe.spec = std::move(spec_result.value());
  recipe.tiny = true;
  recipe.lock_id = "tiny-gqa";
  recipe.tokenizer_digest = std::string(kTinyTokenizerDigest);
  recipe.config_semantic_digest = recipe.spec.config_digest;
  recipe.checkpoint.root = root.path;
  return ok(std::move(recipe));
}

} // namespace

std::span<const EmbeddedLockView> builtin_qwen_locks() {
  extern const EmbeddedLockView kEmbeddedQwenLocks[];
  extern const std::size_t kEmbeddedQwenLockCount;
  return std::span<const EmbeddedLockView>(kEmbeddedQwenLocks,
                                           kEmbeddedQwenLockCount);
}

Result<LocalRecipe> resolve_local_recipe(const ModelRoot &root,
                                         const Limits &limits) {
  return resolve_local_recipe(root, limits, builtin_qwen_locks());
}

Result<LocalRecipe>
resolve_local_recipe(const ModelRoot &root, const Limits &limits,
                     std::span<const EmbeddedLockView> registry) {
  const fs::path root_path(root.path);
  std::error_code error;
  if (!fs::is_directory(root_path, error) || error) {
    return fail<LocalRecipe>(io_error("model root is not a directory: " +
                                      root.path));
  }
  const fs::path config_path = root_path / "config.json";
  const fs::path manifest_path = root_path / "manifest.json";
  const bool config_exists = fs::exists(config_path, error);
  if (error) {
    return fail<LocalRecipe>(io_error("cannot inspect config.json"));
  }
  const bool manifest_exists = fs::exists(manifest_path, error);
  if (error) {
    return fail<LocalRecipe>(io_error("cannot inspect manifest.json"));
  }

  if (config_exists) {
    auto config_bytes = read_bounded_file(
        config_path, limits.max_manifest_bytes, "config.json");
    if (!config_bytes) {
      return fail<LocalRecipe>(config_bytes.error());
    }
    const std::string config_sha =
        "sha256:" + sha256_hex(config_bytes.value());
    std::vector<const EmbeddedLockView *> matches;
    for (const EmbeddedLockView &entry : registry) {
      auto document = parse_bounded_json(entry.json, limits);
      if (!document) {
        return fail<LocalRecipe>(document.error());
      }
      if (!document.value().is_object()) {
        return fail<LocalRecipe>(
            invalid("model: embedded recipe lock must be an object"));
      }
      auto identity =
          read_config_file_identity(document.value(), limits);
      if (!identity) {
        return fail<LocalRecipe>(identity.error());
      }
      if (identity.value().sha256 == config_sha) {
        if (identity.value().bytes != config_bytes.value().size()) {
          return fail<LocalRecipe>(
              invalid("model: config file length disagrees with the lock"));
        }
        matches.push_back(&entry);
      }
    }
    if (matches.empty()) {
      return fail<LocalRecipe>(Error(StatusCode::unsupported_capability,
                                     "model: unverified config"));
    }
    if (matches.size() > 1) {
      return fail<LocalRecipe>(
          invalid("model: ambiguous recipe match"));
    }
    return parse_qwen_lock(*matches.front(), config_sha,
                           config_bytes.value().size(), root, limits,
                           manifest_exists);
  }

  if (!manifest_exists) {
    return fail<LocalRecipe>(
        io_error("cannot open " + manifest_path.string()));
  }
  auto manifest_text = read_bounded_file(
      manifest_path, limits.max_manifest_bytes, "manifest.json");
  if (!manifest_text) {
    return fail<LocalRecipe>(manifest_text.error());
  }
  auto spec_result = parse_model_spec(manifest_text.value(), limits);
  if (!spec_result) {
    return fail<LocalRecipe>(spec_result.error());
  }
  if (spec_result.value().architecture != Architecture::tiny_gqa) {
    return fail<LocalRecipe>(Error(StatusCode::unsupported_capability,
                                   "model: unverified architecture"));
  }
  return resolve_tiny(root, manifest_text.value(), limits);
}

} // namespace edgellm
