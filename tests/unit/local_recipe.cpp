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

// T-M1-09.resolve: local Qwen recipe resolution, checkpoint admission and
// bounded neglection of altered or contradictory roots.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/canonical_json.hpp"
#include "model/file_io.hpp"
#include "model/local_recipe.hpp"
#include "model/sha256.hpp"
#include "test_support.hpp"
#include "weights/loader.hpp"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

using edgellm::EmbeddedLockView;
using edgellm::Limits;
using edgellm::LocalRecipe;
using edgellm::ModelRoot;
using edgellm::StatusCode;

struct TempDir {
  fs::path path;
  TempDir() {
    std::string pattern =
        (fs::temp_directory_path() / "edgellm-m109-XXXXXX").string();
    const char *created = ::mkdtemp(pattern.data());
    if (created == nullptr) {
      std::perror("mkdtemp");
      std::abort();
    }
    path = created;
  }
  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;
  ~TempDir() {
    std::error_code error;
    fs::remove_all(path, error);
  }
};

void write_file(const fs::path &path, std::string_view bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string read_file(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

std::string digest_text(std::string_view text) {
  return "sha256:" + edgellm::sha256_hex(text);
}

std::string digest_json(const json &value) {
  return "sha256:" + edgellm::sha256_hex(edgellm::canonical_json(value));
}

json recompute_manifest_digest(json lock) {
  json copy = lock;
  if (copy["digests"].contains("manifest_sha256")) {
    copy["digests"].erase("manifest_sha256");
  }
  const std::string digest = digest_json(copy);
  lock["digests"]["manifest_sha256"] = digest;
  return lock;
}

const std::string kRevision = "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25";

json build_injected_lock(const std::string &config_bytes) {
  const json base = json::parse(
      edgellm::test::read_file("fixtures/qwen3-safetensors/manifest.json"));
  json lock;
  lock["schema"] = "edgellm.model-manifest/1";
  lock["id"] = "injected-qwen3";
  lock["architecture"] = "qwen3";
  lock["config"] = base["config"];
  lock["quantization"] = base["quantization"];
  lock["tensor_inventory"] = base["tensor_inventory"];
  const std::uint64_t bits = lock["quantization"]["bits"].get<std::uint64_t>();
  for (json &entry : lock["tensor_inventory"]) {
    if (entry.contains("logical_shape")) {
      continue;
    }
    if (entry["quantized"].get<bool>()) {
      const auto shape = entry["shape"].get<std::vector<std::uint64_t>>();
      entry["logical_shape"] = json::array({shape[0], shape[1] * 32u / bits});
    } else {
      entry["logical_shape"] = entry["shape"];
    }
  }
  lock["tied_aliases"] = base["tied_aliases"];
  lock["revision"] = {{"resolved_commit", kRevision},
                      {"requested", kRevision},
                      {"status", "PASS"}};
  lock["digests"] = base["digests"];
  lock["digests"].erase("manifest_sha256");
  lock["digests"]["inventory_sha256"] =
      digest_json(json{{"tensor_inventory", lock["tensor_inventory"]},
                       {"tied_aliases", lock["tied_aliases"]}});
  json bindings = json::array();
  for (const json &entry : lock["tensor_inventory"]) {
    if (entry["role"].get<std::string>() == "norm_weight") {
      continue;
    }
    bindings.push_back(json{{"name", entry["name"]},
                            {"role", entry["role"]},
                            {"dtype", entry["dtype"]},
                            {"shape", entry["shape"]},
                            {"logical_shape", entry["logical_shape"]}});
  }
  lock["digests"]["quantization_sha256"] =
      digest_json(json{{"quantization", lock["quantization"]},
                       {"bindings", bindings},
                       {"tied_aliases", lock["tied_aliases"]}});

  constexpr std::array<std::string_view, 6> kTokenizerFiles = {
      "added_tokens.json",       "merges.txt",
      "special_tokens_map.json", "tokenizer.json",
      "tokenizer_config.json",   "vocab.json"};
  const std::string dummy_sha = "sha256:" + std::string(64, '0');
  json tokenizer_files = json::array();
  json lock_files = json::array();
  for (const std::string_view name : kTokenizerFiles) {
    tokenizer_files.push_back({{"path", name},
                               {"bytes", 1},
                               {"sha256", dummy_sha},
                               {"role", "tokenizer"}});
    lock_files.push_back({{"path", name},
                          {"bytes", 1},
                          {"sha256", dummy_sha},
                          {"role", "tokenizer"}});
  }
  lock_files.push_back({{"path", "config.json"},
                        {"bytes", config_bytes.size()},
                        {"sha256", digest_text(config_bytes)},
                        {"role", "config"}});
  const fs::path source =
      fs::path(EDGELLM_SOURCE_DIR) / "fixtures" / "qwen3-safetensors";
  const std::string shard_bytes = read_file(source / "model.safetensors");
  const std::string index_bytes =
      read_file(source / "model.safetensors.index.json");
  lock_files.push_back({{"path", "model.safetensors"},
                        {"bytes", shard_bytes.size()},
                        {"sha256", digest_text(shard_bytes)},
                        {"role", "shard"}});
  lock_files.push_back({{"path", "model.safetensors.index.json"},
                        {"bytes", index_bytes.size()},
                        {"sha256", digest_text(index_bytes)},
                        {"role", "shard_index"}});
  lock["files"] = std::move(lock_files);
  lock["digests"]["weight_sha256"] =
      digest_json(json::array({json{{"path", "model.safetensors"},
                                    {"bytes", shard_bytes.size()},
                                    {"sha256", digest_text(shard_bytes)}}}));

  json tokenizer;
  tokenizer["kind"] = "hf-byte-level-bpe";
  tokenizer["digest"] = "sha256:" + std::string(64, '1');
  tokenizer["vocab_sha256"] = "sha256:" + std::string(64, '2');
  tokenizer["merges_sha256"] = "sha256:" + std::string(64, '3');
  tokenizer["revision"] = kRevision;
  tokenizer["template"] = {{"name", "qwen-chatml"},
                           {"sha256", "sha256:" + std::string(64, '4')}};
  tokenizer["ordered_stop_ids"] =
      json::array({base["tokenizer"]["special_tokens"]["eos"]["id"]});
  tokenizer["files"] = std::move(tokenizer_files);
  tokenizer["special_tokens"] = base["tokenizer"]["special_tokens"];
  lock["tokenizer"] = std::move(tokenizer);
  return recompute_manifest_digest(std::move(lock));
}

struct InjectedRoot {
  TempDir temp;
  fs::path root;
  json lock;
  std::string config_bytes = R"({"injected":"config"})";
  std::vector<EmbeddedLockView> registry;
  std::string lock_text;

  InjectedRoot() {
    root = temp.path / "model-view";
    fs::create_directories(root);
    lock = build_injected_lock(config_bytes);
    lock_text = lock.dump();
    registry.push_back({"injected-qwen3", lock_text});
    write_file(root / "config.json", config_bytes);
    const fs::path source =
        fs::path(EDGELLM_SOURCE_DIR) / "fixtures" / "qwen3-safetensors";
    fs::copy_file(source / "model.safetensors", root / "model.safetensors");
    fs::copy_file(source / "model.safetensors.index.json",
                  root / "model.safetensors.index.json");
  }

  void rebuild_lock() {
    lock_text = lock.dump();
    registry.clear();
    registry.push_back({"injected-qwen3", lock_text});
  }
};

// Run one isolated mutation on a fresh injected root.
template <typename Mutation>
void expect_rejected(const char *label, Mutation mutate,
                     StatusCode expected_code = StatusCode::invalid_argument) {
  InjectedRoot context;
  mutate(context);
  const auto result = edgellm::resolve_local_recipe(
      ModelRoot{context.root.string()}, Limits{}, context.registry);
  if (result) {
    std::fprintf(stderr, "FAIL: %s unexpectedly resolved\n", label);
    ++edgellm::test::failures;
    return;
  }
  if (result.error().code() != expected_code) {
    std::fprintf(stderr, "FAIL: %s returned code %d (%s), expected %d\n", label,
                 static_cast<int>(result.error().code()),
                 std::string(result.error().context()).c_str(),
                 static_cast<int>(expected_code));
    ++edgellm::test::failures;
  }
}

void test_tiny_fixture() {
  const fs::path root = fs::path(EDGELLM_SOURCE_DIR) / "fixtures" / "tiny-gqa";
  auto recipe =
      edgellm::resolve_local_recipe(ModelRoot{root.string()}, Limits{});
  CHECK(recipe.has_value());
  if (!recipe) {
    std::fprintf(stderr, "tiny failure: %s\n",
                 std::string(recipe.error().context()).c_str());
    return;
  }
  CHECK(recipe.value().tiny);
  CHECK(recipe.value().spec.architecture == edgellm::Architecture::tiny_gqa);
  CHECK(recipe.value().lock_id == "tiny-gqa");
  CHECK(recipe.value().tokenizer_digest ==
        "sha256:"
        "ac34141bac924f27db46e36089073d4152617ccd18e7ef131ea87d7c88b6c1ad");
}

void test_injected_positive() {
  InjectedRoot context;
  auto recipe = edgellm::resolve_local_recipe(ModelRoot{context.root.string()},
                                              Limits{}, context.registry);
  CHECK(recipe.has_value());
  if (!recipe) {
    std::fprintf(stderr, "injected positive failure: %s\n",
                 std::string(recipe.error().context()).c_str());
    return;
  }
  CHECK(recipe.value().spec.architecture == edgellm::Architecture::qwen3);
  CHECK(recipe.value().lock_id == "injected-qwen3");
  CHECK(recipe.value().revision == kRevision);
  CHECK(recipe.value().config_file_sha256 == digest_text(context.config_bytes));
  CHECK(recipe.value().tokenizer_files.size() == 6);
  CHECK(recipe.value().ordered_stop_ids == std::vector<edgellm::TokenId>{257});
  CHECK(recipe.value().checkpoint.ranges.size() ==
        context.lock["tensor_inventory"].size());
  CHECK(recipe.value().checkpoint.shards.size() == 1);
  CHECK(recipe.value().checkpoint.shards[0].name == "model.safetensors");
  CHECK(recipe.value().checkpoint.shards[0].bytes ==
        read_file(fs::path(EDGELLM_SOURCE_DIR) / "fixtures" /
                  "qwen3-safetensors" / "model.safetensors")
            .size());

  // An identical local manifest beside config.json remains compatible.
  write_file(context.root / "manifest.json", context.lock_text);
  auto with_manifest = edgellm::resolve_local_recipe(
      ModelRoot{context.root.string()}, Limits{}, context.registry);
  CHECK(with_manifest.has_value());
  if (with_manifest) {
    CHECK(with_manifest.value().lock_id == recipe.value().lock_id);
    CHECK(with_manifest.value().checkpoint.ranges.size() ==
          recipe.value().checkpoint.ranges.size());
  }
}

void test_injected_negative_mutations() {
  expect_rejected("missing shard", [](InjectedRoot &context) {
    fs::remove(context.root / "model.safetensors");
  });
  expect_rejected("extra shard", [](InjectedRoot &context) {
    write_file(context.root / "extra.safetensors", "");
  });
  expect_rejected("truncated shard", [](InjectedRoot &context) {
    fs::resize_file(context.root / "model.safetensors", 100);
  });
  expect_rejected("altered shard byte", [](InjectedRoot &context) {
    const auto path = context.root / "model.safetensors";
    std::string bytes = read_file(path);
    bytes[bytes.size() - 1] ^= 0x01;
    write_file(path, bytes);
  });
  expect_rejected(
      "swapped config",
      [](InjectedRoot &context) {
        write_file(context.root / "config.json", "{\"other\":1}");
      },
      StatusCode::unsupported_capability);
  expect_rejected("wrong index", [](InjectedRoot &context) {
    const auto path = context.root / "model.safetensors.index.json";
    std::string bytes = read_file(path);
    bytes.push_back(' ');
    write_file(path, bytes);
  });
  expect_rejected("escaping path", [](InjectedRoot &context) {
    context.lock["files"][0]["path"] = "../escape.safetensors";
    context.lock = recompute_manifest_digest(std::move(context.lock));
    context.rebuild_lock();
  });
  expect_rejected("wrong tensor shape", [](InjectedRoot &context) {
    auto &inventory = context.lock["tensor_inventory"];
    inventory[0]["shape"] = json::array({999});
    context.lock["digests"]["inventory_sha256"] =
        digest_json(json{{"tensor_inventory", inventory},
                         {"tied_aliases", context.lock["tied_aliases"]}});
    context.lock = recompute_manifest_digest(std::move(context.lock));
    context.rebuild_lock();
  });
  expect_rejected("conflicting manifest", [](InjectedRoot &context) {
    write_file(context.root / "manifest.json",
               edgellm::test::read_file("fixtures/tiny-gqa/manifest.json"));
  });
  expect_rejected("conflicting qwen manifest", [](InjectedRoot &context) {
    json manifest = context.lock;
    manifest["config"]["hidden_size"] = 32;
    write_file(context.root / "manifest.json", manifest.dump());
  });
  expect_rejected("conflicting local template lock", [](InjectedRoot &context) {
    json manifest = context.lock;
    manifest["tokenizer"]["template"]["sha256"] =
        "sha256:" + std::string(64, '0');
    write_file(context.root / "manifest.json", manifest.dump());
  });
  expect_rejected(
      "conflicting local tokenizer lock", [](InjectedRoot &context) {
        json manifest = context.lock;
        manifest["tokenizer"]["digest"] = "sha256:" + std::string(64, '0');
        write_file(context.root / "manifest.json", manifest.dump());
      });
  expect_rejected("conflicting local vocab lock", [](InjectedRoot &context) {
    json manifest = context.lock;
    manifest["tokenizer"]["vocab_sha256"] = "sha256:" + std::string(64, '0');
    write_file(context.root / "manifest.json", manifest.dump());
  });
  expect_rejected("conflicting local merges lock", [](InjectedRoot &context) {
    json manifest = context.lock;
    manifest["tokenizer"]["merges_sha256"] = "sha256:" + std::string(64, '0');
    write_file(context.root / "manifest.json", manifest.dump());
  });
  expect_rejected("conflicting local shard lock", [](InjectedRoot &context) {
    json manifest = context.lock;
    for (json &entry : manifest["files"]) {
      if (entry["role"] == "shard") {
        entry["sha256"] = "sha256:" + std::string(64, '0');
      }
    }
    write_file(context.root / "manifest.json", manifest.dump());
  });
  expect_rejected("conflicting local index lock", [](InjectedRoot &context) {
    json manifest = context.lock;
    for (json &entry : manifest["files"]) {
      if (entry["role"] == "shard_index") {
        entry["sha256"] = "sha256:" + std::string(64, '0');
      }
    }
    write_file(context.root / "manifest.json", manifest.dump());
  });
  expect_rejected("conflicting local tokenizer digest summary",
                  [](InjectedRoot &context) {
                    json manifest = context.lock;
                    manifest["digests"]["tokenizer_sha256"] =
                        "sha256:" + std::string(64, '0');
                    write_file(context.root / "manifest.json", manifest.dump());
                  });
  expect_rejected(
      "conflicting local weight digest summary", [](InjectedRoot &context) {
        json manifest = context.lock;
        manifest["digests"]["weight_sha256"] = "sha256:" + std::string(64, '0');
        write_file(context.root / "manifest.json", manifest.dump());
      });
  expect_rejected(
      "oversized input",
      [](InjectedRoot &context) {
        write_file(context.root / "config.json",
                   std::string((2u << 20) + 1, ' '));
      },
      StatusCode::resource_exhausted);
  expect_rejected("ambiguous match", [](InjectedRoot &context) {
    context.registry.push_back(context.registry.front());
  });
  expect_rejected(
      "missing locked config file identity", [](InjectedRoot &context) {
        context.lock["files"].erase(6);
        context.lock = recompute_manifest_digest(std::move(context.lock));
        context.rebuild_lock();
      });
  expect_rejected("changed lock digest", [](InjectedRoot &context) {
    context.lock["digests"]["config_sha256"] = "sha256:" + std::string(64, 'e');
    context.lock = recompute_manifest_digest(std::move(context.lock));
    context.rebuild_lock();
  });
  expect_rejected(
      "missing manifest and config",
      [](InjectedRoot &context) { fs::remove(context.root / "config.json"); },
      StatusCode::io_error);
  expect_rejected(
      "manifest-only qwen lock",
      [](InjectedRoot &context) {
        fs::remove(context.root / "config.json");
        write_file(context.root / "manifest.json", context.lock_text);
      },
      StatusCode::unsupported_capability);
}

void verify_root_unchanged(const fs::path &root, const fs::path &lock_path) {
  auto lock_bytes =
      edgellm::detail::read_bounded_file(lock_path, 1u << 20, "lock");
  CHECK(lock_bytes.has_value());
  if (!lock_bytes) {
    return;
  }
  const json lock = json::parse(lock_bytes.value());
  std::vector<std::string> expected_names;
  for (const json &entry : lock["files"]) {
    const std::string path = entry["path"].get<std::string>();
    expected_names.push_back(path);
    const fs::path target = root / path;
    CHECK(fs::is_regular_file(target));
    if (!fs::is_regular_file(target)) {
      continue;
    }
    std::error_code error;
    const std::uint64_t size = fs::file_size(target, error);
    CHECK(!error && size == entry["bytes"].get<std::uint64_t>());
    auto digest = edgellm::detail::hash_file_bounded(target, size, path);
    CHECK(digest.has_value());
    if (digest) {
      CHECK(digest.value() == entry["sha256"].get<std::string>());
    }
  }
  std::vector<std::string> actual_names;
  for (const auto &entry : fs::directory_iterator(root)) {
    if (entry.is_regular_file()) {
      actual_names.push_back(entry.path().filename().string());
    }
  }
  std::ranges::sort(expected_names);
  std::ranges::sort(actual_names);
  CHECK(expected_names == actual_names);
}

void test_real_snapshot() {
  const char *root_env = std::getenv("QWEN25_MODEL_ROOT");
  const char *cases_env = std::getenv("QWEN25_CASES");
  (void)cases_env;
  std::error_code error;
  const bool root_present = root_env != nullptr && *root_env != '\0' &&
                            fs::is_directory(fs::path(root_env), error);
#ifdef __APPLE__
  CHECK(root_env != nullptr && *root_env != '\0');
  CHECK(root_present);
  CHECK(cases_env != nullptr && *cases_env != '\0');
#else
  if (!root_present) {
    std::printf("T-M1-09.resolve real snapshot: NOT_RUN (QWEN25_MODEL_ROOT "
                "not set)\n");
    std::printf("T-M1-09.resolve reference receipts: NOT_RUN\n");
    return;
  }
#endif
  if (!root_present) {
    return;
  }
  const fs::path real_root(root_env);

#ifdef __APPLE__
  const fs::path cases(cases_env);
  for (const auto &[relative, expected] :
       {std::pair{
            "acceptance/cli.json",
            "3b9d0645a871bb3379d791d9bfd47c9126c6da2b3a69b1b8d71de9cf8d24e77c"},
        std::pair{
            "acceptance/prompt-ids.json",
            "20f4165b7d2d8c80f61f3f6b890383bd2392495de12165b1c223a10d4fa03353"},
        std::pair{"short/fixture.json", "bef658ee59d4e90ec85fecc20b34089f9d6e62"
                                        "cead870019f879de9347ee0a1f"}}) {
    const fs::path path = cases / relative;
    CHECK(fs::is_regular_file(path));
    if (fs::is_regular_file(path)) {
      const auto bytes =
          edgellm::detail::read_bounded_file(path, 8u << 20, relative);
      CHECK(bytes.has_value());
      if (bytes) {
        CHECK("sha256:" + edgellm::sha256_hex(bytes.value()) ==
              std::string("sha256:") + expected);
      }
    }
  }
#endif

  std::string original = root_env;
  if (!original.empty() && original.back() != '/') {
    original.push_back('/');
  }
  auto resolved = edgellm::resolve_local_recipe(ModelRoot{original}, Limits{});
  CHECK(resolved.has_value());
  if (!resolved) {
    std::fprintf(stderr, "real root failure: %s\n",
                 std::string(resolved.error().context()).c_str());
    return;
  }
  const LocalRecipe &recipe = resolved.value();
  CHECK(!recipe.tiny);
  CHECK(recipe.lock_id == "qwen2.5-1.5b-instruct-4bit");
  CHECK(recipe.revision == "8b403126fc14f14cfc99bb4cfa72ecbc129ea677");
  CHECK(recipe.spec.architecture == edgellm::Architecture::qwen2);
  CHECK(recipe.spec.num_hidden_layers == 28);
  CHECK(recipe.spec.hidden_size == 1536);
  CHECK(recipe.spec.num_attention_heads == 12);
  CHECK(recipe.spec.num_key_value_heads == 2);
  CHECK(recipe.spec.head_dim == 128);
  CHECK(recipe.spec.quantization.scales_dtype == edgellm::DType::float16);
  CHECK(recipe.spec.quantization.biases_dtype == edgellm::DType::float16);
  CHECK(recipe.config_file_sha256 ==
        "sha256:"
        "636d3e2a15e8914b8cf82b05cc2288a811f9bd93c3bf1afc00cab701a70b47c0");
  CHECK(recipe.config_semantic_digest ==
        "sha256:"
        "f4c47af769de46ac59942d5b1dfb5b080faced0392aebd57985d78dcaf5af9ef");
  CHECK(recipe.checkpoint.ranges.size() == 732);
  CHECK(recipe.checkpoint.shards.size() == 1);
  CHECK(recipe.checkpoint.shards[0].bytes == 868628559);
  CHECK(recipe.tokenizer_files.size() == 6);
  CHECK(recipe.ordered_stop_ids == std::vector<edgellm::TokenId>{151645});
  CHECK(recipe.tokenizer_digest ==
        "sha256:"
        "825aedf00e24538d1b3fe379c260ddbd4f670035250270c28625c49ff3917a70");
  CHECK(recipe.template_sha256 ==
        "sha256:"
        "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4");

  // A renamed, read-only view with a trailing slash resolves to the same
  // identity. A symlink view avoids copying or touching the snapshot.
  TempDir view;
  const fs::path link = view.path / "renamed-model-view";
  fs::create_directory_symlink(real_root, link);
  std::string renamed = link.string();
  renamed.push_back('/');
  auto from_view = edgellm::resolve_local_recipe(ModelRoot{renamed}, Limits{});
  CHECK(from_view.has_value());
  if (from_view) {
    CHECK(from_view.value().lock_id == recipe.lock_id);
    CHECK(from_view.value().revision == recipe.revision);
    CHECK(from_view.value().checkpoint.ranges.size() == 732);
    CHECK(from_view.value().config_file_sha256 == recipe.config_file_sha256);
  }

  const fs::path lock_file = fs::path(EDGELLM_SOURCE_DIR) / "fixtures" /
                             "manifests" / "qwen2.5-1.5b-instruct.json";
  verify_root_unchanged(real_root, lock_file);
}

} // namespace

int main() {
  test_tiny_fixture();
  test_injected_positive();
  test_injected_negative_mutations();
  test_real_snapshot();
  if (edgellm::test::failures == 0) {
    std::printf("local_recipe: pass\n");
    return 0;
  }
  std::fprintf(stderr, "local_recipe: %d failures\n", edgellm::test::failures);
  return 1;
}
