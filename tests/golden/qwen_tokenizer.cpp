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

// T-M1-09.tokenizer: pinned Qwen2.5 NFC/pretokenization/BPE/added-token
// encoding, decode pieces, streaming stops and corrupted lock rejection.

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
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/canonical_json.hpp"
#include "model/file_io.hpp"
#include "model/local_recipe.hpp"
#include "model/sha256.hpp"
#include "test_support.hpp"
#include "tokenizer/qwen.hpp"
#include "tokenizer/stream_decoder.hpp"
#include "tokenizer/unicode_nfc.hpp"

namespace {

namespace fs = std::filesystem;
using edgellm::LocalRecipe;
using edgellm::ModelRoot;
using edgellm::QwenStreamingDetokenizer;
using edgellm::QwenTokenizer;
using edgellm::StreamDecoder;
using edgellm::TokenId;
using nlohmann::json;

#ifdef EDGELLM_QWEN3_TOKENIZER_TEST
constexpr bool kQwen3Mode = true;
constexpr const char *kRootEnvName = "QWEN3_MODEL_ROOT";
constexpr const char *kCasesEnvName = "QWEN3_CASES";
constexpr const char *kLockRelative = "fixtures/manifests/qwen3-4b.json";
constexpr const char *kVectorRelative = "fixtures/qwen3/tokenizer-vectors.json";
constexpr const char *kCaseLabel = "T-M1-10.tokenizer";
#else
constexpr bool kQwen3Mode = false;
constexpr const char *kRootEnvName = "QWEN25_MODEL_ROOT";
constexpr const char *kCasesEnvName = "QWEN25_CASES";
constexpr const char *kLockRelative =
    "fixtures/manifests/qwen2.5-1.5b-instruct.json";
constexpr const char *kVectorRelative =
    "fixtures/qwen2.5/tokenizer-vectors.json";
constexpr const char *kCaseLabel = "T-M1-09.tokenizer";
#endif

struct TempDir {
  fs::path path;
  TempDir() {
    std::string pattern =
        (fs::temp_directory_path() / "edgellm-qwentok-XXXXXX").string();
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

std::string from_hex(std::string_view hex) {
  std::string out;
  out.reserve(hex.size() / 2);
  for (std::size_t index = 0; index + 1 < hex.size(); index += 2) {
    const auto value = static_cast<char>(
        std::stoul(std::string(hex.substr(index, 2)), nullptr, 16));
    out.push_back(value);
  }
  return out;
}

std::string to_hex(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const char character : bytes) {
    const auto byte = static_cast<unsigned char>(character);
    out.push_back(kHex[byte >> 4]);
    out.push_back(kHex[byte & 0xF]);
  }
  return out;
}

std::string glyph_for_byte(std::uint32_t byte) {
  std::uint32_t code_point = 0;
  if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
      (byte >= 174 && byte <= 255)) {
    code_point = byte;
  } else {
    std::uint32_t next = 256;
    for (std::uint32_t candidate = 0; candidate < 256; ++candidate) {
      const bool identity = (candidate >= 33 && candidate <= 126) ||
                            (candidate >= 161 && candidate <= 172) ||
                            (candidate >= 174 && candidate <= 255);
      if (!identity && candidate == byte) {
        code_point = next;
        break;
      }
      if (!identity) {
        ++next;
      }
    }
  }
  std::string out;
  if (code_point < 0x80) {
    out.push_back(static_cast<char>(code_point));
  } else if (code_point < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  }
  return out;
}

struct SyntheticRoot {
  TempDir temp;
  fs::path root;
  LocalRecipe recipe;
  std::unordered_map<std::string, std::string> files;

  SyntheticRoot() {
    root = temp.path / "model";
    fs::create_directories(root);
    constexpr std::string_view kRegex =
        R"REGEX((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)REGEX";
    json vocab = json::object();
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
      vocab[glyph_for_byte(byte)] = byte;
    }
    vocab["Ġt"] = 259;
    const json tokenizer_json = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"normalizer", {{"type", "NFC"}}},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           json::array({{{"type", "Split"},
                         {"pattern", {{"Regex", std::string(kRegex)}}},
                         {"behavior", "Isolated"},
                         {"invert", false}},
                        {{"type", "ByteLevel"},
                         {"add_prefix_space", false},
                         {"trim_offsets", false},
                         {"use_regex", false}}})}}},
        {"post_processor",
         {{"type", "ByteLevel"},
          {"add_prefix_space", false},
          {"trim_offsets", false},
          {"use_regex", false}}},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", false},
          {"trim_offsets", false},
          {"use_regex", false}}},
        {"added_tokens", json::array({{{"id", 256},
                                       {"content", "<|im_start|>"},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"special", true}},
                                      {{"id", 257},
                                       {"content", "<|im_end|>"},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"special", true}},
                                      {{"id", 258},
                                       {"content", "<|endoftext|>"},
                                       {"single_word", false},
                                       {"lstrip", false},
                                       {"rstrip", false},
                                       {"normalized", false},
                                       {"special", true}}})},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", false},
          {"vocab", vocab},
          {"merges", json::array({"Ġ t"})}}},
    };
    const json config_json = {
        {"chat_template", "synthetic-template"},
        {"add_bos_token", false},
    };
    files = {
        {"added_tokens.json", "{}"},
        {"merges.txt", "Ġ t\n"},
        {"special_tokens_map.json", "{}"},
        {"tokenizer.json", tokenizer_json.dump()},
        {"tokenizer_config.json", config_json.dump()},
        {"vocab.json", "{}"},
    };
    recipe.spec.architecture = edgellm::Architecture::qwen2;
    recipe.spec.vocab_size = 260;
    recipe.spec.special_tokens.eos = 257;
    recipe.spec.special_tokens.pad = 258;
    recipe.tiny = false;
    recipe.template_sha256 =
        digest_text(config_json["chat_template"].get<std::string>());
    recipe.vocab_sha256 = digest_json(vocab);
    recipe.merges_sha256 = digest_json(json::array({"Ġ t"}));
    recipe.ordered_stop_ids = {257};
    recipe.lock_id = "synthetic";
    recipe.tokenizer_files.clear();
    for (const auto &[name, content] : files) {
      recipe.tokenizer_files.push_back(edgellm::ManifestFile{
          name, content.size(), digest_text(content), "tokenizer"});
      write_file(root / name, content);
    }
    // Keep the required file order explicit; the map above sorts by name.
    recipe.tokenizer_files.clear();
    for (const std::string_view name :
         {"added_tokens.json", "merges.txt", "special_tokens_map.json",
          "tokenizer.json", "tokenizer_config.json", "vocab.json"}) {
      const std::string &content = files.at(std::string(name));
      recipe.tokenizer_files.push_back(
          edgellm::ManifestFile{std::string(name), content.size(),
                                digest_text(content), "tokenizer"});
    }
  }

  void replace_file(const std::string &name, std::string content,
                    bool update_recipe = true) {
    files[name] = content;
    write_file(root / name, content);
    if (update_recipe) {
      for (edgellm::ManifestFile &file : recipe.tokenizer_files) {
        if (file.path == name) {
          file.bytes = content.size();
          file.sha256 = digest_text(content);
        }
      }
    }
  }
};

void test_nfc() {
  auto composed = edgellm::normalize_nfc("e\xCC\x81");
  CHECK(composed.has_value());
  if (composed) {
    CHECK(composed.value() == "\xC3\xA9");
  }
  for (const auto &[input_hex, expected_hex] :
       std::vector<std::pair<std::string, std::string>>{
           {"", ""},
           {"c3a9", "c3a9"},
           {"65cc81", "c3a9"},
           {"61cca7cc81", "c3a1cca7"},
           {"e18480e185a1e186a8", "eab081"},
           {"eab080", "eab080"},
           {"e284ab", "c385"},
           {"e284a6", "cea9"},
           {"e0bdb3", "e0bdb1e0bdb2"},
           {"e1b88acca3", "e1b88ccc87"},
           {"44cc87cca3", "e1b88ccc87"},
           {"eab080", "eab080"},
           {"e384b1e185a1", "e384b1e185a1"},
       }) {
    const std::string input = from_hex(input_hex);
    auto actual = edgellm::normalize_nfc(input);
    CHECK(actual.has_value());
    if (actual) {
      if (to_hex(actual.value()) != expected_hex) {
        std::fprintf(stderr, "FAIL: NFC %s -> %s expected %s\n",
                     input_hex.c_str(), to_hex(actual.value()).c_str(),
                     expected_hex.c_str());
        ++edgellm::test::failures;
      }
    }
  }
  CHECK(!edgellm::normalize_nfc("\xC3").has_value());
  CHECK(!edgellm::normalize_nfc("\xFF").has_value());
  CHECK(!edgellm::normalize_nfc("\xC0\xAF").has_value());
}

void test_synthetic_tokenizer() {
  SyntheticRoot context;
  auto loaded = edgellm::load_qwen_tokenizer(ModelRoot{context.root.string()},
                                             context.recipe);
  CHECK(loaded.has_value());
  if (!loaded) {
    std::fprintf(stderr, "synthetic load failed: %s\n",
                 std::string(loaded.error().context()).c_str());
    return;
  }
  const QwenTokenizer &tokenizer = loaded.value();
  CHECK(tokenizer.ordered_stop_ids() == std::vector<TokenId>{257});

  auto ids = tokenizer.encode("ok");
  CHECK(ids.has_value() && ids.value() == (std::vector<TokenId>{111, 107}));

  ids = tokenizer.encode(" t");
  CHECK(ids.has_value() && ids.value() == (std::vector<TokenId>{259}));

  ids = tokenizer.encode("e\xCC\x81");
  CHECK(ids.has_value() && ids.value() == (std::vector<TokenId>{195, 169}));

  ids = tokenizer.encode("<|im_start|>ok<|im_end|>");
  CHECK(ids.has_value() &&
        ids.value() == (std::vector<TokenId>{256, 111, 107, 257}));

  ids = tokenizer.encode("a   b");
  CHECK(ids.has_value());
  if (ids) {
    // Pretokenizer splits "a", "  ", " b" -> byte BPE without space merge.
    CHECK(ids.value() == (std::vector<TokenId>{97, 32, 32, 32, 98}));
  }

  auto rendered = tokenizer.render_user("hi");
  CHECK(rendered.has_value());
  if (rendered) {
    CHECK(rendered.value().find(
              "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
              "You are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\nhi<|im_end|>\n"
              "<|im_start|>assistant\n") != std::string::npos);
    auto encoded_user = tokenizer.encode_user("hi");
    auto encoded_render = tokenizer.encode(rendered.value());
    CHECK(encoded_user.has_value() && encoded_render.has_value() &&
          encoded_user.value() == encoded_render.value());
    if (encoded_user) {
      CHECK(!encoded_user.value().empty());
      CHECK(encoded_user.value().front() == 256);
    }
  }
  CHECK(!tokenizer.encode_user("hi", true).has_value());

  CHECK(!tokenizer.encode("\xC3").has_value());
  CHECK(!tokenizer.encode("\xFF").has_value());
  CHECK(!tokenizer.decode_piece(-1).has_value());
  CHECK(!tokenizer.decode_piece(260).has_value());
  CHECK(!tokenizer.decode_piece(151645).has_value());
  auto literal = tokenizer.decode_piece(256);
  CHECK(literal.has_value() && literal.value() == "<|im_start|>");
  literal = tokenizer.decode_piece(259);
  CHECK(literal.has_value() && literal.value() == " t");
  literal = tokenizer.decode_piece(32);
  CHECK(literal.has_value() && literal.value() == " ");

  // StreamDecoder through decode_piece: split UTF-8, split stop, mid-piece
  // stop, overlapping stops, partial EOF prefix and incomplete final bytes.
  {
    auto decoder = StreamDecoder::create({}).value();
    std::string output;
    for (const TokenId id : {240, 159, 153, 130}) {
      auto piece = tokenizer.decode_piece(id);
      CHECK(piece.has_value());
      if (piece) {
        output += decoder.feed(piece.value());
      }
    }
    output += decoder.finish();
    CHECK(output == "🙂");
  }
  {
    auto decoder = StreamDecoder::create({"STOP"}).value();
    std::string output;
    for (const TokenId id : {83, 84, 79, 80}) {
      auto piece = tokenizer.decode_piece(id);
      CHECK(piece.has_value());
      if (piece) {
        output += decoder.feed(piece.value());
      }
    }
    CHECK(decoder.matched_stop());
    CHECK(output.empty());
    CHECK(decoder.finish().empty());
  }
  {
    auto decoder = StreamDecoder::create({"im_"}).value();
    auto piece = tokenizer.decode_piece(256);
    CHECK(piece.has_value());
    CHECK(decoder.feed(piece.value()) == "<|");
    CHECK(decoder.matched_stop());
  }
  {
    auto decoder = StreamDecoder::create({"###"}).value();
    std::string output;
    for (const TokenId id : {35, 35}) {
      auto piece = tokenizer.decode_piece(id);
      CHECK(piece.has_value());
      if (piece) {
        output += decoder.feed(piece.value());
      }
    }
    CHECK(!decoder.matched_stop());
    CHECK(output.empty());
    CHECK(decoder.buffered() == "##");
    CHECK(decoder.buffered().size() <= 3);
    CHECK(decoder.finish() == "##");
  }
  {
    auto decoder = StreamDecoder::create({"ab", "bc"}).value();
    auto a = tokenizer.decode_piece(97);
    auto b = tokenizer.decode_piece(98);
    CHECK(a.has_value() && b.has_value());
    CHECK(decoder.feed(a.value()).empty());
    CHECK(decoder.feed(b.value()).empty());
    CHECK(decoder.matched_stop());
  }
  {
    auto decoder = StreamDecoder::create({}).value();
    auto piece = tokenizer.decode_piece(240);
    CHECK(piece.has_value());
    CHECK(decoder.feed(piece.value()).empty());
    CHECK(decoder.finish().empty());
  }
  // Locked MLX-LM final detokenizer bytes with bounded eager emission: hold
  // only an incomplete UTF-8 suffix, emit decided U+FFFD replacements and
  // deferred standalone spaces immediately, trim one leading space, and
  // finalize incomplete bytes as U+FFFD.
  {
    QwenStreamingDetokenizer detok;
    CHECK(detok.add_piece(std::string_view("\xF0\x9F", 2)).empty());
    CHECK(detok.pending_bytes() == 2);
    CHECK(detok.pending_bytes() <= QwenStreamingDetokenizer::kMaxPendingBytes);
    CHECK(detok.add_piece(std::string_view("\x99\x82", 2)) == "🙂");
    CHECK(detok.pending_bytes() == 0);
    CHECK(detok.finalize().empty());
    // Invalid trailing bytes are decided immediately.
    CHECK(detok.add_piece(std::string_view("\x8D", 1)) ==
          std::string_view("\xEF\xBF\xBD", 3));
    CHECK(detok.pending_bytes() == 0);
    CHECK(detok.finalize().empty());
    // Truncated valid sequence is held until finalization.
    CHECK(detok.add_piece(std::string_view("\xF0\x9F", 2)).empty());
    CHECK(detok.finalize() == std::string_view("\xEF\xBF\xBD", 3));
    detok.reset();
    CHECK(detok.add_piece(" ").empty());
    CHECK(detok.add_piece(" ") == " ");
    CHECK(detok.finalize().empty());
    detok.reset();
    CHECK(detok.add_piece(" ").empty());
    CHECK(detok.add_piece("A") == "A");
    // Maximal-subpart replacement matches Python decode("utf-8", "replace").
    detok.reset();
    CHECK(detok.add_piece(std::string_view("\xE4", 1)).empty());
    CHECK(detok.pending_bytes() == 1);
    CHECK(detok.add_piece(std::string_view("\x80", 1)).empty());
    CHECK(detok.pending_bytes() == 2);
    CHECK(detok.add_piece("A") == std::string_view("\xEF\xBF\xBD"
                                                   "A",
                                                   4));
    CHECK(detok.pending_bytes() == 0);
    // Token 188 raw byte zero maps through the locked streaming byte decoder.
    detok.reset();
    CHECK(detok.add_piece(std::string_view("\0", 1)) ==
          std::string_view("\xC4\x80", 2));
    CHECK(detok.finalize().empty());
  }
  {
    // A long run of spaces stays bounded and trims only the leading one.
    QwenStreamingDetokenizer detok;
    std::size_t emitted = 0;
    for (std::size_t index = 0; index < 2048; ++index) {
      const std::string piece = detok.add_piece(" ");
      emitted += piece.size();
      CHECK(piece.size() <= 1);
      CHECK(detok.pending_bytes() == 0);
    }
    CHECK(emitted == 2047);
    CHECK(detok.finalize().empty());
  }
  {
    // The trimmed leading space never completes a stop; the second space is
    // emitted immediately and completes a single-space stop.
    auto decoder = StreamDecoder::create({" "}).value();
    QwenStreamingDetokenizer detok;
    CHECK(decoder.feed(detok.add_piece(" ")).empty());
    CHECK(!decoder.matched_stop());
    CHECK(decoder.feed(detok.add_piece(" ")).empty());
    CHECK(decoder.matched_stop());
  }
}

void test_synthetic_corruption() {
  {
    SyntheticRoot context;
    context.replace_file("tokenizer.json",
                         context.files["tokenizer.json"] + " ", false);
    CHECK(!edgellm::load_qwen_tokenizer(ModelRoot{context.root.string()},
                                        context.recipe)
               .has_value());
  }
  {
    SyntheticRoot context;
    json document = json::parse(context.files["tokenizer.json"]);
    document["model"]["vocab"]["o"] = 107;
    document["model"]["vocab"]["k"] = 111;
    context.replace_file("tokenizer.json", document.dump());
    auto failed = edgellm::load_qwen_tokenizer(ModelRoot{context.root.string()},
                                               context.recipe);
    CHECK(!failed.has_value());
    if (failed) {
      CHECK(false);
    } else {
      CHECK(failed.error().code() ==
            edgellm::StatusCode::unsupported_capability);
    }
  }
  {
    SyntheticRoot context;
    json document = json::parse(context.files["tokenizer.json"]);
    document["model"]["merges"] = json::array({"Ġ o"});
    context.replace_file("tokenizer.json", document.dump());
    auto failed = edgellm::load_qwen_tokenizer(ModelRoot{context.root.string()},
                                               context.recipe);
    CHECK(!failed.has_value());
    if (failed) {
      CHECK(failed.error().code() ==
            edgellm::StatusCode::unsupported_capability);
    }
  }
  {
    SyntheticRoot context;
    json document = json::parse(context.files["tokenizer_config.json"]);
    document["chat_template"] = "changed-template";
    context.replace_file("tokenizer_config.json", document.dump());
    auto failed = edgellm::load_qwen_tokenizer(ModelRoot{context.root.string()},
                                               context.recipe);
    CHECK(!failed.has_value());
    if (failed) {
      CHECK(failed.error().code() ==
            edgellm::StatusCode::unsupported_capability);
    }
  }
  {
    SyntheticRoot context;
    fs::remove(context.root / "vocab.json");
    auto failed = edgellm::load_qwen_tokenizer(ModelRoot{context.root.string()},
                                               context.recipe);
    CHECK(!failed.has_value());
    if (failed) {
      CHECK(failed.error().code() == edgellm::StatusCode::io_error);
    }
  }
}

void check_ids_against(const std::vector<TokenId> &actual, const json &expected,
                       const char *label) {
  std::vector<TokenId> wanted;
  for (const json &value : expected) {
    wanted.push_back(value.get<TokenId>());
  }
  if (actual != wanted) {
    std::fprintf(stderr, "FAIL: %s token IDs differ\n", label);
    ++edgellm::test::failures;
  }
}

void test_synthetic_qwen3_template() {
  SyntheticRoot context;
  context.recipe.spec.architecture = edgellm::Architecture::qwen3;
  // Also exercise the Qwen3 tokenizer.json merge representation: [left, right]
  // string pairs instead of "left right" strings.
  json document = json::parse(context.files.at("tokenizer.json"));
  document["model"]["merges"] = json::array({json::array({"Ġ", "t"})});
  context.replace_file("tokenizer.json", document.dump());
  context.recipe.merges_sha256 = digest_json(document["model"]["merges"]);
  auto loaded = edgellm::load_qwen_tokenizer(ModelRoot{context.root.string()},
                                             context.recipe);
  CHECK(loaded.has_value());
  if (!loaded) {
    std::fprintf(stderr, "synthetic qwen3 load failed: %s\n",
                 std::string(loaded.error().context()).c_str());
    return;
  }
  const QwenTokenizer &tokenizer = loaded.value();
  const std::string prefix =
      "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
  auto default_render = tokenizer.render_user("hi");
  CHECK(default_render.has_value());
  if (default_render) {
    CHECK(default_render.value() == prefix + "<think>\n\n</think>\n\n");
    CHECK(default_render.value().find("You are Qwen") == std::string::npos);
  }
  auto explicit_false = tokenizer.render_user("hi", false);
  CHECK(explicit_false.has_value());
  if (explicit_false && default_render) {
    CHECK(explicit_false.value() == default_render.value());
  }
  auto explicit_true = tokenizer.render_user("hi", true);
  CHECK(explicit_true.has_value());
  if (explicit_true) {
    CHECK(explicit_true.value() == prefix);
  }
  auto ids_false = tokenizer.encode_user("hi", false);
  auto ids_default = tokenizer.encode_user("hi");
  CHECK(ids_false.has_value() && ids_default.has_value());
  if (ids_false && ids_default) {
    CHECK(ids_false.value() == ids_default.value());
  }
  auto ids_true = tokenizer.encode_user("hi", true);
  CHECK(ids_true.has_value());
  if (ids_true && ids_false) {
    CHECK(ids_true.value() != ids_false.value());
  }
}

void test_real_vectors() {
  (void)kCaseLabel;
  const char *root_env = std::getenv(kRootEnvName);
  const char *cases_env = std::getenv(kCasesEnvName);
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
    std::printf("%s real snapshot vectors: NOT_RUN (%s not set)\n", kCaseLabel,
                kRootEnvName);
    return;
  }
#endif
  if (!root_present) {
    return;
  }
#ifdef __APPLE__
  if constexpr (kQwen3Mode) {
    CHECK(fs::is_regular_file(fs::path(cases_env) / "false" / "cli.json"));
    CHECK(fs::is_regular_file(fs::path(cases_env) / "true" / "cli.json"));
    CHECK(
        fs::is_regular_file(fs::path(cases_env) / "false" / "prompt-ids.json"));
    CHECK(
        fs::is_regular_file(fs::path(cases_env) / "true" / "prompt-ids.json"));
  } else {
    CHECK(fs::is_regular_file(fs::path(cases_env) / "acceptance" / "cli.json"));
  }
#endif
  auto resolved =
      edgellm::resolve_local_recipe(ModelRoot{root_env}, edgellm::Limits{});
  CHECK(resolved.has_value());
  if (!resolved) {
    std::fprintf(stderr, "real resolve failed: %s\n",
                 std::string(resolved.error().context()).c_str());
    return;
  }
  auto loaded =
      edgellm::load_qwen_tokenizer(ModelRoot{root_env}, resolved.value());
  CHECK(loaded.has_value());
  if (!loaded) {
    std::fprintf(stderr, "real tokenizer load failed: %s\n",
                 std::string(loaded.error().context()).c_str());
    return;
  }
  const QwenTokenizer &tokenizer = loaded.value();
  const json vectors = json::parse(edgellm::test::read_file(kVectorRelative));
  CHECK(vectors["lock_sha256"].get<std::string>() ==
        edgellm::sha256_hex(edgellm::test::read_file(kLockRelative)));

  for (const json &entry : vectors["raw_cases"]) {
    const std::string id = entry["id"].get<std::string>();
    const std::string text =
        from_hex(entry["text_utf8_hex"].get<std::string>());
    auto ids = tokenizer.encode(text);
    CHECK(ids.has_value());
    if (!ids) {
      continue;
    }
    check_ids_against(ids.value(), entry["token_ids"], id.c_str());
    QwenStreamingDetokenizer detokenizer;
    std::string decoded;
    for (std::size_t index = 0; index < ids.value().size(); ++index) {
      auto piece = tokenizer.decode_piece(ids.value()[index]);
      CHECK(piece.has_value());
      if (!piece) {
        continue;
      }
      const std::string expected_piece =
          from_hex(entry["decode_pieces_hex"][index].get<std::string>());
      if (piece.value() != expected_piece) {
        std::fprintf(stderr, "FAIL: %s piece %zu differs\n", id.c_str(), index);
        ++edgellm::test::failures;
      }
      decoded += detokenizer.add_piece(piece.value());
    }
    decoded += detokenizer.finalize();
    if (to_hex(decoded) != entry["decoded_utf8_hex"].get<std::string>()) {
      std::fprintf(stderr, "FAIL: %s decoded bytes differ\n", id.c_str());
      ++edgellm::test::failures;
    }
  }

  for (const json &entry : vectors["templated_cases"]) {
    const std::string id = entry["id"].get<std::string>();
    const std::string user =
        from_hex(entry["user_utf8_hex"].get<std::string>());
    const bool thinking = entry.value("enable_thinking", false);
    const std::string label =
        id + (thinking ? " (thinking on)" : " (thinking off)");
    auto rendered = tokenizer.render_user(user, thinking);
    CHECK(rendered.has_value());
    if (!rendered) {
      continue;
    }
    if (to_hex(rendered.value()) !=
        entry["rendered_utf8_hex"].get<std::string>()) {
      std::fprintf(stderr, "FAIL: %s rendered bytes differ\n", label.c_str());
      ++edgellm::test::failures;
    }
    if (!thinking) {
      auto default_rendered = tokenizer.render_user(user);
      CHECK(default_rendered.has_value());
      if (default_rendered) {
        CHECK(default_rendered.value() == rendered.value());
      }
    }
    auto ids = tokenizer.encode_user(user, thinking);
    CHECK(ids.has_value());
    if (!ids) {
      continue;
    }
    if (!thinking) {
      auto default_ids = tokenizer.encode_user(user);
      CHECK(default_ids.has_value());
      if (default_ids) {
        CHECK(default_ids.value() == ids.value());
      }
    }
    check_ids_against(ids.value(), entry["token_ids"], label.c_str());
    QwenStreamingDetokenizer detokenizer;
    std::string decoded;
    for (std::size_t index = 0; index < ids.value().size(); ++index) {
      auto piece = tokenizer.decode_piece(ids.value()[index]);
      CHECK(piece.has_value());
      if (!piece) {
        continue;
      }
      const std::string expected_piece =
          from_hex(entry["decode_pieces_hex"][index].get<std::string>());
      if (piece.value() != expected_piece) {
        std::fprintf(stderr, "FAIL: %s piece %zu differs\n", label.c_str(),
                     index);
        ++edgellm::test::failures;
      }
      decoded += detokenizer.add_piece(piece.value());
    }
    decoded += detokenizer.finalize();
    if (to_hex(decoded) != entry["decoded_utf8_hex"].get<std::string>()) {
      std::fprintf(stderr, "FAIL: %s decoded bytes differ\n", label.c_str());
      ++edgellm::test::failures;
    }
  }

  // Anchor from the pinned chat template and frozen input checks.
  const std::string prompt = "explain how kv cache works";
  auto anchor_ids = tokenizer.encode_user(prompt);
  CHECK(anchor_ids.has_value());
  auto le32_digest = [](const std::vector<TokenId> &ids) {
    edgellm::Sha256 hasher;
    for (const TokenId token : ids) {
      const std::array<std::uint8_t, 4> little{
          static_cast<std::uint8_t>(token & 0xFF),
          static_cast<std::uint8_t>((token >> 8) & 0xFF),
          static_cast<std::uint8_t>((token >> 16) & 0xFF),
          static_cast<std::uint8_t>((token >> 24) & 0xFF)};
      hasher.update(little);
    }
    return edgellm::hex_encode(hasher.finish());
  };
  if (anchor_ids) {
    if constexpr (kQwen3Mode) {
      CHECK(anchor_ids.value().size() == 17);
      CHECK(le32_digest(anchor_ids.value()) ==
            "13183deb4e5fdad6bd50635026520b5bec253f248f0891b3650d4bf2a6252dcd");
    } else {
      CHECK(anchor_ids.value().size() == 34);
      CHECK(le32_digest(anchor_ids.value()) ==
            "b49d40b9af0b289f8fc84532e0869e02dc5d0555807aec0eda1589598e2560cc");
    }
  }
  auto anchor_render = tokenizer.render_user(prompt);
  CHECK(anchor_render.has_value());
  if (anchor_render) {
    if constexpr (kQwen3Mode) {
      CHECK(edgellm::sha256_hex(anchor_render.value()) ==
            "8c7fe493fae706553f415628cf03ce52322f7435024cde60ee5329ddf84f0353");
      CHECK(anchor_render.value().find("You are Qwen") == std::string::npos);
      CHECK(anchor_render.value().ends_with("<think>\n\n</think>\n\n"));
    } else {
      CHECK(edgellm::sha256_hex(anchor_render.value()) ==
            "3042bc959a51c4334e531de5927fd2209ac20bac0af6ac4e42f77f5c5663cbb5");
    }
  }
  if constexpr (kQwen3Mode) {
    auto thinking_ids = tokenizer.encode_user(prompt, true);
    CHECK(thinking_ids.has_value());
    if (thinking_ids) {
      CHECK(thinking_ids.value().size() == 13);
      CHECK(le32_digest(thinking_ids.value()) ==
            "55dfe4d96a26290852d039292349d8bb88ffd744586565d12b99b5c49281f748");
    }
    auto thinking_render = tokenizer.render_user(prompt, true);
    CHECK(thinking_render.has_value());
    if (thinking_render) {
      CHECK(edgellm::sha256_hex(thinking_render.value()) ==
            "9deee8d9181836ed15337314f641ad79367d8505730ddd41aa0d473705a2ff6f");
      CHECK(thinking_render.value().find("<think>") == std::string::npos);
    }
    CHECK(tokenizer.decode_piece(151643).value() == "<|endoftext|>");
    CHECK(tokenizer.decode_piece(151644).value() == "<|im_start|>");
    CHECK(tokenizer.decode_piece(151645).value() == "<|im_end|>");
    CHECK(tokenizer.decode_piece(151667).value() == "<think>");
    CHECK(tokenizer.decode_piece(151668).value() == "</think>");
    CHECK(tokenizer.ordered_stop_ids() == std::vector<TokenId>{151645});
    CHECK(!tokenizer.decode_piece(151669).has_value());
    CHECK(!tokenizer.decode_piece(-1).has_value());
    CHECK(!tokenizer.decode_piece(151936).has_value());
    CHECK(tokenizer.encode_user("<|im_end|>", true).has_value());
  } else {
    CHECK(tokenizer.decode_piece(151643).value() == "<|endoftext|>");
    CHECK(tokenizer.decode_piece(151644).value() == "<|im_start|>");
    CHECK(tokenizer.decode_piece(151645).value() == "<|im_end|>");
    CHECK(tokenizer.ordered_stop_ids() == std::vector<TokenId>{151645});
    CHECK(!tokenizer.decode_piece(151665).has_value());
    CHECK(!tokenizer.decode_piece(-1).has_value());
    CHECK(!tokenizer.decode_piece(151936).has_value());
    CHECK(!tokenizer.encode_user("<|im_end|>", true).has_value());
  }

  // Single-token scan across every defined vocabulary ID against the locked
  // MLX-LM detokenizer's add_token/finalize bytes (including token 188).
  {
    const json &scan = vectors["streaming_single_token_scan"];
    edgellm::Sha256 hasher;
    std::size_t defined_ids = 0;
    const TokenId scan_end =
        scan.contains("max_id")
            ? static_cast<TokenId>(scan["max_id"].get<std::size_t>() + 1)
            : static_cast<TokenId>(scan["defined_ids"].get<std::size_t>());
    for (TokenId id = 0; id < scan_end; ++id) {
      auto piece = tokenizer.decode_piece(id);
      CHECK(piece.has_value());
      if (!piece) {
        continue;
      }
      ++defined_ids;
      QwenStreamingDetokenizer detokenizer;
      std::string rendered = detokenizer.add_piece(piece.value());
      CHECK(detokenizer.pending_bytes() <=
            QwenStreamingDetokenizer::kMaxPendingBytes);
      rendered += detokenizer.finalize();
      CHECK(detokenizer.pending_bytes() == 0);
      const auto length = static_cast<std::uint32_t>(rendered.size());
      const std::array<std::uint8_t, 4> little{
          static_cast<std::uint8_t>(length & 0xFF),
          static_cast<std::uint8_t>((length >> 8) & 0xFF),
          static_cast<std::uint8_t>((length >> 16) & 0xFF),
          static_cast<std::uint8_t>((length >> 24) & 0xFF)};
      hasher.update(little);
      hasher.update(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(rendered.data()),
          rendered.size()));
    }
    CHECK(defined_ids == scan["defined_ids"].get<std::size_t>());
    CHECK(edgellm::hex_encode(hasher.finish()) ==
          scan["sha256"].get<std::string>());
    auto raw188 = tokenizer.decode_piece(188);
    CHECK(raw188.has_value());
    if (raw188) {
      CHECK(to_hex(raw188.value()) ==
            scan["token_188"]["decode_piece_hex"].get<std::string>());
      QwenStreamingDetokenizer detokenizer;
      std::string rendered = detokenizer.add_piece(raw188.value());
      rendered += detokenizer.finalize();
      CHECK(to_hex(rendered) ==
            scan["token_188"]["rendered_utf8_hex"].get<std::string>());
    }
  }

  for (const json &entry : vectors["stream_cases"]) {
    const std::string id = entry["id"].get<std::string>();
    std::vector<std::string> stops;
    for (const json &stop : entry["stop_strings"]) {
      stops.push_back(stop.get<std::string>());
    }
    auto decoder = StreamDecoder::create(stops);
    CHECK(decoder.has_value());
    if (!decoder) {
      continue;
    }
    QwenStreamingDetokenizer detokenizer;
    const auto &token_ids = entry["token_ids"];
    const auto &pieces = entry["decode_pieces_hex"];
    const auto &expected_outputs = entry["feed_outputs_hex"];
    std::string combined;
    for (std::size_t index = 0; index < token_ids.size(); ++index) {
      auto piece = tokenizer.decode_piece(token_ids[index].get<TokenId>());
      CHECK(piece.has_value());
      if (!piece) {
        continue;
      }
      if (to_hex(piece.value()) != pieces[index].get<std::string>()) {
        std::fprintf(stderr, "FAIL: stream %s piece %zu differs\n", id.c_str(),
                     index);
        ++edgellm::test::failures;
      }
      const std::string text_piece = detokenizer.add_piece(piece.value());
      CHECK(detokenizer.pending_bytes() <=
            QwenStreamingDetokenizer::kMaxPendingBytes);
      const std::string emitted = decoder.value().feed(text_piece);
      if (to_hex(emitted) != expected_outputs[index].get<std::string>()) {
        std::fprintf(stderr, "FAIL: stream %s feed %zu differs\n", id.c_str(),
                     index);
        ++edgellm::test::failures;
      }
      combined += emitted;
    }
    CHECK(decoder.value().matched_stop() == entry["matched_stop"].get<bool>());
    std::string finish;
    if (!decoder.value().matched_stop()) {
      finish += decoder.value().feed(detokenizer.finalize());
      if (!decoder.value().matched_stop()) {
        finish += decoder.value().finish();
      }
    }
    if (to_hex(finish) != entry["finish_utf8_hex"].get<std::string>()) {
      std::fprintf(stderr, "FAIL: stream %s finish differs\n", id.c_str());
      ++edgellm::test::failures;
    }
    combined += finish;
    if (to_hex(combined) != entry["output_utf8_hex"].get<std::string>()) {
      std::fprintf(stderr, "FAIL: stream %s output differs\n", id.c_str());
      ++edgellm::test::failures;
    }
  }

  // Isolated real-file corruption tests: keep the file hash consistent when
  // exercising component/template digest checks.
  const fs::path source(root_env);
  auto make_view = [&](const std::string &file_name, const std::string &content,
                       bool update_recipe = true) {
    auto view = std::make_unique<TempDir>();
    for (const edgellm::ManifestFile &file : resolved.value().tokenizer_files) {
      if (file.path == file_name) {
        write_file(view->path / file.path, content);
      } else {
        fs::create_symlink(source / file.path, view->path / file.path);
      }
    }
    LocalRecipe recipe = resolved.value();
    if (update_recipe) {
      for (edgellm::ManifestFile &file : recipe.tokenizer_files) {
        if (file.path == file_name) {
          file.bytes = content.size();
          file.sha256 = digest_text(content);
        }
      }
    }
    return std::make_pair(std::move(view), std::move(recipe));
  };

  {
    const std::string original = read_file(source / "tokenizer.json");
    json document = json::parse(original);
    auto &vocab = document["model"]["vocab"];
    const auto old_o = vocab["o"];
    vocab["o"] = vocab["k"];
    vocab["k"] = old_o;
    auto [view, recipe] = make_view("tokenizer.json", document.dump());
    auto failed =
        edgellm::load_qwen_tokenizer(ModelRoot{view->path.string()}, recipe);
    CHECK(!failed.has_value());
  }
  {
    const std::string original = read_file(source / "tokenizer.json");
    json document = json::parse(original);
    document["model"]["merges"][0] = "Ġ o";
    auto [view, recipe] = make_view("tokenizer.json", document.dump());
    auto failed =
        edgellm::load_qwen_tokenizer(ModelRoot{view->path.string()}, recipe);
    CHECK(!failed.has_value());
  }
  {
    const std::string original = read_file(source / "tokenizer_config.json");
    json document = json::parse(original);
    document["chat_template"] =
        document["chat_template"].get<std::string>() + " ";
    auto [view, recipe] = make_view("tokenizer_config.json", document.dump());
    auto failed =
        edgellm::load_qwen_tokenizer(ModelRoot{view->path.string()}, recipe);
    CHECK(!failed.has_value());
  }
  {
    const std::string original = read_file(source / "vocab.json");
    auto [view, recipe] = make_view("vocab.json", original + " ", false);
    auto failed =
        edgellm::load_qwen_tokenizer(ModelRoot{view->path.string()}, recipe);
    CHECK(!failed.has_value());
  }
  if constexpr (kQwen3Mode) {
    // A mutated template byte must be rejected even with a consistent file
    // digest, because the locked template digest no longer matches.
    const std::string original = read_file(source / "tokenizer_config.json");
    json document = json::parse(original);
    std::string mutated = document["chat_template"].get<std::string>();
    const std::size_t at = mutated.find("<think>");
    CHECK(at != std::string::npos);
    if (at != std::string::npos) {
      mutated[at] = 'X';
    }
    document["chat_template"] = mutated;
    auto [view, recipe] = make_view("tokenizer_config.json", document.dump());
    auto failed =
        edgellm::load_qwen_tokenizer(ModelRoot{view->path.string()}, recipe);
    CHECK(!failed.has_value());
    // Swapping a differing Qwen2.5 text asset must fail the locked digest.
    const char *qwen25 = std::getenv("QWEN25_MODEL_ROOT");
    std::string foreign;
    if (qwen25 != nullptr && *qwen25 != '\0') {
      foreign = read_file(fs::path(qwen25) / "added_tokens.json");
    }
    if (foreign.empty()) {
      foreign = "{}";
    }
    if (foreign != read_file(source / "added_tokens.json")) {
      auto [swapped, swapped_recipe] =
          make_view("added_tokens.json", foreign, false);
      auto swapped_failed = edgellm::load_qwen_tokenizer(
          ModelRoot{swapped->path.string()}, swapped_recipe);
      CHECK(!swapped_failed.has_value());
    }
  }
}

} // namespace

int main() {
  test_nfc();
  test_synthetic_tokenizer();
  test_synthetic_qwen3_template();
  test_synthetic_corruption();
  test_real_vectors();
  if (edgellm::test::failures == 0) {
    std::printf("qwen_tokenizer: pass\n");
    return 0;
  }
  std::fprintf(stderr, "qwen_tokenizer: %d failures\n",
               edgellm::test::failures);
  return 1;
}
