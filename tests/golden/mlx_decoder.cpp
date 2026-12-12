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
// tiny-gqa oracle, for whole prompts, split prompts and Q=1 decode.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include "model/decoder.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "runtime/context.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"

namespace {

using edgellm::ModelSpec;
using edgellm::mlx_backend::MlxContext;
using edgellm::mlx_backend::MlxModel;
using edgellm::mlx_backend::MlxPast;
using edgellm::mlx_backend::MlxStep;
using edgellm::mlx_backend::StepInput;
using nlohmann::json;

constexpr double kStableMargin = 0.2611808776855469;

struct Loaded {
  MlxModel model;
  json oracle;
};

std::vector<float> read_floats(const mlx::core::array &value) {
  mlx::core::array readback =
      value.dtype() == mlx::core::float32
          ? mlx::core::contiguous(value)
          : mlx::core::astype(value, mlx::core::float32);
  mlx::core::eval(readback);
  const float *data = readback.data<float>();
  return std::vector<float>(data, data + readback.size());
}

void compare(const std::string &label, const std::vector<float> &actual,
             const std::vector<float> &expected, double atol, double rtol) {
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "FAIL: %s size %zu != %zu\n", label.c_str(),
                 actual.size(), expected.size());
    ++edgellm::test::failures;
    return;
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(actual[i]) - expected[i]);
    if (diff > atol + rtol * std::fabs(expected[i])) {
      std::fprintf(stderr, "FAIL: %s[%zu] actual=%g expected=%g\n",
                   label.c_str(), i, static_cast<double>(actual[i]),
                   static_cast<double>(expected[i]));
      ++edgellm::test::failures;
      return;
    }
  }
}

int argmax(const std::vector<float> &logits) {
  int best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[static_cast<std::size_t>(best)]) {
      best = static_cast<int>(i);
    }
  }
  return best;
}

// The oracle's cache slice: positions {0, last}, kv_heads {0..}, dims {0..3},
// flattened in [position][kv_head][dim] order over the MLX [1, Hkv, K, D] root.
std::vector<float> cache_slice(const std::vector<float> &root, int kv_heads,
                               int kv_len, int head_dim) {
  const int dims = head_dim < 4 ? head_dim : 4;
  std::vector<float> out;
  const int last = kv_len - 1;
  for (const int position : {0, last}) {
    for (int head = 0; head < kv_heads; ++head) {
      for (int dim = 0; dim < dims; ++dim) {
        out.push_back(
            root[static_cast<std::size_t>(head * kv_len + position) * head_dim +
                 dim]);
      }
    }
  }
  return out;
}

// The MLX native path accumulates in float32, unlike the double-precision CPU
// reference, so exact values differ by ~1e-3..1e-2. Greedy top-1 agreement is
// the correctness gate; the logits/cache comparison uses a float32 accumulation
// tolerance that still catches structural (O(1)) bugs like a transposed axis.
constexpr double kAtol = 5e-2;
constexpr double kRtol = 5e-2;

std::optional<Loaded> load_model() {
  const std::string manifest_json =
      edgellm::test::read_file("fixtures/m1-02/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest_json, edgellm::Limits{});
  auto index = edgellm::parse_tensor_index(manifest_json, edgellm::Limits{});
  if (!spec || !index) {
    std::fprintf(stderr, "FAIL: manifest parse\n");
    return std::nullopt;
  }
  auto manifest = edgellm::validate_inventory(spec.value(), index.value());
  if (!manifest) {
    std::fprintf(stderr, "FAIL: validate_inventory\n");
    return std::nullopt;
  }
  edgellm::ModelRoot root{edgellm::test::source_path("fixtures/m1-02")};
  auto checkpoint =
      edgellm::open_checkpoint(root, manifest.value(), edgellm::ReaderLimits{});
  if (!checkpoint) {
    std::fprintf(stderr, "FAIL: open_checkpoint: %s\n",
                 std::string(checkpoint.error().context()).c_str());
    return std::nullopt;
  }
  edgellm::LocalBudget budget(1ull << 30);
  auto weights = edgellm::load_weights(checkpoint.value(), budget);
  if (!weights) {
    std::fprintf(stderr, "FAIL: load_weights: %s\n",
                 std::string(weights.error().context()).c_str());
    return std::nullopt;
  }
  auto model = edgellm::mlx_backend::bind_model(spec.value(), weights.value());
  if (!model) {
    std::fprintf(stderr, "FAIL: bind_model: %s\n",
                 std::string(model.error().context()).c_str());
    return std::nullopt;
  }
  try {
    json oracle = json::parse(
        edgellm::test::read_file("fixtures/tiny-gqa/oracle/slices.json"));
    return Loaded{std::move(model.value()), std::move(oracle)};
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: oracle parse: %s\n", error.what());
    return std::nullopt;
  }
}

bool run_record(const Loaded &loaded, const MlxPast &past, const json &record,
                bool with_logits, MlxStep &step) {
  const auto token_ids =
      record.at("token_ids").get<std::vector<std::int32_t>>();
  StepInput input;
  input.token_ids.reserve(token_ids.size());
  for (const std::int32_t id : token_ids) {
    input.token_ids.push_back(static_cast<edgellm::TokenId>(id));
  }
  input.prior_kv = past.prior_kv;
  if (with_logits) {
    input.selected_rows = {static_cast<std::uint32_t>(token_ids.size() - 1)};
  }

  auto result = edgellm::mlx_backend::forward_dense(loaded.model, past, input);
  if (!result) {
    std::fprintf(stderr, "FAIL: forward_dense: %s\n",
                 std::string(result.error().context()).c_str());
    return false;
  }
  step = std::move(result.value());
  return true;
}

void check_logits_and_cache(const Loaded &loaded, const json &record,
                            const MlxPast &past, MlxStep &step, MlxContext &ctx,
                            const std::string &name) {
  const ModelSpec &spec = loaded.model.spec;

  std::vector<mlx::core::array> roots = step.k_roots;
  roots.insert(roots.end(), step.v_roots.begin(), step.v_roots.end());
  if (step.logits.has_value()) {
    roots.push_back(*step.logits);
  }
  ctx.submit(roots);
  ctx.synchronize();

  if (step.logits.has_value()) {
    const auto actual = read_floats(*step.logits);
    const auto expected = record.at("stages")
                              .at("logits")
                              .at("float32")
                              .get<std::vector<float>>();
    compare(name + " logits", actual, expected, kAtol, kRtol);

    const int actual_argmax = argmax(actual);
    const int expected_argmax = record.at("greedy").at("argmax").get<int>();
    const double margin = record.at("greedy").at("top1_margin").get<double>();
    if (margin >= kStableMargin) {
      CHECK(actual_argmax == expected_argmax);
    }
  }

  const int kv_heads = static_cast<int>(spec.num_key_value_heads);
  const int head_dim = static_cast<int>(spec.head_dim);
  const int q_len = static_cast<int>(record.at("token_ids").size());
  const int kv_len = static_cast<int>(past.prior_kv) + q_len;
  for (std::size_t layer = 0; layer < step.k_roots.size(); ++layer) {
    const std::string key = "layers." + std::to_string(layer);

    const auto k_actual = cache_slice(read_floats(step.k_roots[layer]),
                                      kv_heads, kv_len, head_dim);
    const auto k_expected = record.at("stages")
                                .at(key + ".k_cache")
                                .at("float32")
                                .get<std::vector<float>>();
    compare(key + " k_cache", k_actual, k_expected, kAtol, kRtol);

    const auto v_actual = cache_slice(read_floats(step.v_roots[layer]),
                                      kv_heads, kv_len, head_dim);
    const auto v_expected = record.at("stages")
                                .at(key + ".v_cache")
                                .at("float32")
                                .get<std::vector<float>>();
    compare(key + " v_cache", v_actual, v_expected, kAtol, kRtol);
  }
}

// forward_dense_incremental must emit only the new-token K/V roots: on an empty
// past they equal the full roots, and on a decode step they equal the final
// position of the full roots. This pins the dense-cache commit candidates.
void test_incremental_forward(const Loaded &loaded) {
  const ModelSpec &spec = loaded.model.spec;
  const json &record = loaded.oracle.at("prefill").at(0);
  const auto token_ids =
      record.at("token_ids").get<std::vector<std::int32_t>>();
  const std::uint32_t q_len = static_cast<std::uint32_t>(token_ids.size());

  StepInput input;
  for (const std::int32_t id : token_ids) {
    input.token_ids.push_back(static_cast<edgellm::TokenId>(id));
  }
  input.prior_kv = 0;
  input.selected_rows = {q_len - 1};

  MlxPast empty;
  auto full = edgellm::mlx_backend::forward_dense(loaded.model, empty, input);
  auto incr = edgellm::mlx_backend::forward_dense_incremental(loaded.model,
                                                              empty, input);
  CHECK(full.has_value() && incr.has_value());
  if (!full || !incr)
    return;

  // Empty past: full and incremental roots are identical [1, Hkv, Q, D].
  CHECK(incr.value().k_roots.size() == full.value().k_roots.size());
  for (std::size_t layer = 0; layer < incr.value().k_roots.size(); ++layer) {
    const mlx::core::Shape &shape = incr.value().k_roots[layer].shape();
    CHECK(shape.size() == 4 && shape[0] == 1 &&
          shape[1] == static_cast<int>(spec.num_key_value_heads) &&
          shape[2] == static_cast<int>(q_len) &&
          shape[3] == static_cast<int>(spec.head_dim));
    compare("incremental k (empty past)",
            read_floats(incr.value().k_roots[layer]),
            read_floats(full.value().k_roots[layer]), 1e-4, 1e-4);
  }

  // Decode step: past = full roots, one token. The incremental roots must be
  // [1, Hkv, 1, D] and equal the final position of the full roots.
  MlxPast past;
  past.prior_kv = q_len;
  past.k = full.value().k_roots;
  past.v = full.value().v_roots;
  StepInput decode;
  decode.token_ids = {static_cast<edgellm::TokenId>(token_ids.back())};
  decode.prior_kv = q_len;
  decode.selected_rows = {0};

  auto full_d = edgellm::mlx_backend::forward_dense(loaded.model, past, decode);
  auto incr_d = edgellm::mlx_backend::forward_dense_incremental(loaded.model,
                                                                past, decode);
  CHECK(full_d.has_value() && incr_d.has_value());
  if (!full_d || !incr_d)
    return;
  for (std::size_t layer = 0; layer < incr_d.value().k_roots.size(); ++layer) {
    const mlx::core::Shape &shape = incr_d.value().k_roots[layer].shape();
    CHECK(shape.size() == 4 && shape[2] == 1);
    const mlx::core::Shape start = {0, 0, static_cast<int>(q_len), 0};
    const mlx::core::Shape stop = {
        1, static_cast<int>(spec.num_key_value_heads),
        static_cast<int>(q_len + 1), static_cast<int>(spec.head_dim)};
    const mlx::core::array tail =
        mlx::core::slice(full_d.value().k_roots[layer], start, stop);
    compare("incremental k (decode)",
            read_floats(incr_d.value().k_roots[layer]), read_floats(tail), 1e-4,
            1e-4);
  }
}

std::string normalize_trace_path(const std::string &path) {
  std::filesystem::path trace = std::filesystem::absolute(path);
  if (trace.extension() != ".gputrace") {
    trace += ".gputrace";
  }
  return trace.string();
}

// A Metal capture embeds the whole MLX metallib (by far the largest file),
// which lists every kernel MLX could dispatch; a match there does not prove the
// kernel ran. The command-stream files record the kernels actually encoded, so
// attribution scans every file except the embedded metallib.
struct TraceScan {
  std::size_t files = 0;
  std::size_t bytes = 0;
  bool found = false;
  std::string where;
};

TraceScan scan_command_stream(const std::string &path,
                              const std::string &needle) {
  TraceScan scan;
  std::error_code error;

  std::uintmax_t largest = 0;
  std::string metallib_name;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path, error)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    if (entry.file_size() > largest) {
      largest = entry.file_size();
      metallib_name = entry.path().filename().string();
    }
  }

  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path, error)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    ++scan.files;
    scan.bytes += static_cast<std::size_t>(entry.file_size());
    if (entry.path().filename().string() == metallib_name) {
      continue;
    }
    std::ifstream input(entry.path(), std::ios::binary);
    if (!input) {
      continue;
    }
    std::string content((std::istreambuf_iterator<char>(input)),
                        std::istreambuf_iterator<char>());
    if (content.find(needle) != std::string::npos) {
      scan.found = true;
      if (!scan.where.empty()) {
        scan.where += ",";
      }
      scan.where += entry.path().filename().string();
    }
  }
  return scan;
}

int run_trace(const std::string &raw_path, const Loaded &loaded) {
  const std::string path = normalize_trace_path(raw_path);
  const json &prefills = loaded.oracle.at("prefill");
  if (prefills.empty()) {
    std::fprintf(stderr, "trace: no prefill records\n");
    return 1;
  }

  MlxContext ctx;

  // A single Q=1 forward (one token, empty past) lowers every packed
  // projection to an affine quantized matvec. The graph is built before
  // start_capture; the capture window holds only the GPU dispatch and one
  // synchronize. The sole host read happens after stop_capture.
  const std::int32_t token =
      prefills.at(0).at("token_ids").at(0).get<std::int32_t>();
  const json record = json{{"token_ids", std::vector<std::int32_t>{token}}};
  MlxPast past;
  MlxStep step;
  if (!run_record(loaded, past, record, /*with_logits=*/true, step)) {
    return 1;
  }

  std::error_code error;
  std::filesystem::remove_all(path, error);
  try {
    mlx::core::metal::start_capture(path);
  } catch (const std::exception &failure) {
    std::printf("trace_status=NOT_RUN\n");
    std::printf("trace_reason=%s\n", failure.what());
    return 77;
  }

  std::vector<mlx::core::array> roots = step.k_roots;
  roots.insert(roots.end(), step.v_roots.begin(), step.v_roots.end());
  if (step.logits.has_value()) {
    roots.push_back(*step.logits);
  }
  ctx.submit(roots);
  ctx.synchronize();
  mlx::core::metal::stop_capture();

  // Post-synchronize completion observation — the only host read, outside the
  // capture window.
  const std::vector<float> logits = read_floats(*step.logits);
  if (logits.empty()) {
    std::fprintf(stderr, "trace: empty logits readback\n");
    return 1;
  }

  constexpr const char *kAffineQmv = "affine_qmv_float_gs_32_b_4";
  const TraceScan scan = scan_command_stream(path, kAffineQmv);
  std::printf("trace_status=%s\n", scan.found ? "PASS" : "FAIL");
  std::printf("trace_path=%s\n", path.c_str());
  std::printf("trace_files=%zu\n", scan.files);
  std::printf("trace_bytes=%zu\n", scan.bytes);
  std::printf("kernel=%s found=%s\n", kAffineQmv,
              scan.found ? "true" : "false");
  std::printf("attribution=%s\n", scan.found ? scan.where.c_str() : "(none)");
  return scan.found ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  std::string trace_path;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--trace") {
      trace_path = argv[i + 1];
    }
  }

  // Capability rejection: the native kernels only cover group sizes 32/64/128.
  {
    edgellm::ModelSpec unsupported;
    unsupported.quantization.mode = edgellm::QuantMode::affine;
    unsupported.quantization.bits = 4;
    unsupported.quantization.group_size = 16;
    unsupported.quantization.scales_dtype = edgellm::DType::float32;
    unsupported.quantization.biases_dtype = edgellm::DType::float32;
    auto config =
        edgellm::mlx_backend::AffineConfig::from(unsupported.quantization);
    CHECK(!config.has_value());
    if (!config.has_value()) {
      CHECK(config.error().code() ==
            edgellm::StatusCode::unsupported_capability);
    }
  }
  {
    edgellm::ModelSpec supported;
    supported.quantization.mode = edgellm::QuantMode::affine;
    supported.quantization.bits = 4;
    supported.quantization.group_size = 32;
    supported.quantization.scales_dtype = edgellm::DType::float32;
    supported.quantization.biases_dtype = edgellm::DType::float32;
    CHECK(edgellm::mlx_backend::AffineConfig::from(supported.quantization)
              .has_value());
  }
  // Every floating-point scale/bias dtype MLX can lower is accepted; the
  // packed-word uint32 dtype is not a valid scale/bias type.
  for (const edgellm::DType dtype :
       {edgellm::DType::float32, edgellm::DType::float16,
        edgellm::DType::bfloat16}) {
    edgellm::ModelSpec float_scales;
    float_scales.quantization.mode = edgellm::QuantMode::affine;
    float_scales.quantization.bits = 4;
    float_scales.quantization.group_size = 64;
    float_scales.quantization.scales_dtype = dtype;
    float_scales.quantization.biases_dtype = dtype;
    CHECK(edgellm::mlx_backend::AffineConfig::from(float_scales.quantization)
              .has_value());
  }
  {
    edgellm::ModelSpec uint32_scales;
    uint32_scales.quantization.mode = edgellm::QuantMode::affine;
    uint32_scales.quantization.bits = 4;
    uint32_scales.quantization.group_size = 64;
    uint32_scales.quantization.scales_dtype = edgellm::DType::uint32;
    uint32_scales.quantization.biases_dtype = edgellm::DType::float32;
    CHECK(!edgellm::mlx_backend::AffineConfig::from(uint32_scales.quantization)
               .has_value());
  }

  auto loaded = load_model();
  if (!loaded.has_value()) {
    return 1;
  }

  if (!trace_path.empty()) {
    return run_trace(trace_path, *loaded);
  }

  test_incremental_forward(*loaded);

  MlxContext ctx;

  const json &prefills = loaded->oracle.at("prefill");
  const json &decodes = loaded->oracle.at("decode");
  std::vector<bool> decode_used(decodes.size(), false);

  bool checked_no_logits = false;
  for (std::size_t p = 0; p < prefills.size(); ++p) {
    const json &record = prefills.at(p);
    // Skip the "nonzero position with empty past" record: it exercises an
    // absolute RoPE offset independent of the cache length, which StepInput
    // (prior_kv == rope offset) cannot express.
    if (record.value("start_position", 0) != 0) {
      continue;
    }
    const std::string name = record.at("name").get<std::string>();

    MlxPast past;
    MlxStep step;
    if (!run_record(*loaded, past, record, true, step)) {
      return 1;
    }
    check_logits_and_cache(*loaded, record, past, step, ctx, name);

    if (!checked_no_logits) {
      MlxStep no_logits_step;
      if (!run_record(*loaded, past, record, false, no_logits_step)) {
        return 1;
      }
      CHECK(!no_logits_step.logits.has_value());
      check_logits_and_cache(*loaded, record, past, no_logits_step, ctx,
                             name + " no-logits");
      checked_no_logits = true;
    }

    MlxPast next = past;
    next.prior_kv = static_cast<std::uint32_t>(past.prior_kv +
                                               record.at("token_ids").size());
    next.k = step.k_roots;
    next.v = step.v_roots;
    std::uint32_t position = next.prior_kv;

    for (;;) {
      std::size_t matched = decodes.size();
      for (std::size_t d = 0; d < decodes.size(); ++d) {
        if (!decode_used[d] && decodes.at(d).at("name") == name &&
            decodes.at(d).at("start_position") == position) {
          matched = d;
          break;
        }
      }
      if (matched == decodes.size()) {
        break;
      }
      decode_used[matched] = true;
      const json &decode = decodes.at(matched);

      MlxStep decode_step;
      if (!run_record(*loaded, next, decode, true, decode_step)) {
        return 1;
      }
      check_logits_and_cache(*loaded, decode, next, decode_step, ctx,
                             name + " decode");

      next.prior_kv += 1;
      next.k = decode_step.k_roots;
      next.v = decode_step.v_roots;
      position += 1;
    }
  }

  for (const bool used : decode_used) {
    CHECK(used);
  }

  if (edgellm::test::failures == 0) {
    std::printf("mlx_decoder: pass\n");
    return 0;
  }
  std::fprintf(stderr, "mlx_decoder: %d failures\n", edgellm::test::failures);
  return 1;
}
