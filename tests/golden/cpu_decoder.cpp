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

// T-M1-03.golden: runs the independent CPU decoder against the pinned tiny-GQA
// oracle. Every required stage in every prefill/decode record is compared in
// float32; the first diverging element is reported with its stage and axes.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "decoder.hpp"
#include "model/spec.hpp"
#include "tensor.hpp"
#include "test_support.hpp"

namespace {

using nlohmann::json;

using edgellm::ModelSpec;
using edgellm::cpuref::DenseMatrix;
using edgellm::cpuref::PackedMatrix;
using edgellm::cpuref::RefPast;
using edgellm::cpuref::RefStep;
using edgellm::cpuref::TinyWeights;

// Every shipped record clears this margin (the oracle's top1_margin_min), so
// greedy agreement is required. The near-tie branch is informational only.
constexpr double kStableMargin = 0.2611808776855469;

struct TensorEntry {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::uint64_t offset_bytes = 0;
  std::uint64_t nbytes = 0;
  bool quantized = false;
};

struct Divergence {
  bool found = false;
  std::string stage;
  std::size_t flat_index = 0;
  float actual = 0.0f;
  double reference = 0.0;
};

struct StageMetrics {
  double max_abs = 0.0;
  double stage_scale = 0.0;
  double sum_squared = 0.0;
  std::size_t count = 0;
};

// One compared record, kept so --dump and --report can expose exactly what the
// default pass/fail path already computed. `oracle` points into the parsed
// slices.json, which outlives every record.
struct RecordResult {
  std::string name;
  std::string kind;
  std::vector<std::int32_t> token_ids;
  std::vector<std::uint32_t> positions;
  std::map<std::string, std::vector<float>> stages;
  std::vector<float> logits;
  int actual_argmax = 0;
  double actual_margin = 0.0;
  int expected_argmax = 0;
  double expected_margin = 0.0;
  const json *oracle = nullptr;
};

void tensor_error(const std::string &name, const std::string &detail) {
  std::fprintf(stderr, "FAIL: tensor '%s': %s\n", name.c_str(), detail.c_str());
  ++edgellm::test::failures;
}

[[nodiscard]] std::uint64_t product(const std::vector<std::uint64_t> &shape) {
  std::uint64_t total = 1;
  for (const std::uint64_t dimension : shape) {
    total *= dimension;
  }
  return total;
}

[[nodiscard]] std::uint32_t read_u32(const std::string &blob,
                                     std::uint64_t offset) {
  const auto byte = [&](std::uint64_t index) {
    return static_cast<std::uint32_t>(
        static_cast<unsigned char>(blob[offset + index]));
  };
  return byte(0) | (byte(1) << 8) | (byte(2) << 16) | (byte(3) << 24);
}

[[nodiscard]] float read_f32(const std::string &blob, std::uint64_t offset) {
  return std::bit_cast<float>(read_u32(blob, offset));
}

[[nodiscard]] std::vector<std::uint32_t> read_words(const std::string &blob,
                                                    const TensorEntry &entry) {
  std::vector<std::uint32_t> values(static_cast<std::size_t>(entry.nbytes / 4));
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index] = read_u32(blob, entry.offset_bytes + index * 4);
  }
  return values;
}

[[nodiscard]] std::vector<float> read_floats(const std::string &blob,
                                             const TensorEntry &entry) {
  std::vector<float> values(static_cast<std::size_t>(entry.nbytes / 4));
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index] = read_f32(blob, entry.offset_bytes + index * 4);
  }
  return values;
}

[[nodiscard]] bool load_weights(const ModelSpec &spec, const json &index,
                                const std::string &blob, TinyWeights &weights) {
  std::unordered_map<std::string, TensorEntry> entries;
  bool ok = true;
  for (const auto &tensor : index.at("tensors")) {
    TensorEntry entry;
    entry.name = tensor.at("name").get<std::string>();
    entry.dtype = tensor.at("dtype").get<std::string>();
    entry.shape = tensor.at("shape").get<std::vector<std::uint64_t>>();
    entry.offset_bytes = tensor.at("offset_bytes").get<std::uint64_t>();
    entry.nbytes = tensor.at("nbytes").get<std::uint64_t>();
    entry.quantized = tensor.at("quantized").get<bool>();

    if (entry.dtype != "uint32" && entry.dtype != "float32") {
      tensor_error(entry.name, "unsupported dtype '" + entry.dtype + "'");
      ok = false;
      continue;
    }
    if (entry.offset_bytes > blob.size() ||
        entry.nbytes > blob.size() - entry.offset_bytes) {
      tensor_error(entry.name, "byte range exceeds the weight blob");
      ok = false;
      continue;
    }
    if (entry.nbytes != product(entry.shape) * 4) {
      tensor_error(entry.name, "nbytes does not match the declared shape");
      ok = false;
      continue;
    }
    entries.emplace(entry.name, std::move(entry));
  }

  std::unordered_map<std::string, edgellm::TensorRequirement> requirements;
  for (const auto &requirement : spec.required_tensors) {
    requirements.emplace(requirement.name, requirement);
  }

  for (const auto &[name, requirement] : requirements) {
    const auto found = entries.find(name);
    if (found == entries.end()) {
      tensor_error(name, "missing from weights/index.json");
      ok = false;
      continue;
    }
    if (found->second.shape != requirement.shape) {
      tensor_error(name, "packed shape does not match the model recipe");
      ok = false;
      continue;
    }
    const bool wants_uint32 = requirement.quantized;
    if (found->second.dtype != (wants_uint32 ? "uint32" : "float32")) {
      tensor_error(name, "dtype does not match the model recipe");
      ok = false;
    }
  }
  if (!ok) {
    return false;
  }

  const auto &quantization = spec.quantization;
  const std::uint32_t values_per_word = 32 / quantization.bits;
  for (const auto &[name, requirement] : requirements) {
    const auto entry = entries.find(name);
    if (requirement.quantized) {
      const std::string parameter =
          name.substr(0, name.size() - std::string_view(".weight").size());
      const auto scales = entries.find(parameter + ".scales");
      const auto biases = entries.find(parameter + ".biases");
      if (scales == entries.end() || biases == entries.end()) {
        tensor_error(name, "missing affine scales/biases");
        ok = false;
        continue;
      }
      if (requirement.logical_shape.size() != 2 ||
          entry->second.shape.size() != 2) {
        tensor_error(name, "expected a two-dimensional weight");
        ok = false;
        continue;
      }
      const std::uint64_t rows = requirement.shape[0];
      const std::uint64_t packed_cols = requirement.shape[1];
      const std::uint64_t cols = packed_cols * values_per_word;
      const std::uint64_t groups = cols / quantization.group_size;
      if (requirement.logical_shape[0] != rows ||
          requirement.logical_shape[1] != cols) {
        tensor_error(name, "logical shape is inconsistent with the packing");
        ok = false;
        continue;
      }
      if (scales->second.shape != std::vector<std::uint64_t>{rows, groups} ||
          biases->second.shape != std::vector<std::uint64_t>{rows, groups}) {
        tensor_error(name, "affine scales/biases shape mismatch");
        ok = false;
        continue;
      }
      PackedMatrix packed;
      packed.rows = static_cast<std::uint32_t>(rows);
      packed.cols = static_cast<std::uint32_t>(cols);
      packed.group_size = quantization.group_size;
      packed.bits = quantization.bits;
      packed.words = read_words(blob, entry->second);
      packed.scales = read_floats(blob, scales->second);
      packed.biases = read_floats(blob, biases->second);
      auto dense = edgellm::cpuref::affine_unpack(packed);
      if (!dense) {
        tensor_error(name, std::string(dense.error().context()));
        ok = false;
        continue;
      }
      if (dense.value().rows != rows || dense.value().cols != cols) {
        tensor_error(name, "unpacked shape mismatch");
        ok = false;
        continue;
      }
      weights.matrices.emplace(name, std::move(dense.value()));
    } else {
      weights.vectors.emplace(name, read_floats(blob, entry->second));
    }
  }
  return ok;
}

[[nodiscard]] std::string leaf_stage(std::string_view stage) {
  const std::size_t dot = stage.rfind('.');
  return dot == std::string_view::npos ? std::string(stage)
                                       : std::string(stage.substr(dot + 1));
}

[[nodiscard]] std::string describe_index(const ModelSpec &spec,
                                         const std::string &stage,
                                         std::size_t flat) {
  const std::string leaf = leaf_stage(stage);
  const auto min_size = [](std::uint32_t configured, std::size_t cap) {
    return std::min<std::uint64_t>(configured, cap);
  };
  if (leaf == "logits") {
    return "vocab_index=" + std::to_string(flat);
  }
  if (leaf == "final_norm") {
    return "dim=" + std::to_string(flat);
  }
  if (leaf == "q_rot" || leaf == "k_rot" || leaf == "v") {
    const std::uint64_t dims = min_size(spec.head_dim, 4);
    const std::uint64_t heads = leaf == "q_rot"
                                    ? min_size(spec.num_attention_heads, 2)
                                    : spec.num_key_value_heads;
    const std::uint64_t per_position = heads * dims;
    const std::size_t position = per_position == 0 ? 0 : flat / per_position;
    const std::size_t within = per_position == 0 ? 0 : flat % per_position;
    return "position_index=" + std::to_string(position) +
           ", head=" + std::to_string(within / dims) +
           ", dim=" + std::to_string(within % dims);
  }
  if (leaf == "k_cache" || leaf == "v_cache") {
    const std::uint64_t dims = min_size(spec.head_dim, 4);
    const std::uint64_t per_position =
        static_cast<std::uint64_t>(spec.num_key_value_heads) * dims;
    const std::size_t cache_position =
        per_position == 0 ? 0 : flat / per_position;
    const std::size_t within = per_position == 0 ? 0 : flat % per_position;
    return "cache_position=" + std::to_string(cache_position) +
           ", kv_head=" + std::to_string(within / dims) +
           ", dim=" + std::to_string(within % dims);
  }
  const std::uint64_t dims = (leaf == "gate" || leaf == "up")
                                 ? min_size(spec.intermediate_size, 8)
                                 : min_size(spec.hidden_size, 8);
  const std::size_t position = dims == 0 ? 0 : flat / dims;
  return "position_index=" + std::to_string(position) +
         ", dim=" + std::to_string(dims == 0 ? 0 : flat % dims);
}

[[nodiscard]] Divergence first_divergence(const ModelSpec &spec,
                                          const RefStep &step,
                                          const json &record,
                                          const json &tolerances) {
  Divergence divergence;
  for (const std::string &stage : edgellm::cpuref::stage_keys(spec)) {
    const auto found = step.slices.find(stage);
    if (found == step.slices.end()) {
      divergence.found = true;
      divergence.stage = stage;
      return divergence;
    }
    const auto &expected = record.at("stages").at(stage).at("float32");
    const auto &actual = found->second;
    if (actual.size() != expected.size()) {
      divergence.found = true;
      divergence.stage = stage;
      return divergence;
    }
    const double atol = tolerances.at(stage).at("atol").get<double>();
    const double rtol = tolerances.at(stage).at("rtol").get<double>();
    for (std::size_t index = 0; index < actual.size(); ++index) {
      const double reference = expected.at(index).get<double>();
      const double difference =
          std::fabs(static_cast<double>(actual[index]) - reference);
      if (difference > atol + rtol * std::fabs(reference)) {
        divergence.found = true;
        divergence.stage = stage;
        divergence.flat_index = index;
        divergence.actual = actual[index];
        divergence.reference = reference;
        return divergence;
      }
    }
  }
  return divergence;
}

void accumulate_metrics(const ModelSpec &spec, const RefStep &step,
                        const json &record,
                        std::map<std::string, StageMetrics> &metrics) {
  for (const std::string &stage : edgellm::cpuref::stage_keys(spec)) {
    const auto found = step.slices.find(stage);
    if (found == step.slices.end()) {
      continue;
    }
    const auto &expected = record.at("stages").at(stage).at("float32");
    StageMetrics &slot = metrics[stage];
    for (std::size_t index = 0; index < found->second.size(); ++index) {
      const double reference = expected.at(index).get<double>();
      const double difference =
          std::fabs(static_cast<double>(found->second[index]) - reference);
      slot.max_abs = std::max(slot.max_abs, difference);
      slot.stage_scale = std::max(slot.stage_scale, std::fabs(reference));
      slot.sum_squared += difference * difference;
      ++slot.count;
    }
  }
}

struct Greedy {
  int argmax = 0;
  double margin = 0.0;
};

[[nodiscard]] Greedy greedy_of(const std::vector<float> &logits) {
  Greedy greedy;
  for (std::size_t index = 1; index < logits.size(); ++index) {
    if (logits[index] > logits[static_cast<std::size_t>(greedy.argmax)]) {
      greedy.argmax = static_cast<int>(index);
    }
  }
  int second = -1;
  for (std::size_t index = 0; index < logits.size(); ++index) {
    if (static_cast<int>(index) == greedy.argmax) {
      continue;
    }
    if (second < 0 ||
        logits[index] > logits[static_cast<std::size_t>(second)]) {
      second = static_cast<int>(index);
    }
  }
  if (second < 0) {
    greedy.margin = std::numeric_limits<double>::infinity();
  } else {
    greedy.margin =
        static_cast<double>(logits[static_cast<std::size_t>(greedy.argmax)]) -
        static_cast<double>(logits[static_cast<std::size_t>(second)]);
  }
  return greedy;
}

// Highest positions in descending value order, breaking ties by lowest index.
[[nodiscard]] std::vector<std::size_t>
top_indices(const std::vector<float> &values, std::size_t count) {
  std::vector<std::size_t> indices(values.size());
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  const std::size_t keep = std::min(count, indices.size());
  std::partial_sort(
      indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(keep),
      indices.end(), [&values](std::size_t left, std::size_t right) {
        if (values[left] != values[right]) {
          return values[left] > values[right];
        }
        return left < right;
      });
  indices.resize(keep);
  return indices;
}

void capture_record(std::vector<RecordResult> &records, std::string name,
                    std::string kind, const json &record, const RefStep &step) {
  RecordResult result;
  result.name = std::move(name);
  result.kind = std::move(kind);
  result.token_ids = record.at("token_ids").get<std::vector<std::int32_t>>();
  result.positions = record.at("positions").get<std::vector<std::uint32_t>>();
  result.stages = step.slices;
  result.logits = step.logits;
  const Greedy greedy = greedy_of(step.logits);
  result.actual_argmax = greedy.argmax;
  result.actual_margin = greedy.margin;
  result.expected_argmax = record.at("greedy").at("argmax").get<int>();
  result.expected_margin = record.at("greedy").at("top1_margin").get<double>();
  result.oracle = &record;
  records.push_back(std::move(result));
}

[[nodiscard]] bool write_json_file(const std::string &path,
                                   const std::string &text) {
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    std::fprintf(stderr, "FAIL: cannot open %s for writing\n", path.c_str());
    return false;
  }
  output << text;
  if (!output) {
    std::fprintf(stderr, "FAIL: cannot write %s\n", path.c_str());
    return false;
  }
  return true;
}

// The --dump payload: the records the comparison ran, with float32-only stage
// values in stage_keys order so first-divergence ordering matches the checks.
[[nodiscard]] nlohmann::ordered_json
build_dump(const std::vector<RecordResult> &records, const ModelSpec &spec) {
  nlohmann::ordered_json dump;
  dump["profile"] = "tiny-gqa";
  nlohmann::ordered_json entries = nlohmann::ordered_json::array();
  for (const RecordResult &record : records) {
    nlohmann::ordered_json entry;
    entry["name"] = record.name;
    entry["kind"] = record.kind;
    entry["token_ids"] = record.token_ids;
    entry["positions"] = record.positions;
    nlohmann::ordered_json stages = nlohmann::ordered_json::object();
    for (const std::string &stage : edgellm::cpuref::stage_keys(spec)) {
      const auto found = record.stages.find(stage);
      if (found != record.stages.end()) {
        stages[stage] = found->second;
      }
    }
    entry["stages"] = std::move(stages);
    entry["logits"] = record.logits;
    entry["argmax"] = record.actual_argmax;
    entry["margin"] = record.actual_margin;
    entries.push_back(std::move(entry));
  }
  dump["records"] = std::move(entries);
  return dump;
}

// The --report payload: the same fields compare.py writes, derived from the
// collected records and their oracle references.
[[nodiscard]] json build_report(const std::vector<RecordResult> &records,
                                const ModelSpec &spec, const json &tolerances) {
  struct Accumulator {
    double max_abs = 0.0;
    double scale = 0.0;
    double sum_squared = 0.0;
    std::uint64_t count = 0;
    bool passed = true;
  };
  std::map<std::string, Accumulator> accumulators;
  json first_divergence = nullptr;
  json logits = json::array();
  bool passed = true;

  const auto note_divergence = [&](const RecordResult &record,
                                   const std::string &stage,
                                   std::size_t index) {
    passed = false;
    if (first_divergence.is_null()) {
      first_divergence = json{{"record", record.name},
                              {"kind", record.kind},
                              {"stage", stage},
                              {"index", index}};
    }
  };

  for (const RecordResult &record : records) {
    for (const std::string &stage : edgellm::cpuref::stage_keys(spec)) {
      Accumulator &accumulator = accumulators[stage];
      const auto actual = record.stages.find(stage);
      if (actual == record.stages.end() || record.oracle == nullptr ||
          !record.oracle->at("stages").contains(stage)) {
        accumulator.passed = false;
        note_divergence(record, stage, 0);
        continue;
      }
      const auto &reference =
          record.oracle->at("stages").at(stage).at("float32");
      const double atol = tolerances.at(stage).at("atol").get<double>();
      const double rtol = tolerances.at(stage).at("rtol").get<double>();
      if (actual->second.size() != reference.size()) {
        accumulator.passed = false;
        note_divergence(record, stage, 0);
      }
      const std::size_t extent =
          std::min(actual->second.size(), reference.size());
      for (std::size_t index = 0; index < extent; ++index) {
        const double expected = reference.at(index).get<double>();
        const double difference =
            std::fabs(static_cast<double>(actual->second[index]) - expected);
        accumulator.max_abs = std::max(accumulator.max_abs, difference);
        accumulator.scale = std::max(accumulator.scale, std::fabs(expected));
        accumulator.sum_squared += difference * difference;
        ++accumulator.count;
        if (difference > atol + rtol * std::fabs(expected)) {
          accumulator.passed = false;
          note_divergence(record, stage, index);
        }
      }
    }

    json entry;
    entry["record"] = record.name;
    entry["kind"] = record.kind;
    entry["positions"] = record.positions;
    entry["expected_argmax"] = record.expected_argmax;
    entry["actual_argmax"] = record.actual_argmax;
    entry["top1_agreement"] = record.actual_argmax == record.expected_argmax;
    entry["margin"] = record.actual_margin;
    entry["expected_margin"] = record.expected_margin;
    entry["stable"] = record.expected_margin >= kStableMargin;
    std::size_t overlap = 0;
    if (record.oracle != nullptr &&
        record.oracle->at("stages").contains("logits")) {
      const auto &reference =
          record.oracle->at("stages").at("logits").at("float32");
      std::vector<float> expected_logits;
      expected_logits.reserve(reference.size());
      for (const auto &value : reference) {
        expected_logits.push_back(value.get<float>());
      }
      const auto actual_top = top_indices(record.logits, 5);
      const auto expected_top = top_indices(expected_logits, 5);
      for (const std::size_t left : actual_top) {
        for (const std::size_t right : expected_top) {
          if (left == right) {
            ++overlap;
          }
        }
      }
    }
    entry["top5_overlap"] = overlap;
    if (record.expected_margin >= kStableMargin &&
        record.actual_argmax != record.expected_argmax) {
      passed = false;
      if (first_divergence.is_null()) {
        first_divergence = json{{"record", record.name},
                                {"kind", record.kind},
                                {"stage", "logits"},
                                {"index", record.expected_argmax}};
      }
    }
    logits.push_back(std::move(entry));
  }

  json per_stage = json::object();
  for (const auto &[stage, accumulator] : accumulators) {
    json entry;
    entry["max_abs"] = accumulator.max_abs;
    entry["max_rel"] = accumulator.max_abs / std::max(accumulator.scale, 1e-12);
    entry["rms"] = accumulator.count == 0
                       ? 0.0
                       : std::sqrt(accumulator.sum_squared /
                                   static_cast<double>(accumulator.count));
    entry["elements"] = accumulator.count;
    entry["status"] = accumulator.passed ? "PASS" : "FAIL";
    per_stage[stage] = std::move(entry);
  }

  json report;
  report["schema_version"] = 1;
  report["profile"] = "tiny-gqa";
  report["status"] = passed ? "PASS" : "FAIL";
  report["per_stage"] = std::move(per_stage);
  report["first_divergence"] = std::move(first_divergence);
  report["logits"] = std::move(logits);
  return report;
}

[[nodiscard]] RefPast fresh_past(const ModelSpec &spec) {
  RefPast past;
  past.layers = spec.num_hidden_layers;
  past.kv_heads = spec.num_key_value_heads;
  past.head_dim = spec.head_dim;
  return past;
}

[[nodiscard]] RefPast extend_past(const RefPast &past, const RefStep &step,
                                  std::uint32_t q_len) {
  RefPast next = past;
  const std::size_t layers = past.layers;
  const std::size_t kv_heads = past.kv_heads;
  const std::size_t head_dim = past.head_dim;
  const std::size_t cache_len_after = past.cache_len + q_len;
  next.cache_len = static_cast<std::uint32_t>(cache_len_after);
  next.k.assign(layers * kv_heads * cache_len_after * head_dim, 0.0f);
  next.v.assign(layers * kv_heads * cache_len_after * head_dim, 0.0f);
  for (std::size_t layer = 0; layer < layers; ++layer) {
    for (std::size_t head = 0; head < kv_heads; ++head) {
      for (std::size_t position = 0; position < cache_len_after; ++position) {
        const std::size_t out =
            ((layer * kv_heads + head) * cache_len_after + position) * head_dim;
        if (position < past.cache_len) {
          const std::size_t in =
              ((layer * kv_heads + head) * past.cache_len + position) *
              head_dim;
          for (std::size_t dim = 0; dim < head_dim; ++dim) {
            next.k[out + dim] = past.k[in + dim];
            next.v[out + dim] = past.v[in + dim];
          }
        } else {
          const std::size_t token = position - past.cache_len;
          const std::size_t in =
              ((layer * kv_heads + head) * q_len + token) * head_dim;
          for (std::size_t dim = 0; dim < head_dim; ++dim) {
            next.k[out + dim] = step.k[in + dim];
            next.v[out + dim] = step.v[in + dim];
          }
        }
      }
    }
  }
  return next;
}

[[nodiscard]] bool run_record(const ModelSpec &spec, const TinyWeights &weights,
                              const RefPast &past, const json &record,
                              RefStep &step) {
  const auto token_ids =
      record.at("token_ids").get<std::vector<std::int32_t>>();
  const auto positions =
      record.at("positions").get<std::vector<std::uint32_t>>();
  auto result = edgellm::cpuref::reference_forward(spec, weights, past,
                                                   token_ids, positions);
  if (!result) {
    std::fprintf(stderr, "FAIL: reference_forward (%s): %s\n",
                 record.at("name").get<std::string>().c_str(),
                 std::string(result.error().context()).c_str());
    ++edgellm::test::failures;
    return false;
  }
  step = std::move(result.value());
  return true;
}

void report_divergence(const ModelSpec &spec, const Divergence &divergence,
                       const std::string &record_name,
                       std::size_t record_index) {
  if (!divergence.found) {
    return;
  }
  std::fprintf(
      stderr,
      "FAIL: %s[%zu] first divergence at stage '%s' flat=%zu (%s): "
      "actual=%a ref=%a\n",
      record_name.c_str(), record_index, divergence.stage.c_str(),
      divergence.flat_index,
      describe_index(spec, divergence.stage, divergence.flat_index).c_str(),
      static_cast<double>(divergence.actual), divergence.reference);
  ++edgellm::test::failures;
}

} // namespace

int main(int argc, char **argv) {
  std::string dump_path;
  std::string report_path;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if ((argument != "--dump" && argument != "--report") || index + 1 >= argc) {
      std::fprintf(stderr, "usage: %s [--dump <path>] [--report <path>]\n",
                   argv[0]);
      return 2;
    }
    std::string &target = argument == "--dump" ? dump_path : report_path;
    target = argv[++index];
  }

  const std::string manifest =
      edgellm::test::read_file("fixtures/manifests/tiny-gqa.json");
  const auto spec_result =
      edgellm::parse_model_spec(manifest, edgellm::Limits{});
  if (!spec_result) {
    std::fprintf(stderr, "FAIL: parse_model_spec: %s\n",
                 std::string(spec_result.error().context()).c_str());
    return 1;
  }
  const ModelSpec &spec = spec_result.value();

  json index;
  json oracle;
  try {
    index = json::parse(
        edgellm::test::read_file("fixtures/tiny-gqa/weights/index.json"));
    oracle = json::parse(
        edgellm::test::read_file("fixtures/tiny-gqa/oracle/slices.json"));
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: fixture JSON: %s\n", error.what());
    return 1;
  }
  const std::string blob =
      edgellm::test::read_file("fixtures/tiny-gqa/weights/tensors.bin");

  TinyWeights weights;
  if (!load_weights(spec, index, blob, weights)) {
    std::fprintf(stderr, "FAIL: weight load aborted\n");
    return 1;
  }

  const json &tolerances = oracle.at("tolerances").at("float32");
  const json &prefills = oracle.at("prefill");
  const json &decodes = oracle.at("decode");
  std::vector<bool> decode_used(decodes.size(), false);
  std::map<std::string, StageMetrics> metrics;
  std::vector<RecordResult> records;
  bool checked_perturbation = false;

  for (std::size_t prefill_index = 0; prefill_index < prefills.size();
       ++prefill_index) {
    const json &record = prefills.at(prefill_index);
    const std::string name = record.at("name").get<std::string>();
    RefPast past = fresh_past(spec);
    RefStep step;
    if (!run_record(spec, weights, past, record, step)) {
      continue;
    }

    const Divergence divergence =
        first_divergence(spec, step, record, tolerances);
    report_divergence(spec, divergence, "prefill " + name, prefill_index);
    capture_record(records, name, "prefill", record, step);
    if (!divergence.found) {
      accumulate_metrics(spec, step, record, metrics);
    }

    if (!checked_perturbation) {
      RefStep perturbed = step;
      auto &slice = perturbed.slices.at("layers.0.q_rot");
      CHECK(!slice.empty());
      if (!slice.empty()) {
        slice[0] += 1.0f;
        const Divergence flipped =
            first_divergence(spec, perturbed, record, tolerances);
        CHECK(flipped.found);
        CHECK(flipped.stage == "layers.0.q_rot");
        CHECK(flipped.flat_index == 0);
      }
      checked_perturbation = true;
    }

    const auto greedy = greedy_of(step.logits);
    const int expected_argmax = record.at("greedy").at("argmax").get<int>();
    const double record_margin =
        record.at("greedy").at("top1_margin").get<double>();
    if (record_margin >= kStableMargin) {
      CHECK(greedy.argmax == expected_argmax);
    } else {
      std::printf("note: %s near-tie margin=%g observed_argmax=%d "
                  "expected_argmax=%d\n",
                  name.c_str(), record_margin, greedy.argmax, expected_argmax);
    }

    std::uint32_t next_position =
        record.at("start_position").get<std::uint32_t>() +
        static_cast<std::uint32_t>(record.at("token_ids").size());
    past = extend_past(
        past, step, static_cast<std::uint32_t>(record.at("token_ids").size()));

    for (;;) {
      std::size_t matched = decodes.size();
      for (std::size_t decode_index = 0; decode_index < decodes.size();
           ++decode_index) {
        if (decode_used[decode_index]) {
          continue;
        }
        const json &candidate = decodes.at(decode_index);
        if (candidate.at("name").get<std::string>() != name) {
          continue;
        }
        if (candidate.at("start_position").get<std::uint32_t>() !=
            next_position) {
          continue;
        }
        matched = decode_index;
        break;
      }
      if (matched == decodes.size()) {
        break;
      }
      decode_used[matched] = true;
      const json &candidate = decodes.at(matched);
      RefStep decode_step;
      if (!run_record(spec, weights, past, candidate, decode_step)) {
        break;
      }
      const Divergence decode_divergence =
          first_divergence(spec, decode_step, candidate, tolerances);
      report_divergence(spec, decode_divergence, "decode " + name, matched);
      capture_record(records, name, "decode", candidate, decode_step);
      if (!decode_divergence.found) {
        accumulate_metrics(spec, decode_step, candidate, metrics);
      }

      const auto decode_greedy = greedy_of(decode_step.logits);
      const int decode_argmax = candidate.at("greedy").at("argmax").get<int>();
      const double decode_margin =
          candidate.at("greedy").at("top1_margin").get<double>();
      if (decode_margin >= kStableMargin) {
        CHECK(decode_greedy.argmax == decode_argmax);
      } else {
        std::printf("note: decode %s near-tie margin=%g observed_argmax=%d "
                    "expected_argmax=%d\n",
                    name.c_str(), decode_margin, decode_greedy.argmax,
                    decode_argmax);
      }

      past = extend_past(past, decode_step, 1);
      ++next_position;
    }
  }

  CHECK(checked_perturbation);
  for (const bool used : decode_used) {
    CHECK(used);
  }

  for (const auto &[stage, slot] : metrics) {
    const double rms =
        slot.count == 0
            ? 0.0
            : std::sqrt(slot.sum_squared / static_cast<double>(slot.count));
    const double max_rel = slot.max_abs / std::max(slot.stage_scale, 1e-12);
    std::printf("metrics: %-24s max_abs=%.9g max_rel=%.9g rms=%.9g\n",
                stage.c_str(), slot.max_abs, max_rel, rms);
  }

  if (!dump_path.empty()) {
    const std::string text = build_dump(records, spec).dump(2);
    if (!write_json_file(dump_path, text + "\n")) {
      return 1;
    }
    std::printf("cpu_decoder: wrote dump %s\n", dump_path.c_str());
  }
  if (!report_path.empty()) {
    const std::string text = build_report(records, spec, tolerances).dump(2);
    if (!write_json_file(report_path, text + "\n")) {
      return 1;
    }
    std::printf("cpu_decoder: wrote report %s\n", report_path.c_str());
  }

  if (edgellm::test::failures == 0) {
    std::printf("cpu_decoder: pass\n");
    return 0;
  }
  std::fprintf(stderr, "cpu_decoder: %d failures\n", edgellm::test::failures);
  return 1;
}
