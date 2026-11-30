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

// M0.02 operator matrix: exercises the pinned MLX 0.30.5 C++ operations that
// M1-M2 will rely on and compares each result to an independent scalar
// reference from reference.hpp. Shared by tests/golden/mlx_ops.cpp and
// spikes/mlx/ops.cpp so the test and the evidence file cannot drift.

#pragma once

#include "reference.hpp"

#include <mlx/fast.h>
#include <mlx/mlx.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace edgellm::spike {

inline constexpr const char *kDevicePath =
    "gpu (default stream index 0 via set_default_device)";
inline constexpr const char *kKernelAttribution =
    "unknown (MLX internal dispatch)";
inline constexpr const char *kCompletionMechanism =
    "eval() + host readback (synchronous spike path)";

struct CaseRow {
  std::string op;
  std::string case_name;
  std::string shape;
  std::string dtype;
  std::string symbol;
  std::string device_path = kDevicePath;
  std::string completion_mechanism = kCompletionMechanism;
  std::string kernel_attribution = kKernelAttribution;
  std::string evidence = "artifacts/M0/M0.02/README.md";
  std::string status = "NOT_RUN";
  std::string note;
  std::string error;
  std::vector<float> expected;
  std::vector<float> observed;
  double max_abs_error = 0.0;
  double tolerance = 0.0;
  double rtol = 0.0;
};

inline std::string json_escape(const std::string &text) {
  std::string out;
  out.reserve(text.size() + 8);
  for (const char c : text) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) {
        std::ostringstream esc;
        esc << "\\u" << std::hex << std::setw(4) << std::setfill('0')
            << static_cast<int>(static_cast<unsigned char>(c));
        out += esc.str();
      } else {
        out += c;
      }
      break;
    }
  }
  return out;
}

inline std::string numbers_json(std::span<const float> values) {
  std::ostringstream out;
  out << '[';
  out << std::setprecision(9);
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out << ", ";
    }
    out << static_cast<double>(values[i]);
  }
  out << ']';
  return out.str();
}

inline std::string shape_string(const mlx::core::Shape &shape) {
  std::ostringstream out;
  out << '[';
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      out << ',';
    }
    out << shape[i];
  }
  out << ']';
  return out.str();
}

inline std::string dtype_name(mlx::core::Dtype dtype) {
  using mlx::core::Dtype;
  if (dtype == mlx::core::float32) {
    return "float32";
  }
  if (dtype == mlx::core::float16) {
    return "float16";
  }
  if (dtype == mlx::core::bfloat16) {
    return "bfloat16";
  }
  if (dtype == mlx::core::int32) {
    return "int32";
  }
  if (dtype == mlx::core::uint32) {
    return "uint32";
  }
  return "other";
}

inline std::string timestamp_utc() {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
#if defined(_WIN32)
  gmtime_s(&tm_buf, &now);
#else
  gmtime_r(&now, &tm_buf);
#endif
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);
  return buffer;
}

class CaseReport {
public:
  void add(CaseRow row) { rows_.push_back(std::move(row)); }

  std::vector<CaseRow> &rows() { return rows_; }
  const std::vector<CaseRow> &rows() const { return rows_; }

  std::string to_json() const {
    std::ostringstream out;
    out << "{\n";
    out << "  \"work_package\": \"M0.02\",\n";
    out << "  \"generated\": \"" << timestamp_utc() << "\",\n";
    out << "  \"revision\": \""
        << json_escape(evidence_revision_.empty() ? "unrecorded"
                                                  : evidence_revision_)
        << "\",\n";
    out << "  \"device_path\": \"" << json_escape(kDevicePath) << "\",\n";
    out << "  \"kernel_attribution\": \"" << json_escape(kKernelAttribution)
        << "\",\n";
    out << "  \"offline_oracle\": "
           "\"N/A (M0.03 owns the offline Python oracle; scalar C++ "
           "references are the M0.02 oracle)\",\n";
    out << "  \"rows\": [\n";
    for (std::size_t i = 0; i < rows_.size(); ++i) {
      const CaseRow &row = rows_[i];
      out << "    {\n";
      out << "      \"op\": \"" << json_escape(row.op) << "\",\n";
      out << "      \"case\": \"" << json_escape(row.case_name) << "\",\n";
      out << "      \"shape\": \"" << json_escape(row.shape) << "\",\n";
      out << "      \"dtype\": \"" << json_escape(row.dtype) << "\",\n";
      out << "      \"symbol\": \"" << json_escape(row.symbol) << "\",\n";
      out << "      \"device_path\": \"" << json_escape(row.device_path)
          << "\",\n";
      out << "      \"expected\": " << numbers_json(row.expected) << ",\n";
      out << "      \"observed\": " << numbers_json(row.observed) << ",\n";
      out << "      \"max_abs_error\": " << row.max_abs_error << ",\n";
      out << "      \"tolerance\": " << row.tolerance << ",\n";
      out << "      \"rtol\": " << row.rtol << ",\n";
      out << "      \"status\": \"" << json_escape(row.status) << "\",\n";
      out << "      \"completion_mechanism\": \""
          << json_escape(row.completion_mechanism) << "\",\n";
      out << "      \"kernel_attribution\": \""
          << json_escape(row.kernel_attribution) << "\",\n";
      out << "      \"evidence\": \"" << json_escape(row.evidence) << "\",\n";
      out << "      \"note\": \"" << json_escape(row.note) << "\",\n";
      out << "      \"error\": \"" << json_escape(row.error) << "\"\n";
      out << "    }" << (i + 1 == rows_.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
    return out.str();
  }

  void set_revision(std::string revision) {
    evidence_revision_ = std::move(revision);
  }

private:
  std::vector<CaseRow> rows_;
  std::string evidence_revision_;
};

inline mlx::core::array make_array(std::span<const float> values,
                                   const mlx::core::Shape &shape,
                                   mlx::core::Dtype dtype) {
  using mlx::core::array;
  using mlx::core::float32;
  array base(values.data(), shape, float32);
  return dtype == float32 ? base : mlx::core::astype(base, dtype);
}

inline std::vector<float> read_floats(const mlx::core::array &value) {
  using mlx::core::array;
  using mlx::core::float32;
  // Slice views are not row-contiguous. Materialize a contiguous copy before
  // reading the raw host pointer; otherwise the host loop walks the base
  // buffer instead of the sliced elements.
  array readback = value.dtype() == float32 ? mlx::core::contiguous(value)
                                            : mlx::core::astype(value, float32);
  mlx::core::eval(readback);
  const float *data = readback.data<float>();
  return std::vector<float>(data, data + readback.size());
}

inline std::pair<double, double> tolerances_for(mlx::core::Dtype dtype) {
  using mlx::core::Dtype;
  if (dtype == mlx::core::float16) {
    return {kFp16Atol, kFp16Rtol};
  }
  if (dtype == mlx::core::bfloat16) {
    return {kBf16Atol, kBf16Rtol};
  }
  return {kFp32Atol, kFp32Rtol};
}

inline void add_checked(CaseReport &report, std::string op, std::string name,
                        std::string shape, std::string dtype,
                        std::string symbol, std::vector<float> expected,
                        std::vector<float> observed, double atol, double rtol,
                        std::string note = {}) {
  CaseRow row;
  row.op = std::move(op);
  row.case_name = std::move(name);
  row.shape = std::move(shape);
  row.dtype = std::move(dtype);
  row.symbol = std::move(symbol);
  row.note = std::move(note);
  row.expected = std::move(expected);
  row.observed = std::move(observed);
  row.tolerance = atol;
  row.rtol = rtol;
  row.max_abs_error = max_abs_error(row.expected, row.observed);
  row.status = within_tolerance(row.expected, row.observed, atol, rtol)
                   ? "PASS"
                   : "FAIL";
  report.add(std::move(row));
}

inline void add_unsupported(CaseReport &report, std::string op,
                            std::string name, std::string shape,
                            std::string dtype, std::string symbol,
                            const std::string &error) {
  CaseRow row;
  row.op = std::move(op);
  row.case_name = std::move(name);
  row.shape = std::move(shape);
  row.dtype = std::move(dtype);
  row.symbol = std::move(symbol);
  row.status = "N/A";
  row.note = "MLX rejected this op/shape/dtype; not advertised";
  row.error = error;
  report.add(std::move(row));
}

// Records a shape/path that ran but cannot be advertised because the result
// disagrees with the independent reference. It keeps the observed values and
// error text available while keeping the row out of the advertised set.
inline void add_unsupported_result(CaseReport &report, std::string op,
                                   std::string name, std::string shape,
                                   std::string dtype, std::string symbol,
                                   std::vector<float> expected,
                                   std::vector<float> observed,
                                   std::string note, std::string error) {
  CaseRow row;
  row.op = std::move(op);
  row.case_name = std::move(name);
  row.shape = std::move(shape);
  row.dtype = std::move(dtype);
  row.symbol = std::move(symbol);
  row.expected = std::move(expected);
  row.observed = std::move(observed);
  row.max_abs_error = max_abs_error(row.expected, row.observed);
  row.status = "N/A";
  row.note = std::move(note);
  row.error = std::move(error);
  report.add(std::move(row));
}

inline void run_float_matmul(CaseReport &report, int b, int q,
                             mlx::core::Dtype dtype) {
  using mlx::core::array;
  constexpr int k = 3;
  constexpr int n = 2;
  try {
    std::vector<float> x(static_cast<std::size_t>(b) * q * k);
    for (int bi = 0; bi < b; ++bi) {
      for (int qi = 0; qi < q; ++qi) {
        for (int ki = 0; ki < k; ++ki) {
          x[(static_cast<std::size_t>(bi) * q + qi) * k + ki] =
              static_cast<float>(bi + 1) + 0.5F * qi + 0.25F * ki;
        }
      }
    }
    std::vector<float> w = {1.0F, 0.5F, 2.0F, 1.5F, 0.25F, 3.0F};
    array xa = make_array(x, {b, q, k}, dtype);
    array wa = make_array(w, {k, n}, dtype);
    array ya = mlx::core::matmul(xa, wa);
    const std::vector<float> expected = matmul_ref(x, b, q, k, w, n);
    const std::vector<float> observed = read_floats(ya);
    const auto [atol, rtol] = tolerances_for(dtype);
    add_checked(report, "float_matmul",
                "B=" + std::to_string(b) + ",Q=" + std::to_string(q),
                "[" + std::to_string(b) + "," + std::to_string(q) +
                    ",3] x "
                    "[3,2]",
                dtype_name(dtype),
                "mlx::core::matmul(a, b) with a=[B,Q,3], b=[3,2]", expected,
                observed, atol, rtol);
  } catch (const std::exception &error) {
    add_unsupported(report, "float_matmul",
                    "B=" + std::to_string(b) + ",Q=" + std::to_string(q),
                    "[" + std::to_string(b) + "," + std::to_string(q) + ",3]",
                    dtype_name(dtype), "mlx::core::matmul", error.what());
  }
}

inline void run_quantized_matmul(CaseReport &report) {
  using mlx::core::array;
  constexpr int k = 32;
  constexpr int bits = 4;
  constexpr int group = 32;
  std::vector<float> weight(k);
  for (int i = 0; i < k; ++i) {
    weight[static_cast<std::size_t>(i)] = static_cast<float>(i % 16);
  }
  try {
    array wq = make_array(weight, {1, k}, mlx::core::float32);
    const std::vector<array> quantized =
        mlx::core::quantize(wq, group, bits, "affine");
    if (quantized.size() != 3) {
      throw std::runtime_error("quantize did not return packed/scales/biases");
    }
    const std::vector<float> dequantized = read_floats(mlx::core::dequantize(
        quantized[0], quantized[1], quantized[2], group, bits, "affine"));
    const std::vector<float> scales = read_floats(quantized[1]);
    const std::vector<float> biases = read_floats(quantized[2]);
    array packed = mlx::core::contiguous(quantized[0]);
    mlx::core::eval(packed);
    const std::uint32_t *words = packed.data<std::uint32_t>();
    std::string packed_hex;
    char word[16];
    for (std::size_t i = 0; i < packed.size(); ++i) {
      std::snprintf(word, sizeof(word), "0x%08X ", words[i]);
      packed_hex += word;
    }
    std::string scale_text;
    for (const float value : scales) {
      scale_text += std::to_string(value) + " ";
    }
    std::string bias_text;
    for (const float value : biases) {
      bias_text += std::to_string(value) + " ";
    }
    add_checked(report, "quantize_dequantize", "w[i]=i%16, group=32, bits=4",
                "[1,32] -> packed[1,4] + scales[1,1] + biases[1,1]", "float32",
                "mlx::core::quantize(w, group_size=32, bits=4, mode=\"affine\")"
                " then dequantize",
                weight, dequantized, 0.0, 0.0,
                "Lossless on the intended 4-bit grid. Observed packed uint32 "
                "words: " +
                    packed_hex + "; observed scales={" + scale_text +
                    "}, biases={" + bias_text +
                    "}. MLX chose a negative scale and a 15 offset rather "
                    "than scale 1 / bias 0; the independent expectation is "
                    "computed from the intended weights and never depends on "
                    "the packing order or the scale sign.");

    auto run = [&](const std::string &name, const std::vector<float> &x, int b,
                   int q, const std::vector<float> &source_weight, int m,
                   int in_dim, int group_size, mlx::core::Dtype dtype,
                   const std::string &note) {
      array xa = make_array(x, {b, q, in_dim}, dtype);
      array wa = make_array(source_weight, {m, in_dim}, mlx::core::float32);
      const std::vector<array> qw =
          mlx::core::quantize(wa, group_size, bits, "affine");
      array ya = mlx::core::quantized_matmul(xa, qw[0], qw[1], qw[2], true,
                                             group_size, bits, "affine");
      const std::vector<float> expected =
          quantized_matmul_ref(x, b, q, in_dim, source_weight, m);
      const std::vector<float> observed = read_floats(ya);
      const auto [atol, rtol] = tolerances_for(dtype);
      add_checked(report, "quantized_matmul", name,
                  "[" + std::to_string(b) + "," + std::to_string(q) + "," +
                      std::to_string(in_dim) + "] x packed[" +
                      std::to_string(m) + "," + std::to_string(in_dim / 8) +
                      "]",
                  dtype_name(dtype),
                  "mlx::core::quantized_matmul(x, w, scales, biases, "
                  "transpose=true, group_size=" +
                      std::to_string(group_size) +
                      ", bits=4, "
                      "mode=\"affine\")",
                  expected, observed, atol, rtol, note);
    };

    auto build_x = [](int b, int q, int in_dim) {
      std::vector<float> x(static_cast<std::size_t>(b) * q * in_dim);
      for (int bi = 0; bi < b; ++bi) {
        for (int qi = 0; qi < q; ++qi) {
          for (int i = 0; i < in_dim; ++i) {
            x[(static_cast<std::size_t>(bi) * q + qi) * in_dim + i] =
                static_cast<float>((i + bi + qi) % 5 + 1);
          }
        }
      }
      return x;
    };

    std::vector<float> ones(k, 1.0F);
    std::vector<float> first_half(k, 0.0F);
    for (int i = 0; i < 16; ++i) {
      first_half[static_cast<std::size_t>(i)] = 1.0F;
    }
    run("ones, B=1,Q=1", ones, 1, 1, weight, 1, k, group, mlx::core::float32,
        "expected 240");
    run("first-half, B=1,Q=1", first_half, 1, 1, weight, 1, k, group,
        mlx::core::float32, "expected 120");
    run("mixed, B=1,Q=1", build_x(1, 1, k), 1, 1, weight, 1, k, group,
        mlx::core::float32, {});
    run("mixed, B=1,Q=3", build_x(1, 3, k), 1, 3, weight, 1, k, group,
        mlx::core::float32, {});
    run("mixed, B=2,Q=1", build_x(2, 1, k), 2, 1, weight, 1, k, group,
        mlx::core::float32, {});
    run("mixed, B=2,Q=3", build_x(2, 3, k), 2, 3, weight, 1, k, group,
        mlx::core::float32, {});
    run("mixed, B=1,Q=1", build_x(1, 1, k), 1, 1, weight, 1, k, group,
        mlx::core::float16, "float16 activations");
    run("mixed, B=1,Q=1", build_x(1, 1, k), 1, 1, weight, 1, k, group,
        mlx::core::bfloat16, "bfloat16 activations");

    std::vector<float> weight2(2 * k);
    for (int m = 0; m < 2; ++m) {
      for (int i = 0; i < k; ++i) {
        weight2[static_cast<std::size_t>(m) * k + i] =
            m == 0 ? static_cast<float>(i % 16)
                   : static_cast<float>(15 - (i % 16));
      }
    }
    run("two output rows, B=1,Q=1", build_x(1, 1, k), 1, 1, weight2, 2, k,
        group, mlx::core::float32, "second row reverses the 4-bit grid");

    constexpr int k64 = 64;
    std::vector<float> weight64(k64);
    for (int i = 0; i < k64; ++i) {
      weight64[static_cast<std::size_t>(i)] = static_cast<float>(i % 16);
    }
    run("in-dim 64, group 64, B=1,Q=1", build_x(1, 1, k64), 1, 1, weight64, 1,
        k64, 64, mlx::core::float32, "second supported group size");
  } catch (const std::exception &error) {
    add_unsupported(report, "quantized_matmul", "suite", "[1,32]", "float32",
                    "mlx::core::quantized_matmul", error.what());
  }
}

inline void run_embedding(CaseReport &report, int b, int q,
                          mlx::core::Dtype dtype) {
  using mlx::core::array;
  constexpr int vocab = 8;
  constexpr int dim = 4;
  try {
    std::vector<float> table(vocab * dim);
    for (int v = 0; v < vocab; ++v) {
      for (int d = 0; d < dim; ++d) {
        table[static_cast<std::size_t>(v) * dim + d] =
            static_cast<float>(v * 10 + d);
      }
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(b) * q);
    for (int bi = 0; bi < b; ++bi) {
      for (int qi = 0; qi < q; ++qi) {
        ids[static_cast<std::size_t>(bi) * q + qi] = (qi * 3 + bi) % vocab;
      }
    }
    array table_a = make_array(table, {vocab, dim}, dtype);
    array ids_a(ids.data(), {b, q}, mlx::core::int32);
    array gathered = mlx::core::take(table_a, ids_a, 0);
    const std::vector<float> expected =
        embedding_ref(table, vocab, dim, ids, b, q);
    const std::vector<float> observed = read_floats(gathered);
    const auto [atol, rtol] = tolerances_for(dtype);
    add_checked(report, "embedding_lookup",
                "B=" + std::to_string(b) + ",Q=" + std::to_string(q),
                "table[8,4], ids[" + std::to_string(b) + "," +
                    std::to_string(q) + "]",
                dtype_name(dtype) + " table, int32 ids",
                "mlx::core::take(table, ids, axis=0)", expected, observed,
                dtype == mlx::core::float32 ? 0.0 : atol,
                dtype == mlx::core::float32 ? 0.0 : rtol);
  } catch (const std::exception &error) {
    add_unsupported(report, "embedding_lookup",
                    "B=" + std::to_string(b) + ",Q=" + std::to_string(q),
                    "table[8,4], ids[" + std::to_string(b) + "," +
                        std::to_string(q) + "]",
                    dtype_name(dtype), "mlx::core::take", error.what());
  }
}

inline void run_rms_norm(CaseReport &report, int b, int q,
                         mlx::core::Dtype dtype) {
  using mlx::core::array;
  constexpr int dim = 8;
  try {
    std::vector<float> x(static_cast<std::size_t>(b) * q * dim);
    for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5F;
    }
    const std::vector<float> weight = {0.5F,  1.0F,  1.5F,  2.0F,
                                       0.75F, 1.25F, 1.75F, 0.25F};
    constexpr float eps = 1e-5F;
    array xa = make_array(x, {b, q, dim}, dtype);
    array wa = make_array(weight, {dim}, dtype);
    array ya = mlx::core::fast::rms_norm(xa, wa, eps);
    const std::vector<float> expected = rms_norm_ref(x, b, q, dim, weight, eps);
    const std::vector<float> observed = read_floats(ya);
    const auto [atol, rtol] = tolerances_for(dtype);
    add_checked(report, "rms_norm",
                "B=" + std::to_string(b) + ",Q=" + std::to_string(q),
                "[" + std::to_string(b) + "," + std::to_string(q) + ",8]",
                dtype_name(dtype),
                "mlx::core::fast::rms_norm(x, weight, eps=1e-5)", expected,
                observed, atol, rtol);
  } catch (const std::exception &error) {
    add_unsupported(report, "rms_norm",
                    "B=" + std::to_string(b) + ",Q=" + std::to_string(q),
                    "[" + std::to_string(b) + "," + std::to_string(q) + ",8]",
                    dtype_name(dtype), "mlx::core::fast::rms_norm",
                    error.what());
  }
}

inline void run_rope(CaseReport &report, int b, int q, mlx::core::Dtype dtype) {
  using mlx::core::array;
  constexpr int heads = 2;
  constexpr int dim = 8;
  constexpr int dims = 8;
  constexpr int offset = 3;
  constexpr float base = 10000.0F;
  constexpr float scale = 1.0F;
  const std::string case_tag =
      "B=" + std::to_string(b) + ",Q=" + std::to_string(q);
  const std::string shape = "[" + std::to_string(b) + "," +
                            std::to_string(heads) + "," + std::to_string(q) +
                            ",8]";
  try {
    std::vector<float> x(static_cast<std::size_t>(b) * heads * q * dim);
    for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(i % 5) * 0.5F - 1.0F;
    }
    array xa = make_array(x, {b, heads, q, dim}, dtype);
    // MLX 0.30.5's scalar-int offset overload is wrong for B>1, Q=1. The
    // array-offset overload carries the per-batch start positions and is
    // correct there, so it is the advertised path for that shape.
    const bool needs_batch_offset = b > 1 && q == 1;
    std::vector<std::int32_t> offsets(static_cast<std::size_t>(b), offset);
    array offsets_a(offsets.data(), {b}, mlx::core::int32);
    auto rope_call = [&](const array &input) {
      if (needs_batch_offset) {
        return mlx::core::fast::rope(input, dims, false, base, scale,
                                     offsets_a);
      }
      return mlx::core::fast::rope(input, dims, false, base, scale, offset);
    };
    array ya = rope_call(xa);
    const std::vector<float> expected =
        rope_split_half_ref(x, b, heads, q, dim, dims, base, scale, offset);
    const std::vector<float> observed = read_floats(ya);
    const auto [atol, rtol] = tolerances_for(dtype);
    const std::string symbol =
        needs_batch_offset
            ? "mlx::core::fast::rope(x, dims=8, traditional=false, "
              "base=10000, scale=1, offset=array[" +
                  std::to_string(b) + "]={3,...})"
            : "mlx::core::fast::rope(x, dims=8, traditional=false, "
              "base=10000, scale=1, offset=3)";
    add_checked(report, "rope_nonzero_offset",
                "split-half, offset=3, " + case_tag, shape, dtype_name(dtype),
                symbol, expected, observed, atol, rtol,
                "Empirically matched split-half (LLaMA/Qwen) pairs; the "
                "interleaved convention was rejected by >10 absolute error.");

    if (needs_batch_offset) {
      array scalar_ya =
          mlx::core::fast::rope(xa, dims, false, base, scale, offset);
      add_unsupported_result(
          report, "rope_nonzero_offset", "scalar-int offset, " + case_tag,
          shape, dtype_name(dtype),
          "mlx::core::fast::rope(x, dims=8, traditional=false, base=10000, "
          "scale=1, offset=3)",
          expected, read_floats(scalar_ya),
          "MLX 0.30.5 returns incorrect values for the scalar-int offset "
          "overload when B>1 and Q=1. The array-offset overload is advertised "
          "instead; this path is not.",
          "scalar-int offset result disagrees with the independent scalar "
          "reference");
    }

    // Shift equivalence: rope at offset 3 equals the offset-0 result sliced at
    // positions 3.. for the same absolute token values.
    std::vector<float> x_full(static_cast<std::size_t>(b) * heads *
                              (q + offset) * dim);
    for (std::size_t i = 0; i < x_full.size(); ++i) {
      x_full[i] = static_cast<float>((i * 7) % 11) * 0.5F - 2.0F;
    }
    array full_a =
        make_array(x_full, {b, heads, q + offset, dim}, mlx::core::float32);
    array full_rope =
        mlx::core::fast::rope(full_a, dims, false, base, scale, 0);
    array sliced = mlx::core::slice(full_rope, {0, 0, offset, 0},
                                    {b, heads, q + offset, dim});
    std::vector<float> x_new(static_cast<std::size_t>(b) * heads * q * dim);
    for (int bi = 0; bi < b; ++bi) {
      for (int hi = 0; hi < heads; ++hi) {
        for (int qi = 0; qi < q; ++qi) {
          for (int di = 0; di < dim; ++di) {
            x_new[((static_cast<std::size_t>(bi) * heads + hi) * q + qi) * dim +
                  di] = x_full[((static_cast<std::size_t>(bi) * heads + hi) *
                                    (q + offset) +
                                (qi + offset)) *
                                   dim +
                               di];
          }
        }
      }
    }
    array new_a = make_array(x_new, {b, heads, q, dim}, mlx::core::float32);
    array new_rope = rope_call(new_a);
    add_checked(
        report, "rope_shift_equivalence",
        "offset=0 slice vs offset=3, " + case_tag,
        shape + " vs [" + std::to_string(b) + "," + std::to_string(heads) +
            "," + std::to_string(q + offset) + ",8] slice",
        "float32", "fast::rope(offset=0) sliced at 3.. == fast::rope(offset=3)",
        read_floats(sliced), read_floats(new_rope), kFp32Atol, kFp32Rtol,
        "Proves the offset is an absolute position shift.");
  } catch (const std::exception &error) {
    add_unsupported(report, "rope_nonzero_offset",
                    "split-half, offset=3, " + case_tag, shape,
                    dtype_name(dtype), "mlx::core::fast::rope", error.what());
  }
}

inline void run_sdpa(CaseReport &report, mlx::core::Dtype dtype) {
  using mlx::core::array;
  constexpr int heads_q = 2;
  constexpr int heads_kv = 1;
  constexpr int kv_len = 3;
  constexpr int dim = 1;
  constexpr float scale = 1.0F;
  const auto [atol, rtol] = tolerances_for(dtype);

  auto run_offset = [&](int b, int q_len) {
    const std::string case_name = "B=" + std::to_string(b) +
                                  ",Q=" + std::to_string(q_len) +
                                  ",explicit mask";
    const std::string shape =
        "q[" + std::to_string(b) + ",2," + std::to_string(q_len) + ",1], k/v[" +
        std::to_string(b) + ",1,3,1], additive mask[" + std::to_string(b) +
        ",1," + std::to_string(q_len) + ",3]";
    try {
      // Batch 0 is V=[2,4,8]; a second batch adds V=[4,8,16].
      std::vector<float> v = {2.0F, 4.0F, 8.0F};
      if (b > 1) {
        v.insert(v.end(), {4.0F, 8.0F, 16.0F});
      }
      std::vector<float> q(static_cast<std::size_t>(b) * heads_q * q_len * dim,
                           0.0F);
      std::vector<float> k(
          static_cast<std::size_t>(b) * heads_kv * kv_len * dim, 0.0F);
      std::vector<float> mask;
      if (q_len == 1) {
        mask.assign(static_cast<std::size_t>(b) * q_len * kv_len, 0.0F);
      } else {
        mask = causal_offset_mask_ref(b, q_len, kv_len, 1,
                                      -std::numeric_limits<float>::infinity());
      }
      array qa = make_array(q, {b, heads_q, q_len, dim}, dtype);
      array ka = make_array(k, {b, heads_kv, kv_len, dim}, dtype);
      array va = make_array(v, {b, heads_kv, kv_len, dim}, dtype);
      array ma = make_array(mask, {b, 1, q_len, kv_len}, dtype);
      array oa = mlx::core::fast::scaled_dot_product_attention(qa, ka, va,
                                                               scale, "", ma);
      const std::vector<float> expected = sdpa_ref(
          q, b, heads_q, q_len, dim, k, heads_kv, kv_len, v, mask, scale);
      add_checked(
          report, "gqa_sdpa_causal_offset", case_name, shape, dtype_name(dtype),
          "fast::scaled_dot_product_attention(q, k, v, scale=1, "
          "mask_mode=\"\", mask_arr=explicit)",
          expected, read_floats(oa), atol, rtol,
          q_len == 1 ? "Single query at position 2 sees all keys: 14/3 for "
                       "batch 0 and 28/3 for batch 1."
                     : "Query 0 sees keys 0..1, query 1 sees keys 0..2. "
                       "Batch 0 expects 3 and 14/3; batch 1 expects 6 and "
                       "28/3. mask_mode=\"causal\" is not used for the "
                       "offset.");
    } catch (const std::exception &error) {
      add_unsupported(report, "gqa_sdpa_causal_offset", case_name, shape,
                      dtype_name(dtype), "fast::scaled_dot_product_attention",
                      error.what());
    }
  };

  for (const int b : {1, 2}) {
    for (const int q_len : {1, 2}) {
      run_offset(b, q_len);
    }
  }

  // Aligned causal (q_len == kv_len, offset 0) through mask_mode="causal".
  try {
    std::vector<float> aligned_v = {1.0F, 2.0F, 4.0F};
    std::vector<float> zeros(3, 0.0F);
    array qa2 = make_array(zeros, {1, 1, 3, 1}, dtype);
    array ka2 = make_array(zeros, {1, 1, 3, 1}, dtype);
    array va2 = make_array(aligned_v, {1, 1, 3, 1}, dtype);
    array oa2 = mlx::core::fast::scaled_dot_product_attention(qa2, ka2, va2,
                                                              scale, "causal");
    const std::vector<float> causal_mask = causal_offset_mask_ref(
        1, 3, 3, 0, -std::numeric_limits<float>::infinity());
    const std::vector<float> expected2 =
        sdpa_ref(zeros, 1, 1, 3, 1, zeros, 1, 3, aligned_v, causal_mask, scale);
    add_checked(report, "sdpa_causal_aligned", "B=1,Q=3,mask_mode=causal",
                "q[1,1,3,1], k/v[1,1,3,1]", dtype_name(dtype),
                "fast::scaled_dot_product_attention(q, k, v, scale=1, "
                "mask_mode=\"causal\")",
                expected2, read_floats(oa2), atol, rtol,
                "Aligned lower-triangular path; expected 1, 1.5, 7/3.");
  } catch (const std::exception &error) {
    add_unsupported(report, "sdpa_causal_aligned", "B=1,Q=3",
                    "q[1,1,3,1], k/v[1,1,3,1]", dtype_name(dtype),
                    "fast::scaled_dot_product_attention", error.what());
  }
}

inline void run_final_row(CaseReport &report, int b, int q) {
  using mlx::core::array;
  constexpr int v = 4;
  const std::string case_tag =
      "B=" + std::to_string(b) + ",Q=" + std::to_string(q);
  const std::string shape =
      "[" + std::to_string(b) + "," + std::to_string(q) + ",4]";
  try {
    std::vector<float> logits(static_cast<std::size_t>(b) * q * v);
    for (std::size_t i = 0; i < logits.size(); ++i) {
      logits[i] = static_cast<float>(i) * 0.25F - 1.0F;
    }
    array logits_a = make_array(logits, {b, q, v}, mlx::core::float32);
    const std::vector<float> expected = final_row_ref(logits, b, q, v);

    array sliced = mlx::core::slice(logits_a, {0, q - 1, 0}, {b, q, v});
    add_checked(report, "final_row_selection", "slice, " + case_tag,
                shape + " -> [" + std::to_string(b) + ",1,4]", "float32",
                "mlx::core::slice(logits, {0," + std::to_string(q - 1) +
                    ",0}, {" + std::to_string(b) + "," + std::to_string(q) +
                    ",4})",
                expected, read_floats(sliced), 0.0, 0.0);

    array taken = mlx::core::take(logits_a, q - 1, 1);
    add_checked(report, "final_row_selection", "take, " + case_tag,
                shape + " -> [" + std::to_string(b) + ",4]", "float32",
                "mlx::core::take(logits, " + std::to_string(q - 1) +
                    ", axis=1)",
                expected, read_floats(taken), 0.0, 0.0);
  } catch (const std::exception &error) {
    add_unsupported(report, "final_row_selection", "slice/take, " + case_tag,
                    shape, "float32", "mlx::core::slice/take", error.what());
  }
}

inline std::vector<float> run_custom_kernel(CaseReport &report) {
  using mlx::core::array;
  std::vector<float> result;
  try {
    const std::vector<float> x = {1.0F, 2.0F, 3.0F};
    array xa = make_array(x, {3}, mlx::core::float32);
    const std::string source = R"(
      uint v = thread_position_in_grid.x;
      out[v] = 2.0f * x[v] + 1.0f;
    )";
    auto kernel = mlx::core::fast::metal_kernel("edgellm_m0_02_scale2", {"x"},
                                                {"out"}, source);
    std::vector<array> outputs =
        kernel({xa}, {mlx::core::Shape{3}}, {mlx::core::float32}, {3, 1, 1},
               {1, 1, 1}, {}, std::nullopt, false, {});
    result = read_floats(outputs.at(0));
    add_checked(report, "custom_metal_kernel", "out[v]=2*x[v]+1",
                "x[3] -> out[3]", "float32",
                "mlx::core::fast::metal_kernel(name, inputs, outputs, "
                "source)(inputs, output_shapes, output_dtypes, grid, "
                "threadgroup, {}, nullopt, false, {})",
                {3.0F, 5.0F, 7.0F}, result, 0.0, 0.0,
                "Output allocation is explicit through output_shapes and "
                "output_dtypes and the buffer is MLX-owned. A full Primitive "
                "subclass with an installed metallib needs Xcode's Metal "
                "toolchain; this host has Command Line Tools only.");
  } catch (const std::exception &error) {
    add_unsupported(report, "custom_metal_kernel", "out[v]=2*x[v]+1", "x[3]",
                    "float32", "mlx::core::fast::metal_kernel", error.what());
  }
  return result;
}

inline void append_unrun_rows(CaseReport &report) {
  CaseRow fence;
  fence.op = "cross_stream_fence";
  fence.case_name = "Fence update/wait on two streams";
  fence.shape = "n/a";
  fence.dtype = "n/a";
  fence.symbol = "mlx::core::Fence(Stream), update(Stream, array, bool), "
                 "wait(Stream, array)";
  fence.status = "NOT_RUN";
  fence.note = "Fence methods exist only as local symbols in the pinned "
               "libmlx.dylib and are not exported, so an external target "
               "cannot link them. Recorded as NOT_RUN, not PASS.";
  fence.error = "Undefined symbols for architecture arm64: "
                "mlx::core::Fence::Fence(Stream), "
                "mlx::core::Fence::update(Stream, array const&, bool), "
                "mlx::core::Fence::wait(Stream, array const&)";
  fence.evidence = "artifacts/M0/M0.02/linkage/fence-link-error.txt";
  report.add(std::move(fence));

  CaseRow xctrace;
  xctrace.op = "device_trace";
  xctrace.case_name = "xctrace GPU trace";
  xctrace.shape = "n/a";
  xctrace.dtype = "n/a";
  xctrace.symbol = "/usr/bin/xctrace";
  xctrace.status = "NOT_RUN";
  xctrace.note = "xctrace requires full Xcode.app; this host has Command Line "
                 "Tools only. MLX metal::start_capture with "
                 "MTL_CAPTURE_ENABLED=1 is the supported trace path.";
  xctrace.error = "xctrace requires Xcode; no /Applications/Xcode.app";
  xctrace.evidence = "artifacts/M0/M0.02/trace-reference.json";
  report.add(std::move(xctrace));
}

inline void run_operator_cases(CaseReport &report) {
  mlx::core::set_default_device(mlx::core::Device(mlx::core::Device::gpu, 0));
  for (const int b : {1, 2}) {
    for (const int q : {1, 3}) {
      run_float_matmul(report, b, q, mlx::core::float32);
      run_float_matmul(report, b, q, mlx::core::float16);
      run_float_matmul(report, b, q, mlx::core::bfloat16);
      run_embedding(report, b, q, mlx::core::float32);
      run_embedding(report, b, q, mlx::core::float16);
      run_embedding(report, b, q, mlx::core::bfloat16);
      run_rms_norm(report, b, q, mlx::core::float32);
      run_rms_norm(report, b, q, mlx::core::float16);
      run_rms_norm(report, b, q, mlx::core::bfloat16);
      run_rope(report, b, q, mlx::core::float32);
      run_rope(report, b, q, mlx::core::float16);
      run_rope(report, b, q, mlx::core::bfloat16);
      run_final_row(report, b, q);
    }
  }
  run_quantized_matmul(report);
  run_sdpa(report, mlx::core::float32);
  run_sdpa(report, mlx::core::float16);
  run_sdpa(report, mlx::core::bfloat16);
  run_custom_kernel(report);
  append_unrun_rows(report);
}

} // namespace edgellm::spike
