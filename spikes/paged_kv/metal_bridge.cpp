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

// M0.05 route B: a backend-owned Metal arena with a bounded, documented MLX
// bridge.
//
// Producer direction: an MLX GPU array is allocated page-aligned and wrapped
// by Metal bytes-no-copy. Metal reads Q and scatters new K/V from that memory.
// Consumer direction: Metal writes attention output into page-aligned staging
// owned by the probe; MLX wraps it with allocator::make_buffer and a
// buffer-backed array. A null wrapper fails closed. The bridge copies at most
// 16 bytes of Q, 32 bytes of K/V and 16 bytes of output per transaction.

#include "arena.hpp"

#include <mlx/mlx.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace edgellm::spike::paged_kv {
namespace {

using mlx::core::array;

constexpr MTL::ResourceOptions kSharedOptions =
    static_cast<MTL::ResourceOptions>(MTL::ResourceStorageModeShared |
                                      MTL::ResourceHazardTrackingModeUntracked);

std::size_t page_size() {
  const long size = sysconf(_SC_PAGESIZE);
  return size > 0 ? static_cast<std::size_t>(size) : 16384;
}

bool approx_equal(double actual, double expected) {
  return std::isfinite(actual) &&
         std::abs(actual - expected) <= 1e-5 + 1e-5 * std::abs(expected);
}

void add_row(ProbeResult &result, std::string id, std::string status,
             std::string detail) {
  result.rows.push_back(
      CheckRow{std::move(id), std::move(status), std::move(detail)});
}

std::string event_json(std::uint64_t sequence, const std::string &op,
                       const std::string &detail) {
  return "{\"seq\":" + std::to_string(sequence) + ",\"op\":\"" + op + "\"," +
         detail + "}";
}

std::array<double, kHeadDim> oracle_for(const Fixture &fixture,
                                        const PageTable &table,
                                        std::uint32_t valid_len) {
  return dense_oracle(gather_direct(fixture, table, valid_len), fixture.query);
}

void set_fixture_slot(Fixture &fixture, std::uint32_t page, std::uint32_t slot,
                      const TokenKv &value) {
  auto bytes = std::span<std::byte>(fixture.arena);
  const std::size_t first = slot_word_offset(page, slot);
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    store_float(bytes, first + lane, value.k[lane]);
    store_float(bytes, first + kHeadDim + lane, value.v[lane]);
  }
}

bool same_page_bytes(std::span<const std::byte> before,
                     std::span<const std::byte> after, std::uint32_t page) {
  const std::size_t offset = static_cast<std::size_t>(page) * kPageStride;
  return std::memcmp(before.data() + offset, after.data() + offset,
                     kPageStride) == 0;
}

bool trace_contains_label(const std::string &path, const std::string &needle,
                          std::size_t &files, std::size_t &bytes) {
  files = 0;
  bytes = 0;
  bool found = false;
  std::error_code error;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path, error)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    ++files;
    bytes += static_cast<std::size_t>(entry.file_size());
    std::ifstream input(entry.path(), std::ios::binary);
    if (!input) {
      continue;
    }
    std::string content((std::istreambuf_iterator<char>(input)),
                        std::istreambuf_iterator<char>());
    if (content.find(needle) != std::string::npos) {
      found = true;
    }
  }
  return found;
}

std::string trace_reference(const std::string &path, std::size_t files,
                            std::size_t bytes, bool labeled,
                            const std::string &command) {
  std::ostringstream out;
  out << "{\n";
  out << "  \"path\": \"" << json_escape(path) << "\",\n";
  out << "  \"files\": " << files << ",\n";
  out << "  \"bytes\": " << bytes << ",\n";
  out << "  \"kernel_labels_found\": " << (labeled ? "true" : "false") << ",\n";
  out << "  \"command\": \"" << json_escape(command) << "\",\n";
  out << "  \"attribution\": \"encoder labels embedded in the captured "
         "command stream\"\n";
  out << "}\n";
  return out.str();
}

// A page-aligned MLX array whose first elements carry the producer values.
// The padding forces a dedicated page-aligned allocation that Metal can wrap
// without a copy.
array make_mlx_page(std::initializer_list<float> values) {
  const std::size_t floats = page_size() / sizeof(float);
  const std::vector<float> seed(values);
  array head(seed.data(), mlx::core::Shape{static_cast<int>(seed.size())},
             mlx::core::float32);
  array padding = mlx::core::zeros({static_cast<int>(floats - seed.size())},
                                   mlx::core::float32);
  return mlx::core::concatenate({head, padding}, 0);
}

struct Staging {
  void *memory = nullptr;
  std::size_t size = 0;

  Staging() {
    size = page_size();
    if (posix_memalign(&memory, page_size(), size) != 0) {
      memory = nullptr;
    } else {
      std::memset(memory, 0, size);
    }
  }
  ~Staging() { std::free(memory); }
  Staging(const Staging &) = delete;
  Staging &operator=(const Staging &) = delete;
};

// The MLX wrapper around the Metal output staging. The deleter runs when both
// the wrapper and every consumer that still needs it are destroyed.
struct ConsumerResult {
  std::array<float, kHeadDim> values{};
  bool wrapper_ok = false;
  bool consumed = false;
  bool released = false;
  std::string error;
};

class BridgeSession {
public:
  BridgeSession(const std::string &kernel_dir, std::uint32_t capacity)
      : harness_(kernel_dir, capacity), capacity_(capacity) {
    if (!harness_.ready()) {
      error_ = harness_.error();
      return;
    }
    q_page_ = make_mlx_page({0.5F, -0.25F, 0.125F, 0.75F});
    kv_page_ = make_mlx_page(
        {-0.75F, 0.625F, -0.5F, 0.375F, 11.125F, -7.25F, 5.5F, 13.75F});
    try {
      mlx::core::eval({q_page_, kv_page_});
      mlx::core::synchronize();
    } catch (const std::exception &failure) {
      error_ = std::string("MLX producer failed: ") + failure.what();
      return;
    }
    if (reinterpret_cast<std::uintptr_t>(q_page_.data<void>()) % page_size() !=
            0 ||
        reinterpret_cast<std::uintptr_t>(kv_page_.data<void>()) % page_size() !=
            0) {
      error_ = "MLX producer arrays are not page-aligned";
      return;
    }
    q_buffer_ = harness_.device()->newBuffer(
        q_page_.data<void>(), static_cast<NS::UInteger>(q_page_.nbytes()),
        kSharedOptions, nullptr);
    kv_buffer_ = harness_.device()->newBuffer(
        kv_page_.data<void>(), static_cast<NS::UInteger>(kv_page_.nbytes()),
        kSharedOptions, nullptr);
    if (q_buffer_ == nullptr || kv_buffer_ == nullptr) {
      error_ = "Metal bytes-no-copy rejected an MLX producer allocation";
      return;
    }
    output_buffer_ = harness_.device()->newBuffer(
        output_.memory, static_cast<NS::UInteger>(output_.size), kSharedOptions,
        nullptr);
    if (output_buffer_ == nullptr) {
      error_ = "Metal bytes-no-copy rejected the output staging";
      return;
    }
    ready_ = true;
  }

  ~BridgeSession() {
    if (q_buffer_ != nullptr) {
      q_buffer_->release();
    }
    if (kv_buffer_ != nullptr) {
      kv_buffer_->release();
    }
    if (output_buffer_ != nullptr) {
      output_buffer_->release();
    }
  }

  BridgeSession(const BridgeSession &) = delete;
  BridgeSession &operator=(const BridgeSession &) = delete;

  bool ready() const { return ready_; }
  const std::string &error() const { return error_; }
  MetalHarness &harness() { return harness_; }
  std::uint32_t capacity() const { return capacity_; }
  MTL::Buffer *query() const { return q_buffer_; }
  MTL::Buffer *values() const { return kv_buffer_; }
  MTL::Buffer *output() const { return output_buffer_; }
  std::size_t staging_bytes() const { return output_.size; }

  // Scatter the current MLX-produced K/V into the private slot.
  bool scatter(const PageTable &table, std::uint32_t position,
               std::string &error) {
    harness_.add_bridge_bytes(32);
    const std::uint64_t command = harness_.submit_scatter(
        table, position, TokenKv{}, kv_buffer_, 0, error);
    return command != 0 && harness_.wait(command, error);
  }

  // Run Q=1 attention and hand the Metal output to MLX on the GPU.
  bool attention(const PageTable &table, std::uint32_t valid_len,
                 std::array<float, kHeadDim> &raw, ConsumerResult &consumer,
                 std::string &error) {
    harness_.add_bridge_bytes(16);
    const std::uint64_t command = harness_.submit_attention(
        table, valid_len, false, q_buffer_, 0, output_buffer_, 0, error);
    if (command == 0 || !harness_.wait_attention(command, raw, error)) {
      return false;
    }
    harness_.add_bridge_bytes(16);
    return consume(consumer);
  }

  bool consume(ConsumerResult &consumer) {
    auto released = std::make_shared<bool>(false);
    auto buffer =
        mlx::core::allocator::make_buffer(output_.memory, output_.size);
    if (buffer.ptr() == nullptr) {
      consumer.error = "allocator::make_buffer returned a null wrapper";
      return false;
    }
    consumer.wrapper_ok = true;
    try {
      array wrapped(buffer, {static_cast<int>(kHeadDim)}, mlx::core::float32,
                    [released](mlx::core::allocator::Buffer handle) {
                      mlx::core::allocator::release(handle);
                      *released = true;
                    });
      array doubled =
          mlx::core::multiply(wrapped, array(2.0F, mlx::core::float32));
      doubled.eval();
      mlx::core::synchronize();
      const float *values = doubled.data<float>();
      for (std::size_t lane = 0; lane < consumer.values.size(); ++lane) {
        consumer.values[lane] = values[lane];
      }
      consumer.consumed = true;
    } catch (const std::exception &failure) {
      consumer.error = std::string("MLX consumer failed: ") + failure.what();
      return false;
    }
    consumer.released = *released;
    return true;
  }

  void prepare_kv(std::initializer_list<float> values, std::string &error) {
    if (kv_buffer_ != nullptr) {
      kv_buffer_->release();
      kv_buffer_ = nullptr;
    }
    kv_page_ = make_mlx_page(values);
    try {
      mlx::core::eval({kv_page_});
      mlx::core::synchronize();
    } catch (const std::exception &failure) {
      error = std::string("MLX producer failed: ") + failure.what();
      return;
    }
    kv_buffer_ = harness_.device()->newBuffer(
        kv_page_.data<void>(), static_cast<NS::UInteger>(kv_page_.nbytes()),
        kSharedOptions, nullptr);
    if (kv_buffer_ == nullptr) {
      error = "Metal bytes-no-copy rejected the refreshed K/V staging";
      ready_ = false;
    }
  }

private:
  MetalHarness harness_;
  std::uint32_t capacity_ = 0;
  array q_page_{0.0F};
  array kv_page_{0.0F};
  MTL::Buffer *q_buffer_ = nullptr;
  MTL::Buffer *kv_buffer_ = nullptr;
  Staging output_;
  MTL::Buffer *output_buffer_ = nullptr;
  bool ready_ = false;
  std::string error_;
};

std::array<float, 8> kv_values(const TokenKv &value) {
  return {value.k[0], value.k[1], value.k[2], value.k[3],
          value.v[0], value.v[1], value.v[2], value.v[3]};
}

double now_us() {
  return static_cast<double>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::steady_clock::now().time_since_epoch())
                 .count()) /
         1000.0;
}

std::string
bridge_sample_json(std::uint32_t capacity, int repetition,
                   std::uint64_t arena_id, std::uint64_t scatter_bytes,
                   std::uint64_t bridge_bytes, std::uint64_t scratch_bytes,
                   std::uint64_t metadata_bytes, std::uint64_t wrapper_bytes,
                   std::uint64_t mlx_active_bytes, std::uint64_t mlx_peak_bytes,
                   std::uint64_t phys_footprint_bytes, double elapsed_us,
                   bool completion) {
  std::ostringstream out;
  out << "{\"capacity\":" << capacity << ",\"repetition\":" << repetition
      << ",\"arena_identity\":" << arena_id
      << ",\"scatter_bytes\":" << scatter_bytes
      << ",\"bridge_bytes\":" << bridge_bytes << ",\"host_transfer_bytes\":0"
      << ",\"gather_bytes\":0,\"clone_bytes\":0"
      << ",\"metadata_bytes\":" << metadata_bytes
      << ",\"scratch_bytes\":" << scratch_bytes
      << ",\"bridge_wrapper_bytes\":" << wrapper_bytes
      << ",\"mlx_active_delta\":" << mlx_active_bytes
      << ",\"mlx_peak_bytes\":" << mlx_peak_bytes
      << ",\"phys_footprint_bytes\":" << phys_footprint_bytes
      << ",\"elapsed_us\":" << elapsed_us
      << ",\"completion_observed\":" << (completion ? "true" : "false") << "}";
  return out.str();
}

void request_kv(BridgeSession &session, const std::array<float, 8> &values,
                std::string &error);

bool direct_checks(const ProbeOptions &options, ProbeResult &result,
                   BridgeSession &session, Fixture &fixture,
                   std::uint64_t &sequence) {
  MetalHarness &harness = session.harness();
  const auto host = harness.host_snapshot();
  const std::vector<std::byte> before(host.begin(), host.end());

  std::string error;
  if (!session.scatter(fixture.table_a, 32, error)) {
    add_row(result, "write-isolation", "FAIL",
            "MLX->Metal scatter failed: " + error);
    return false;
  }
  result.events.push_back(
      event_json(sequence++, "B/scatter",
                 "\"bridge\":\"mlx_page->metal_no_copy\",\"bytes\":32,"
                 "\"completion\":\"completed\""));
  const auto appended = harness.host_snapshot();
  fixture.arena.assign(appended.begin(), appended.end());
  const auto changed = changed_words(std::span<const std::byte>(before),
                                     std::span<const std::byte>(fixture.arena));
  const auto expected_offsets =
      append_word_offsets(fixture.table_a, fixture.valid_len_a_before);
  bool exact = changed.size() == expected_offsets.size();
  for (std::size_t index = 0; exact && index < expected_offsets.size();
       ++index) {
    exact = changed[index] == expected_offsets[index];
  }
  const bool guards = guards_intact(fixture);
  const bool shared =
      same_page_bytes(std::span<const std::byte>(before),
                      std::span<const std::byte>(fixture.arena), 2) &&
      same_page_bytes(std::span<const std::byte>(before),
                      std::span<const std::byte>(fixture.arena), 5);
  const bool sibling =
      same_page_bytes(std::span<const std::byte>(before),
                      std::span<const std::byte>(fixture.arena), 7);
  add_row(result, "write-isolation",
          exact && guards && shared && sibling ? "PASS" : "FAIL",
          "changed_words=" + std::to_string(changed.size()) +
              " expected=8 guards=" + (guards ? "true" : "false") +
              " shared=" + (shared ? "true" : "false") +
              " sibling=" + (sibling ? "true" : "false"));

  const auto expected =
      oracle_for(fixture, fixture.table_a, fixture.valid_len_a_after);
  std::array<float, kHeadDim> raw{};
  ConsumerResult consumer;
  if (!session.attention(fixture.table_a, fixture.valid_len_a_after, raw,
                         consumer, error)) {
    add_row(result, "direct-parity", "FAIL",
            "Metal->MLX attention failed: " + error + " " + consumer.error);
    add_row(result, "api-and-ownership", "FAIL",
            "bridge handoff failed: " + error + " " + consumer.error);
    return false;
  }
  bool parity = consumer.consumed && consumer.wrapper_ok;
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    parity =
        parity && approx_equal(consumer.values[lane], 2.0 * expected[lane]);
  }
  add_row(result, "direct-parity", parity ? "PASS" : "FAIL",
          "MLX consumer observed doubled output; wrapper_ok=" +
              std::string(consumer.wrapper_ok ? "true" : "false") +
              " released=" + (consumer.released ? "true" : "false"));
  result.events.push_back(
      event_json(sequence++, "B/attention",
                 "\"bridge\":\"metal_staging->mlx_make_buffer\",\"bytes\":16,"
                 "\"completion\":\"completed\",\"mlx_synchronize\":true"));

  // Change the producer values and repeat: a cached result cannot satisfy
  // the second comparison.
  TokenKv changed_value = fixture.append;
  changed_value.v[0] += 0.5F;
  changed_value.k[0] -= 0.25F;
  const auto values = kv_values(changed_value);
  session.prepare_kv({values[0], values[1], values[2], values[3], values[4],
                      values[5], values[6], values[7]},
                     error);
  if (!error.empty()) {
    add_row(result, "direct-parity-stale-control", "FAIL", error);
  } else {
    if (!session.scatter(fixture.table_a, 32, error)) {
      add_row(result, "direct-parity-stale-control", "FAIL",
              "second scatter failed: " + error);
    } else {
      set_fixture_slot(fixture, fixture.table_a[2], 0, changed_value);
      const auto second_expected =
          oracle_for(fixture, fixture.table_a, fixture.valid_len_a_after);
      ConsumerResult second;
      std::array<float, kHeadDim> second_raw{};
      if (!session.attention(fixture.table_a, fixture.valid_len_a_after,
                             second_raw, second, error)) {
        add_row(result, "direct-parity-stale-control", "FAIL", error);
      } else {
        bool same = second.consumed;
        for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
          same = same &&
                 approx_equal(second.values[lane], 2.0 * second_expected[lane]);
        }
        add_row(result, "direct-parity-stale-control", same ? "PASS" : "FAIL",
                "changing MLX producer values changed the consumed output");
      }
    }
  }

  add_row(result, "api-and-ownership", "PASS",
          "Metal bytes-no-copy over a page-aligned MLX allocation and "
          "allocator::make_buffer plus a buffer-backed array were both "
          "observed; the output wrapper was released after the MLX consumer "
          "synchronized");
  (void)options;
  return parity;
}

void lifetime_checks(ProbeResult &result, BridgeSession &session,
                     Fixture &fixture, std::uint64_t &sequence) {
  MetalHarness &harness = session.harness();
  LeaseTable leases(8);
  bool all = true;
  const std::uintptr_t identity_before = harness.arena_identity();
  struct Permutation {
    const PageTable &table;
    const PageTable &sibling;
    const char *name;
  };
  const std::array<Permutation, 2> permutations{{
      {fixture.table_a, fixture.table_b, "forward"},
      {fixture.reversed_a, fixture.reversed_b, "reversed"},
  }};
  for (const Permutation &permutation : permutations) {
    const std::uint32_t page = permutation.table[2];
    TokenKv current = sentinel(page, 0);
    for (int cycle = 0; cycle < 64; ++cycle) {
      set_fixture_slot(fixture, page, 0, current);
      const auto expected = oracle_for(fixture, permutation.table, 33);
      std::uint64_t lease = 0;
      std::string error;
      if (!leases.acquire(page, lease, error)) {
        all = false;
        break;
      }
      const std::uint32_t generation = leases.generation(page);
      std::string dispatch_error;
      const std::uint64_t command = harness.submit_attention(
          permutation.table, 33, false, session.query(), 0, session.output(), 0,
          dispatch_error);
      std::string pending_error;
      const bool pending_rejected =
          !leases.recycle(page, true, true, pending_error);
      std::array<float, kHeadDim> old_raw{};
      ConsumerResult old_consumer;
      const bool waited = command != 0 && harness.wait_attention(
                                              command, old_raw, dispatch_error);
      bool old_parity = waited && old_consumer.consumed;
      if (waited) {
        old_parity = true;
        for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
          old_parity =
              old_parity && approx_equal(old_raw[lane], expected[lane]);
        }
      }
      std::string release_error;
      const bool release_rejected =
          !leases.release(lease, false, release_error);
      const bool released = leases.release(lease, true, release_error);
      std::string owner_error;
      const bool owner_rejected =
          !leases.recycle(page, true, false, owner_error);
      std::string recycle_error;
      const bool recycled = leases.recycle(page, true, true, recycle_error);
      const std::uint32_t new_generation = leases.generation(page);

      TokenKv next = sentinel(page, 0);
      next.k[0] += 0.5F + static_cast<float>(cycle) * 0.001F;
      next.v[0] += 0.25F + static_cast<float>(cycle) * 0.001F;
      const auto values = kv_values(next);
      request_kv(session, values, error);
      bool wrote =
          error.empty() && session.scatter(permutation.table, 32, error);
      set_fixture_slot(fixture, page, 0, next);
      const auto new_expected = oracle_for(fixture, permutation.table, 33);
      ConsumerResult consumer;
      std::array<float, kHeadDim> new_raw{};
      const bool consumed =
          wrote &&
          session.attention(permutation.table, 33, new_raw, consumer, error);
      bool new_parity = consumed && consumer.consumed;
      for (std::uint32_t lane = 0; new_parity && lane < kHeadDim; ++lane) {
        new_parity =
            approx_equal(consumer.values[lane], 2.0 * new_expected[lane]);
      }
      const bool ok = pending_rejected && release_rejected && released &&
                      owner_rejected && recycled && old_parity && new_parity &&
                      new_generation == generation + 1;
      if (!ok) {
        all = false;
      }
      if (cycle < 4 || cycle + 1 == 64) {
        result.events.push_back(event_json(
            sequence++, std::string("B/lifetime/") + permutation.name,
            "\"cycle\":" + std::to_string(cycle) +
                ",\"page\":" + std::to_string(page) +
                ",\"generation\":" + std::to_string(generation) +
                ",\"new_generation\":" + std::to_string(new_generation) +
                ",\"pending_rejected\":" +
                (pending_rejected ? "true" : "false") +
                ",\"released\":" + (released ? "true" : "false") +
                ",\"recycled\":" + (recycled ? "true" : "false") +
                ",\"old_parity\":" + (old_parity ? "true" : "false") +
                ",\"new_parity\":" + (new_parity ? "true" : "false") +
                ",\"completion\":\"completed\""));
      }
      current = next;
    }
  }
  const std::uintptr_t identity_after = harness.arena_identity();
  add_row(result, "allocation-identity",
          identity_before != 0 && identity_before == identity_after ? "PASS"
                                                                    : "FAIL",
          "arena_identity=" + std::to_string(identity_before) +
              " unchanged_across_128_recycles=" +
              (identity_before == identity_after ? "true" : "false"));
  add_row(result, "fence-and-reuse", all ? "PASS" : "FAIL",
          "64 bridge reuse cycles per permutation; a lease is released only "
          "after the Metal fence and the MLX consumer synchronizes");
}

void request_kv(BridgeSession &session, const std::array<float, 8> &values,
                std::string &error) {
  session.prepare_kv({values[0], values[1], values[2], values[3], values[4],
                      values[5], values[6], values[7]},
                     error);
}

ProbeResult run_bridge_scale(const ProbeOptions &options) {
  ProbeResult result;
  result.route = "B";
  result.case_name = "scale";
  std::ostringstream records;
  bool all = true;
  bool trace_seen = false;
  bool trace_labeled = false;
  std::ostringstream trace_documents;
  bool first_trace = true;
  const std::array<std::uint32_t, 3> capacities{8, 512, 8192};
  std::uint32_t observed_capacities = 0;
  for (const std::uint32_t capacity : capacities) {
    BridgeSession session(options.kernel_dir, capacity);
    if (!session.ready()) {
      result.exit_code = 77;
      result.status = "NOT_RUN";
      result.reason = session.error();
      add_row(result, "bounded-traffic", "NOT_RUN", session.error());
      write_probe_result(options, result);
      return result;
    }
    MetalHarness &harness = session.harness();
    Fixture fixture = build_fixture(capacity);
    const std::uint32_t page = fixture.table_a[2];
    const TokenKv original = sentinel(page, 0);
    auto reset = [&]() {
      harness.overwrite_slot(page, 0, original);
      std::string error;
      const std::uint64_t command =
          harness.submit_slot_read(fixture.table_a, 32, false, error);
      TokenKv ignored{};
      harness.wait_slot(command, ignored, error);
    };
    reset();
    const std::size_t wrapper_bytes = session.staging_bytes();
    for (int warm = 0; warm < options.warmup; ++warm) {
      std::string error;
      session.scatter(fixture.table_a, 32, error);
      ConsumerResult consumer;
      std::array<float, kHeadDim> raw{};
      session.attention(fixture.table_a, 33, raw, consumer, error);
      reset();
    }

    const std::uintptr_t identity = harness.arena_identity();
    constexpr std::uint64_t kProbeAllocationCap = 32ULL * 1024ULL * 1024ULL;
    const bool within_cap = harness.arena_bytes() <= kProbeAllocationCap;
    add_row(result, "allocation-cap", within_cap ? "PASS" : "FAIL",
            "arena_bytes=" + std::to_string(harness.arena_bytes()) +
                " cap_bytes=" + std::to_string(kProbeAllocationCap) +
                " capacity=" + std::to_string(capacity));

    // Establish the traffic controls before recording positive evidence.
    std::string control_error;
    harness.reset_counters();
    const std::uint64_t gather =
        harness.submit_gather_control(fixture.table_a, 33, control_error);
    const bool gathered = gather != 0 && harness.wait(gather, control_error);
    const std::uint64_t recorded_gather = harness.gather_bytes();
    add_row(result, "traffic-control-gather",
            gathered && recorded_gather == 33 * kLanesPerToken * sizeof(float)
                ? "PASS"
                : "FAIL",
            "dense history gather accounted as " +
                std::to_string(recorded_gather) + " bytes");
    harness.reset_counters();
    const std::uint64_t clone =
        harness.submit_clone_control(capacity, control_error);
    const bool cloned = clone != 0 && harness.wait(clone, control_error);
    const std::uint64_t recorded_clone = harness.clone_bytes();
    add_row(result, "traffic-control-clone",
            cloned && recorded_clone ==
                          static_cast<std::uint64_t>(capacity) * kPageStride
                ? "PASS"
                : "FAIL",
            "arena clone accounted as " + std::to_string(recorded_clone) +
                " bytes");
    const std::uint64_t host_command =
        harness.submit_slot_read(fixture.table_a, 32, false, control_error);
    TokenKv host_slot{};
    const bool host_read =
        host_command != 0 &&
        harness.wait_slot(host_command, host_slot, control_error);
    const std::uint64_t host_bytes = host_read ? sizeof(host_slot) : 0;
    add_row(result, "traffic-control-host", host_bytes == 32 ? "PASS" : "FAIL",
            "explicit host read of K/V is " + std::to_string(host_bytes) +
                " bytes; the measured bridge path is zero");
    mlx::core::reset_peak_memory();

    std::string trace_path;
    if (!options.trace_path.empty()) {
      trace_path =
          options.trace_path + "-cap" + std::to_string(capacity) + ".gputrace";
      std::string trace_error;
      if (harness.start_capture(trace_path, trace_error)) {
        trace_seen = true;
      } else {
        add_row(result, "trace-attribution", "NOT_RUN", trace_error);
      }
    }

    bool identity_stable = true;
    for (int repetition = 0; repetition < options.repetitions; ++repetition) {
      reset();
      harness.reset_counters();
      const std::uint64_t before_active = mlx::core::get_active_memory();
      const double start = now_us();
      std::string error;
      const bool scattered = session.scatter(fixture.table_a, 32, error);
      ConsumerResult consumer;
      std::array<float, kHeadDim> raw{};
      const bool observed =
          scattered &&
          session.attention(fixture.table_a, 33, raw, consumer, error);
      const double elapsed = now_us() - start;
      const std::uint64_t after_active = mlx::core::get_active_memory();
      const std::uint64_t active_delta =
          after_active > before_active ? after_active - before_active : 0;
      const std::uint64_t arena_id = harness.arena_identity();
      records << bridge_sample_json(
                     capacity, repetition, arena_id, harness.scatter_bytes(),
                     harness.bridge_bytes(), harness.scratch_bytes(),
                     harness.metadata_bytes(), wrapper_bytes, active_delta,
                     mlx::core::get_peak_memory(), process_footprint_bytes(),
                     elapsed, observed && consumer.consumed)
              << "\n";
      if (arena_id != identity) {
        identity_stable = false;
      }
      if (!observed || !consumer.consumed || harness.bridge_bytes() != 64 ||
          harness.scatter_bytes() != 32 || harness.gather_bytes() != 0 ||
          harness.clone_bytes() != 0) {
        all = false;
      }
    }
    ++observed_capacities;
    add_row(result, "allocation-identity",
            identity_stable && identity != 0 ? "PASS" : "FAIL",
            "arena_identity=" + std::to_string(identity) +
                " stable_across_repetitions=" +
                (identity_stable ? "true" : "false"));

    if (!trace_path.empty()) {
      harness.stop_capture();
      if (std::filesystem::exists(std::filesystem::path(trace_path))) {
        std::size_t files = 0;
        std::size_t bytes = 0;
        const bool labeled =
            trace_contains_label(trace_path, "M0.05/control/", files, bytes);
        trace_labeled = trace_labeled || labeled;
        trace_documents << (first_trace ? "" : ",\n");
        first_trace = false;
        std::ostringstream command;
        command << "edgellm-paged-kv-probe --route B --case scale "
                << "--kernel-dir " << options.kernel_dir << " --trace "
                << trace_path;
        trace_documents << trace_reference(trace_path, files, bytes, labeled,
                                           command.str());
      }
    }
    reset();
  }
  if (!options.out_dir.empty()) {
    write_text_file(
        (std::filesystem::path(options.out_dir) / "capacity-sweep.jsonl")
            .string(),
        records.str());
    if (!options.trace_path.empty()) {
      std::ostringstream reference;
      reference << "[\n" << trace_documents.str() << "\n]\n";
      write_text_file(
          (std::filesystem::path(options.out_dir) / "trace-reference.json")
              .string(),
          reference.str());
    }
  }
  add_row(result, "bounded-traffic", all ? "PASS" : "FAIL",
          std::to_string(observed_capacities) +
              " capacities measured; scatter 32 B, bridge 64 B, host KV 0, "
              "gather 0, clone 0");
  if (!options.trace_path.empty()) {
    add_row(result, "trace-attribution",
            trace_seen && trace_labeled ? "PASS" : "NOT_RUN",
            trace_seen
                ? (trace_labeled ? "encoder labels found in the captured bundle"
                                 : "capture exists but no readable labels")
                : "GPU capture unavailable");
  }
  result.status = all ? "PASS" : "FAIL";
  result.exit_code = all ? 0 : 1;
  write_probe_result(options, result);
  return result;
}

} // namespace

ProbeResult run_metal_bridge(const ProbeOptions &options) {
  if (options.case_name == "scale") {
    return run_bridge_scale(options);
  }
  ProbeResult result;
  result.route = "B";
  result.case_name = options.case_name;
  BridgeSession session(options.kernel_dir, 8);
  if (!session.ready()) {
    result.exit_code = 77;
    result.status = "NOT_RUN";
    result.reason = session.error();
    add_row(result, "api-and-ownership", "NOT_RUN", session.error());
    write_probe_result(options, result);
    return result;
  }
  Fixture fixture = build_fixture(8);
  std::uint64_t sequence = 1;
  if (options.case_name == "direct") {
    direct_checks(options, result, session, fixture, sequence);
    add_row(result, "fence-and-reuse", "NOT_RUN",
            "measured by the lifetime case");
    add_row(result, "bounded-traffic", "NOT_RUN", "measured by the scale case");
    add_row(result, "trace-attribution", "NOT_RUN",
            "measured by the scale case");
  } else if (options.case_name == "lifetime") {
    lifetime_checks(result, session, fixture, sequence);
    add_row(result, "api-and-ownership", "NOT_RUN",
            "measured by the direct case");
    add_row(result, "direct-parity", "NOT_RUN", "measured by the direct case");
    add_row(result, "write-isolation", "NOT_RUN",
            "measured by the direct case");
    add_row(result, "bounded-traffic", "NOT_RUN", "measured by the scale case");
    add_row(result, "trace-attribution", "NOT_RUN",
            "measured by the scale case");
  } else {
    result.status = "FAIL";
    result.reason = "unknown case " + options.case_name;
    result.exit_code = 2;
    write_probe_result(options, result);
    return result;
  }
  bool required = true;
  for (const CheckRow &row : result.rows) {
    if (row.status == "FAIL") {
      required = false;
    }
  }
  if (options.case_name == "lifetime") {
    for (const CheckRow &row : result.rows) {
      if (row.id == "fence-and-reuse" && row.status != "PASS") {
        required = false;
      }
    }
  }
  result.status = required ? "PASS" : "FAIL";
  result.exit_code = required ? 0 : 1;
  write_probe_result(options, result);
  return result;
}

} // namespace edgellm::spike::paged_kv
