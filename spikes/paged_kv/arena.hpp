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

// M0.05 native probe interface.
//
// The control route owns a persistent Metal arena with guarded pages and
// dispatches the same fixtures the portable test checks. Routes A and B reuse
// the harness and add a bounded MLX bridge. Only native targets include this
// header.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#if !defined(INFINITY)
// metal-cpp is header-only C++ and references INFINITY from
// MTLAccelerationStructureTypes.hpp; strict -std=c++20 hides the C macro.
#define INFINITY __builtin_inff()
#endif
#include <Metal/Metal.hpp>

#include "fixture.hpp"

namespace edgellm::spike::paged_kv {

struct ProbeOptions {
  std::string route = "metal-control";
  std::string case_name = "direct";
  std::string kernel_dir;
  std::string out_dir;
  std::string trace_path;
  std::string traffic_control;
  std::string self_path;
  std::uint32_t capacity = 8;
  int warmup = 3;
  int repetitions = 10;
  bool disable_write = false;
  bool inject_write_failure = false;
  bool missing_fence = false;
};

struct CheckRow {
  std::string id;
  std::string status;
  std::string detail;
};

struct ProbeResult {
  int exit_code = 0;
  std::string route;
  std::string case_name;
  std::string status = "NOT_RUN";
  std::string reason;
  std::vector<CheckRow> rows;
  std::vector<std::string> events;
};

std::string json_escape(const std::string &value);
bool write_text_file(const std::string &path, const std::string &text);
void write_probe_result(const ProbeOptions &options, const ProbeResult &result);
std::uint64_t process_footprint_bytes();

// One lease per in-flight command that can still read a page. Recycling a
// page requires the lease to be released only after a real fence, and the
// final owner to have dropped the logical handle.
class LeaseTable {
public:
  explicit LeaseTable(std::uint32_t pages);

  std::uint32_t generation(std::uint32_t page) const;
  bool quarantined(std::uint32_t page) const;
  std::uint32_t active_leases(std::uint32_t page) const;

  bool acquire(std::uint32_t page, std::uint64_t &lease, std::string &error);
  bool release(std::uint64_t lease, bool fence_observed, std::string &error);
  bool recycle(std::uint32_t page, bool fence_observed, bool owner_dropped,
               std::string &error);
  void quarantine(std::uint32_t page);
  void unquarantine(std::uint32_t page);

private:
  struct PageState {
    std::uint32_t generation = 0;
    std::uint32_t leases = 0;
    bool quarantined = false;
  };
  struct Lease {
    std::uint64_t id = 0;
    std::uint32_t page = 0;
    std::uint32_t generation = 0;
    bool active = false;
  };

  Lease *find(std::uint64_t lease);

  std::vector<PageState> pages_;
  std::vector<Lease> leases_;
  std::uint64_t next_id_ = 1;
};

struct TrafficRecord {
  std::uint32_t capacity = 0;
  std::uint64_t arena_bytes = 0;
  std::uint64_t scatter_bytes = 0;
  std::uint64_t bridge_bytes = 0;
  std::uint64_t host_transfer_bytes = 0;
  std::uint64_t gather_bytes = 0;
  std::uint64_t clone_bytes = 0;
  std::uint64_t metadata_bytes = 0;
  std::uint64_t scratch_bytes = 0;
  std::uint64_t mlx_active_bytes = 0;
  bool completion_observed = false;
};

class MetalHarness {
public:
  MetalHarness(const std::string &kernel_dir, std::uint32_t capacity);
  ~MetalHarness();
  MetalHarness(const MetalHarness &) = delete;
  MetalHarness &operator=(const MetalHarness &) = delete;

  bool ready() const noexcept;
  const std::string &error() const noexcept;
  MTL::Device *device() const noexcept;
  MTL::CommandQueue *queue() const noexcept;
  std::uint32_t capacity() const noexcept;
  std::size_t arena_bytes() const noexcept;
  std::uintptr_t arena_identity() const noexcept;
  std::string device_summary() const;

  std::span<const std::byte> host_snapshot();
  void overwrite_slot(std::uint32_t page, std::uint32_t slot,
                      const TokenKv &value);

  std::uint64_t submit_scatter(const PageTable &table, std::uint32_t position,
                               const TokenKv &value, MTL::Buffer *value_buffer,
                               std::size_t value_offset, std::string &error);
  std::uint64_t submit_attention(const PageTable &table,
                                 std::uint32_t valid_len, bool contiguous,
                                 MTL::Buffer *query_buffer,
                                 std::size_t query_offset,
                                 MTL::Buffer *output_buffer,
                                 std::size_t output_offset, std::string &error);
  std::uint64_t submit_slot_read(const PageTable &table, std::uint32_t position,
                                 bool contiguous, std::string &error);
  std::uint64_t submit_gather_control(const PageTable &table,
                                      std::uint32_t valid_len,
                                      std::string &error);
  std::uint64_t submit_clone_control(std::uint32_t page_count,
                                     std::string &error);

  bool wait(std::uint64_t command, std::string &error);
  bool wait_attention(std::uint64_t command, std::array<float, 4> &output,
                      std::string &error);
  bool wait_slot(std::uint64_t command, TokenKv &output, std::string &error);
  bool completed(std::uint64_t command, bool &is_complete) const;

  std::uint64_t command_count() const noexcept;
  std::uint64_t scatter_bytes() const noexcept;
  std::uint64_t scratch_bytes() const noexcept;
  std::uint64_t metadata_bytes() const noexcept;
  std::uint64_t gather_bytes() const noexcept;
  std::uint64_t clone_bytes() const noexcept;
  std::uint64_t bridge_bytes() const noexcept;
  void add_bridge_bytes(std::uint64_t bytes);
  void reset_counters();

  bool start_capture(const std::string &path, std::string &error);
  void stop_capture();

private:
  struct Impl;
  Impl *impl_;
};

ProbeResult run_metal_control(const ProbeOptions &options);
ProbeResult run_mlx_extension(const ProbeOptions &options);
ProbeResult run_metal_bridge(const ProbeOptions &options);

// Re-executed child entry for the route-A input-constness probe. Running in a
// fresh process keeps the Metal runtime compiler service available.
int run_const_probe_child();

} // namespace edgellm::spike::paged_kv
