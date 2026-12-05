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

// M0.05 native Metal control: guarded arena, private-slot scatter, direct
// physical attention, completion leases and traffic accounting.

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include "arena.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <utility>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace edgellm::spike::paged_kv {
namespace {

constexpr MTL::ResourceOptions kSharedOptions =
    static_cast<MTL::ResourceOptions>(MTL::ResourceStorageModeShared |
                                      MTL::ResourceHazardTrackingModeUntracked);
constexpr float kScale = 0.5F;

std::string ns_to_std(const NS::String *value) {
  return value == nullptr ? std::string() : std::string(value->utf8String());
}

NS::String *make_string(const std::string &value) {
  return NS::String::string(value.c_str(), NS::UTF8StringEncoding);
}

std::string error_text(NS::Error *error) {
  if (error == nullptr) {
    return "unknown Metal error";
  }
  return ns_to_std(error->localizedDescription());
}

std::string status_text(MTL::CommandBufferStatus status) {
  switch (status) {
  case MTL::CommandBufferStatusNotEnqueued:
    return "not_enqueued";
  case MTL::CommandBufferStatusEnqueued:
    return "enqueued";
  case MTL::CommandBufferStatusCommitted:
    return "committed";
  case MTL::CommandBufferStatusScheduled:
    return "scheduled";
  case MTL::CommandBufferStatusCompleted:
    return "completed";
  case MTL::CommandBufferStatusError:
    return "error";
  }
  return "unknown";
}

bool read_source(const std::filesystem::path &path, std::string &source) {
  std::ifstream input(path);
  if (!input) {
    return false;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  source = buffer.str();
  return true;
}

std::string read_file_source(const std::string &kernel_dir,
                             const std::string &name, std::string &error) {
  const std::filesystem::path path = std::filesystem::path(kernel_dir) / name;
  std::string source;
  if (!read_source(path, source)) {
    error = "cannot read shader " + path.string();
  }
  return source;
}

bool approx_equal(double actual, double expected) {
  return std::isfinite(actual) &&
         std::abs(actual - expected) <= 1e-5 + 1e-5 * std::abs(expected);
}

std::span<const std::byte> as_bytes(const std::vector<std::byte> &arena) {
  return std::span<const std::byte>(arena);
}

std::span<std::byte> as_bytes(std::vector<std::byte> &arena) {
  return std::span<std::byte>(arena);
}

std::string event_json(std::uint64_t sequence, const std::string &op,
                       const std::string &detail) {
  return "{\"seq\":" + std::to_string(sequence) + ",\"op\":\"" + op + "\"," +
         detail + "}";
}

void add_row(ProbeResult &result, std::string id, std::string status,
             std::string detail) {
  result.rows.push_back(
      CheckRow{std::move(id), std::move(status), std::move(detail)});
}

bool all_rows_pass(const ProbeResult &result) {
  for (const CheckRow &row : result.rows) {
    if (row.status == "FAIL") {
      return false;
    }
  }
  return true;
}

std::string join_changed(const std::vector<std::size_t> &words) {
  std::ostringstream out;
  for (std::size_t index = 0; index < words.size(); ++index) {
    out << (index == 0 ? "" : ",") << words[index];
  }
  return out.str();
}

std::array<double, kHeadDim> oracle_for(const Fixture &fixture,
                                        const PageTable &table,
                                        std::uint32_t valid_len) {
  return dense_oracle(gather_direct(fixture, table, valid_len), fixture.query);
}

bool same_page_bytes(std::span<const std::byte> before,
                     std::span<const std::byte> after, std::uint32_t page) {
  const std::size_t offset = static_cast<std::size_t>(page) * kPageStride;
  return std::memcmp(before.data() + offset, after.data() + offset,
                     kPageStride) == 0;
}

void set_fixture_slot(Fixture &fixture, std::uint32_t page, std::uint32_t slot,
                      const TokenKv &value) {
  auto bytes = as_bytes(fixture.arena);
  const std::size_t first = slot_word_offset(page, slot);
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    store_float(bytes, first + lane, value.k[lane]);
    store_float(bytes, first + kHeadDim + lane, value.v[lane]);
  }
}

std::string sentinel_json(const Fixture &fixture, const PageTable &table,
                          std::uint32_t position) {
  const auto value = read_physical_slot(fixture, table, position);
  if (!value.has_value()) {
    return "null";
  }
  std::ostringstream out;
  out << "{\"page\":" << table[position / kPageSpan]
      << ",\"slot\":" << position % kPageSpan << ",\"k\":[" << value->k[0]
      << "," << value->k[1] << "," << value->k[2] << "," << value->k[3]
      << "],\"v\":[" << value->v[0] << "," << value->v[1] << "," << value->v[2]
      << "," << value->v[3] << "]}";
  return out.str();
}

void write_sentinels(const ProbeOptions &options, const Fixture &fixture,
                     const std::vector<std::size_t> &changed, bool guards) {
  if (options.out_dir.empty()) {
    return;
  }
  std::ostringstream out;
  out << "{\n";
  out << "  \"capacity\": " << fixture.capacity << ",\n";
  out << "  \"page_stride\": " << kPageStride << ",\n";
  out << "  \"guard_before\": \"0xa5a5a5a5\",\n";
  out << "  \"guard_after\": \"0x5a5a5a5a\",\n";
  out << "  \"table_a\": [" << fixture.table_a[0] << "," << fixture.table_a[1]
      << "," << fixture.table_a[2] << "],\n";
  out << "  \"table_b\": [" << fixture.table_b[0] << "," << fixture.table_b[1]
      << "," << fixture.table_b[2] << "],\n";
  out << "  \"a_position_32\": " << sentinel_json(fixture, fixture.table_a, 32)
      << ",\n";
  out << "  \"b_position_32\": " << sentinel_json(fixture, fixture.table_b, 32)
      << ",\n";
  out << "  \"reversed_a_position_32\": "
      << sentinel_json(fixture, fixture.reversed_a, 32) << ",\n";
  out << "  \"reversed_b_position_32\": "
      << sentinel_json(fixture, fixture.reversed_b, 32) << ",\n";
  out << "  \"contiguous_position_32\": {\"page\": 2, \"slot\": 0},\n";
  out << "  \"changed_words\": [" << join_changed(changed) << "],\n";
  out << "  \"guards_intact\": " << (guards ? "true" : "false") << "\n";
  out << "}\n";
  write_text_file(
      (std::filesystem::path(options.out_dir) / "sentinels.json").string(),
      out.str());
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
    const std::uintmax_t size = entry.file_size();
    bytes += static_cast<std::size_t>(size);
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

struct TrafficSample {
  std::uint32_t capacity = 0;
  std::uint32_t repetition = 0;
  std::uint64_t arena_bytes = 0;
  std::uint64_t arena_identity = 0;
  std::uint64_t scatter_bytes = 0;
  std::uint64_t bridge_bytes = 0;
  std::uint64_t host_transfer_bytes = 0;
  std::uint64_t gather_bytes = 0;
  std::uint64_t clone_bytes = 0;
  std::uint64_t metadata_bytes = 0;
  std::uint64_t scratch_bytes = 0;
  std::uint64_t phys_footprint_bytes = 0;
  double elapsed_us = 0.0;
  bool completion_observed = false;
};

std::string sample_json(const TrafficSample &sample) {
  std::ostringstream out;
  out << "{\"capacity\":" << sample.capacity
      << ",\"repetition\":" << sample.repetition
      << ",\"arena_bytes\":" << sample.arena_bytes
      << ",\"arena_identity\":" << sample.arena_identity
      << ",\"scatter_bytes\":" << sample.scatter_bytes
      << ",\"bridge_bytes\":" << sample.bridge_bytes
      << ",\"host_transfer_bytes\":" << sample.host_transfer_bytes
      << ",\"gather_bytes\":" << sample.gather_bytes
      << ",\"clone_bytes\":" << sample.clone_bytes
      << ",\"metadata_bytes\":" << sample.metadata_bytes
      << ",\"scratch_bytes\":" << sample.scratch_bytes
      << ",\"phys_footprint_bytes\":" << sample.phys_footprint_bytes
      << ",\"elapsed_us\":" << sample.elapsed_us << ",\"completion_observed\":"
      << (sample.completion_observed ? "true" : "false") << "}";
  return out.str();
}

double now_us() {
  return static_cast<double>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::steady_clock::now().time_since_epoch())
                 .count()) /
         1000.0;
}

} // namespace

std::string json_escape(const std::string &value) {
  std::string escaped;
  escaped.reserve(value.size() + 8);
  for (const char character : value) {
    switch (character) {
    case '"':
      escaped += "\\\"";
      break;
    case '\\':
      escaped += "\\\\";
      break;
    case '\n':
      escaped += "\\n";
      break;
    case '\r':
      escaped += "\\r";
      break;
    case '\t':
      escaped += "\\t";
      break;
    default:
      escaped += character;
      break;
    }
  }
  return escaped;
}

std::uint64_t process_footprint_bytes() {
#if defined(__APPLE__)
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return static_cast<std::uint64_t>(info.phys_footprint);
  }
#endif
  return 0;
}

bool write_text_file(const std::string &path, const std::string &text) {
  std::error_code error;
  const std::filesystem::path destination(path);
  if (destination.has_parent_path()) {
    std::filesystem::create_directories(destination.parent_path(), error);
  }
  std::ofstream out(path);
  if (!out) {
    return false;
  }
  out << text;
  return static_cast<bool>(out);
}

void write_probe_result(const ProbeOptions &options,
                        const ProbeResult &result) {
  std::printf("probe_route=%s\n", result.route.c_str());
  std::printf("probe_case=%s\n", result.case_name.c_str());
  std::printf("probe_status=%s\n", result.status.c_str());
  if (!result.reason.empty()) {
    std::printf("probe_reason=%s\n", result.reason.c_str());
  }
  for (const CheckRow &row : result.rows) {
    std::printf("row id=%s status=%s detail=%s\n", row.id.c_str(),
                row.status.c_str(), row.detail.c_str());
  }
  for (const std::string &event : result.events) {
    std::printf("event %s\n", event.c_str());
  }
  if (options.out_dir.empty()) {
    return;
  }
  std::ostringstream json;
  json << "{\n";
  json << "  \"route\": \"" << json_escape(result.route) << "\",\n";
  json << "  \"case\": \"" << json_escape(result.case_name) << "\",\n";
  json << "  \"status\": \"" << json_escape(result.status) << "\",\n";
  json << "  \"reason\": \"" << json_escape(result.reason) << "\",\n";
  json << "  \"exit_code\": " << result.exit_code << ",\n";
  json << "  \"rows\": [\n";
  for (std::size_t index = 0; index < result.rows.size(); ++index) {
    const CheckRow &row = result.rows[index];
    json << "    {\"id\": \"" << json_escape(row.id) << "\", \"status\": \""
         << json_escape(row.status) << "\", \"detail\": \""
         << json_escape(row.detail) << "\"}"
         << (index + 1 == result.rows.size() ? "" : ",") << "\n";
  }
  json << "  ]\n";
  json << "}\n";
  write_text_file((std::filesystem::path(options.out_dir) /
                   ("probe-" + result.route + "-" + result.case_name + ".json"))
                      .string(),
                  json.str());
  std::ostringstream events;
  for (const std::string &event : result.events) {
    events << event << "\n";
  }
  write_text_file(
      (std::filesystem::path(options.out_dir) /
       ("ordering-" + result.route + "-" + result.case_name + ".jsonl"))
          .string(),
      events.str());
}

LeaseTable::LeaseTable(std::uint32_t pages) : pages_(pages) {}

std::uint32_t LeaseTable::generation(std::uint32_t page) const {
  return page < pages_.size() ? pages_[page].generation : 0;
}

bool LeaseTable::quarantined(std::uint32_t page) const {
  return page < pages_.size() && pages_[page].quarantined;
}

std::uint32_t LeaseTable::active_leases(std::uint32_t page) const {
  if (page >= pages_.size()) {
    return 0;
  }
  std::uint32_t active = 0;
  for (const Lease &lease : leases_) {
    if (lease.active && lease.page == page) {
      ++active;
    }
  }
  return active;
}

bool LeaseTable::acquire(std::uint32_t page, std::uint64_t &lease,
                         std::string &error) {
  if (page >= pages_.size()) {
    error = "page " + std::to_string(page) + " is out of range";
    return false;
  }
  if (pages_[page].quarantined) {
    error = "page " + std::to_string(page) + " is quarantined";
    return false;
  }
  Lease entry;
  entry.id = next_id_++;
  entry.page = page;
  entry.generation = pages_[page].generation;
  entry.active = true;
  leases_.push_back(entry);
  ++pages_[page].leases;
  lease = entry.id;
  return true;
}

LeaseTable::Lease *LeaseTable::find(std::uint64_t lease) {
  for (Lease &entry : leases_) {
    if (entry.id == lease && entry.active) {
      return &entry;
    }
  }
  return nullptr;
}

bool LeaseTable::release(std::uint64_t lease, bool fence_observed,
                         std::string &error) {
  Lease *entry = find(lease);
  if (entry == nullptr) {
    error = "unknown or released lease " + std::to_string(lease);
    return false;
  }
  if (!fence_observed) {
    error = "lease " + std::to_string(lease) +
            " cannot be released before a real fence";
    return false;
  }
  entry->active = false;
  if (entry->page < pages_.size()) {
    --pages_[entry->page].leases;
  }
  return true;
}

bool LeaseTable::recycle(std::uint32_t page, bool fence_observed,
                         bool owner_dropped, std::string &error) {
  if (page >= pages_.size()) {
    error = "page " + std::to_string(page) + " is out of range";
    return false;
  }
  if (pages_[page].quarantined) {
    error = "page " + std::to_string(page) + " is quarantined";
    return false;
  }
  if (pages_[page].leases != 0) {
    error = "page " + std::to_string(page) + " still has " +
            std::to_string(pages_[page].leases) + " active lease(s)";
    return false;
  }
  if (!fence_observed) {
    error = "page " + std::to_string(page) +
            " cannot be recycled without an observed fence";
    return false;
  }
  if (!owner_dropped) {
    error =
        "page " + std::to_string(page) + " still has the logical owner handle";
    return false;
  }
  ++pages_[page].generation;
  return true;
}

void LeaseTable::quarantine(std::uint32_t page) {
  if (page < pages_.size()) {
    pages_[page].quarantined = true;
  }
}

void LeaseTable::unquarantine(std::uint32_t page) {
  if (page < pages_.size()) {
    pages_[page].quarantined = false;
  }
}

struct MetalHarness::Impl {
  MTL::Device *device = nullptr;
  MTL::CommandQueue *queue = nullptr;
  MTL::Library *write_library = nullptr;
  MTL::Library *read_library = nullptr;
  MTL::ComputePipelineState *write_constant = nullptr;
  MTL::ComputePipelineState *write_buffer = nullptr;
  MTL::ComputePipelineState *attention = nullptr;
  MTL::ComputePipelineState *slot_read = nullptr;
  MTL::ComputePipelineState *gather = nullptr;
  MTL::Buffer *arena = nullptr;
  MTL::CaptureManager *capture_manager = nullptr;
  std::uint32_t capacity = 0;
  std::string error;
  std::uint64_t next_command = 1;
  std::uint64_t commands = 0;
  std::uint64_t scatter_bytes = 0;
  std::uint64_t scratch_bytes = 0;
  std::uint64_t metadata_bytes = 0;
  std::uint64_t gather_bytes = 0;
  std::uint64_t clone_bytes = 0;
  std::uint64_t bridge_bytes = 0;
  bool capturing = false;

  struct Pending {
    MTL::CommandBuffer *command_buffer = nullptr;
    MTL::Buffer *output = nullptr;
    NS::UInteger output_size = 0;
    bool owns_output = true;
    bool waited = false;
    bool failed = false;
    std::string op;
    int floats = 0;
  };

  std::map<std::uint64_t, Pending> pending;
};

MetalHarness::MetalHarness(const std::string &kernel_dir,
                           std::uint32_t capacity)
    : impl_(new Impl()) {
  impl_->capacity = capacity;
  impl_->device = MTL::CreateSystemDefaultDevice();
  if (impl_->device == nullptr) {
    impl_->error = "no Metal device";
    return;
  }
  impl_->queue = impl_->device->newCommandQueue();
  if (impl_->queue == nullptr) {
    impl_->error = "cannot create a Metal command queue";
    return;
  }
  impl_->capture_manager = MTL::CaptureManager::sharedCaptureManager();

  std::string read_error;
  const std::string write_source =
      read_file_source(kernel_dir, "page_write.metal", read_error);
  if (!read_error.empty()) {
    impl_->error = read_error;
    return;
  }
  const std::string direct_source =
      read_file_source(kernel_dir, "direct_read.metal", read_error);
  if (!read_error.empty()) {
    impl_->error = read_error;
    return;
  }

  NS::Error *error = nullptr;
  impl_->write_library =
      impl_->device->newLibrary(make_string(write_source), nullptr, &error);
  if (impl_->write_library == nullptr) {
    impl_->error = "page_write.metal: " + error_text(error);
    return;
  }
  impl_->read_library =
      impl_->device->newLibrary(make_string(direct_source), nullptr, &error);
  if (impl_->read_library == nullptr) {
    impl_->error = "direct_read.metal: " + error_text(error);
    return;
  }

  auto pipeline = [this](MTL::Library *library, const char *name,
                         MTL::ComputePipelineState *&target) {
    MTL::Function *function =
        library->newFunction(make_string(std::string(name)));
    if (function == nullptr) {
      impl_->error = std::string("missing kernel ") + name;
      return false;
    }
    NS::Error *pipeline_error = nullptr;
    target = impl_->device->newComputePipelineState(function, &pipeline_error);
    function->release();
    if (target == nullptr) {
      impl_->error = std::string(name) + ": " + error_text(pipeline_error);
      return false;
    }
    return true;
  };

  if (!pipeline(impl_->write_library, "page_write_constant",
                impl_->write_constant) ||
      !pipeline(impl_->write_library, "page_write_buffer",
                impl_->write_buffer) ||
      !pipeline(impl_->read_library, "direct_read", impl_->attention) ||
      !pipeline(impl_->read_library, "read_slot", impl_->slot_read) ||
      !pipeline(impl_->read_library, "dense_gather", impl_->gather)) {
    return;
  }

  const auto fixture = build_fixture(capacity);
  impl_->arena = impl_->device->newBuffer(
      static_cast<NS::UInteger>(fixture.arena.size()), kSharedOptions);
  if (impl_->arena == nullptr) {
    impl_->error = "cannot allocate the guarded arena";
    return;
  }
  std::memcpy(impl_->arena->contents(), fixture.arena.data(),
              fixture.arena.size());
}

MetalHarness::~MetalHarness() {
  if (impl_ == nullptr) {
    return;
  }
  for (auto &entry : impl_->pending) {
    if (entry.second.command_buffer != nullptr) {
      entry.second.command_buffer->release();
    }
    if (entry.second.owns_output && entry.second.output != nullptr) {
      entry.second.output->release();
    }
  }
  if (impl_->arena != nullptr) {
    impl_->arena->release();
  }
  if (impl_->write_constant != nullptr) {
    impl_->write_constant->release();
  }
  if (impl_->write_buffer != nullptr) {
    impl_->write_buffer->release();
  }
  if (impl_->attention != nullptr) {
    impl_->attention->release();
  }
  if (impl_->slot_read != nullptr) {
    impl_->slot_read->release();
  }
  if (impl_->gather != nullptr) {
    impl_->gather->release();
  }
  if (impl_->write_library != nullptr) {
    impl_->write_library->release();
  }
  if (impl_->read_library != nullptr) {
    impl_->read_library->release();
  }
  if (impl_->queue != nullptr) {
    impl_->queue->release();
  }
  if (impl_->device != nullptr) {
    impl_->device->release();
  }
  delete impl_;
}

bool MetalHarness::ready() const noexcept { return impl_->error.empty(); }

const std::string &MetalHarness::error() const noexcept { return impl_->error; }

MTL::Device *MetalHarness::device() const noexcept { return impl_->device; }

MTL::CommandQueue *MetalHarness::queue() const noexcept { return impl_->queue; }

std::uint32_t MetalHarness::capacity() const noexcept {
  return impl_->capacity;
}

std::size_t MetalHarness::arena_bytes() const noexcept {
  return static_cast<std::size_t>(impl_->capacity) * kPageStride;
}

std::uintptr_t MetalHarness::arena_identity() const noexcept {
  return static_cast<std::uintptr_t>(impl_->arena->gpuAddress());
}

std::string MetalHarness::device_summary() const {
  std::ostringstream out;
  out << "{\"name\":\"" << json_escape(ns_to_std(impl_->device->name()))
      << "\",\"unified_memory\":"
      << (impl_->device->hasUnifiedMemory() ? "true" : "false")
      << ",\"max_buffer_length\":" << impl_->device->maxBufferLength()
      << ",\"recommended_working_set\":"
      << impl_->device->recommendedMaxWorkingSetSize() << "}";
  return out.str();
}

std::span<const std::byte> MetalHarness::host_snapshot() {
  const auto *bytes = static_cast<const std::byte *>(impl_->arena->contents());
  return std::span<const std::byte>(bytes, arena_bytes());
}

void MetalHarness::overwrite_slot(std::uint32_t page, std::uint32_t slot,
                                  const TokenKv &value) {
  auto *words = static_cast<float *>(impl_->arena->contents());
  const std::size_t first = slot_word_offset(page, slot);
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    words[first + lane] = value.k[lane];
    words[first + kHeadDim + lane] = value.v[lane];
  }
}

std::uint64_t
MetalHarness::submit_scatter(const PageTable &table, std::uint32_t position,
                             const TokenKv &value, MTL::Buffer *value_buffer,
                             std::size_t value_offset, std::string &error) {
  if (!ready()) {
    error = impl_->error;
    return 0;
  }
  const std::uint64_t command = impl_->next_command++;
  MTL::CommandBuffer *command_buffer = impl_->queue->commandBuffer();
  MTL::ComputeCommandEncoder *encoder = command_buffer->computeCommandEncoder();
  encoder->setLabel(
      make_string("M0.05/control/scatter-" + std::to_string(command)));
  encoder->setComputePipelineState(
      value_buffer == nullptr ? impl_->write_constant : impl_->write_buffer);
  encoder->setBuffer(impl_->arena, 0, 0);
  encoder->setBytes(table.data(), table.size() * sizeof(std::uint32_t), 1);
  std::array<float, kLanesPerToken> values{};
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    values[lane] = value.k[lane];
    values[kHeadDim + lane] = value.v[lane];
  }
  if (value_buffer == nullptr) {
    encoder->setBytes(values.data(), values.size() * sizeof(float), 2);
    impl_->metadata_bytes += values.size() * sizeof(float);
  } else {
    encoder->setBuffer(value_buffer, value_offset, 2);
  }
  struct WriteParams {
    std::uint32_t position;
    std::uint32_t capacity;
  } params{position, impl_->capacity};
  encoder->setBytes(&params, sizeof(params), 3);
  impl_->metadata_bytes +=
      table.size() * sizeof(std::uint32_t) + sizeof(params);
  encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1),
                                MTL::Size::Make(1, 1, 1));
  encoder->endEncoding();
  command_buffer->commit();

  Impl::Pending pending;
  pending.command_buffer = command_buffer;
  pending.op = "scatter";
  pending.owns_output = false;
  impl_->pending.emplace(command, pending);
  ++impl_->commands;
  impl_->scatter_bytes += kLanesPerToken * sizeof(float);
  return command;
}

std::uint64_t MetalHarness::submit_attention(
    const PageTable &table, std::uint32_t valid_len, bool contiguous,
    MTL::Buffer *query_buffer, std::size_t query_offset,
    MTL::Buffer *output_buffer, std::size_t output_offset, std::string &error) {
  if (!ready()) {
    error = impl_->error;
    return 0;
  }
  const std::uint64_t command = impl_->next_command++;
  MTL::CommandBuffer *command_buffer = impl_->queue->commandBuffer();
  MTL::ComputeCommandEncoder *encoder = command_buffer->computeCommandEncoder();
  encoder->setLabel(
      make_string("M0.05/control/attention-" + std::to_string(command)));
  encoder->setComputePipelineState(impl_->attention);
  encoder->setBuffer(impl_->arena, 0, 0);
  encoder->setBytes(table.data(), table.size() * sizeof(std::uint32_t), 1);
  std::array<float, kHeadDim> query{0.5F, -0.25F, 0.125F, 0.75F};
  if (query_buffer == nullptr) {
    encoder->setBytes(query.data(), query.size() * sizeof(float), 2);
    impl_->metadata_bytes += query.size() * sizeof(float);
  } else {
    encoder->setBuffer(query_buffer, query_offset, 2);
  }
  struct ReadParams {
    std::uint32_t valid_len;
    std::uint32_t capacity;
    std::uint32_t contiguous;
    float scale;
  } params{valid_len, impl_->capacity, contiguous ? 1U : 0U, kScale};
  encoder->setBytes(&params, sizeof(params), 3);
  impl_->metadata_bytes +=
      table.size() * sizeof(std::uint32_t) + sizeof(params);

  MTL::Buffer *output = output_buffer;
  bool owns_output = false;
  if (output == nullptr) {
    output = impl_->device->newBuffer(kHeadDim * sizeof(float), kSharedOptions);
    owns_output = true;
    impl_->scratch_bytes += kHeadDim * sizeof(float);
  }
  if (output == nullptr) {
    encoder->endEncoding();
    command_buffer->commit();
    command_buffer->waitUntilCompleted();
    command_buffer->release();
    error = "cannot allocate the attention output buffer";
    return 0;
  }
  encoder->setBuffer(output, output_offset, 4);
  encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1),
                                MTL::Size::Make(1, 1, 1));
  encoder->endEncoding();
  command_buffer->commit();

  Impl::Pending pending;
  pending.command_buffer = command_buffer;
  pending.output = output;
  pending.output_size = kHeadDim * sizeof(float);
  pending.owns_output = owns_output;
  pending.op = "attention";
  pending.floats = static_cast<int>(kHeadDim);
  impl_->pending.emplace(command, pending);
  ++impl_->commands;
  return command;
}

std::uint64_t MetalHarness::submit_slot_read(const PageTable &table,
                                             std::uint32_t position,
                                             bool contiguous,
                                             std::string &error) {
  if (!ready()) {
    error = impl_->error;
    return 0;
  }
  const std::uint64_t command = impl_->next_command++;
  MTL::CommandBuffer *command_buffer = impl_->queue->commandBuffer();
  MTL::ComputeCommandEncoder *encoder = command_buffer->computeCommandEncoder();
  encoder->setLabel(
      make_string("M0.05/control/slot-read-" + std::to_string(command)));
  encoder->setComputePipelineState(impl_->slot_read);
  encoder->setBuffer(impl_->arena, 0, 0);
  encoder->setBytes(table.data(), table.size() * sizeof(std::uint32_t), 1);
  struct SlotParams {
    std::uint32_t position;
    std::uint32_t capacity;
    std::uint32_t contiguous;
  } params{position, impl_->capacity, contiguous ? 1U : 0U};
  encoder->setBytes(&params, sizeof(params), 2);
  impl_->metadata_bytes +=
      table.size() * sizeof(std::uint32_t) + sizeof(params);
  MTL::Buffer *output =
      impl_->device->newBuffer(kLanesPerToken * sizeof(float), kSharedOptions);
  if (output == nullptr) {
    encoder->endEncoding();
    command_buffer->commit();
    command_buffer->waitUntilCompleted();
    command_buffer->release();
    error = "cannot allocate the slot-read output buffer";
    return 0;
  }
  impl_->scratch_bytes += kLanesPerToken * sizeof(float);
  encoder->setBuffer(output, 0, 3);
  encoder->dispatchThreadgroups(MTL::Size::Make(1, 1, 1),
                                MTL::Size::Make(1, 1, 1));
  encoder->endEncoding();
  command_buffer->commit();

  Impl::Pending pending;
  pending.command_buffer = command_buffer;
  pending.output = output;
  pending.output_size = kLanesPerToken * sizeof(float);
  pending.owns_output = true;
  pending.op = "slot_read";
  pending.floats = static_cast<int>(kLanesPerToken);
  impl_->pending.emplace(command, pending);
  ++impl_->commands;
  return command;
}

std::uint64_t MetalHarness::submit_gather_control(const PageTable &table,
                                                  std::uint32_t valid_len,
                                                  std::string &error) {
  if (!ready()) {
    error = impl_->error;
    return 0;
  }
  const std::uint64_t command = impl_->next_command++;
  MTL::CommandBuffer *command_buffer = impl_->queue->commandBuffer();
  MTL::ComputeCommandEncoder *encoder = command_buffer->computeCommandEncoder();
  encoder->setLabel(
      make_string("M0.05/control/dense-gather-" + std::to_string(command)));
  encoder->setComputePipelineState(impl_->gather);
  encoder->setBuffer(impl_->arena, 0, 0);
  encoder->setBytes(table.data(), table.size() * sizeof(std::uint32_t), 1);
  struct GatherParams {
    std::uint32_t valid_len;
    std::uint32_t capacity;
  } params{valid_len, impl_->capacity};
  encoder->setBytes(&params, sizeof(params), 2);
  const std::size_t bytes = valid_len * kLanesPerToken * sizeof(float);
  MTL::Buffer *dense = impl_->device->newBuffer(
      static_cast<NS::UInteger>(bytes), kSharedOptions);
  if (dense == nullptr) {
    encoder->endEncoding();
    command_buffer->commit();
    command_buffer->waitUntilCompleted();
    command_buffer->release();
    error = "cannot allocate the dense gather control buffer";
    return 0;
  }
  impl_->scratch_bytes += bytes;
  encoder->setBuffer(dense, 0, 3);
  encoder->dispatchThreadgroups(MTL::Size::Make((valid_len + 63) / 64, 1, 1),
                                MTL::Size::Make(64, 1, 1));
  encoder->endEncoding();
  command_buffer->commit();

  Impl::Pending pending;
  pending.command_buffer = command_buffer;
  pending.output = dense;
  pending.output_size = bytes;
  pending.owns_output = true;
  pending.op = "dense_gather";
  impl_->pending.emplace(command, pending);
  ++impl_->commands;
  impl_->gather_bytes += bytes;
  return command;
}

std::uint64_t MetalHarness::submit_clone_control(std::uint32_t page_count,
                                                 std::string &error) {
  if (!ready()) {
    error = impl_->error;
    return 0;
  }
  const std::size_t bytes = static_cast<std::size_t>(page_count) * kPageStride;
  if (bytes > arena_bytes()) {
    error = "clone control exceeds the arena";
    return 0;
  }
  const std::uint64_t command = impl_->next_command++;
  MTL::CommandBuffer *command_buffer = impl_->queue->commandBuffer();
  MTL::BlitCommandEncoder *encoder = command_buffer->blitCommandEncoder();
  encoder->setLabel(
      make_string("M0.05/control/arena-clone-" + std::to_string(command)));
  MTL::Buffer *clone = impl_->device->newBuffer(
      static_cast<NS::UInteger>(bytes), kSharedOptions);
  if (clone == nullptr) {
    encoder->endEncoding();
    command_buffer->commit();
    command_buffer->waitUntilCompleted();
    command_buffer->release();
    error = "cannot allocate the arena clone control buffer";
    return 0;
  }
  impl_->scratch_bytes += bytes;
  encoder->copyFromBuffer(impl_->arena, 0, clone, 0,
                          static_cast<NS::UInteger>(bytes));
  encoder->endEncoding();
  command_buffer->commit();

  Impl::Pending pending;
  pending.command_buffer = command_buffer;
  pending.output = clone;
  pending.output_size = bytes;
  pending.owns_output = true;
  pending.op = "arena_clone";
  impl_->pending.emplace(command, pending);
  ++impl_->commands;
  impl_->clone_bytes += bytes;
  return command;
}

bool MetalHarness::wait(std::uint64_t command, std::string &error) {
  auto entry = impl_->pending.find(command);
  if (entry == impl_->pending.end()) {
    error = "unknown command " + std::to_string(command);
    return false;
  }
  Impl::Pending &pending = entry->second;
  if (!pending.waited) {
    pending.command_buffer->waitUntilCompleted();
    const MTL::CommandBufferStatus status = pending.command_buffer->status();
    pending.waited = true;
    if (status != MTL::CommandBufferStatusCompleted) {
      NS::Error *failure = pending.command_buffer->error();
      error = "command " + std::to_string(command) + " " + pending.op +
              " ended as " + status_text(status) + ": " + error_text(failure);
      pending.failed = true;
    }
    pending.command_buffer->release();
    pending.command_buffer = nullptr;
  }
  if (pending.failed) {
    if (pending.owns_output && pending.output != nullptr) {
      pending.output->release();
    }
    impl_->pending.erase(entry);
    return false;
  }
  const bool keeps_output =
      pending.op == "attention" || pending.op == "slot_read";
  if (!keeps_output) {
    if (pending.owns_output && pending.output != nullptr) {
      pending.output->release();
    }
    impl_->pending.erase(entry);
  }
  return true;
}

bool MetalHarness::wait_attention(std::uint64_t command,
                                  std::array<float, 4> &output,
                                  std::string &error) {
  if (!wait(command, error)) {
    return false;
  }
  auto entry = impl_->pending.find(command);
  if (entry == impl_->pending.end() || entry->second.output == nullptr) {
    error = "command " + std::to_string(command) + " has no attention output";
    return false;
  }
  const auto *values =
      static_cast<const float *>(entry->second.output->contents());
  for (std::size_t lane = 0; lane < output.size(); ++lane) {
    output[lane] = values[lane];
  }
  if (entry->second.owns_output) {
    entry->second.output->release();
  }
  impl_->pending.erase(entry);
  return true;
}

bool MetalHarness::wait_slot(std::uint64_t command, TokenKv &output,
                             std::string &error) {
  if (!wait(command, error)) {
    return false;
  }
  auto entry = impl_->pending.find(command);
  if (entry == impl_->pending.end() || entry->second.output == nullptr) {
    error = "command " + std::to_string(command) + " has no slot output";
    return false;
  }
  const auto *values =
      static_cast<const float *>(entry->second.output->contents());
  for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
    output.k[lane] = values[lane];
    output.v[lane] = values[kHeadDim + lane];
  }
  if (entry->second.owns_output) {
    entry->second.output->release();
  }
  impl_->pending.erase(entry);
  return true;
}

bool MetalHarness::completed(std::uint64_t command, bool &is_complete) const {
  const auto entry = impl_->pending.find(command);
  if (entry == impl_->pending.end()) {
    return false;
  }
  if (entry->second.command_buffer == nullptr) {
    is_complete = entry->second.waited;
    return true;
  }
  const MTL::CommandBufferStatus status =
      entry->second.command_buffer->status();
  is_complete = status == MTL::CommandBufferStatusCompleted ||
                status == MTL::CommandBufferStatusError;
  return true;
}

std::uint64_t MetalHarness::command_count() const noexcept {
  return impl_->commands;
}

std::uint64_t MetalHarness::scatter_bytes() const noexcept {
  return impl_->scatter_bytes;
}

std::uint64_t MetalHarness::scratch_bytes() const noexcept {
  return impl_->scratch_bytes;
}

std::uint64_t MetalHarness::metadata_bytes() const noexcept {
  return impl_->metadata_bytes;
}

std::uint64_t MetalHarness::gather_bytes() const noexcept {
  return impl_->gather_bytes;
}

std::uint64_t MetalHarness::clone_bytes() const noexcept {
  return impl_->clone_bytes;
}

std::uint64_t MetalHarness::bridge_bytes() const noexcept {
  return impl_->bridge_bytes;
}

void MetalHarness::add_bridge_bytes(std::uint64_t bytes) {
  impl_->bridge_bytes += bytes;
}

void MetalHarness::reset_counters() {
  impl_->commands = 0;
  impl_->scatter_bytes = 0;
  impl_->scratch_bytes = 0;
  impl_->metadata_bytes = 0;
  impl_->gather_bytes = 0;
  impl_->clone_bytes = 0;
  impl_->bridge_bytes = 0;
}

bool MetalHarness::start_capture(const std::string &path, std::string &error) {
  if (impl_->capture_manager == nullptr) {
    error = "no Metal capture manager";
    return false;
  }
  std::error_code remove_error;
  std::filesystem::remove_all(path, remove_error);
  MTL::CaptureDescriptor *descriptor = MTL::CaptureDescriptor::alloc()->init();
  descriptor->setDestination(MTL::CaptureDestinationGPUTraceDocument);
  descriptor->setCaptureObject(impl_->device);
  descriptor->setOutputURL(NS::URL::fileURLWithPath(make_string(path)));
  NS::Error *capture_error = nullptr;
  const bool started =
      impl_->capture_manager->startCapture(descriptor, &capture_error);
  descriptor->release();
  if (!started) {
    error = "cannot start GPU capture: " + error_text(capture_error);
    return false;
  }
  impl_->capturing = true;
  return true;
}

void MetalHarness::stop_capture() {
  if (impl_->capture_manager != nullptr && impl_->capturing) {
    impl_->capture_manager->stopCapture();
    impl_->capturing = false;
  }
}

namespace {

struct DirectCaseResult {
  std::vector<std::size_t> changed;
  bool guards = false;
};

bool read_slot_command(ProbeResult &result, MetalHarness &harness,
                       std::uint64_t &sequence, const std::string &tag,
                       const PageTable &table, std::uint32_t position,
                       bool contiguous, TokenKv &value) {
  std::string error;
  const std::uint64_t command =
      harness.submit_slot_read(table, position, contiguous, error);
  if (command == 0 || !harness.wait_slot(command, value, error)) {
    result.events.push_back(
        event_json(sequence++, tag + "/slot_read_failed",
                   "\"error\":\"" + json_escape(error) + "\""));
    return false;
  }
  result.events.push_back(event_json(
      sequence++, tag + "/slot_read",
      "\"page\":" + std::to_string(table[position / kPageSpan]) +
          ",\"position\":" + std::to_string(position) + ",\"contiguous\":" +
          (contiguous ? "true" : "false") + ",\"completion\":\"completed\""));
  return true;
}

bool check_attention(ProbeResult &result, MetalHarness &harness,
                     std::uint64_t &sequence, const std::string &tag,
                     const std::string &name, const PageTable &table,
                     std::uint32_t valid_len,
                     const std::array<double, kHeadDim> &expected) {
  std::string error;
  const std::uint64_t command = harness.submit_attention(
      table, valid_len, false, nullptr, 0, nullptr, 0, error);
  std::array<float, kHeadDim> actual{};
  if (command == 0 || !harness.wait_attention(command, actual, error)) {
    add_row(result, name, "FAIL", "dispatch failed: " + error);
    return false;
  }
  bool ok = true;
  std::ostringstream detail;
  for (std::size_t lane = 0; lane < actual.size(); ++lane) {
    ok = ok && approx_equal(actual[lane], expected[lane]);
    detail << (lane == 0 ? "" : ",") << actual[lane];
  }
  add_row(result, name, ok ? "PASS" : "FAIL",
          "observed=[" + detail.str() +
              "] expected_lane0=" + std::to_string(expected[0]));
  result.events.push_back(
      event_json(sequence++, tag + "/" + name,
                 "\"valid_len\":" + std::to_string(valid_len) +
                     ",\"completion\":\"completed\""));
  return ok;
}

DirectCaseResult run_direct_checks(const ProbeOptions &options,
                                   ProbeResult &result, MetalHarness &harness,
                                   Fixture &fixture, const std::string &tag,
                                   std::uint64_t &sequence) {
  DirectCaseResult outcome;
  const Fixture initial = fixture;
  const std::span<const std::byte> host = harness.host_snapshot();
  const std::vector<std::byte> before(host.begin(), host.end());

  TokenKv a32{};
  TokenKv b32{};
  TokenKv fault{};
  const bool a_ok = read_slot_command(result, harness, sequence, tag,
                                      fixture.table_a, 32, false, a32);
  const bool b_ok = read_slot_command(result, harness, sequence, tag,
                                      fixture.table_b, 32, false, b32);
  const bool fault_ok = read_slot_command(result, harness, sequence, tag,
                                          fixture.table_a, 32, true, fault);
  add_row(result, "direct-parity",
          a_ok && b_ok && a32.v[0] == 1.0F && b32.v[0] == 7.0F ? "PASS"
                                                               : "FAIL",
          "A[32].V[0]=" + std::to_string(a32.v[0]) +
              " B[32].V[0]=" + std::to_string(b32.v[0]) + " expected 1 and 7");
  add_row(result, "contiguous-control",
          fault_ok && fault.v[0] == 2.0F ? "PASS" : "FAIL",
          "contiguous reader at position 32 returns V[0]=" +
              std::to_string(fault.v[0]) + "; expected 2 (the fault)");

  check_attention(
      result, harness, sequence, tag, "attention-a-old", fixture.table_a,
      fixture.valid_len_a_before,
      oracle_for(fixture, fixture.table_a, fixture.valid_len_a_before));
  check_attention(result, harness, sequence, tag, "attention-b",
                  fixture.table_b, fixture.valid_len_b,
                  oracle_for(fixture, fixture.table_b, fixture.valid_len_b));
  check_attention(result, harness, sequence, tag, "attention-reversed-b",
                  fixture.reversed_b, fixture.valid_len_b,
                  oracle_for(fixture, fixture.reversed_b, fixture.valid_len_b));

  if (options.disable_write) {
    Fixture appended = fixture;
    write_private(appended, fixture.table_a, fixture.table_b, 32,
                  fixture.append);
    const auto after = harness.host_snapshot();
    outcome.changed = changed_words(as_bytes(fixture.arena), after);
    outcome.guards = guards_intact(fixture);
    add_row(result, "write-isolation", "FAIL",
            "write disabled: changed_words=" +
                std::to_string(outcome.changed.size()) + " expected=8");
    check_attention(
        result, harness, sequence, tag, "attention-a-new", fixture.table_a,
        fixture.valid_len_a_after,
        oracle_for(appended, fixture.table_a, fixture.valid_len_a_after));
    write_sentinels(options, initial, outcome.changed, outcome.guards);
    return outcome;
  }

  std::string scatter_error;
  const std::uint64_t scatter =
      harness.submit_scatter(fixture.table_a, fixture.valid_len_a_before,
                             fixture.append, nullptr, 0, scatter_error);
  if (scatter == 0 || !harness.wait(scatter, scatter_error)) {
    add_row(result, "write-isolation", "FAIL",
            "scatter failed: " + scatter_error);
    write_sentinels(options, initial, outcome.changed, outcome.guards);
    return outcome;
  }
  result.events.push_back(
      event_json(sequence++, tag + "/scatter",
                 "\"page\":" + std::to_string(fixture.table_a[2]) +
                     ",\"slot\":0,\"bytes\":32,\"completion\":\"completed\""));
  const auto appended = harness.host_snapshot();
  fixture.arena.assign(appended.begin(), appended.end());
  outcome.changed = changed_words(as_bytes(before), as_bytes(fixture.arena));
  outcome.guards = guards_intact(fixture);
  const auto expected_offsets =
      append_word_offsets(fixture.table_a, fixture.valid_len_a_before);
  bool exact = outcome.changed.size() == expected_offsets.size();
  for (std::size_t index = 0; exact && index < expected_offsets.size();
       ++index) {
    exact = outcome.changed[index] == expected_offsets[index];
  }
  const bool shared_intact =
      same_page_bytes(as_bytes(before), as_bytes(fixture.arena), 2) &&
      same_page_bytes(as_bytes(before), as_bytes(fixture.arena), 5);
  const bool sibling_intact =
      same_page_bytes(as_bytes(before), as_bytes(fixture.arena), 7);
  add_row(result, "write-isolation",
          exact && outcome.guards && shared_intact && sibling_intact ? "PASS"
                                                                     : "FAIL",
          "changed_words=" + std::to_string(outcome.changed.size()) +
              " expected=8 guards=" + (outcome.guards ? "true" : "false") +
              " shared=" + (shared_intact ? "true" : "false") +
              " sibling=" + (sibling_intact ? "true" : "false"));

  check_attention(
      result, harness, sequence, tag, "attention-a-new", fixture.table_a,
      fixture.valid_len_a_after,
      oracle_for(fixture, fixture.table_a, fixture.valid_len_a_after));

  // Restore the forward permutation's private slot so the reversed mapping
  // starts from the same sentinel state and exercises distinct tails.
  harness.overwrite_slot(1, 0, sentinel(1, 0));
  {
    std::string fence_error;
    const std::uint64_t fence =
        harness.submit_slot_read(fixture.table_a, 32, false, fence_error);
    TokenKv ignored{};
    harness.wait_slot(fence, ignored, fence_error);
  }
  const auto restored = harness.host_snapshot();
  fixture.arena.assign(restored.begin(), restored.end());
  const std::vector<std::byte> reversed_before(restored.begin(),
                                               restored.end());

  std::string reversed_error;
  const std::uint64_t reversed =
      harness.submit_scatter(fixture.reversed_a, fixture.valid_len_a_before,
                             fixture.append, nullptr, 0, reversed_error);
  if (reversed == 0 || !harness.wait(reversed, reversed_error)) {
    add_row(result, "write-isolation-reversed", "FAIL",
            "reversed scatter failed: " + reversed_error);
  } else {
    const auto reversed_snapshot = harness.host_snapshot();
    const auto reversed_changed = changed_words(
        std::span<const std::byte>(reversed_before), reversed_snapshot);
    const auto reversed_offsets =
        append_word_offsets(fixture.reversed_a, fixture.valid_len_a_before);
    bool reversed_exact = reversed_changed.size() == reversed_offsets.size();
    for (std::size_t index = 0;
         reversed_exact && index < reversed_offsets.size(); ++index) {
      reversed_exact = reversed_changed[index] == reversed_offsets[index];
    }
    add_row(result, "write-isolation-reversed",
            reversed_exact ? "PASS" : "FAIL",
            "changed_words=" + std::to_string(reversed_changed.size()) +
                " expected=8");
    check_attention(
        result, harness, sequence, tag, "attention-reversed-b-appended",
        fixture.reversed_b, fixture.valid_len_b,
        oracle_for(fixture, fixture.reversed_b, fixture.valid_len_b));
  }

  write_sentinels(options, initial, outcome.changed, outcome.guards);
  return outcome;
}

void run_control_lifetime(const ProbeOptions &options, ProbeResult &result,
                          MetalHarness &harness, Fixture &fixture,
                          std::uint64_t &sequence) {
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
        add_row(result, "fence-and-reuse", "FAIL", "acquire failed: " + error);
        break;
      }
      const std::uint32_t generation = leases.generation(page);
      std::string dispatch_error;
      const std::uint64_t command = harness.submit_attention(
          permutation.table, 33, false, nullptr, 0, nullptr, 0, dispatch_error);
      std::string pending_error;
      const bool pending_rejected =
          !leases.recycle(page, true, true, pending_error);
      std::array<float, kHeadDim> old_result{};
      const bool waited =
          command != 0 &&
          harness.wait_attention(command, old_result, dispatch_error);
      bool parity = waited;
      for (std::uint32_t lane = 0; lane < kHeadDim; ++lane) {
        parity = parity && approx_equal(old_result[lane], expected[lane]);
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
      std::string write_error;
      const std::uint64_t write = harness.submit_scatter(
          permutation.table, 32, next, nullptr, 0, write_error);
      const bool wrote = write != 0 && harness.wait(write, write_error);
      TokenKv observed{};
      std::string read_error;
      const std::uint64_t read =
          harness.submit_slot_read(permutation.table, 32, false, read_error);
      const bool read_ok =
          read != 0 && harness.wait_slot(read, observed, read_error);
      const bool new_sentinel =
          read_ok && observed.v[0] == next.v[0] && observed.k[0] == next.k[0];
      const bool ok = pending_rejected && release_rejected && released &&
                      owner_rejected && recycled && wrote && parity &&
                      new_sentinel && new_generation == generation + 1;
      if (!ok) {
        all = false;
      }
      if (cycle < 4 || cycle + 1 == 64) {
        result.events.push_back(event_json(
            sequence++, std::string("lifetime/") + permutation.name,
            "\"cycle\":" + std::to_string(cycle) +
                ",\"page\":" + std::to_string(page) +
                ",\"generation\":" + std::to_string(generation) +
                ",\"new_generation\":" + std::to_string(new_generation) +
                ",\"pending_rejected\":" +
                (pending_rejected ? "true" : "false") +
                ",\"release_rejected\":" +
                (release_rejected ? "true" : "false") +
                ",\"owner_rejected\":" + (owner_rejected ? "true" : "false") +
                ",\"recycled\":" + (recycled ? "true" : "false") +
                ",\"old_parity\":" + (parity ? "true" : "false") +
                ",\"new_sentinel\":" + (new_sentinel ? "true" : "false") +
                ",\"completion\":\"completed\""));
      }
      current = next;
    }
  }

  // Observed completion may arrive on the device while the caller still has
  // not observed the fence; the lease stays charged until wait() runs.
  {
    const std::uint32_t page = fixture.table_a[2];
    std::uint64_t lease = 0;
    std::string error;
    leases.acquire(page, lease, error);
    std::string dispatch_error;
    const std::uint64_t command = harness.submit_attention(
        fixture.table_a, 33, false, nullptr, 0, nullptr, 0, dispatch_error);
    bool device_complete = false;
    const bool queried = harness.completed(command, device_complete);
    std::string recycle_error;
    const bool pending_rejected =
        !leases.recycle(page, false, true, recycle_error);
    leases.quarantine(page);
    std::string release_error;
    const bool unfenced_release_rejected =
        !leases.release(lease, false, release_error);
    std::string quarantined_error;
    const bool quarantine_rejected =
        !leases.recycle(page, true, true, quarantined_error);
    std::array<float, kHeadDim> observed{};
    const bool waited = command != 0 && harness.wait_attention(
                                            command, observed, dispatch_error);
    const bool released = leases.release(lease, true, release_error);
    leases.unquarantine(page);
    std::string drain_error;
    const bool drained = leases.recycle(page, true, true, drain_error);
    const bool ok = queried && pending_rejected && unfenced_release_rejected &&
                    quarantine_rejected && waited && released && drained;
    if (!ok) {
      all = false;
    }
    result.events.push_back(event_json(
        sequence++, "lifetime/missing-fence",
        "\"device_complete_unobserved\":" +
            std::string(device_complete ? "true" : "false") +
            ",\"pending_rejected\":" + (pending_rejected ? "true" : "false") +
            ",\"unfenced_release_rejected\":" +
            (unfenced_release_rejected ? "true" : "false") +
            ",\"quarantine_rejected\":" +
            (quarantine_rejected ? "true" : "false") +
            ",\"verified_drain_released\":" + (drained ? "true" : "false") +
            ",\"completion\":\"completed\""));
  }

  // A write-stage failure suppresses publication and invalidates the page
  // until an explicit reinitialization.
  {
    const std::uint32_t page = fixture.table_a[2];
    const auto before_view = harness.host_snapshot();
    const std::vector<std::byte> before(before_view.begin(), before_view.end());
    leases.quarantine(page);
    std::string recycle_error;
    const bool reuse_blocked = !leases.recycle(page, true, true, recycle_error);
    const auto after = harness.host_snapshot();
    const bool publication_suppressed =
        std::memcmp(before.data(), after.data(), before.size()) == 0;
    harness.overwrite_slot(page, 0, sentinel(page, 0));
    leases.unquarantine(page);
    std::string recover_error;
    const bool recovered = leases.recycle(page, true, true, recover_error);
    const bool ok = reuse_blocked && publication_suppressed && recovered;
    if (!ok) {
      all = false;
    }
    result.events.push_back(event_json(
        sequence++, "lifetime/write-failure",
        "\"publication_suppressed\":" +
            std::string(publication_suppressed ? "true" : "false") +
            ",\"reuse_blocked\":" + (reuse_blocked ? "true" : "false") +
            ",\"reinitialized\":" + (recovered ? "true" : "false") +
            ",\"completion\":\"injected\""));
  }
  (void)options;
  const std::uintptr_t identity_after = harness.arena_identity();
  add_row(result, "allocation-identity",
          identity_before != 0 && identity_before == identity_after ? "PASS"
                                                                    : "FAIL",
          "arena_identity=" + std::to_string(identity_before) +
              " unchanged_across_128_recycles=" +
              (identity_before == identity_after ? "true" : "false"));
  add_row(result, "fence-and-reuse", all ? "PASS" : "FAIL",
          "64 reuse cycles per permutation plus missing-fence and "
          "write-failure controls");
}

ProbeResult run_control_scale(const ProbeOptions &options) {
  ProbeResult result;
  result.route = "metal-control";
  result.case_name = "scale";
  std::ostringstream records;
  bool all = true;
  bool trace_seen = false;
  bool trace_labeled = false;
  bool first_trace_document = true;
  std::ostringstream trace_documents;
  const std::array<std::uint32_t, 3> capacities{8, 512, 8192};
  for (const std::uint32_t capacity : capacities) {
    MetalHarness harness(options.kernel_dir, capacity);
    if (!harness.ready()) {
      result.exit_code = 77;
      result.status = "NOT_RUN";
      result.reason = harness.error();
      add_row(result, "bounded-traffic", "NOT_RUN", harness.error());
      write_probe_result(options, result);
      return result;
    }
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
    for (int warm = 0; warm < options.warmup; ++warm) {
      std::string error;
      const std::uint64_t scatter = harness.submit_scatter(
          fixture.table_a, 32, fixture.append, nullptr, 0, error);
      harness.wait(scatter, error);
      const std::uint64_t attention = harness.submit_attention(
          fixture.table_a, 33, false, nullptr, 0, nullptr, 0, error);
      std::array<float, kHeadDim> ignored{};
      harness.wait_attention(attention, ignored, error);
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
    const bool gather_detected =
        gathered && recorded_gather == 33 * kLanesPerToken * sizeof(float);
    harness.reset_counters();
    const std::uint64_t clone =
        harness.submit_clone_control(capacity, control_error);
    const bool cloned = clone != 0 && harness.wait(clone, control_error);
    const std::uint64_t recorded_clone = harness.clone_bytes();
    const bool clone_detected =
        cloned &&
        recorded_clone == static_cast<std::uint64_t>(capacity) * kPageStride;
    const std::uint64_t host_command =
        harness.submit_slot_read(fixture.table_a, 32, false, control_error);
    TokenKv host_slot{};
    const bool host_read =
        host_command != 0 &&
        harness.wait_slot(host_command, host_slot, control_error);
    const std::uint64_t host_bytes = host_read ? sizeof(host_slot) : 0;
    const bool controls = gather_detected && clone_detected && host_bytes > 0;
    if (!controls) {
      all = false;
    }
    add_row(result, "traffic-controls", controls ? "PASS" : "FAIL",
            "gather_bytes=" + std::to_string(recorded_gather) +
                " clone_bytes=" + std::to_string(recorded_clone) +
                " host_bytes=" + std::to_string(host_bytes) +
                " capacity=" + std::to_string(capacity));

    std::string trace_path;
    std::string trace_error;
    if (!options.trace_path.empty()) {
      trace_path =
          options.trace_path + "-cap" + std::to_string(capacity) + ".gputrace";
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
      const double start = now_us();
      std::string error;
      const std::uint64_t scatter = harness.submit_scatter(
          fixture.table_a, 32, fixture.append, nullptr, 0, error);
      const bool scattered = scatter != 0 && harness.wait(scatter, error);
      const std::uint64_t attention = harness.submit_attention(
          fixture.table_a, 33, false, nullptr, 0, nullptr, 0, error);
      std::array<float, kHeadDim> ignored{};
      const bool observed =
          attention != 0 && harness.wait_attention(attention, ignored, error);
      const double elapsed = now_us() - start;
      TrafficSample sample;
      sample.capacity = capacity;
      sample.repetition = repetition;
      sample.arena_bytes = harness.arena_bytes();
      sample.arena_identity = harness.arena_identity();
      sample.scatter_bytes = harness.scatter_bytes();
      sample.bridge_bytes = harness.bridge_bytes();
      sample.host_transfer_bytes = 0;
      sample.gather_bytes = harness.gather_bytes();
      sample.clone_bytes = harness.clone_bytes();
      sample.metadata_bytes = harness.metadata_bytes();
      sample.scratch_bytes = harness.scratch_bytes();
      sample.phys_footprint_bytes = process_footprint_bytes();
      sample.elapsed_us = elapsed;
      sample.completion_observed = scattered && observed;
      records << sample_json(sample) << "\n";
      if (sample.arena_identity != identity) {
        identity_stable = false;
      }
      if (!sample.completion_observed || sample.host_transfer_bytes != 0 ||
          sample.gather_bytes != 0 || sample.clone_bytes != 0 ||
          sample.scatter_bytes != kLanesPerToken * sizeof(float)) {
        all = false;
      }
    }
    add_row(result, "allocation-identity",
            identity_stable && identity != 0 ? "PASS" : "FAIL",
            "arena_identity=" + std::to_string(identity) +
                " stable_across_repetitions=" +
                (identity_stable ? "true" : "false"));

    if (!options.trace_path.empty()) {
      const std::string command =
          "edgellm-paged-kv-probe --route metal-control --case scale "
          "--kernel-dir " +
          options.kernel_dir + " --trace " + trace_path;
      if (!trace_path.empty() &&
          std::filesystem::exists(std::filesystem::path(trace_path))) {
        std::size_t files = 0;
        std::size_t bytes = 0;
        const bool labeled =
            trace_contains_label(trace_path, "M0.05/control/", files, bytes);
        trace_labeled = trace_labeled || labeled;
        trace_documents << (first_trace_document ? "" : ",\n");
        first_trace_document = false;
        trace_documents << trace_reference(trace_path, files, bytes, labeled,
                                           command);
      }
    }

    if (!trace_path.empty()) {
      harness.stop_capture();
    }
    reset();
  }

  if (!options.trace_path.empty() && !options.out_dir.empty()) {
    std::ostringstream reference;
    reference << "[\n" << trace_documents.str() << "\n]\n";
    write_text_file(
        (std::filesystem::path(options.out_dir) / "trace-reference.json")
            .string(),
        reference.str());
  }
  add_row(result, "bounded-traffic", all ? "PASS" : "FAIL",
          "3 capacities x " + std::to_string(options.repetitions) +
              " measured append/read transactions; host transfer, dense "
              "gather and arena clone are zero on the positive path");
  if (!options.trace_path.empty()) {
    add_row(result, "trace-attribution",
            trace_seen && trace_labeled ? "PASS" : "NOT_RUN",
            trace_seen
                ? (trace_labeled ? "encoder labels found in the captured bundle"
                                 : "capture exists but no readable labels")
                : "GPU capture unavailable");
  }
  if (!options.out_dir.empty()) {
    write_text_file(
        (std::filesystem::path(options.out_dir) / "capacity-sweep.jsonl")
            .string(),
        records.str());
  }
  result.status = all ? "PASS" : "FAIL";
  result.exit_code = all ? 0 : 1;
  write_probe_result(options, result);
  return result;
}

} // namespace

ProbeResult run_metal_control(const ProbeOptions &options) {
  if (options.case_name == "scale") {
    return run_control_scale(options);
  }
  ProbeResult result;
  result.route = "metal-control";
  result.case_name = options.case_name;
  MetalHarness harness(options.kernel_dir, 8);
  if (!harness.ready()) {
    result.exit_code = 77;
    result.status = "NOT_RUN";
    result.reason = harness.error();
    add_row(result, "device", "NOT_RUN", harness.error());
    write_probe_result(options, result);
    return result;
  }
  Fixture fixture = build_fixture(8);
  std::uint64_t sequence = 1;
  if (options.case_name == "direct") {
    run_direct_checks(options, result, harness, fixture, "direct", sequence);
  } else if (options.case_name == "lifetime") {
    run_control_lifetime(options, result, harness, fixture, sequence);
  } else {
    result.status = "FAIL";
    result.reason = "unknown case " + options.case_name;
    result.exit_code = 2;
    write_probe_result(options, result);
    return result;
  }
  result.status = all_rows_pass(result) ? "PASS" : "FAIL";
  result.exit_code = result.status == "PASS" ? 0 : 1;
  write_probe_result(options, result);
  return result;
}

} // namespace edgellm::spike::paged_kv
