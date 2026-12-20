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

// T-M2-02.cpu_ref / T-M2-02.mock: the portable composition exposes exactly
// `mock` and `cpu_ref`, and both backends run the same open -> negotiate ->
// create sequence -> estimate -> reserve -> prepare -> submit -> poll -> adopt
// -> read -> release -> drain driver. CPU supplies numerical evidence (the
// locked templated_hello prefill emits 173 at 8 processed tokens, then 93 at 1);
// mock proves the protocol (a pending poll, deterministic synthetic logits,
// no-emission, a terminal error and repeated terminal polls). Every case checks
// zero leaked handles and unchanged state on proven rejection.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <common/handle_table.hpp>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>
#include <execution/completion.hpp>
#include <execution/descriptors.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendDomain;
using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::CheckedBatch;
using edgellm::EventHandle;
using edgellm::ExecutionResult;
using edgellm::HandleKind;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::ResultHandle;
using edgellm::StatusCode;

constexpr std::uint32_t kVocabSize = 260;
constexpr std::uint32_t kPromptTokens = 8;

struct Expectations {
  const char *id;
  int first_token;
  int second_token;
  bool synthetic;
};

template <typename Desc> Desc make_desc() {
  Desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size = static_cast<std::uint32_t>(sizeof(Desc));
  return desc;
}

// Caller-side initialization of a versioned output header, exactly as a real
// consumer must do before dispatching a backend that validates it.
template <typename T> void init_output_header(T &value) {
  value.header.abi_version = ELLM_ABI_VERSION;
  value.header.struct_size = static_cast<std::uint32_t>(sizeof(T));
}

[[nodiscard]] ProfileRequest dense_request() {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 64;
  request.context = 64;
  request.required_features = ELLM_FEATURE_DENSE;
  return request;
}

[[nodiscard]] ModelSource make_source() {
  auto source = ModelSource::from_paths(
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa/manifest.json",
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa");
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

[[nodiscard]] int argmax(const std::vector<float> &logits) {
  int best = 0;
  for (std::size_t index = 1; index < logits.size(); ++index) {
    if (logits[index] > logits[static_cast<std::size_t>(best)]) {
      best = static_cast<int>(index);
    }
  }
  return best;
}

struct BatchFixture {
  std::vector<ellm_batch_item> items;
  std::vector<std::int32_t> tokens;
  std::vector<std::uint32_t> positions;
  ellm_batch_desc desc{};

  void bind(ellm_handle model, std::uint32_t mode, std::uint32_t layout) {
    desc = ellm_batch_desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_batch_desc));
    desc.model = model;
    desc.layout_id = layout;
    desc.mode = mode;
    desc.items = items.empty() ? nullptr : items.data();
    desc.item_count = items.size();
    desc.tokens = tokens.empty() ? nullptr : tokens.data();
    desc.token_count = tokens.size();
    desc.positions = positions.empty() ? nullptr : positions.data();
    desc.position_count = positions.size();
  }
};

[[nodiscard]] BatchFixture
make_batch(ellm_handle model, ellm_handle sequence, std::uint64_t epoch,
           std::uint32_t prior_kv, std::span<const std::int32_t> tokens,
           std::span<const std::uint32_t> positions,
           std::uint32_t emit = ELLM_EMIT_NEXT_TOKEN) {
  BatchFixture batch;
  batch.tokens.assign(tokens.begin(), tokens.end());
  batch.positions.assign(positions.begin(), positions.end());
  ellm_batch_item item{};
  item.request.slot = 1;
  item.request.generation = static_cast<std::uint32_t>(epoch);
  item.epoch = epoch;
  item.prior_kv = prior_kv;
  item.query_count = static_cast<std::uint32_t>(tokens.size());
  item.emit_policy = emit;
  item.token_range = {0, tokens.size()};
  item.position_range = {0, positions.size()};
  item.sequence_state = sequence;
  batch.items.push_back(item);
  batch.bind(model, ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
  return batch;
}

[[nodiscard]] std::shared_ptr<BackendDomain>
domain_of(const BackendSession &session) {
  auto created =
      BackendDomain::create(session.domain().api(), session.domain().owner());
  if (!created) {
    std::terminate();
  }
  return std::move(created).value();
}

[[nodiscard]] ellm_handle create_sequence(BackendSession &session,
                                          ellm_handle model_override) {
  const ellm_backend_api &api = session.domain().api();
  ellm_create_sequence_desc desc = make_desc<ellm_create_sequence_desc>();
  desc.model = model_override;
  ellm_profile_row profile = session.profile().actual;
  desc.profile = &profile;
  ellm_handle out = ELLM_HANDLE_INVALID;
  desc.sequence_out = &out;
  const ellm_status status = api.create_sequence(&desc);
  if (status != ELLM_STATUS_OK) {
    return ELLM_HANDLE_INVALID;
  }
  return out;
}

[[nodiscard]] ellm_telemetry query_telemetry(BackendSession &session) {
  const ellm_backend_api &api = session.domain().api();
  ellm_telemetry telemetry{};
  init_output_header(telemetry);
  ellm_telemetry_desc desc = make_desc<ellm_telemetry_desc>();
  desc.device = session.device();
  desc.telemetry_out = &telemetry;
  CHECK(api.telemetry(&desc) == ELLM_STATUS_OK);
  return telemetry;
}

void expect_zero_runtime_handles(const ellm_telemetry &telemetry) {
  CHECK(telemetry.live_sequences == 0);
  CHECK(telemetry.live_reservations == 0);
  CHECK(telemetry.live_plans == 0);
  CHECK(telemetry.live_events == 0);
  CHECK(telemetry.live_results == 0);
}

// One complete execution step. The source sequence stays alive across calls;
// the backend builds the new prefix in a private destination, which the caller
// carries into the next step after closing result -> event -> plan ->
// reservation. Every plan-scoped handle is released leaf-first before
// returning.
struct StepResult {
  bool ok = false;
  ellm_handle destination = ELLM_HANDLE_INVALID;
  std::uint32_t processed = 0;
  std::uint32_t selection_mode = ELLM_SELECTION_NONE;
  std::vector<float> logits;
  std::int32_t token = -1;
  std::uint64_t resident_delta = 0;
};

[[nodiscard]] StepResult
execute_step(BackendSession &session, ellm_handle sequence, std::uint64_t epoch,
             std::uint32_t prior_kv, std::span<const std::int32_t> tokens,
             std::span<const std::uint32_t> positions,
             std::uint32_t emit = ELLM_EMIT_NEXT_TOKEN) {
  StepResult output;
  const ellm_backend_api &api = session.domain().api();
  const std::shared_ptr<BackendDomain> domain = domain_of(session);
  BatchFixture batch = make_batch(session.model(), sequence, epoch, prior_kv,
                                  tokens, positions, emit);

  auto checked = CheckedBatch::from(session, batch.desc);
  CHECK(checked.has_value());
  if (!checked) {
    return output;
  }
  CHECK(session.validate_batch(batch.desc).has_value());

  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
  estimate_desc.model = session.model();
  estimate_desc.batch = &batch.desc;
  estimate_desc.estimate_out = &estimate;
  CHECK(api.estimate(&estimate_desc) == ELLM_STATUS_OK);
  CHECK(estimate.slots == 1);
  CHECK(estimate.resident_delta > 0);
  output.resident_delta = estimate.resident_delta;

  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_reserve_desc reserve_desc = make_desc<ellm_reserve_desc>();
  reserve_desc.model = session.model();
  reserve_desc.batch = &batch.desc;
  reserve_desc.estimate = &estimate;
  reserve_desc.reservation_out = &reservation;
  CHECK(api.reserve(&reserve_desc) == ELLM_STATUS_OK);
  CHECK(reservation != ELLM_HANDLE_INVALID);

  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_prepare_desc prepare_desc = make_desc<ellm_prepare_desc>();
  prepare_desc.model = session.model();
  prepare_desc.reservation = reservation;
  prepare_desc.batch = &batch.desc;
  prepare_desc.epoch = epoch;
  prepare_desc.plan_out = &plan;
  CHECK(api.prepare(&prepare_desc) == ELLM_STATUS_OK);
  CHECK(plan != ELLM_HANDLE_INVALID);

  // The private destination is created after reservation and must be empty.
  const ellm_handle candidate = create_sequence(session, session.model());
  CHECK(candidate != ELLM_HANDLE_INVALID);
  if (candidate == ELLM_HANDLE_INVALID) {
    (void)domain->release(plan, HandleKind::plan);
    (void)domain->release(reservation, HandleKind::reservation);
    return output;
  }

  auto outcome = edgellm::execution::submit_transaction(
      domain, session.profile().actual.caps.feature_flags, plan, candidate);
  auto *accepted = std::get_if<edgellm::execution::AcceptedEvent>(&outcome);
  CHECK(accepted != nullptr);
  if (accepted == nullptr) {
    (void)domain->release(candidate, HandleKind::sequence);
    (void)domain->release(plan, HandleKind::plan);
    (void)domain->release(reservation, HandleKind::reservation);
    return output;
  }
  EventHandle event = std::move(accepted->event());

  ellm_completion completion{};
  bool terminal = false;
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto polled = session.poll(event, 0);
    CHECK(polled.has_value());
    if (!polled) {
      break;
    }
    completion = polled.value();
    if (completion.completion_state != ELLM_COMPLETION_PENDING) {
      terminal = true;
      break;
    }
  }
  CHECK(terminal);
  CHECK(completion.completion_state == ELLM_COMPLETION_OK);

  auto adopted = session.adopt_result(event, completion);
  CHECK(adopted.has_value());
  if (adopted) {
    ResultHandle result = std::move(adopted).value();
    auto read = session.read_result(result, checked.value());
    CHECK(read.has_value());
    if (read) {
      const ExecutionResult &value = read.value();
      CHECK(value.operation_status() == ELLM_STATUS_OK);
      CHECK(value.items().size() == 1);
      if (!value.items().empty()) {
        const ExecutionResult::Item &item = value.items()[0];
        CHECK(item.request.slot == 1);
        CHECK(item.state_disposition == ELLM_STATE_REPLACED);
        output.ok = true;
        output.processed = item.processed_count;
        output.selection_mode = item.selection_mode;
        output.logits = item.logits;
        output.token = item.token;
      }
    }
    CHECK(result.close().has_value());
  }

  CHECK(event.close().has_value());
  CHECK(domain->release(plan, HandleKind::plan).has_value());
  CHECK(domain->release(reservation, HandleKind::reservation).has_value());
  if (output.ok) {
    output.destination = candidate;
  } else {
    CHECK(domain->release(candidate, HandleKind::sequence).has_value());
  }
  return output;
}

// Every versioned output must be validated before it is written. A caller that
// declares only `sizeof(ellm_header)` (or a different major) must receive
// `abi_mismatch`, keep its header, and see zero trailing writes. The probe is a
// direct raw-thunk call so the core adapter is not hiding the defect.
void run_abi_output_guards(BackendSession &session) {
  const ellm_backend_api &api = session.domain().api();
  const ellm_handle sequence = create_sequence(session, session.model());
  CHECK(sequence != ELLM_HANDLE_INVALID);
  if (sequence == ELLM_HANDLE_INVALID) {
    return;
  }

  const std::int32_t token = 256;
  const std::uint32_t position = 0;
  BatchFixture batch = make_batch(session.model(), sequence, 1, 0,
                                  std::span<const std::int32_t>(&token, 1),
                                  std::span<const std::uint32_t>(&position, 1));

  const std::uint64_t sentinel = 98765;
  const std::uint32_t short_size =
      static_cast<std::uint32_t>(sizeof(ellm_header));
  const std::uint32_t wrong_major = (std::uint32_t{2} << 16) | 1u;

  // estimate: short header, then wrong major.
  {
    ellm_memory_estimate estimate{};
    estimate.header.abi_version = ELLM_ABI_VERSION;
    estimate.header.struct_size = short_size;
    estimate.resident_delta = sentinel;
    estimate.temporary_peak = sentinel + 1;
    estimate.slots = sentinel + 2;
    estimate.margin = sentinel + 3;
    ellm_estimate_desc desc = make_desc<ellm_estimate_desc>();
    desc.model = session.model();
    desc.batch = &batch.desc;
    desc.estimate_out = &estimate;

    CHECK(api.estimate(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(estimate.resident_delta == sentinel);
    CHECK(estimate.temporary_peak == sentinel + 1);
    CHECK(estimate.slots == sentinel + 2);
    CHECK(estimate.margin == sentinel + 3);
    CHECK(estimate.header.abi_version == ELLM_ABI_VERSION);
    CHECK(estimate.header.struct_size == short_size);

    estimate.header.abi_version = wrong_major;
    estimate.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
    CHECK(api.estimate(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(estimate.resident_delta == sentinel);
    CHECK(estimate.header.abi_version == wrong_major);
  }

  // telemetry: short header, then wrong major.
  {
    ellm_telemetry telemetry{};
    telemetry.header.abi_version = ELLM_ABI_VERSION;
    telemetry.header.struct_size = short_size;
    telemetry.live_devices = sentinel;
    telemetry.live_models = sentinel + 1;
    telemetry.resident_bytes = sentinel + 2;
    ellm_telemetry_desc desc = make_desc<ellm_telemetry_desc>();
    desc.device = session.device();
    desc.telemetry_out = &telemetry;

    CHECK(api.telemetry(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(telemetry.live_devices == sentinel);
    CHECK(telemetry.live_models == sentinel + 1);
    CHECK(telemetry.resident_bytes == sentinel + 2);
    CHECK(telemetry.header.abi_version == ELLM_ABI_VERSION);
    CHECK(telemetry.header.struct_size == short_size);

    telemetry.header.abi_version = wrong_major;
    telemetry.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_telemetry));
    CHECK(api.telemetry(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(telemetry.live_devices == sentinel);
  }

  // A well-formed estimate is now required to reserve, prepare and submit.
  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
  estimate_desc.model = session.model();
  estimate_desc.batch = &batch.desc;
  estimate_desc.estimate_out = &estimate;
  CHECK(api.estimate(&estimate_desc) == ELLM_STATUS_OK);

  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_reserve_desc reserve = make_desc<ellm_reserve_desc>();
  reserve.model = session.model();
  reserve.batch = &batch.desc;
  reserve.estimate = &estimate;
  reserve.reservation_out = &reservation;
  CHECK(api.reserve(&reserve) == ELLM_STATUS_OK);

  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
  prepare.model = session.model();
  prepare.reservation = reservation;
  prepare.batch = &batch.desc;
  prepare.epoch = 1;
  prepare.plan_out = &plan;
  CHECK(api.prepare(&prepare) == ELLM_STATUS_OK);

  // The submission uses the transaction extension: the new prefix lands in a
  // private destination, never in the source sequence.
  const ellm_handle candidate = create_sequence(session, session.model());
  CHECK(candidate != ELLM_HANDLE_INVALID);
  ellm_handle raw_event = ELLM_HANDLE_INVALID;
  std::uint32_t outcome = ELLM_TX_UNPROVEN;
  ellm_tx_submit_desc submit{};
  submit.base.header.abi_version = ELLM_ABI_VERSION;
  submit.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc));
  submit.base.plan = plan;
  submit.base.event_out = &raw_event;
  submit.tag = ELLM_TX_SUBMIT;
  submit.reserved = 0;
  submit.candidate = candidate;
  submit.outcome_out = &outcome;
  CHECK(api.submit(reinterpret_cast<const ellm_submit_desc *>(&submit)) ==
        ELLM_STATUS_OK);
  CHECK(outcome == ELLM_TX_ACCEPTED);
  CHECK(raw_event != ELLM_HANDLE_INVALID);

  // poll: short header, then wrong major. Neither may advance the event and
  // neither may touch any completion field.
  {
    ellm_completion completion{};
    completion.header.abi_version = ELLM_ABI_VERSION;
    completion.header.struct_size = short_size;
    completion.completion_state = 0x5a5a5a5au;
    completion.operation_status = 0x5a5a5a5a;
    completion.result = sentinel;
    ellm_poll_desc desc = make_desc<ellm_poll_desc>();
    desc.event = raw_event;
    desc.completion_out = &completion;

    CHECK(api.poll(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(completion.completion_state == 0x5a5a5a5au);
    CHECK(completion.operation_status == 0x5a5a5a5a);
    CHECK(completion.result == sentinel);
    CHECK(completion.header.abi_version == ELLM_ABI_VERSION);
    CHECK(completion.header.struct_size == short_size);

    completion.header.abi_version = wrong_major;
    completion.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_completion));
    CHECK(api.poll(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(completion.completion_state == 0x5a5a5a5au);
    CHECK(completion.result == sentinel);
  }

  // Obtain a terminal completion through the checked core path, so the mock
  // script must still be at its pending step after the rejected raw polls.
  auto event = EventHandle::adopt(domain_of(session), raw_event);
  CHECK(event.has_value());
  if (!event) {
    return;
  }
  EventHandle owner = std::move(event).value();

  ellm_completion completion{};
  bool terminal = false;
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto polled = session.poll(owner, 0);
    CHECK(polled.has_value());
    if (!polled) {
      break;
    }
    completion = polled.value();
    if (completion.completion_state != ELLM_COMPLETION_PENDING) {
      terminal = true;
      break;
    }
  }
  CHECK(terminal);
  CHECK(completion.completion_state == ELLM_COMPLETION_OK);
  CHECK(completion.result != ELLM_HANDLE_INVALID);

  // read_result: short header, then wrong major. The caller's row sentinel and
  // descriptor fields must survive unchanged.
  {
    std::array<ellm_result_item, 2> rows{};
    rows[0].request.slot = 0x11111111u;
    rows[0].processed_count = 0x22222222u;
    rows[1].request.slot = 0x33333333u;
    ellm_result_desc out{};
    out.header.abi_version = ELLM_ABI_VERSION;
    out.header.struct_size = short_size;
    out.model = 0x4444444444444444ULL;
    out.selection_mode = 0x55555555u;
    out.item_count = sentinel;
    out.item_capacity = static_cast<std::uint32_t>(rows.size());
    out.items = rows.data();
    ellm_read_result_desc read = make_desc<ellm_read_result_desc>();
    read.result = completion.result;
    read.items_out = &out;

    CHECK(api.read_result(&read) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(out.header.abi_version == ELLM_ABI_VERSION);
    CHECK(out.header.struct_size == short_size);
    CHECK(out.model == 0x4444444444444444ULL);
    CHECK(out.selection_mode == 0x55555555u);
    CHECK(out.item_count == sentinel);
    CHECK(rows[0].request.slot == 0x11111111u);
    CHECK(rows[0].processed_count == 0x22222222u);
    CHECK(rows[1].request.slot == 0x33333333u);

    out.header.abi_version = wrong_major;
    out.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_result_desc));
    CHECK(api.read_result(&read) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(out.item_count == sentinel);
    CHECK(rows[0].request.slot == 0x11111111u);
  }

  // Release leaf-first: result, event, plan, reservation, destination, source.
  CHECK(domain_of(session)
            ->release(completion.result, HandleKind::result)
            .has_value());
  CHECK(owner.close().has_value());
  CHECK(domain_of(session)->release(plan, HandleKind::plan).has_value());
  CHECK(domain_of(session)
            ->release(reservation, HandleKind::reservation)
            .has_value());
  CHECK(
      domain_of(session)->release(candidate, HandleKind::sequence).has_value());
  CHECK(
      domain_of(session)->release(sequence, HandleKind::sequence).has_value());
}

void run_portable_composition(BackendRegistry &registry) {
  CHECK(registry.all().size() == 2);
  CHECK(registry.find("mock").has_value());
  CHECK(registry.find("cpu_ref").has_value());
  const auto absent = registry.find("mlx");
  CHECK(!absent.has_value());
  if (!absent) {
    CHECK(absent.error().code() == StatusCode::unsupported_capability);
  }
}

void run_driver(const Expectations &expected) {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  run_portable_composition(registry);

  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened = registry.open(expected.id, source,
                              std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  CHECK(session.profile().actual.caps.state_mode == ELLM_STATE_MODE_DENSE);
  CHECK(session.profile().actual.caps.layout_id == ELLM_LAYOUT_DENSE);
  CHECK(session.profile().actual.caps.dtype == ELLM_DTYPE_F32);
  CHECK(session.profile().actual.caps.max_context == 64);
  CHECK(session.profile().actual.exact_batch == 1);
  CHECK(session.profile().actual.exact_query == 0);

  run_abi_output_guards(session);

  const std::shared_ptr<BackendDomain> domain = domain_of(session);
  ellm_handle sequence = create_sequence(session, session.model());
  CHECK(sequence != ELLM_HANDLE_INVALID);

  const std::int32_t canonical[kPromptTokens] = {256, 259, 104, 101,
                                                 108, 108, 111, 257};
  std::array<std::uint32_t, kPromptTokens> positions{};
  for (std::uint32_t index = 0; index < kPromptTokens; ++index) {
    positions[index] = index;
  }

  StepResult first =
      execute_step(session, sequence, 1, 0, canonical, positions);
  CHECK(first.ok);
  CHECK(first.processed == 8);
  CHECK(first.selection_mode == ELLM_SELECTION_LOGITS);
  CHECK(first.logits.size() == kVocabSize);
  if (first.logits.size() == kVocabSize) {
    CHECK(argmax(first.logits) == expected.first_token);
  }
  if (expected.synthetic) {
    // The mock maximum is (last_input_id + 1) % 260; templated_hello ends 257.
    CHECK(first.logits[(257u + 1u) % kVocabSize] == 1.0f);
  }

  // The accepted destination carries the new prefix; the source stays at zero,
  // so it is now obsolete and may be released.
  CHECK(first.destination != ELLM_HANDLE_INVALID);
  CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  sequence = first.destination;

  const std::int32_t decode_token =
      static_cast<std::int32_t>(argmax(first.logits));
  const std::uint32_t decode_position = kPromptTokens;
  StepResult second =
      execute_step(session, sequence, 2, kPromptTokens,
                   std::span<const std::int32_t>(&decode_token, 1),
                   std::span<const std::uint32_t>(&decode_position, 1));
  CHECK(second.ok);
  CHECK(second.processed == 1);
  CHECK(second.selection_mode == ELLM_SELECTION_LOGITS);
  CHECK(second.logits.size() == kVocabSize);
  if (second.logits.size() == kVocabSize) {
    CHECK(argmax(second.logits) == expected.second_token);
  }
  if (expected.synthetic) {
    CHECK(second.logits[(static_cast<std::uint32_t>(decode_token) + 1u) %
                        kVocabSize] == 1.0f);
  }

  CHECK(second.destination != ELLM_HANDLE_INVALID);
  CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  sequence = second.destination;

  // Release the final destination, then confirm only the session's own
  // device/model remain live before the drain fence and the reverse teardown.
  CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  const ellm_telemetry telemetry = query_telemetry(session);
  expect_zero_runtime_handles(telemetry);
  CHECK(telemetry.live_models == 1);
  CHECK(telemetry.live_devices == 1);
  if (!expected.synthetic) {
    CHECK(telemetry.resident_bytes > 0);
  }

  const ellm_backend_api &api = session.domain().api();
  ellm_drain_desc drain = make_desc<ellm_drain_desc>();
  drain.device = session.device();
  drain.timeout_ns = 0;
  CHECK(api.drain(&drain) == ELLM_STATUS_OK);

  CHECK(domain->release(session.model(), HandleKind::model).has_value());
  CHECK(domain->release(session.device(), HandleKind::device).has_value());
}

void run_failure_injection(const Expectations &expected) {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened = registry.open(expected.id, source,
                              std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  const std::shared_ptr<BackendDomain> domain = domain_of(session);
  const ellm_backend_api &api = session.domain().api();

  // After load: a wrong model identity and a missing output pointer are both
  // rejected before any sequence is allocated.
  CHECK(create_sequence(session, session.device()) == ELLM_HANDLE_INVALID);
  {
    ellm_create_sequence_desc desc = make_desc<ellm_create_sequence_desc>();
    desc.model = session.model();
    ellm_profile_row profile = session.profile().actual;
    desc.profile = &profile;
    desc.sequence_out = nullptr;
    CHECK(api.create_sequence(&desc) == ELLM_STATUS_INVALID_ARGUMENT);
  }
  CHECK(query_telemetry(session).live_sequences == 0);

  ellm_handle sequence = create_sequence(session, session.model());
  CHECK(sequence != ELLM_HANDLE_INVALID);

  const std::int32_t tokens[kPromptTokens] = {256, 259, 104, 101,
                                              108, 108, 111, 257};
  std::array<std::uint32_t, kPromptTokens> positions{};
  for (std::uint32_t index = 0; index < kPromptTokens; ++index) {
    positions[index] = index;
  }
  BatchFixture batch =
      make_batch(session.model(), sequence, 1, 0, tokens, positions);
  auto checked = CheckedBatch::from(session, batch.desc);
  CHECK(checked.has_value());

  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
  estimate_desc.model = session.model();
  estimate_desc.batch = &batch.desc;
  estimate_desc.estimate_out = &estimate;
  CHECK(api.estimate(&estimate_desc) == ELLM_STATUS_OK);

  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_reserve_desc reserve_desc = make_desc<ellm_reserve_desc>();
  reserve_desc.model = session.model();
  reserve_desc.batch = &batch.desc;
  reserve_desc.estimate = &estimate;
  reserve_desc.reservation_out = &reservation;
  CHECK(api.reserve(&reserve_desc) == ELLM_STATUS_OK);
  const ellm_handle candidate = create_sequence(session, session.model());
  CHECK(candidate != ELLM_HANDLE_INVALID);

  // After reserve: a batch naming the wrong model and a sequence handle of the
  // wrong kind both fail without allocating a plan; the reservation survives.
  {
    BatchFixture wrong_model =
        make_batch(session.model(), sequence, 1, 0, tokens, positions);
    wrong_model.desc.model = session.device();
    ellm_handle plan = ELLM_HANDLE_INVALID;
    ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
    prepare.model = session.model();
    prepare.reservation = reservation;
    prepare.batch = &wrong_model.desc;
    prepare.epoch = 1;
    prepare.plan_out = &plan;
    CHECK(api.prepare(&prepare) == ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(plan == ELLM_HANDLE_INVALID);
  }
  {
    BatchFixture wrong_sequence =
        make_batch(session.model(), sequence, 1, 0, tokens, positions);
    wrong_sequence.items[0].sequence_state = reservation;
    wrong_sequence.bind(session.model(), ELLM_STATE_MODE_DENSE,
                        ELLM_LAYOUT_DENSE);
    ellm_handle plan = ELLM_HANDLE_INVALID;
    ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
    prepare.model = session.model();
    prepare.reservation = reservation;
    prepare.batch = &wrong_sequence.desc;
    prepare.epoch = 1;
    prepare.plan_out = &plan;
    CHECK(api.prepare(&prepare) == ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(plan == ELLM_HANDLE_INVALID);
  }
  CHECK(query_telemetry(session).live_plans == 0);
  CHECK(query_telemetry(session).live_reservations == 1);

  // Prepare succeeds, then a submit with a missing event pointer is rejected
  // without allocating an event. The plan stays live for release.
  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
  prepare.model = session.model();
  prepare.reservation = reservation;
  prepare.batch = &batch.desc;
  prepare.epoch = 1;
  prepare.plan_out = &plan;
  CHECK(api.prepare(&prepare) == ELLM_STATUS_OK);
  // The plan pins both the reservation and the sequence, so releasing the
  // reservation before the plan retires must fail closed.
  {
    ellm_release_desc release = make_desc<ellm_release_desc>();
    release.handle = reservation;
    release.kind = ELLM_HANDLE_RESERVATION;
    CHECK(api.release(&release) == ELLM_STATUS_RESOURCE_EXHAUSTED);
  }
  CHECK(query_telemetry(session).live_plans == 1);
  CHECK(query_telemetry(session).live_reservations == 1);
  {
    std::uint32_t outcome = ELLM_TX_UNPROVEN;
    ellm_tx_submit_desc submit{};
    submit.base.header.abi_version = ELLM_ABI_VERSION;
    submit.base.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc));
    submit.base.plan = plan;
    submit.base.event_out = nullptr;
    submit.tag = ELLM_TX_SUBMIT;
    submit.reserved = 0;
    submit.candidate = candidate;
    submit.outcome_out = &outcome;
    CHECK(api.submit(reinterpret_cast<const ellm_submit_desc *>(&submit)) ==
          ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(outcome == ELLM_TX_NO_WORK);
  }
  const ellm_telemetry after_submit = query_telemetry(session);
  CHECK(after_submit.live_plans == 1);
  CHECK(after_submit.live_events == 0);

  CHECK(domain->release(plan, HandleKind::plan).has_value());
  CHECK(domain->release(reservation, HandleKind::reservation).has_value());
  CHECK(domain->release(candidate, HandleKind::sequence).has_value());
  CHECK(query_telemetry(session).live_plans == 0);
  CHECK(query_telemetry(session).live_reservations == 0);

  // The rejected prepare/submit proved nothing was consumed: a fresh valid step
  // on the same sequence still emits the expected first token.
  StepResult first = execute_step(session, sequence, 3, 0, tokens, positions);
  CHECK(first.ok);
  CHECK(first.processed == 8);
  if (first.logits.size() == kVocabSize) {
    CHECK(argmax(first.logits) == expected.first_token);
  }

  CHECK(first.destination != ELLM_HANDLE_INVALID);
  CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  sequence = first.destination;
  CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  expect_zero_runtime_handles(query_telemetry(session));
  CHECK(domain->release(session.model(), HandleKind::model).has_value());
  CHECK(domain->release(session.device(), HandleKind::device).has_value());
}

// Reserves, prepares and transactionally submits one step into a fresh private
// destination. The caller owns the returned handles and must close them
// leaf-first.
struct PreparedStep {
  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_handle candidate = ELLM_HANDLE_INVALID;
  ellm_handle event = ELLM_HANDLE_INVALID;
  std::uint32_t outcome = ELLM_TX_UNPROVEN;
  bool accepted = false;
};

[[nodiscard]] PreparedStep prepare_and_submit(BackendSession &session,
                                              const ellm_batch_desc &batch,
                                              std::uint64_t epoch) {
  PreparedStep step;
  const ellm_backend_api &api = session.domain().api();

  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
  estimate_desc.model = session.model();
  estimate_desc.batch = &batch;
  estimate_desc.estimate_out = &estimate;
  CHECK(api.estimate(&estimate_desc) == ELLM_STATUS_OK);

  ellm_reserve_desc reserve_desc = make_desc<ellm_reserve_desc>();
  reserve_desc.model = session.model();
  reserve_desc.batch = &batch;
  reserve_desc.estimate = &estimate;
  reserve_desc.reservation_out = &step.reservation;
  CHECK(api.reserve(&reserve_desc) == ELLM_STATUS_OK);

  ellm_prepare_desc prepare_desc = make_desc<ellm_prepare_desc>();
  prepare_desc.model = session.model();
  prepare_desc.reservation = step.reservation;
  prepare_desc.batch = &batch;
  prepare_desc.epoch = epoch;
  prepare_desc.plan_out = &step.plan;
  CHECK(api.prepare(&prepare_desc) == ELLM_STATUS_OK);

  step.candidate = create_sequence(session, session.model());
  CHECK(step.candidate != ELLM_HANDLE_INVALID);

  ellm_tx_submit_desc tx{};
  tx.base.header.abi_version = ELLM_ABI_VERSION;
  tx.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc));
  tx.base.plan = step.plan;
  tx.base.event_out = &step.event;
  tx.tag = ELLM_TX_SUBMIT;
  tx.reserved = 0;
  tx.candidate = step.candidate;
  tx.outcome_out = &step.outcome;
  const ellm_status status =
      api.submit(reinterpret_cast<const ellm_submit_desc *>(&tx));
  step.accepted = status == ELLM_STATUS_OK &&
                  step.outcome == ELLM_TX_ACCEPTED &&
                  step.event != ELLM_HANDLE_INVALID;
  CHECK(step.accepted);
  return step;
}

void close_prepared(const std::shared_ptr<BackendDomain> &domain,
                    PreparedStep &step) {
  CHECK(domain->release(step.plan, HandleKind::plan).has_value());
  CHECK(domain->release(step.reservation, HandleKind::reservation).has_value());
}

// Mock-only protocol cases: no-emission, pending-then-terminal, a terminal
// error and stable repeated terminal polls.
void run_mock_cases() {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened =
      registry.open("mock", source, std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  const std::shared_ptr<BackendDomain> domain = domain_of(session);
  ellm_handle sequence = create_sequence(session, session.model());
  CHECK(sequence != ELLM_HANDLE_INVALID);

  const std::int32_t tokens[kPromptTokens] = {256, 259, 104, 101,
                                              108, 108, 111, 257};
  std::array<std::uint32_t, kPromptTokens> positions{};
  for (std::uint32_t index = 0; index < kPromptTokens; ++index) {
    positions[index] = index;
  }

  // No emission: a successful step with NONE selection.
  {
    BatchFixture batch = make_batch(session.model(), sequence, 1, 0, tokens,
                                    positions, ELLM_EMIT_NONE);
    auto checked = CheckedBatch::from(session, batch.desc);
    CHECK(checked.has_value());
    PreparedStep step = prepare_and_submit(session, batch.desc, 1);
    if (step.accepted) {
      auto event = EventHandle::adopt(domain, step.event);
      CHECK(event.has_value());
      if (event) {
        auto polled = session.poll(event.value(), 0);
        CHECK(polled.has_value());
        if (polled) {
          CHECK(polled.value().completion_state == ELLM_COMPLETION_PENDING);
          auto terminal = session.poll(event.value(), 0);
          CHECK(terminal.has_value());
          if (terminal) {
            CHECK(terminal.value().completion_state == ELLM_COMPLETION_OK);
            auto adopted =
                session.adopt_result(event.value(), terminal.value());
            CHECK(adopted.has_value());
            if (adopted) {
              ResultHandle result = std::move(adopted).value();
              auto read = session.read_result(result, checked.value());
              CHECK(read.has_value());
              if (read) {
                CHECK(read.value().items().size() == 1);
                const ExecutionResult::Item &item = read.value().items()[0];
                CHECK(item.processed_count == kPromptTokens);
                CHECK(item.state_disposition == ELLM_STATE_REPLACED);
                CHECK(item.selection_mode == ELLM_SELECTION_NONE);
                CHECK(item.logits.empty());
                CHECK(item.token == -1);
              }
              CHECK(result.close().has_value());
            }
          }
        }
        CHECK(event.value().close().has_value());
      }
      close_prepared(domain, step);
      // Carry the destination forward; the source stayed at its old prefix.
      CHECK(domain->release(sequence, HandleKind::sequence).has_value());
      sequence = step.candidate;
    }
  }

  // Repeated terminal polls preserve the same result handle.
  {
    BatchFixture batch =
        make_batch(session.model(), sequence, 2, kPromptTokens,
                   std::span<const std::int32_t>(tokens).subspan(0, 1),
                   std::span<const std::uint32_t>(positions).subspan(0, 1));
    auto checked = CheckedBatch::from(session, batch.desc);
    CHECK(checked.has_value());
    PreparedStep step = prepare_and_submit(session, batch.desc, 2);
    if (step.accepted) {
      auto event = EventHandle::adopt(domain, step.event);
      CHECK(event.has_value());
      if (event) {
        auto pending = session.poll(event.value(), 0);
        CHECK(pending.has_value());
        if (pending) {
          CHECK(pending.value().completion_state == ELLM_COMPLETION_PENDING);
        }
        auto first = session.poll(event.value(), 0);
        auto second = session.poll(event.value(), 0);
        CHECK(first.has_value());
        CHECK(second.has_value());
        if (first && second) {
          CHECK(first.value().completion_state == ELLM_COMPLETION_OK);
          CHECK(second.value().completion_state == ELLM_COMPLETION_OK);
          CHECK(first.value().result == second.value().result);
          CHECK(first.value().result != ELLM_HANDLE_INVALID);
          auto adopted = session.adopt_result(event.value(), first.value());
          CHECK(adopted.has_value());
          if (adopted) {
            ResultHandle result = std::move(adopted).value();
            CHECK(result.close().has_value());
          }
        }
        CHECK(event.value().close().has_value());
      }
      close_prepared(domain, step);
      CHECK(domain->release(sequence, HandleKind::sequence).has_value());
      sequence = step.candidate;
    }
  }

  // Terminal error: an out-of-vocabulary token is accepted, then reported as a
  // terminal error with no result. State is unchanged, so a valid step still
  // runs afterwards.
  {
    const std::int32_t bad_token = 300;
    BatchFixture batch =
        make_batch(session.model(), sequence, 3, kPromptTokens + 1,
                   std::span<const std::int32_t>(&bad_token, 1),
                   std::span<const std::uint32_t>(positions).subspan(0, 1));
    auto checked = CheckedBatch::from(session, batch.desc);
    CHECK(checked.has_value());
    PreparedStep step = prepare_and_submit(session, batch.desc, 3);
    if (step.accepted) {
      auto event = EventHandle::adopt(domain, step.event);
      CHECK(event.has_value());
      if (event) {
        ellm_completion completion{};
        bool terminal = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
          auto polled = session.poll(event.value(), 0);
          CHECK(polled.has_value());
          if (!polled) {
            break;
          }
          completion = polled.value();
          if (completion.completion_state != ELLM_COMPLETION_PENDING) {
            terminal = true;
            break;
          }
        }
        CHECK(terminal);
        CHECK(completion.completion_state == ELLM_COMPLETION_ERROR);
        CHECK(completion.operation_status == ELLM_STATUS_INVALID_ARGUMENT);
        auto adopted = session.adopt_result(event.value(), completion);
        CHECK(!adopted.has_value());
        if (!adopted) {
          CHECK(adopted.error().code() == StatusCode::invalid_argument);
        }
        CHECK(event.value().close().has_value());
      }
      close_prepared(domain, step);
      // The terminal error proves no state change, so the empty destination is
      // discarded and the source still holds the accepted prefix.
      CHECK(domain->release(step.candidate, HandleKind::sequence).has_value());
      CHECK(query_telemetry(session).live_results == 0);
    }

    const std::int32_t decode = 258;
    std::uint32_t position = kPromptTokens + 1;
    StepResult valid =
        execute_step(session, sequence, 4, kPromptTokens + 1,
                     std::span<const std::int32_t>(&decode, 1),
                     std::span<const std::uint32_t>(&position, 1));
    CHECK(valid.ok);
    CHECK(valid.processed == 1);
    if (valid.ok) {
      CHECK(domain->release(sequence, HandleKind::sequence).has_value());
      sequence = valid.destination;
    }
  }

  CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  expect_zero_runtime_handles(query_telemetry(session));
  CHECK(domain->release(session.model(), HandleKind::model).has_value());
  CHECK(domain->release(session.device(), HandleKind::device).has_value());
}

// A terminal error carries no result, so only the event release can reclaim
// its transfer record. More than 1024 sequential errors must not exhaust the
// session, and a successful step must still run afterwards.
void run_transfer_reclamation() {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened =
      registry.open("mock", source, std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  const std::shared_ptr<BackendDomain> domain = domain_of(session);

  const std::int32_t bad_token = 300; // outside the 260-token vocabulary
  const std::uint32_t zero_position = 0;
  for (int step = 0; step < 1025; ++step) {
    const ellm_handle sequence = create_sequence(session, session.model());
    CHECK(sequence != ELLM_HANDLE_INVALID);
    if (sequence == ELLM_HANDLE_INVALID) {
      return;
    }
    BatchFixture batch = make_batch(
        session.model(), sequence, static_cast<std::uint64_t>(step + 1), 0,
        std::span<const std::int32_t>(&bad_token, 1),
        std::span<const std::uint32_t>(&zero_position, 1));

    PreparedStep prepared = prepare_and_submit(
        session, batch.desc, static_cast<std::uint64_t>(step + 1));
    if (!prepared.accepted) {
      return;
    }
    auto event = EventHandle::adopt(domain, prepared.event);
    CHECK(event.has_value());
    if (!event) {
      return;
    }
    {
      EventHandle owner = std::move(event).value();
      ellm_completion completion{};
      bool terminal = false;
      for (int attempt = 0; attempt < 8; ++attempt) {
        auto polled = session.poll(owner, 0);
        CHECK(polled.has_value());
        if (!polled) {
          return;
        }
        completion = polled.value();
        if (completion.completion_state != ELLM_COMPLETION_PENDING) {
          terminal = true;
          break;
        }
      }
      CHECK(terminal);
      CHECK(completion.completion_state == ELLM_COMPLETION_ERROR);
      auto adopted = session.adopt_result(owner, completion);
      CHECK(!adopted.has_value());
    }

    close_prepared(domain, prepared);
    CHECK(
        domain->release(prepared.candidate, HandleKind::sequence).has_value());
    CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  }

  // A successful step proves the transfer table was reclaimed, not exhausted.
  ellm_handle sequence = create_sequence(session, session.model());
  CHECK(sequence != ELLM_HANDLE_INVALID);
  if (sequence == ELLM_HANDLE_INVALID) {
    return;
  }
  const std::int32_t decode = 258;
  StepResult valid = execute_step(
      session, sequence, 2000, 0, std::span<const std::int32_t>(&decode, 1),
      std::span<const std::uint32_t>(&zero_position, 1));
  CHECK(valid.ok);
  CHECK(valid.processed == 1);
  if (valid.ok) {
    CHECK(domain->release(sequence, HandleKind::sequence).has_value());
    sequence = valid.destination;
  }
  CHECK(domain->release(sequence, HandleKind::sequence).has_value());
  expect_zero_runtime_handles(query_telemetry(session));
  CHECK(domain->release(session.model(), HandleKind::model).has_value());
  CHECK(domain->release(session.device(), HandleKind::device).has_value());
}

} // namespace

int main(int argc, char **argv) {
  const std::string id = argc > 1 ? argv[1] : "";
  Expectations expected;
  if (id == "cpu_ref") {
    expected = Expectations{"cpu_ref", 173, 93, false};
  } else if (id == "mock") {
    expected = Expectations{"mock", 258, 259, true};
  } else {
    std::fprintf(stderr, "usage: %s <cpu_ref|mock>\n", argv[0]);
    return 2;
  }

  run_driver(expected);
  run_failure_injection(expected);
  if (expected.synthetic) {
    run_mock_cases();
    run_transfer_reclamation();
  }

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}
