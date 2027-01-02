# Embedded engine API

The portable package exports one link target, `EdgeLLM::core`, with the public
headers `edgellm/engine.hpp`, `edgellm/sampling.hpp`, `edgellm/types.hpp`,
`edgellm/version.hpp` and `edgellm/backend/abi.h`. A downstream project needs
no manual include or library flags:

```cmake
cmake_minimum_required(VERSION 3.25)
project(embedded_consumer LANGUAGES CXX)
find_package(EdgeLLM CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE EdgeLLM::core)
```

## Lifecycle

An engine is created with one validated configuration and later binds one
verified local model:

```cpp
auto config = edgellm::EngineConfig::from("cpu_ref", budget_bytes);
auto engine = edgellm::Engine::create(std::move(config).value());

auto model = edgellm::ModelConfig::from(root, edgellm::KvPrecision::fp32);
auto binding = engine->load_model(std::move(model).value());
```

The lifecycle is `unloaded -> loaded -> closing -> drained`.

- `Engine::create` resolves the explicit built-in backend ID and returns an
  unloaded engine. There is no fallback to another backend.
- `load_model` resolves the read-only snapshot by content, sizes the engine
  limits from the verified vocabulary and context, and binds the model to the
  single owner, device worker and memory ledger. The model root is never
  modified and no manifest or weight copy is written.
- `ModelHandle` is a read-only description of that single binding
  (`backend_id()`, `lock_id()`, `kv()`, `max_context()`, `max_query()`,
  `max_batch()`). It owns its strings and carries no device handle or release
  obligation.
- `submit` accepts a `RequestSpec` (moved), `poll` observes `TokenEvent` or one
  `TerminalEvent`, and `cancel` requests cancellation by `RequestId`.
- `shutdown` closes admission, drains outstanding work and releases every
  lease. A timed-out shutdown retains all live handles and charges; retry it
  after the blocking condition clears.

## Threading contract

Serialize setup on the caller. Do not call `create`, `load_model` or
`shutdown` concurrently with each other or with request operations. After
`load_model` succeeds the engine may be shared: `submit` and `cancel` are safe
from any thread, and each `RequestHandle` has exactly one consumer. A
`RequestHandle` is move-only; dropping a live handle detaches its reader and
signals cancellation, while the engine keeps the submitted device lease until
a real completion fence. A further `poll` on an exhausted stream is rejected
with `invalid_argument` rather than replaying the terminal.

## Typed errors

| Status | When |
|---|---|
| `invalid_argument` | Empty or NUL-embedded configuration input, zero budget, submit before load, a second `load_model`, an out-of-order load after shutdown, negative/out-of-vocabulary token IDs, malformed request limits. |
| `unsupported_capability` | Unknown backend ID, a model/precision/backend tuple the backend does not negotiate, or a negotiation that does not match the verified model. |
| `resource_exhausted` | The application byte grant cannot hold the host baseline, model weights and staging peak; the load is rejected before any weight payload is read. |
| `io_error` | The model root is missing or unreadable. |
| `timeout` | A poll interval elapsed without an event, or shutdown did not finish within its timeout (retryable once the fence completes). |

A failed `load_model` leaves the engine unloaded and retryable. Unknown
backends fail at `Engine::create`; unsupported tuples and insufficient grants
fail at `load_model` with zero dispatch.

## Limits

`load_model` sizes the engine for batch 1 with one slot and one ingress entry:

- context, maximum prompt tokens, maximum new tokens and mailbox token count
  equal the verified model context with a separate terminal cell;
- prompt and ingress byte limits are `context * sizeof(TokenId)`;
- `submit` rejects a prompt plus output cap that would exceed the context.

The binding's `max_context()`, `max_query()` and `max_batch()` report the
profile negotiated between the device and model rows; the device ceiling is
never reported as a model context claim.

## Building and running the examples

The installed package is relocatable. From a relocated prefix `P`:

```sh
cmake -S tests/fixtures/consumer -B /tmp/consumer-build \
  -DCMAKE_PREFIX_PATH="$P"
cmake --build /tmp/consumer-build
/tmp/consumer-build/consumer /path/to/tiny-gqa

cmake -S examples/embedded -B /tmp/embedded-example-build \
  -DCMAKE_PREFIX_PATH="$P"
cmake --build /tmp/embedded-example-build
/tmp/embedded-example-build/embedded_example --model /path/to/tiny-gqa
/tmp/embedded-example-build/embedded_example --model /path/to/tiny-gqa --cancel
```

For the checked-in tiny fixture, both the consumer and the example print
`tokens=153,237` with positions `3,4` and one `max_tokens` terminal; the
example's `--cancel` mode requests cancellation by request ID and requires one
`cancelled` terminal within a bounded deadline before the checked drain. The
consumer and example include only the installed public headers and link only
`EdgeLLM::core`; the package metadata contains no producer paths, MLX, Python
or agent-host dependencies.
