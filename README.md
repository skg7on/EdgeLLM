# EdgeLLM

EdgeLLM is an ARM64-first C++20 runtime in development for local text generation
on edge devices. It targets interactive inference with a configurable memory
budget, concurrent sessions, and reuse of shared prompt prefixes.

## Try the CLI

The installed `edgellm generate` command runs the checked-in `tiny-gqa` fixture
on the CPU reference decoder. It needs no model download or Python at runtime.
On Apple silicon, follow the [build prerequisites](docs/building.md#prerequisites)
and run these commands from the repository root. On
[Ubuntu x86_64](docs/building.md#ubuntu-x86_64), replace `macos-arm64-debug`
with `linux-x86_64-debug` in all three commands.

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
./build/macos-arm64-debug/edgellm generate --model fixtures/tiny-gqa \
  --tokens '[1,2,3]' --max-new-tokens 2 --greedy
```

This prints `153` and `237` on separate lines. Statistics go to stderr.
The fixture also supports [text input and output](docs/building.md#generate-command).
Some sampled byte sequences can produce invalid UTF-8. Use token IDs when you
need to preserve the exact output.

## Native inference status

The MLX tests and benchmark run separately from the installed CLI, which
currently accepts only the `tiny-gqa` recipe. For Python tests and reference
benchmarks, [set up MLX-LM in the repository's `.venv/`](docs/building.md#mlx-lm-tests-and-benchmarks).

| Path | Evidence on Apple M5 |
| --- | --- |
| Qwen2.5-1.5B-Instruct, FP16 KV | [Native token-ID generation](artifacts/M1/M1.07/native-generate-dense-parity.md) runs through a separate MLX executable. |
| Qwen3-4B, BF16 KV | The synthetic fixture passes. Real prefill matches, but greedy decode diverges at a near-tie. |

[Native text generation](docs/model-support.md#planned-native-cli-support) is
planned in [M1.09](https://github.com/skg7on/EdgeLLM/issues/92) for Qwen2.5
and [M1.10](https://github.com/skg7on/EdgeLLM/issues/93) for Qwen3-4B.
[M2.06](https://github.com/skg7on/EdgeLLM/issues/23) will verify the same
installed command through the engine.

The [M1.07 batch-1 comparison](artifacts/M1/M1.07/README.md) reports
Qwen2.5 throughput ratios of **0.800 for prefill** and **0.645 for decode**
against MLX-LM. Both miss the 0.90 target and carry forward to M5.

## Planned runtime

- Apple M5 and M5 Pro are the first targets, using native MLX C++. MLX-LM
  serves as the offline reference for correctness and performance comparisons.
- Qwen2.5-1.5B-Instruct is the first model target. The initial scope is one
  device and one dense decoder-only model with grouped-query attention, 4-bit
  affine weights, and an FP16 or BF16 key-value (KV) cache. The target is 1–8
  active sequences with 2K–16K-token contexts as the memory budget allows.
- The portable core will manage request scheduling, memory admission, and
  logical KV state. Backends will own device allocations and execution behind a
  versioned C ABI. Later targets include Linux ARM64 with vendor NPUs.

## Design and roadmap

| Topic | Document |
| --- | --- |
| Runtime goals, component boundaries, and backend strategy | [Architecture concept](docs/design/draft/01-architecture-concept.md) |
| State ownership, memory accounting, execution, and backend ABI | [Architecture RFC 0.3, §14](docs/design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) |
| Milestone dependencies and acceptance gates | [Implementation roadmap](docs/design/draft/03-implementation-roadmap.md) |
| Detailed work packages, fixtures, and evidence requirements | [M0–M7 implementation plans](docs/implementation/detailed/README.md) |

The embedded release follows **M0 → M1 → M2 → batch-1 M5 → M7**. Local serving
adds M3 and concurrent qualification. Paged serving adds M4 and its own device
and prefix-reuse evidence. The public backend SDK qualifies independently of the
embedding API. [Release profiles](docs/design/draft/02-detailed-architecture.md#148-product-profiles-and-operating-envelope)

## License

[Apache License 2.0](LICENSE)
