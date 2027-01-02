<h1 align="center">
  <img src="docs/assets/edgellm-wide.png" alt="EdgeLLM" width="480">
</h1>

<p align="center">
  <a href="https://github.com/skg7on/EdgeLLM/actions/workflows/linux-arm64-ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/skg7on/EdgeLLM/linux-arm64-ci.yml?branch=main&amp;label=Linux%20ARM64%20CI" alt="Linux ARM64 CI on main"></a>
  <a href="https://github.com/skg7on/EdgeLLM/tree/5accef12537c648deeb4d93a7e952cfe54312503"><img src="https://img.shields.io/badge/line%20coverage-75.4%25%20%40%205accef1-green" alt="C++ line coverage at 5accef1 was 75.4%" title="macOS ARM64 Debug · 7,591 of 10,072 lines in apps, backends, include and src"></a>
  <a href="https://skg7on.github.io/EdgeLLM/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-blue" alt="EdgeLLM documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache License 2.0"></a>
</p>

EdgeLLM is an ARM64-first C++20 runtime in development for local text generation
on edge devices. It targets interactive inference with a configurable memory
budget, concurrent sessions, and reuse of shared prompt prefixes.

## Try the CLI

The installed `edgellm generate` command runs the checked-in `tiny-gqa` fixture
on the CPU reference decoder. It needs no model download or Python at runtime.
On Apple silicon with MLX enabled, the same command also accepts the verified
Qwen2.5-1.5B-Instruct and Qwen3-4B snapshots directly (see below).
Follow the [build prerequisites](docs/building.md#prerequisites) and run these
commands from the repository root. On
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
On the `tiny-gqa` CPU reference path, some sampled byte sequences can produce
invalid UTF-8; use token IDs when you need to preserve the exact output. The
native Qwen paths stream the locked detokenizer bytes and finalize incomplete
trailing UTF-8 with U+FFFD.

## Native inference status

On Apple silicon with MLX enabled, the installed `edgellm generate` command
accepts the locked Qwen2.5-1.5B-Instruct and Qwen3-4B snapshots unchanged,
resolving each read-only snapshot by verified content and rendering the pinned
chat template offline in C++. MLX-disabled builds reject those recipes. For
Python tests and reference benchmarks, [set up MLX-LM in the repository's
`.venv/`](docs/building.md#mlx-lm-tests-and-benchmarks).

| Path | Evidence on Apple M5 |
| --- | --- |
| Qwen2.5-1.5B-Instruct, FP16 KV | **PASS** — installed `edgellm generate` streams text with the pinned template/tokenizer, exact 256-ID / 1162-byte reference output and a single request ledger ([M1.09](artifacts/M1/M1.09/README.md)). |
| Qwen3-4B, BF16 KV | **PASS** — installed `edgellm generate` streams text with BF16 KV, both thinking templates (default off), exact 256-ID / 1266-byte reference output and an independent single request ledger ([M1.10](artifacts/M1/M1.10/README.md)). The historical M1.07 near-tie was a benchmark prefill chunk-boundary mismatch ([divergence.json](artifacts/M1/M1.10/divergence.json)). |

The [native CLI acceptance commands](docs/implementation/detailed/M1-native-inference.md#native-cli-acceptance)
use the original snapshot directories with no extra manifest. Qwen3-8B
remains unsupported. [M2.06](https://github.com/skg7on/EdgeLLM/issues/23) will
verify the same installed command through the engine. See the
[support matrix](docs/model-support.md#native-cli-support) for the locked
profiles.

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
| Reproduce and minimize engine lifecycle failures | [Deterministic trace replay](docs/manual/developer/trace-replay.rst) |
| User manual and developer guide (rendered site) | [EdgeLLM documentation](https://skg7on.github.io/EdgeLLM/) |
| Manual sources (reStructuredText) | [docs/manual](docs/manual/index.rst) |

The embedded release follows **M0 → M1 → M2 → batch-1 M5 → M7**. Local serving
adds M3 and concurrent qualification. Paged serving adds M4 and its own device
and prefix-reuse evidence. The public backend SDK qualifies independently of the
embedding API. [Release profiles](docs/design/draft/02-detailed-architecture.md#148-product-profiles-and-operating-envelope)

## License

[Apache License 2.0](LICENSE)
