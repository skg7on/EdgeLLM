# EdgeLLM

EdgeLLM is a planned ARM64-first C++20 runtime for autoregressive text generation
on edge devices. It targets interactive local inference with a configurable
memory budget, concurrent sessions, and reuse of shared prompt prefixes.

## Project status

M0 feasibility is recorded. The repository includes checkpoint validation, a
tiny CPU oracle, native MLX forward and packed-projection trace evidence, and
tested single-request dense KV and cursor primitives. The installed
`edgellm` CLI provides self-test and version commands. M1.06–07 cover the next
checkpoint: atomic KV commit and qualified native generation on the pinned real
Qwen2.5 checkpoint. [M1 plan](docs/implementation/detailed/M1-native-inference.md)

[Build and test the bootstrap](docs/building.md) ·
[M0 feasibility plan](docs/implementation/detailed/M0-feasibility.md)

## Planned runtime

- Apple M5 and M5 Pro are the first targets, using native MLX C++. MLX-LM will
  serve as the reference for correctness and performance comparisons.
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
| State ownership, memory accounting, execution, and backend ABI | [Architecture RFC 0.2 contracts](docs/design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) |
| Milestone dependencies and acceptance gates | [Implementation roadmap](docs/design/draft/03-implementation-roadmap.md) |
| Detailed work packages, fixtures, and evidence requirements | [M0–M7 implementation plans](docs/implementation/detailed/README.md) |

The embedded release follows **M0 → M1 → M2 → batch-1 M5 → M7**. Local serving
adds M3 and concurrent qualification. Paged serving adds M4 and its own device
and prefix-reuse evidence. The public backend SDK qualifies independently of the
embedding API. [Release profiles](docs/design/draft/02-detailed-architecture.md#148-product-profiles-and-operating-envelope)

## License

[Apache License 2.0](LICENSE)
