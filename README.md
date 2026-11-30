# EdgeLLM

EdgeLLM is a planned ARM64-first C++20 runtime for autoregressive text generation
on edge devices. It targets interactive local inference with a configurable
memory budget, concurrent sessions, and reuse of shared prompt prefixes.

## Project status

The repository is design-first and contains the architecture RFC and M0–M7
implementation plans. M0.01 now provides the first runnable slice: a portable
C++20 core, a mock backend, an installed `edgellm` CLI, a strict C11 ABI
conformance check, and a conditional native MLX smoke test. Model loading,
scheduling, KV state, and the frozen backend ABI are not implemented yet.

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

The dense release follows **M0 → M1 → M2 → M3 → M5 → M6 → M7**. M4 covers
physical paged KV and radix prefix reuse and has separate qualification gates.

## License

[Apache License 2.0](LICENSE)
