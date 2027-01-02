# ADR 0007 — Native Qwen text generation from local checkpoints

- **Status** Proposed
- **Date** 2026-12-13
- **Work packages** M1.09, M1.10, M2.06, M7.01 and M7.05

## Context

The installed CLI reads `<model>/manifest.json` and accepts the tiny fixture.
The pinned Qwen snapshots instead contain upstream config, weights and
tokenizer files. The [MLX tool](../../artifacts/M1/M1.07/native-generate-dense-parity.md)
accepts a separate manifest and token IDs. Its results establish neither
prompt handling nor the installed command. Qwen3-4B also has a reproducible
[BF16 decode discrepancy](../../artifacts/M1/M1.07/README.md).

## Decision

Give the existing `edgellm generate` command one local model root. A user
can point it at the unchanged, read-only snapshot, even after renaming the
directory or moving the installation. No conversion, copied manifest,
network access, Python interpreter or source checkout is required.

### Resolve a pinned recipe

Build a small read-only registry into the native distribution from the
[Qwen2.5](../../fixtures/manifests/qwen2.5-1.5b-instruct.json) and
[Qwen3](../../fixtures/manifests/qwen3-4b.json) locks. Keep weights and
tokenizer files external. Match bounded config bytes by their recorded file
hash, then validate the selected recipe, index, shard identities and tensor
inventory against that lock. Check sizes before allocation and hash the
bytes consumed. A path or architecture name alone cannot select weights.
Preserve the verified tiny fixture layout. A conflicting local manifest,
ambiguous match or altered artifact fails before execution. Never rewrite
the snapshot or run code supplied by it.

Both upstream configs declare `bfloat16`. Check the packed tensor headers
against each quantization lock. The Qwen2.5 scale and affine bias tensors
are FP16 and the Qwen3 tensors are BF16. Independently verify the negotiated
KV dtype on the materialized cache roots for each model.

### Keep text processing outside the engine

The CLI owns an offline C++ adapter for the pinned normalization, added
tokens, byte-level BPE and chat template. For a prompt, render one user
message with the locked system policy and assistant generation prefix.
Qwen3 defaults to `enable_thinking=false`. Verify both template variants
against the oracle before exposing a second mode. Do not evaluate arbitrary
templates. Check the tokenizer and template digests before accepting text.
Plain `--tokens` without text output or string stops bypasses this adapter.

The engine accepts owned token IDs. Only the Apple backend owns MLX arrays,
prefill, decode and physical KV. The CLI converts emitted IDs to bounded
UTF-8 chunks, holds split characters and stop prefixes, suppresses EOS
text and sends statistics and errors to stderr. Token history retains
the terminal ID. Keep the [cursor and fence](0004-execution-ownership.md)
and [budget](0005-memory-and-capabilities.md) contracts across both models.

### Qualify each model independently

M1.09 establishes the Qwen2.5 FP16 direct result. M1.10 reuses the adapter
contract and qualifies Qwen3-4B with its own BF16 reference. M2.06 moves
the same command behind the engine and repeats both comparisons. Ship one
execution route per qualified model. The direct driver remains a test
control after the transition. A missing profile returns a typed error
without switching models, backends or precision.

## Consequences

Changing a checkpoint or chat template requires a new lock, registry build
and qualification. A package must carry the registry and approved native
tokenizer dependencies through relocation. Linux ARM64 retains CPU/mock
coverage with MLX disabled. Only measured Mac rows can establish native
Qwen support. See the [release contract](../design/draft/02-detailed-architecture.md#148-product-profiles-and-operating-envelope).


## M2.06 installed engine route

The installed CLI now sends the verified Qwen prompt IDs through the public
engine worker and ledger instead of the direct driver. The direct driver and
its profile/weight validation module (`backends/mlx/model/qwen_profile`) remain
compiled only for the M1 controls and tests. Qwen bindings retain the sampled
EOS ID in history and publish it once through the token-then-terminal path;
the renderer hides its text and stop-enabled streams finalize pending bytes
before settling. Installed qualification (`T-M2-06.qwen25`/`qwen3`) requires
the unchanged snapshot roots and compares prompt/generated counts, rendered
UTF-8 bytes, one terminal and the engine execution receipt against the M1
controls and locked oracle.
