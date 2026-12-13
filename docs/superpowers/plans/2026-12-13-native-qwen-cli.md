# Native Qwen CLI implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track each step with its checkbox.

**Goal** Run the [two native CLI acceptance commands](../../implementation/detailed/M1-native-inference.md#native-cli-acceptance) against the original external snapshots without Python or a copied manifest.

**Architecture** Resolve one immutable local recipe. The CLI owns the tokenizer, template and renderer. M1 verifies direct C++ inference on MLX. M2.06 replaces the direct caller with the engine and retains the direct result as a test control.

**Tech stack** C++20, CMake/CTest, Apple silicon, MLX 0.30.5 and the locked offline MLX-LM 0.30.6 oracle.

**Spec** [FR-07 and §14.8](../../design/draft/02-detailed-architecture.md#148-product-profiles-and-operating-envelope) · [ADR 0007](../../adr/0007-native-qwen-text.md) · [M1.09](https://github.com/skg7on/EdgeLLM/issues/92) · [M1.10](https://github.com/skg7on/EdgeLLM/issues/93) · [M2.06](https://github.com/skg7on/EdgeLLM/issues/23)

## Model-specific implementation plans

- [M1.09 · Qwen2.5 text generation](2026-12-13-m1-09-native-qwen25-text-generation.md) expands Tasks 1–3 for [#92](https://github.com/skg7on/EdgeLLM/issues/92) and defines the shared CLI and test interfaces.
- [M1.10 · Qwen3-4B inference and text generation](2026-12-13-m1-10-native-qwen3-4b-inference.md) expands Tasks 2 and 4 for [#93](https://github.com/skg7on/EdgeLLM/issues/93). Start the BF16 reproduction in parallel and reuse the M1.09 interfaces for installation.

## Global constraints

- One device, one model, batch 1. Keep packed affine 4-bit group-64 weights. Qwen2.5-1.5B-Instruct uses FP16 KV and Qwen3-4B uses BF16 KV. Keep the [locks](../../model-support.md#qwen25-15b-instruct-and-qwen3-4b) and tolerances fixed.
- Apply [ADR 0004](../../adr/0004-execution-ownership.md) and [ADR 0005](../../adr/0005-memory-and-capabilities.md). Keep MLX private to Apple targets. Preserve the Linux CPU/mock build.
- Use the [locked Python environment](../../building.md#mlx-lm-tests-and-benchmarks) for offline oracle preparation only. Freeze project-authored inputs, rendered prompt bytes, IDs, reference outputs, finish reasons and comparison digests before changing generation. Keep snapshots and raw user data out of Git.
- These are future tests. Require every named case on the target. Missing checkpoints, hardware or skipped cases leave the affected row `NOT_RUN`. Record the actual candidate commit, lock hashes, target, command and failure or passing result under the owning work package.

## Review focus

| Failure to reproduce | Expected result | Task |
|---|---|---|
| Snapshot renamed or read-only | Same model identity without writes | 1 |
| Correct weights but altered template | Reject text before execution, plain IDs still work | 2 |
| A stop prefix splits a multibyte character | No partial UTF-8 or stop leakage | 2 |
| BF16 top candidates tie after matching prefill | Replay the first mismatch and require exact greedy IDs | 4 |
| An installed command silently invokes the direct helper | Reject the engine result even when IDs match | 5 |

---

## Verification loop

Set `QWEN25_MODEL_ROOT` and `QWEN3_MODEL_ROOT` to absolute snapshot paths outside the worktree. Prepare a debug tree and use an exact filter. Register tests before the red run. Check the inventory as well as the exit code.

```sh
cmake --preset macos-arm64-debug -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
check_qwen_case() {
  cmake --build --preset macos-arm64-debug &&
    ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R "^$1$"
}
```

### Task 1 — Resolve unchanged snapshots (M1.09)

**Files** Add `src/model/local_recipe.{hpp,cpp}` and `tests/unit/local_recipe.cpp`. Update `cmake/PortableTargets.cmake`, `cmake/tests/Portable.cmake` and `apps/cli/main.cpp`.

**Interface** `resolve_local_recipe(const ModelRoot&, const Limits&) -> Result<LocalRecipe>` returns the verified model spec, weight inventory and expected text identities. Reuse M1.02 for checkpoint validation.

- [ ] Register `T-M1-09.resolve`. Test a renamed, read-only root with a trailing slash, a missing shard, swapped config, bad hash, escaping path, contradictory manifest and the tiny layout.
- [ ] Run `check_qwen_case 'T-M1-09[.]resolve'`. Reproduce the unconditional manifest lookup.
- [ ] Generate the embedded lock table from the two checked-in manifests with rebuild dependencies. Parse bounded input, match the recorded config file hash and verify the chosen inventory before weight allocation. Keep tokenizer I/O lazy.
- [ ] Rerun the filter. Verify typed rejection with zero forward calls on invalid roots. Commit the resolver and tests.

### Task 2 — Verify both text recipes (M1.09 and M1.10)

**Files** Extend `src/tokenizer/{adapter,stream_decoder}.cpp`, add `src/tokenizer/qwen.{hpp,cpp}` and `tests/golden/qwen_tokenizer.cpp`. Register in `cmake/tests/Portable.cmake`.

**Interface** `load_qwen_tokenizer(const ModelRoot&, const LocalRecipe&) -> Result<QwenTokenizer>`. Provide `encode_user(std::string_view, bool thinking) -> Result<std::vector<TokenId>>` and `decode_piece(TokenId) -> Result<std::string>` for the existing `StreamDecoder`.

- [ ] Register each model's tokenizer case. Freeze oracle vectors for NFC equivalents, whitespace, CJK, emoji, added tokens, special literals, malformed input and both Qwen3 thinking settings. Cover a split stop, incomplete final bytes and a modified template.
- [ ] Run `check_qwen_case 'T-M1-(09|10)[.]tokenizer'`. Capture the first mismatch with the tiny byte tokenizer.
- [ ] Implement the exact pinned BPE and template semantics. Pin and license-check any native dependency. Use the generation prefix without an extra BOS, default Qwen3 thinking off and suppress EOS in text. Preserve raw emitted IDs. Require the text lock for prompt, string stops or rendered output.
- [ ] Rerun both cases and `T-M1-06.tokenizer`. Compare prompt bytes, token sequences and streamed output byte for byte. Commit shared support with the Qwen2.5 vectors first and the Qwen3 vectors separately.

### Task 3 — Verify the Qwen2.5 direct control (M1.09)

**Files** Update `apps/cli/{main,generation}.cpp`, `backends/mlx/app/native_generate.cpp`, `cmake/{MlxTargets,InstallRules}.cmake` and `cmake/tests/{Mlx,Installation}.cmake`. Add `tests/integration/{qwen_generation.cpp,installed_qwen.cmake}`.

**Interface** Use the existing `edgellm generate` flags. Feed resolved token IDs and sampling options to the decoder and publish each committed ID exactly once.

- [ ] Register `T-M1-09.native` and `T-M1-09.installed`. Run `check_qwen_case 'T-M1-09[.](native|installed)'`. Capture the unsupported recipe when a manifest is staged as a negative control.
- [ ] Extract the reusable MLX forward and dense commit operations from the test-only executable. Extend the Apple target outside `if(EDGELLM_TESTS)` and verify a second build with `EDGELLM_TESTS=OFF`. Audit `T-M0-01.core_audit` for the new executable linkage while retaining strict MLX isolation in the portable core and Linux CLI. Keep the installed CLI independent of the helper. Verify a single load and KV budget, including retained roots and transient copies.
- [ ] Rerun the filter and all [M1 acceptance cases](../../implementation/detailed/M1-native-inference.md#native-cli-acceptance). Test the 2/2/1 short split and growth as numerical regressions. Record any unsupported split explicitly and do not advertise it. Commit the direct control and its evidence.

### Task 4 — Resolve Qwen3 BF16 divergence (M1.10)

**Files** Extend `tests/golden/qwen3_decoder.cpp`, the Task 3 tests and `backends/mlx/model/{decoder,qwen2,attention,weights}.cpp` where the first mismatch occurs.

**Interface** Use the same input and output contract as Task 3 with the separately verified Qwen3 model, tokenizer, template and capacity.

- [ ] Register `T-M1-10.bf16`, `T-M1-10.native` and `T-M1-10.installed`. Include the real near-tie and a negative control that moves Q/K normalization after RoPE.
- [ ] Run `check_qwen_case 'T-M1-10[.](bf16|native|installed)'`. Pin the earliest divergent position and top-two margins. Compare full and split prefill and then feed identical reference tokens to both decoders to isolate the layer, cache update or sampling difference.
- [ ] Fix the first demonstrated cause. Preserve head dimension 128, pre-RoPE norms, packed projections, BF16 and the frozen tie rule. Keep the recipe disabled while the regression fails.
- [ ] Rerun free decoding through the divergent step and the entire locked sequence. Run `check_qwen_case 'T-M1-(09|10)[.].+'` and the synthetic `T-M1-07.qwen3` case. Commit a separate real-model result including logits, KV, generated IDs and memory measurements.

### Task 5 — Verify the engine and release paths (M2.06, M7.01 and M7.05)

**Files** Follow the [M2.06 file map](../../implementation/detailed/M2-engine-memory.md#m206--arm64-portability-and-embedding-api) and [M7.05 packaging plan](../../implementation/detailed/M7-release-qualification.md#m705--packaging-sdk-integration-and-deployment-docs).

**Interface** Submit owned IDs with `RequestSpec::from`. Consume engine events in the CLI and feed only committed IDs into the same renderer.

- [ ] After M2.01–05 register `T-M2-06.qwen25` and `T-M2-06.qwen3`. Run `check_qwen_case 'T-M2-06[.]qwen(25|3)'`. Require the direct-only build to fail the engine execution assertion.
- [ ] Select one built-in composition per target. Exercise the negotiated model and KV profile through submit, poll, cancel and drain. Compare the actual committed KV dtype at every layer to the negotiated profile even though both configs declare BF16. Check event order, bounded memory and exactly one terminal outcome. Prove backend execution with test-owned observations and with the helper absent.
- [ ] Rerun both cases plus portable consumer, shutdown and tiny tests. Compare both models to their M1 controls and the frozen oracle. Commit each engine result under M2.06.
- [ ] At M7.01 test missing and swapped model receipts. At M7.05 run `T-M7-05.qwen25` and `T-M7-05.qwen3` for the two-model candidate. First remove a required resource and confirm failure. Restore it and run `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M7-05[.]qwen(25|3)$'` with the relocated package. Commit the package results and update the [support matrix](../../model-support.md#planned-native-cli-support).
