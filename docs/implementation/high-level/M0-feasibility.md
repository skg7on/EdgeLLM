# M0 — Feasibility, repository foundation and reference lock

**Week 1 | Required | Predecessor: none | Owners: A runtime, B MLX, C validation**

Goal: remove assumptions about native MLX deployment, checkpoint semantics and physical cache interoperability before investing in runtime abstraction. Do not build a production scheduler during this spike.

## M0.01 — Repository and reproducible build (A)

**Targets:** `CMakeLists.txt`, `CMakePresets.json`, `cmake/Dependencies.cmake`, `cmake/Platform.cmake`, `ci/`, `docs/adr/0001-platform.md`.

1. Create core static library, CLI, mock and optional MLX targets. Enforce `cxx_std_20`, no extensions, private accelerator include paths. Set Apple deployment target from tested SDK, not guessed. Compile a minimal C11 translation unit including ABI header.
2. Pin MLX tag AND resolved commit; record MLX-LM, model artifact SHA/revision, compiler, CMake, Xcode, macOS, GPU SKU/RAM. Use lock manifest and reproducible checkout instructions; do not chase main mid-milestone.
3. Verify macOS ARM64 native link, runtime library/metallib discovery from non-build working directory, optional MLX disabled path; establish native Linux ARM64 CI or clearly label emulated build.
4. Configure CTest, warnings, sanitizer options, `clang-format` and optional clang-tidy. Build offline after dependencies cached. Separate Python tooling environment from runtime.

**T-M0-01:** clean configure/build/test with MLX on and off; core include audit; `otool -L`/Linux linkage checks; installed smoke executable; C header compiles; no Python library import/link at runtime. Evidence: lockfile, build logs and `environment.json`.

## M0.02 — MLX C++ operation feasibility (B; after M0.01)

**Targets:** `spikes/mlx/{ops,async,memory}.cpp`, `docs/adr/0002-mlx-api.md`, `artifacts/M0/mlx_api_matrix.json`.

Implement microprograms for float matmul, affine quantized matmul (one matrix with independently decoded scalar reference), embedding gather, RMSNorm, RoPE with nonzero positions, GQA SDPA with explicit causal offset, logits selection and `eval`/`async_eval`. Inspect pinned `mlx/ops.h`, `fast.h`, `transforms.h`, `memory.h`; use exact overloads from checkout. Test B=1 and B>1, Q=1 and Q>1, multiple context lengths and dtypes; record actual fallback and GPU path, not just API success. Compare outputs with Python oracle (offline only). Build and execute a documented custom extension allocating output correctly. Confirm metallib installation.

Investigate memory: warmup, allocate, materialize, free, allocator cache, peak; compare MLX counters vs OS process footprint; record unified-memory caveat. Evaluate lazy graph with all K/V roots retained; confirm safe release only after execution. Measure host time of async call, later synchronization and result readback separately. Use one device-owner thread; test whether completion mechanism safely identifies actual completion. If only whole-stream sync available, choose conservative worker adapter. Record no assumed native CUDA Graph equivalent.

**T-M0-02:** all selected operations execute and compare against oracle; error paths typed; correct teardown after async work; telemetry samples; capability matrix per op/dtype/shape. M5 GPU neural accelerator selection is a profiling question, not inferred from M5 brand. Apple M5 MLX research describes matrix acceleration; verify selected kernel on target.

## M0.03 — Model and tokenizer reference (C/B; after M0.01)

**Targets:** `tools/oracle/export_fixture.py`, `tools/convert/lock_model.py`, `fixtures/manifests/`, `docs/model-support.md`.

Pin a Qwen2.5-1.5B-Instruct MLX affine 4-bit checkpoint as first real model and Qwen3-4B as optimization model; select actual revisions from accessible repositories. Preserve safetensors shards, config, tokenizer files, quant group/scale/bias dtype, tied weights, vocabulary and stop IDs. Verify shard hashes and license. Generate synthetic tiny decoder fixture with deterministic seed and same mathematical operators. Export input IDs, embedding, layer norm, q/k after rotary, attention output, residual, FFN, final logits and cache slices at prefill and first 2–3 decode steps. Select small slices to avoid bloating fixtures. Include Unicode/multilingual, whitespace, special IDs, empty/BOS, maximum shape and nonzero position. Export top-1 margins and establish dtype tolerance using reference repeatability; lock before M1 acceptance. Tokenizer adapter must use matching normalization/added tokens; token-ID interface is mandatory even if text adapter delayed.

**T-M0-03:** independently regenerate tiny fixture and check hashes; run oracle on real selected model; manifest includes every tensor or explicitly tied alias; no missing/reordered tokens. Fixture storage path and offline acquisition instructions verified.

## M0.04 — Baseline and trace profile freeze (C; after M0.03)

**Targets:** `tools/bench/run_reference.py`, `configs/bench/{interactive,mixed,prefix,pressure}.json`, `tools/bench/schema.json`.

Run matched MLX-LM single-request and batch/server benchmark (read pinned APIs and use equivalent generation mode). Measure 512/128 and 2K/256 input/output, 4K and 8K context if memory admits, batch/concurrency 1/2/4; save exact token IDs and generated counts. Separate cold load, first compile, warm TTFT, steady decode, wall end-to-end. Fix seed, temperature/greedy, EOS handling, cache resets, KV dtype and sample counts. Define mixed-arrival trace (short decode sessions plus large prompt bursts) and shared-prefix trace with ≥75% common tokens, disjoint private suffixes; choose TTFT and ITL goodput thresholds from baseline and freeze prior to optimization. Record physical RAM, available headroom, MLX and OS counters, thermal/power profile. Use comparable batch/server path; if unavailable, label concurrent comparison not yet valid and resolve before M5.

**T-M0-04:** benchmark reproducible from manifest, structured results parse against schema (raw snapshot commit recorded), report median/tails with sample counts, baseline config digest and documented unavailable cases. No fabricated hardware data.

## M0.05 — Direct physical paging feasibility decision (B; after M0.02)

**Targets:** `spikes/paged_kv/`, `docs/adr/0003-physical-kv.md`.

Create a toy arena with 8 physical pages, page span 16, two logical sequences [2,5,1] and [2,5,7], shared prefix and disjoint tail. Prove a write of new token into selected physical slot, then read noncontiguous history with a custom kernel (first simple gather for correctness test only; then dot-product attention reads physical pages directly). Compare against dense reference. Validate prior arrays are immutable under MLX lazy semantics, storage ownership and aliasing; test whether output arena is copied in full, whether device-pointer interop is supported, whether barriers/order are sufficient between MLX and Metal, and whether actual GPU completion precedes reclamation. Capture allocation and trace evidence. A public custom primitive API does not establish safe mutable arena semantics. No private pointer extraction, undocumented ownership or CPU bounce as stable architecture.

Decision A: documented MLX extension with safe persistent storage and bounded writes. B: backend-owned Metal arena only if documented/validated synchronization and bridge path. C: dense-only release; retain logical page design but do not advertise physical paging. If spike cannot establish safety, mark M4 hardware implementation BLOCKED and timebox later research; continue mandatory chain. Preserve spike source and trace.

**T-M0-05 (conditional):** noncontiguous read parity, no arena-sized per-token copy, no host readback, repeat recycling under fences. Failure is acceptable for M0 if decision C recorded, not a feature pass.

## M0.06 — Contract lock and backlog (A/B/C; after M0.01–05)

Write ADRs for ownership/cursors, capability negotiation, memory reservations, MLX completion and dense/paged split, benchmark protocol. Create `include/edgellm/backend/abi.h` skeleton (typed descriptors from architecture §14), `Result<T>` C++20 design, build dependency boundary and initial mock event protocol. Freeze names/status enum values for first internal ABI; mark ABI unstable until M6. Create milestone gate manifest and issue dependencies.

### Gate M0

Mandatory: reproducible build and native MLX smoke on actual Mac, model/oracle lock, benchmark profile and evidence, ownership/ABI ADR. Paging decision recorded regardless of outcome. If Mac hardware unavailable, M0 hardware gates remain NOT_RUN, development of portable code may proceed but no release qualification. Deliver `artifacts/M0/gate.json`, ADRs, source anchors, backlog and test fixtures.

Primary references: [MLX C++ install](https://ml-explore.github.io/mlx/build/html/install.html), [extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html), [async API header](https://github.com/ml-explore/mlx/blob/main/mlx/transforms.h), [MLX-LM Qwen3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3.py), [cache](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py), [Apple M5 MLX](https://machinelearning.apple.com/research/exploring-llms-mlx-m5).
