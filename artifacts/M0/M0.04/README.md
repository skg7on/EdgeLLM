# M0.04 · Matched MLX-LM benchmark evidence

This directory records the Apple M5 calibration series for the benchmark contract in [issue #8](https://github.com/skg7on/EdgeLLM/issues/8). Each cohort has a locked workload, its preflight, independent warmed runs, a numerical SLO lock, and a summary recomputed from raw records. The [gate receipt](gate-evidence.json) identifies each target and its evidence. The [benchmark plan](../../../docs/superpowers/plans/2026-12-03-m0-04-benchmark-baselines.md) specifies the cohort shapes and replay schedules.

All 12 declared cohorts qualified. The archive contains 40 independent batch-1 runs and 40 concurrent replays. The measured runs used revision `128d09838e70f82beb298ddfad160e5629bdf9ce`. The final verifier rechecked the original journals with additional checks for locked arrival order and distinct-request overlap.

## Read the results

- [Cohort results](summary.json) index batch-1 prefill and decode rates separately from concurrent SLO goodput. Each linked summary gives repetition counts, sample counts, tails, median and spread.
- Each `preflight/` directory identifies the actual Qwen2.5 snapshot, prompt corpus token pool, request schedule, and cache conditions. The checked-in token pool and workload recipe reproduce the exact prompt ID arrays. The journals use prompt and output digests.
- Each `rNN/` directory contains the receipt, observed device and environment, and compressed JSONL for first execution, warmup and the measured replay. The file digests in the receipt cover those original bytes.
- The source is the reviewed runner revision in each environment receipt. The target uses the [M0.03 wheel lock](../../../tools/oracle/requirements.lock), the [verified Qwen2.5 manifest](../../../fixtures/manifests/qwen2.5-1.5b-instruct.json), and dense FP16 K/V.
- [The first failing run](red-evidence.md), [macOS CTest](macos-ctest.log), and [independent goodput recomputation](independent-recompute.json) support the portable and hardware evidence.

## Measurement boundaries

Batch 1 uses the pinned MLX-LM `generate_step`. Concurrent replay uses the pinned `BatchGenerator` with an independent clocked arrival queue. Token emission time is assigned when the local token API publishes a ready step. One batch return uses one timestamp across UIDs. The replay wall ends after the final device fence. Rejection contributes to the arrival count and leaves the full elapsed denominator intact.

Each independent measured process records synchronized model load and first execution separately. One shape-matched warmup uses the first representative wave from that cohort. The seeded prefix is prepared after the cold first execution and before warmup, with independent request caches copied during the replay. The receipt reports both seed time and the upstream wired-limit policy. The pressure cap is a logical reservation budget for dense K/V. MLX allocator peaks and macOS sampled process footprint are separate observations.

Numerical SLO limits are the calibration P95 TTFT and P95 of each full completion's nearest-rank P95 ITL. Per-request P95 ITL is evaluated on consecutive emitted token timestamps. SLO goodput counts requests that emitted the full quota and met both limits per elapsed replay second. P99 TTFT is descriptive for cohorts with fewer than 1,000 first-token observations.

## Reproduce

Set `BENCH_PYTHON` to the pinned Python interpreter described in [the M0.03 environment setup](../../../docs/model-support.md#verify-a-local-checkpoint-and-reproduce-the-oracle). Use the verified local snapshot in the repository's ignored model store or pass `--model-root`. Run the captures sequentially on the nominated Mac.

```sh
./ci/test-preset.sh macos-arm64-debug -R '^T-M0-0[34]'
for profile in interactive mixed prefix pressure; do
  "$BENCH_PYTHON" tools/bench/run_reference.py \
    --profile "configs/bench/$profile.json" --out ".cache/bench/$profile"
done
```

For each captured cohort, run the following commands. The summarizer and verifier use standard-library Python and the raw files.

```sh
cohort=.cache/bench/mixed/b2
python3 tools/bench/run_reference.py --mode freeze-slo --raw "$cohort" --out "$cohort"
python3 tools/bench/run_reference.py --mode summarize --raw "$cohort" \
  --slo-lock "$cohort/slo.json" --out "$cohort"
python3 tools/bench/run_reference.py --mode verify --raw "$cohort"
```

To check the committed evidence directly, pass the corresponding directory under `artifacts/M0/M0.04/` to `--mode verify --raw`. The [configuration lock index](../../../configs/bench/locks/) lists the exact cohort workload and SLO digests for downstream comparisons.
