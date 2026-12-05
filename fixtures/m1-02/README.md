# M1.02 two-shard safetensors fixture

This directory is generated. Do not hand-edit the shards, index or manifest;
regenerate with:

```sh
python3 -I tools/convert/make_m102_fixture.py
```

The fixture re-splits the M0.03 tiny-gqa packed weights
(`fixtures/tiny-gqa/weights/tensors.bin`) into two safetensors shards so M1.02
can exercise the safetensors parser, checked shard ranges, the shard index, and
transactional load with a tied output. The tensor bytes are byte-identical to
the M0 lock; only the container layout changes.

| File | Contents |
|---|---|
| `model-00001-of-00002.safetensors` | Embedding (tied output) + layer 0 |
| `model-00002-of-00002.safetensors` | Layer 1 + final norm |
| `model.safetensors.index.json` | `weight_map` and `metadata.total_size` |
| `manifest.json` | `edgellm.model-manifest/1` lock with per-tensor `shard`/`data_offsets` |

`tied_aliases` maps `lm_head.weight -> model.embed_tokens.weight`; the stored
embedding serves both roles and is charged once. The `weight_sha256` digest
covers the two shard entries (`path`, `bytes`, `sha256`); per-file `sha256`
locks each container. Reassembled tensor bytes hash to the M0 `tensors.bin`
digest `sha256:9c83b9c5…` (see `artifacts/M1/M1.02/digests.json`).
