# Tiny synthetic GQA fixture

This directory is generated. Do not hand-edit the weights, index, tokenizer or
oracle slices; regenerate them with:

```sh
python3 -I tools/oracle/export_fixture.py generate --out fixtures/tiny-gqa \
  --slim-manifest
```

The slim manifest omits the inline oracle records and points at
`oracle/slices.json`; the full lock remains
`fixtures/manifests/tiny-gqa.json`.

The manifest is also the model lock at `fixtures/manifests/tiny-gqa.json`. The
fixture is synthetic, Apache-2.0, and contains no third-party model weights.

| File | Contents |
|---|---|
| `manifest.json` | Full lock: config, quantization, inventory, digests and oracle. |
| `weights/tensors.bin` | Little-endian packed affine weights and float32 norms. |
| `weights/index.json` | Tensor names, dtype, shape, byte offsets and tied aliases. |
| `tokenizer.json` | Byte-level tokenizer policy and exact token-ID fixtures. |
| `oracle/slices.json` | Prefill and early-decode layer/logit/KV slices. |

Seed `20251202`. See `docs/model-support.md` and `artifacts/M0/M0.03/` for the
contract, tolerances and evidence.
