#!/usr/bin/env python3
# Copyright 2026 EdgeLLM contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate the frozen M1.02 two-shard safetensors fixture.

Splits the M0.03 tiny-gqa packed weights (``fixtures/tiny-gqa/weights/``) into
two safetensors shards and writes a model.safetensors.index.json plus an
``edgellm.model-manifest/1`` lock whose tensor inventory carries per-tensor
``shard`` and ``data_offsets``. The tensor bytes are byte-identical to the M0
lock; only the container layout changes.

Offline, stdlib-only. Regenerate with:

    python3 -I tools/convert/make_m102_fixture.py
"""

import hashlib
import json
import os
import struct

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST_SRC = os.path.join(REPO, "fixtures/manifests/tiny-gqa.json")
INDEX = os.path.join(REPO, "fixtures/tiny-gqa/weights/index.json")
BIN = os.path.join(REPO, "fixtures/tiny-gqa/weights/tensors.bin")
OUT = os.path.join(REPO, "fixtures/m1-02")

SHARD_A = "model-00001-of-00002.safetensors"
SHARD_B = "model-00002-of-00002.safetensors"
INDEX_NAME = "model.safetensors.index.json"

DTYPE_CODES = {
    "float32": "F32",
    "float16": "F16",
    "bfloat16": "BF16",
    "uint32": "U32",
}


def canonical(value):
    """Mirror tools/convert/lock_model.py canonical_json: sorted keys, no
    insignificant whitespace, Python float repr."""
    if isinstance(value, dict):
        parts = [
            json.dumps(key, ensure_ascii=False) + ":" + canonical(item)
            for key, item in sorted(value.items())
        ]
        return "{" + ",".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical(item) for item in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def digest_json(value):
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def digest_bytes(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def write_safetensors(path, tensors):
    """tensors: list of {name, dtype_code, shape, data(bytes)} in data order."""
    header = {}
    for tensor in tensors:
        header[tensor["name"]] = {
            "dtype": tensor["dtype_code"],
            "shape": tensor["shape"],
            "data_offsets": tensor["data_offsets"],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for tensor in tensors:
            handle.write(tensor["data"])


def main():
    with open(MANIFEST_SRC, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(INDEX, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    with open(BIN, "rb") as handle:
        blob = handle.read()

    by_name = {
        tensor["name"]: tensor
        for tensor in index["tensors"]
    }
    # Preserve the M0 data order (the index is already sorted by offset_bytes).
    ordered = [
        {**by_name[tensor["name"]], "data": blob[tensor["offset_bytes"]:
                                                 tensor["offset_bytes"] +
                                                 tensor["nbytes"]]}
        for tensor in index["tensors"]
    ]

    def in_shard_b(tensor):
        return tensor["name"].startswith("model.layers.1.") or \
            tensor["name"].startswith("model.norm.")

    shard_a, shard_b = [], []
    for tensor in ordered:
        (shard_b if in_shard_b(tensor) else shard_a).append(tensor)

    def pack(shard_tensors):
        cursor = 0
        packed = []
        for tensor in shard_tensors:
            length = len(tensor["data"])
            packed.append({
                "name": tensor["name"],
                "dtype_code": DTYPE_CODES[tensor["dtype"]],
                "shape": tensor["shape"],
                "data_offsets": [cursor, cursor + length],
                "data": tensor["data"],
            })
            cursor += length
        return packed, cursor

    packed_a, bytes_a = pack(shard_a)
    packed_b, bytes_b = pack(shard_b)

    os.makedirs(OUT, exist_ok=True)
    write_safetensors(os.path.join(OUT, SHARD_A), packed_a)
    write_safetensors(os.path.join(OUT, SHARD_B), packed_b)

    weight_map = {}
    for tensor in packed_a:
        weight_map[tensor["name"]] = SHARD_A
    for tensor in packed_b:
        weight_map[tensor["name"]] = SHARD_B

    index_doc = {
        "metadata": {"total_size": bytes_a + bytes_b},
        "weight_map": weight_map,
    }
    with open(os.path.join(OUT, INDEX_NAME), "w", encoding="utf-8") as handle:
        json.dump(index_doc, handle, indent=2, sort_keys=True)
        handle.write("\n")

    # Build the two-shard manifest: copy config/quantization/tokenizer, add
    # shard + data_offsets to the inventory, and lock the shard files.
    def offset_map(packed):
        result = {}
        for tensor in packed:
            result[tensor["name"]] = tensor["data_offsets"]
        return result

    offsets = {**offset_map(packed_a), **offset_map(packed_b)}
    shard_by_name = {**{t["name"]: SHARD_A for t in packed_a},
                     **{t["name"]: SHARD_B for t in packed_b}}

    inventory = []
    for tensor in ordered:
        entry = {key: tensor[key] for key in
                 ("name", "dtype", "quantized", "role", "shape")}
        entry["shard"] = shard_by_name[tensor["name"]]
        entry["data_offsets"] = offsets[tensor["name"]]
        inventory.append(entry)

    with open(os.path.join(OUT, SHARD_A), "rb") as handle:
        sha_a = digest_bytes(handle.read())
    with open(os.path.join(OUT, SHARD_B), "rb") as handle:
        sha_b = digest_bytes(handle.read())
    with open(os.path.join(OUT, INDEX_NAME), "rb") as handle:
        sha_index = digest_bytes(handle.read())

    files = [
        {"path": SHARD_A, "bytes": os.path.getsize(os.path.join(OUT, SHARD_A)),
         "sha256": sha_a, "role": "shard"},
        {"path": SHARD_B, "bytes": os.path.getsize(os.path.join(OUT, SHARD_B)),
         "sha256": sha_b, "role": "shard"},
        {"path": INDEX_NAME, "bytes": os.path.getsize(os.path.join(OUT, INDEX_NAME)),
         "sha256": sha_index, "role": "shard_index"},
    ]

    two_shard = {
        "schema": manifest["schema"],
        "id": "tiny-gqa-m1-02",
        "display_name": "Tiny GQA two-shard safetensors fixture (M1.02)",
        "architecture": manifest["architecture"],
        "config": manifest["config"],
        "quantization": manifest["quantization"],
        "tokenizer": manifest["tokenizer"],
        "tensor_inventory": inventory,
        "tied_aliases": manifest["tied_aliases"],
        "files": files,
        "digests": {
            "config_sha256": manifest["digests"]["config_sha256"],
            "quantization_sha256": manifest["digests"]["quantization_sha256"],
            "tokenizer_sha256": manifest["digests"]["tokenizer_sha256"],
            "weight_sha256": digest_json(
                [{"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"]}
                 for f in files if f["role"] == "shard"]),
        },
        "source": {
            "manifest": "fixtures/manifests/tiny-gqa.json",
            "weights": "fixtures/tiny-gqa/weights/",
            "weight_sha256": manifest["digests"]["weight_sha256"],
        },
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(two_shard, handle, indent=2)
        handle.write("\n")

    print(f"wrote {OUT}/")
    print(f"  {SHARD_A} ({bytes_a} tensor bytes)")
    print(f"  {SHARD_B} ({bytes_b} tensor bytes)")
    print(f"  {INDEX_NAME}")
    print(f"  manifest.json (weight_sha256={two_shard['digests']['weight_sha256']})")


if __name__ == "__main__":
    main()
