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

"""Generate the frozen Qwen3 single-shard safetensors fixture for M1.07.

Converts the synthetic Qwen3 packed weights (``fixtures/qwen3/weights/``) into a
single safetensors shard plus an ``edgellm.model-manifest/1`` lock whose tensor
inventory carries per-tensor ``shard`` and ``data_offsets``. The tensor bytes are
byte-identical to the source; only the container layout changes.

Offline, stdlib-only. Regenerate with:

    python3 -I tools/convert/make_qwen3_safetensors.py
"""

import hashlib
import json
import os
import struct

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCE = os.path.join(REPO, "fixtures/qwen3")
MANIFEST_SRC = os.path.join(SOURCE, "manifest.json")
INDEX = os.path.join(SOURCE, "weights/index.json")
BIN = os.path.join(SOURCE, "weights/tensors.bin")
OUT = os.path.join(REPO, "fixtures/qwen3-safetensors")

SHARD = "model.safetensors"
INDEX_NAME = "model.safetensors.index.json"

DTYPE_CODES = {
    "float32": "F32",
    "float16": "F16",
    "bfloat16": "BF16",
    "uint32": "U32",
}


def digest_bytes(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def digest_json(value):
    return "sha256:" + hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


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

    by_name = {tensor["name"]: tensor for tensor in index["tensors"]}
    ordered = [
        {**by_name[tensor["name"]], "data": blob[tensor["offset_bytes"]:
                                                 tensor["offset_bytes"] +
                                                 tensor["nbytes"]]}
        for tensor in index["tensors"]
    ]

    cursor = 0
    packed = []
    for tensor in ordered:
        length = len(tensor["data"])
        packed.append({
            "name": tensor["name"],
            "dtype_code": DTYPE_CODES[tensor["dtype"]],
            "shape": tensor["shape"],
            "data_offsets": [cursor, cursor + length],
            "data": tensor["data"],
        })
        cursor += length

    os.makedirs(OUT, exist_ok=True)
    write_safetensors(os.path.join(OUT, SHARD), packed)

    weight_map = {tensor["name"]: SHARD for tensor in packed}
    index_doc = {"metadata": {"total_size": cursor}, "weight_map": weight_map}
    with open(os.path.join(OUT, INDEX_NAME), "w", encoding="utf-8") as handle:
        json.dump(index_doc, handle, indent=2, sort_keys=True)
        handle.write("\n")

    inventory = []
    for tensor in ordered:
        entry = {key: tensor[key] for key in
                 ("name", "dtype", "quantized", "role", "shape")}
        entry["shard"] = SHARD
        entry["data_offsets"] = [
            tensor["offset_bytes"], tensor["offset_bytes"] + tensor["nbytes"]
        ]
        inventory.append(entry)

    with open(os.path.join(OUT, SHARD), "rb") as handle:
        sha_shard = digest_bytes(handle.read())
    with open(os.path.join(OUT, INDEX_NAME), "rb") as handle:
        sha_index = digest_bytes(handle.read())

    files = [
        {"path": SHARD, "bytes": os.path.getsize(os.path.join(OUT, SHARD)),
         "sha256": sha_shard, "role": "shard"},
        {"path": INDEX_NAME, "bytes": os.path.getsize(os.path.join(OUT, INDEX_NAME)),
         "sha256": sha_index, "role": "shard_index"},
    ]

    single_shard = {
        "schema": manifest["schema"],
        "id": "qwen3-m1-07",
        "display_name": "Synthetic Qwen3 single-shard safetensors fixture (M1.07)",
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
            "manifest": "fixtures/qwen3/manifest.json",
            "weights": "fixtures/qwen3/weights/",
            "weight_sha256": manifest["digests"]["weight_sha256"],
        },
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(single_shard, handle, indent=2)
        handle.write("\n")

    print(f"wrote {OUT}/")
    print(f"  {SHARD} ({cursor} tensor bytes)")
    print(f"  {INDEX_NAME}")
    print(f"  manifest.json")


if __name__ == "__main__":
    main()
