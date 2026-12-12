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

"""Matched MLX-LM batch-1 reference for the native benchmark (M1.07).

Runs the pinned mlx-lm generate_step with a fixed token prompt and greedy
sampling so the prompt IDs, KV dtype (FP16) and prefill/decode split match
``edgellm-native-bench``. Reports the same per-stage tokens-per-second fields
plus greedy token IDs for parity.
"""

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def _dtype_name(dtype) -> str:
    for name, kind in (("float16", mx.float16), ("bfloat16", mx.bfloat16),
                       ("float32", mx.float32)):
        if dtype == kind:
            return name
    return str(dtype)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--model", default="qwen2.5-1.5b-instruct")
    args = parser.parse_args(argv)

    mx.set_default_device(mx.gpu)
    generate = importlib.import_module("mlx_lm.generate")
    model, _ = load_model(Path(args.model_root), strict=True)
    mx.eval(model.parameters())
    mx.synchronize()

    def argmax(logprobs):
        return mx.argmax(logprobs, axis=-1)

    prompt = mx.array([100] * args.prompt_tokens, dtype=mx.uint32)

    def run():
        cache = make_prompt_cache(model)
        iterator = generate.generate_step(
            prompt,
            model,
            max_tokens=args.max_new_tokens + 1,
            sampler=argmax,
            prompt_cache=cache,
            prefill_step_size=args.prompt_tokens,
            max_kv_size=None,
            kv_bits=None,
        )
        t0 = time.monotonic()
        token, _ = next(iterator)  # prefill + first greedy token
        t1 = time.monotonic()
        tokens = [int(token)]
        for _ in range(args.max_new_tokens):
            token, _ = next(iterator)
            tokens.append(int(token))
        t2 = time.monotonic()
        return t1 - t0, t2 - t1, tokens, cache

    if not args.no_warmup:
        run()
    prefill_s, decode_s, tokens, cache = run()
    # Report the actual KV cache dtype (kv_bits=None -> model forward dtype),
    # read from the filled cache rather than assumed, so a native mismatch is
    # caught by the comparison.
    keys = cache[0].keys
    first_keys = keys[0] if isinstance(keys, (list, tuple)) else keys
    kv_dtype = _dtype_name(first_keys.dtype)

    report = {
        "model": args.model,
        "kv_dtype": kv_dtype,
        "cache": "empty",
        "prompt_tokens": args.prompt_tokens,
        "decode_tokens": args.max_new_tokens,
        "prefill_seconds": prefill_s,
        "decode_seconds": decode_s,
        "prefill_tokens_per_second": args.prompt_tokens / prefill_s,
        "decode_tokens_per_second": args.max_new_tokens / decode_s,
        "token_ids": tokens,
    }
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
