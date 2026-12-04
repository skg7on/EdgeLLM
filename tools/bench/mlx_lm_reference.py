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

"""Pinned MLX-LM token adapters and Apple target preflight."""

from copy import deepcopy
import ctypes
import os
from pathlib import Path
import platform
import subprocess
import sys
from threading import Event, Thread
import time

from tools.bench.contract import assert_matched, file_digest
from tools.bench.run_reference import TokenResult
from tools.oracle.export_mlx_lm import checked_versions


def _system(*command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, check=False, timeout=15)
    return result.stdout.strip() if not result.returncode else None


class FootprintSampler:
    """Sample Darwin ri_phys_footprint while a replay executes."""

    def __init__(self):
        self.stop = Event()
        self.samples = []
        self.process = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        self.process.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.process.restype = ctypes.c_int
        self.task = Thread(target=self._collect, name="benchmark-footprint", daemon=True)

    def _sample(self):
        # rusage_info_v2 begins with a 16-byte UUID and seven uint64 fields
        # before ri_phys_footprint. Request the v2 layout, with room to spare.
        buffer = (ctypes.c_uint64 * 32)()
        if self.process(os.getpid(), 2, ctypes.byref(buffer)) == 0:
            self.samples.append(buffer[9])

    def _collect(self):
        while not self.stop.wait(0.5):
            self._sample()

    def __enter__(self):
        self._sample()
        self.task.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.task.join()
        self._sample()

    @property
    def peak(self):
        return max(self.samples, default=None)


class MLXAdapter:
    def __init__(self, runtime, workload, seed, force_eos=False):
        self.runtime = runtime
        self.mx = runtime.mx
        self.workload = workload
        self.seed = seed
        self.force_eos = force_eos
        self.probes = []
        self.closed = False
        self.requests = {}
        self.observations_pending = []
        self.exhaust_pending = None
        self.single = None
        self.batch = None
        if workload["adapter"] == "batch":
            self.batch = runtime.generate.BatchGenerator(
                runtime.model, stop_tokens=set(), completion_batch_size=workload["batch"],
                prefill_batch_size=workload["prefill_batch_size"],
                prefill_step_size=workload["prefill_step_size"], max_kv_size=None,
            )

    def _sampler(self):
        forced = self.force_eos

        def argmax(logprobs):
            nonlocal forced
            if forced:
                forced = False
                return self.mx.full(logprobs.shape[:-1], self.runtime.eos_id, dtype=self.mx.uint32)
            return self.mx.argmax(logprobs, axis=-1)

        return argmax

    def submit(self, request_id, tokens, max_tokens, initial_cache):
        offset = 0
        if initial_cache:
            if self.seed is None:
                raise ValueError("seeded request has no materialized prefix")
            offset = initial_cache["offset"]
            prompt_cache = deepcopy(self.seed)
        else:
            prompt_cache = self.runtime.new_cache()
        expected = offset + len(tokens) + max_tokens
        if self.batch is not None:
            uid, = self.batch.insert([list(tokens)], max_tokens=[max_tokens],
                                     caches=[prompt_cache], samplers=[self._sampler()])
            self.requests[uid] = (request_id, expected)
        else:
            if self.single is not None:
                raise ValueError("batch-1 adapter is already occupied")
            iterator = self.runtime.generate.generate_step(
                self.mx.array(tokens, dtype=self.mx.uint32), self.runtime.model,
                max_tokens=max_tokens, sampler=self._sampler(), prompt_cache=prompt_cache,
                prefill_step_size=self.workload["prefill_step_size"], max_kv_size=None, kv_bits=None,
            )
            self.single = (request_id, iterator, prompt_cache, max_tokens, expected)

    def _observe(self, cache, expected):
        self.runtime.verify_cache(cache, expected)
        self.probes.append(expected)

    def step(self):
        if self.batch is not None:
            results = []
            for response in self.batch.next():
                request_id, expected = self.requests[response.uid]
                if response.finish_reason is not None:
                    if response.finish_reason == "length":
                        self.observations_pending.append((response.prompt_cache, expected))
                    self.requests.pop(response.uid)
                results.append(TokenResult(request_id, response.token, response.finish_reason))
            return results

        request_id, iterator, cache, remaining, expected = self.single
        try:
            token, _ = next(iterator)
        except StopIteration:
            self.single = None
            raise ValueError(f"{request_id}: generate_step stopped before output quota") from None
        if remaining == 1:
            self.exhaust_pending = (request_id, iterator)
            self.observations_pending.append((cache, expected))
            self.single = None
            return [TokenResult(request_id, token, "length")]
        self.single = (request_id, iterator, cache, remaining - 1, expected)
        return [TokenResult(request_id, token)]

    def finish_step(self):
        if self.exhaust_pending is not None:
            request_id, iterator = self.exhaust_pending
            self.exhaust_pending = None
            if next(iterator, None) is not None:
                raise ValueError(f"{request_id}: generate_step exceeded output quota")
        for cache, expected in self.observations_pending:
            self._observe(cache, expected)
        self.observations_pending.clear()

    def fence(self):
        self.mx.synchronize(self.runtime.generate.generation_stream)

    def observations(self):
        return {"kv_dtype": "float16" if self.probes else None,
                "kv_verified_layers": len(self.runtime.model.layers) if self.probes else 0,
                "kv_verified_offsets": sorted(set(self.probes)),
                "wired_limit_policy": ("mlx_lm_recommended_working_set" if self.batch is not None
                                       else "ambient"),
                "wired_limit_bytes": (self.runtime.device_info["max_recommended_working_set_size"]
                                      if self.batch is not None else None)}

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.batch is not None:
            self.batch.close()
        if self.single is not None:
            self.single[1].close()
        if self.exhaust_pending is not None:
            self.exhaust_pending[1].close()


class Runtime:
    def __init__(self, requirements: Path, model_lock: dict, root: Path):
        if sys.platform != "darwin" or platform.machine() != "arm64" or platform.python_version() != "3.14.8":
            raise RuntimeError("expected CPython 3.14.8 on macOS ARM64")
        self.wheels = checked_versions(requirements)
        if self.wheels.get("mlx") != "0.30.5" or self.wheels.get("mlx-lm") != "0.30.6":
            raise ValueError("expected pinned MLX 0.30.5 and MLX-LM 0.30.6")
        self.requirements_sha256 = file_digest(requirements)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

        import mlx.core as mx
        import importlib
        from mlx_lm.models.cache import KVCache, make_prompt_cache
        from mlx_lm.utils import load_config, load_model, load_tokenizer

        self.mx = mx
        self.generate = importlib.import_module("mlx_lm.generate")
        self.kv_cache = KVCache
        self.make_prompt_cache = make_prompt_cache
        if not mx.metal.is_available():
            raise RuntimeError("the nominated Metal GPU is unavailable")
        mx.set_default_device(mx.gpu)
        self.device_info = mx.device_info()
        self.model_lock = model_lock
        config = load_config(root)
        if config.get("model_type") != "qwen2" or config.get("model_file") is not None:
            raise ValueError("expected pinned built-in Qwen2 recipe")
        stops = config.get("eos_token_id")
        if isinstance(stops, int):
            stops = [stops]
        start = time.monotonic_ns()
        self.tokenizer = load_tokenizer(
            root, {"trust_remote_code": False, "local_files_only": True}, stops
        )
        assert_matched(sorted(self.tokenizer.eos_token_ids),
                       sorted(model_lock["tokenizer"]["ordered_stop_ids"]))
        self.eos_id = min(self.tokenizer.eos_token_ids)
        self.model, _ = load_model(root, strict=True)
        mx.eval(self.model.parameters())
        mx.synchronize()
        self.load_ns = time.monotonic_ns() - start

    def new_cache(self):
        cache = self.make_prompt_cache(self.model)
        if len(cache) != len(self.model.layers) or any(type(layer) is not self.kv_cache for layer in cache):
            raise ValueError("expected dense KVCache on every layer")
        return cache

    def verify_cache(self, cache, expected):
        if (len(cache) != len(self.model.layers)
                or any(type(layer) is not self.kv_cache or layer.size() != expected
                       or layer.keys.dtype != self.mx.float16 or layer.values.dtype != self.mx.float16
                       for layer in cache)):
            details = [(layer.size(), str(layer.keys.dtype), str(layer.values.dtype)) for layer in cache[:2]]
            raise ValueError(f"KV dtype or offset mismatch: expected FP16 at {expected}, found {details}")

    def seed(self, workload, fixture):
        row = workload["requests"][0]
        count = row["cache"]["offset"]
        if not count:
            return None
        cache = self.new_cache()
        prompt = fixture[row["id"]][:count]
        with self.mx.stream(self.generate.generation_stream):
            logits = self.model(self.mx.array([prompt], dtype=self.mx.uint32), cache=cache)
            self.mx.eval(logits, [layer.state for layer in cache])
            self.mx.synchronize(self.generate.generation_stream)
        self.verify_cache(cache, count)
        return cache

    def adapter(self, workload, seed=None, force_eos=False):
        self.mx.random.seed(workload["sampler"]["seed"])
        return MLXAdapter(self, workload, seed, force_eos)

    def footprint_sampler(self):
        return FootprintSampler()

    def memory(self, sampler):
        return {"mlx_peak_bytes": self.mx.get_peak_memory(),
                "mlx_active_bytes": self.mx.get_active_memory(),
                "mlx_cache_bytes": self.mx.get_cache_memory(),
                "os_peak_sampled_footprint_bytes": sampler.peak,
                "os_footprint_samples": len(sampler.samples)}

    def environment(self):
        battery = _system("/usr/bin/pmset", "-g", "batt")
        thermal = _system("/usr/bin/pmset", "-g", "therm")
        return {
            "device": {
                "name": self.device_info["device_name"], "architecture": self.device_info["architecture"],
                "memory_size": self.device_info["memory_size"], "power": battery.splitlines()[0] if battery else None,
                "power_settings": _system("/usr/bin/pmset", "-g", "live"),
            },
            "platform": platform.platform(), "python": platform.python_version(),
            "gpu_details": _system("/usr/sbin/system_profiler", "SPDisplaysDataType"),
            "sdk": _system("/usr/bin/xcrun", "--show-sdk-version"),
            "revision": _system("/usr/bin/git", "rev-parse", "HEAD"),
            "wheels": self.wheels, "requirements_sha256": self.requirements_sha256,
            "thermal": thermal, "thermal_status": "PASS" if thermal else "NOT_RUN",
            "swap": _system("/usr/sbin/sysctl", "-n", "vm.swapusage"),
            "vm_stat": _system("/usr/bin/vm_stat"),
            "memory_pressure": _system("/usr/bin/memory_pressure", "-Q"),
        }

    def preflight(self, workload, fixture):
        model_info = self.model_lock["config"]
        if workload["context"] > model_info["max_position_embeddings"]:
            raise ValueError("context exceeds pinned model bound")
        count = workload["batch"]
        rows = workload["requests"][:count]
        if len(rows) != count:
            raise ValueError("insufficient requests to prove concurrent overlap")
        seed = self.seed(workload, fixture)
        offset = workload["cache"]["offset"]

        def probe(adapter, rows, steps, cache_state):
            first_output = {}
            sequences = {row["id"]: [] for row in rows}
            jointly_emitting = 0
            try:
                for row in rows:
                    adapter.submit(row["id"], fixture[row["id"]][cache_state["offset"]:],
                                   steps, cache_state if cache_state["offset"] else None)
                for _ in range(steps):
                    tokens = adapter.step()
                    adapter.finish_step()
                    jointly_emitting += len(tokens) > 1
                    for token in tokens:
                        sequences[token.request_id].append(token.token_id)
                        first_output[token.request_id] = token.finish_reason
                adapter.fence()
                if any(len(seq) != steps or first_output.get(key) != "length"
                       for key, seq in sequences.items()):
                    raise ValueError("preflight output quota or finish reason mismatch")
            finally:
                adapter.close()
            return sequences, jointly_emitting

        def shape_probe(adapter, rows):
            # The EOS probe is short. Exercise the complete context and all
            # scheduled prefill shapes separately before accepting the cohort.
            pending = {row["id"]: 0 for row in rows}
            try:
                for row in rows:
                    adapter.submit(row["id"], fixture[row["id"]][offset:],
                                   row["max_tokens"], row["cache"] if offset else None)
                while pending:
                    responses = adapter.step()
                    adapter.finish_step()
                    if not responses:
                        raise ValueError("context probe stopped before fixed output count")
                    for token in responses:
                        pending[token.request_id] += 1
                        if token.finish_reason:
                            row = next(row for row in rows if row["id"] == token.request_id)
                            if token.finish_reason != "length" or pending[token.request_id] != row["max_tokens"]:
                                raise ValueError("context probe returned a short or invalid completion")
                            pending.pop(token.request_id)
                adapter.fence()
            finally:
                adapter.close()

        encoded, jointly = probe(self.adapter(workload, seed, force_eos=True), rows, 3, workload["cache"])
        if any(tokens[0] != self.eos_id for tokens in encoded.values()) or count > 1 and not jointly:
            raise ValueError("EOS continuation or joint decoding preflight failed")

        # Choose the longest request for every batch slot so B * context and
        # prompt padding are exercised even when the trace begins with shorts.
        largest = sorted(workload["requests"],
                         key=lambda row: len(fixture[row["id"]]) + row["max_tokens"],
                         reverse=True)[:count]
        shape_probe(self.adapter(workload, seed), largest)
        if offset:
            self.verify_cache(seed, offset)
            one = rows[:1]
            cached, _ = probe(self.adapter(workload, seed), one, 4, workload["cache"])
            plain, _ = probe(self.adapter(workload), one, 4, {"offset": 0})
            assert_matched(cached, plain)
            self.verify_cache(seed, offset)
        return {
            "status": "PASS", "kv_dtype": "float16", "layers": len(self.model.layers),
            "context": workload["context"], "forced_eos_token": self.eos_id,
            "fixed_output_tokens": 3, "actively_probed": count, "jointly_emitting_steps": jointly,
            "prefix_checked": bool(offset), "device": self.device_info,
            "requirements_sha256": self.requirements_sha256,
        }
