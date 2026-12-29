"""One frozen 9B for both prediction and tool calls, with a per-run durable prompt cache."""

import gc
import json
import os
import random
import sqlite3
import subprocess
import time

import numpy as np

from inputs import LIMIT, MODEL, REVISION, SEED, digest, read, utc
from events import SYSTEM

# ustc physical 0/1/2/3 map to CUDA 2/3/0/1. The last two are forbidden.
ALLOWED = {0: 2, 1: 3}
MAX_BATCH = 4
TOKEN_BUDGET = 5000


def hardware(physical):
    if physical not in ALLOWED:
        raise ValueError("Only physical RTX 3090 0 or 1 may be used")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(ALLOWED[physical]):
        raise RuntimeError("Incorrect ustc mapping")

    def info(request):
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(physical), request, "--format=csv,noheader,nounits"], text=True
        ).strip()

    raw = info("--query-gpu=index,name,uuid,memory.free,utilization.gpu")
    index, name, uuid, free, usage = [s.strip() for s in raw.split(",")]
    if int(index) != physical or not name.endswith("RTX 3090"):
        raise RuntimeError(raw)
    if int(free) < 22000 or int(usage) > 5 or info("--query-compute-apps=pid"):
        raise RuntimeError("RTX 3090 busy: " + raw)
    return dict(physical=physical, logical=ALLOWED[physical], name=name, uuid=uuid, free_mib=int(free))


def weights():
    meta = read(MODEL / "checked.json")
    assert meta["id"] == "Qwen/Qwen3.5-9B" and meta["revision"] == REVISION
    for name, item in meta["files"].items():
        actual = (MODEL / name).stat()
        assert (actual.st_size, actual.st_mtime_ns) == (item["bytes"], item["modified"]), name
    return digest(meta)


class Model:
    def __init__(self, path, physical):
        self.device = hardware(physical)
        weights()
        random.seed(SEED)
        np.random.seed(SEED)
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != self.device["name"]:
            raise RuntimeError("Visible device is not the expected RTX 3090")
        visible = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        if visible and str(visible).removeprefix("GPU-") != self.device["uuid"].removeprefix("GPU-"):
            raise RuntimeError("Unexpected physical device")
        print(utc(), "verified before load", self.device, flush=True)
        torch.cuda.set_per_process_memory_fraction(0.96)
        from transformers import Qwen3_5ForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left", local_files_only=True)
        codes = [self.tok.encode(value, add_special_tokens=False) for value in "ABC"]
        assert all(len(c) == 1 for c in codes)
        self.codes = [c[0] for c in codes]
        self.model = (
            Qwen3_5ForCausalLM.from_pretrained(
                MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
            )
            .eval()
            .to("cuda:0")
        )
        assert self.model.config.model_type == "qwen3_5_text" and 8e9 < self.model.num_parameters() < 10e9
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, mode INTEGER, result TEXT, tokens INTEGER, generated INTEGER)"
        )
        self.cache = {
            k: json.loads(value) for k, value in self.db.execute("SELECT key,result FROM replies")
        }
        self.db.commit()
        print(utc(), "9B ready", len(self.cache), "saved prompts", flush=True)

    @staticmethod
    def key(msg, nlabels):
        return digest([REVISION, SYSTEM, nlabels, msg])

    def infer(self, items):
        import torch

        prompt = [q[3] for q in items]
        encoded = self.tok(prompt, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda:0")
        lengths = encoded.attention_mask.sum(dim=1).tolist()
        assert encoded.input_ids.shape[-1] + LIMIT <= self.model.config.max_position_embeddings
        with torch.inference_mode():
            if items[0][2]:
                # Constrained one-token classifier. No generated explanation or fallback classifier.
                raw = (
                    self.model(**encoded, use_cache=False, logits_to_keep=1)
                    .logits[:, -1, self.codes]
                    .float()
                    .cpu()
                    .double()
                )
                assert torch.isfinite(raw).all()
                values = [(raw[j, :n].softmax(-1).tolist(), 1) for j, (_, _, n, _) in enumerate(items)]
            else:
                generated = self.model.generate(
                    **encoded,
                    do_sample=False,
                    temperature=None,
                    top_p=1.0,
                    top_k=None,
                    num_beams=1,
                    max_new_tokens=LIMIT,
                    pad_token_id=self.tok.pad_token_id,
                )
                tokens = generated[:, encoded.input_ids.shape[1] :].cpu()
                answers = self.tok.batch_decode(tokens, skip_special_tokens=True)
                values = [
                    (a.strip(), int((t != self.tok.pad_token_id).sum()))
                    for a, t in zip(answers, tokens, strict=True)
                ]
        return [
            (key, n, json.dumps(v, allow_nan=False), length, out)
            for (_, key, n, _), (v, out), length in zip(items, values, lengths, strict=True)
        ]

    def save_batch(self, items):
        import torch

        try:
            records = self.infer(items)
        except torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
            records = None
        if records is None:
            gc.collect()
            torch.cuda.empty_cache()
            n = len(items) // 2
            print(utc(), "split batch on same RTX 3090", len(items), flush=True)
            self.save_batch(items[:n])
            self.save_batch(items[n:])
            return
        with self.db:
            self.db.executemany("INSERT INTO replies VALUES (?,?,?,?,?)", records)
        self.cache.update({key: json.loads(v) for key, _, v, _, _ in records})

    def run(self, title, requests):
        # nlabels=0 means search generation; 2 or 3 means a direct forecasting decision.
        assert len({bool(n) for _, n in requests}) <= 1
        keys = [self.key(s, n) for s, n in requests]
        todo = {key: (s, n) for key, (s, n) in zip(keys, requests, strict=True) if key not in self.cache}
        groups = []
        for key, (s, n) in todo.items():
            text = self.tok.apply_chat_template(
                [dict(role="system", content=SYSTEM), dict(role="user", content=s)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            groups.append((len(self.tok.encode(text, add_special_tokens=False)), key, n, text))
        groups.sort()
        total = len(groups)
        start = time.monotonic()
        print(utc(), title, "requests", len(keys), "new", total, flush=True)
        i = 0
        last = 0
        while i < total:
            end = min(i + MAX_BATCH, total)
            while end > i + 1 and (end - i) * groups[end - 1][0] > TOKEN_BUDGET:
                end -= 1
            self.save_batch(groups[i:end])
            i = end
            if not last or i - last >= 32 or i == total:
                print(
                    utc(), title, i, "/", total, "seconds", round(time.monotonic() - start, 1), flush=True
                )
                last = i
        return [(key, self.cache[key]) for key in keys]

    def close(self):
        self.db.close()
        del self.model
        gc.collect()
        import torch

        torch.cuda.empty_cache()
