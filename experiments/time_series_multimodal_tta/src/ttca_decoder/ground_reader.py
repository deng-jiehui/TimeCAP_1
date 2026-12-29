"""Five-example local TimeCAP reader. Consume only staged, unlabeled query JSONL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


MAPPING = {0: 2, 1: 3, 2: 0, 3: 1}
DEFAULT = Path("/disk/dengjiehui/.cache/timecap-research/Qwen2.5-1.5B-Instruct/"
               "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
CITIES = {"weather_hs": "Houston", "weather_ny": "New York", "weather_sf": "San Francisco"}
INDEX = {"finance_sp500": "S&P 500", "finance_nikkei": "Nikkei 225"}
TASKS = [*CITIES, *INDEX, "healthcare_positive", "healthcare_mortality"]


def task_spec(ds):
    if ds in CITIES:
        return (f"Predict whether it will rain in {CITIES[ds]} in the next 24 hours "
                "given a weather summary of the past 24 hours.", ["not rain", "rain"])
    if ds in INDEX:
        return (f"Predict the price movement of the {INDEX[ds]} on the next market day "
                "given a summary of the last 20 market days.",
                ["decrease by more than 1%", "neutral (between -1% and 1%)", "increase by more than 1%"])
    if ds == "healthcare_positive":
        target = "percentage of respiratory specimens testing positive for influenza"
        threshold = "6.26%"
    elif ds == "healthcare_mortality":
        target = "percentage of all deaths due to influenza or pneumonia"
        threshold = "7.84%"
    else:
        raise ValueError(ds)
    return (f"Predict whether the {target} will exceed {threshold} in the coming week "
            "given a summary of the past 20 weeks.", ["not exceed", "exceed"])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, writer):
    # A complete temporary file is linked into place, never replacing an existing run.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        writer(tmp)
        tmp.flush()
        os.link(tmp.name, path)


def metadata(path, values):
    data = (json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    publish(path, lambda f: f.write(data))


def prompts(src, tok):
    ds = src.stem
    question, names = task_spec(ds)
    letters = "ABC"[:len(names)]
    options = " / ".join(f"{a} = {b}" for a, b in zip(letters, names))
    head = f"{question}\nReply with exactly one letter. {options}\nReview these five past examples."
    keys, hashes, unique = set(), [], {}
    ids, seeds = [], []
    with src.open() as fp:
        for line in fp:
            r = json.loads(line)
            if set(r) != {"task", "id", "seed", "query", "examples"} or r["task"] != ds:
                raise ValueError(f"Unexpected query schema in {src}")
            key = (r["id"], r["seed"])
            if key in keys or not r["query"].strip():
                raise ValueError(f"Duplicate ID or empty query {key}")
            keys.add(key)
            ids.append(r["id"])
            seeds.append(r["seed"])
            refs = r["examples"]
            if len(refs) != 5 or len({e["id"] for e in refs} | {r["id"]}) != 6:
                raise ValueError(f"Expected five distinct reference cases excluding query {key}")
            lines = [head]
            for i, ref in enumerate(refs, 1):
                if not 0 <= ref["label"] < len(names) or not ref["text"].strip():
                    raise ValueError(f"Invalid training example for {key}")
                lines.append(f"Summary #{i}: {ref['text']}\nOutcome #{i}: {letters[ref['label']]}")
            lines.append(f"Current summary: {r['query']}\nAnswer with one letter only.")
            prompt = tok.apply_chat_template([{"role": "user", "content": "\n\n".join(lines)}],
                                             tokenize=False, add_generation_prompt=True)
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            hashes.append(digest)
            unique.setdefault(digest, prompt)
    if not ids:
        raise ValueError(f"Empty {src}")
    return ids, seeds, hashes, unique


def predict(src, tok, model, batch):
    import numpy as np
    import torch
    start = time.perf_counter()
    ids, seeds, hashes, unique = prompts(src, tok)
    labels = task_spec(src.stem)[1]
    letters = [tok.encode(a, add_special_tokens=False) for a in "ABC"[:len(labels)]]
    if any(len(x) != 1 for x in letters):
        raise ValueError("Class symbols must be single tokens")
    tokens = tok(list(unique.values()), add_special_tokens=False,
                 return_attention_mask=False, truncation=False)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda j: len(tokens[j]), reverse=True)
    longest = len(tokens[order[0]])
    if longest > model.config.max_position_embeddings:
        raise ValueError(f"Full prompt exceeds model context at {longest} tokens")
    p = np.empty((len(tokens), len(labels)), dtype=np.float32)
    token_count = sum(map(len, tokens))
    print(src.stem, "queries", len(ids), "unique", len(tokens), "tokens", token_count,
          "max", longest, flush=True)
    begin = time.perf_counter()
    timings = []
    with torch.inference_mode():
        for off in range(0, len(order), batch):
            tick = time.perf_counter()
            indices = order[off:off + batch]
            length = len(tokens[indices[0]])
            x = torch.full((len(indices), length), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(x)
            for i, j in enumerate(indices):
                x[i, -len(tokens[j]):] = torch.as_tensor(tokens[j])
                mask[i, -len(tokens[j]):] = 1
            logits = model(input_ids=x.to(model.device), attention_mask=mask.to(model.device),
                           use_cache=False, logits_to_keep=1).logits[:, -1, [a[0] for a in letters]]
            out = logits.float().softmax(-1).cpu().numpy()
            if not np.isfinite(out).all():
                raise ArithmeticError(f"Nonfinite logits in {src} at offset {off}")
            p[indices] = out
            timings.append(time.perf_counter() - tick)
            done = off + len(indices)
            if len(timings) % 12 == 0 or done == len(order):
                print(src.stem, f"{done}/{len(order)}", f"{time.perf_counter()-begin:.1f}s", flush=True)
    lookup = {h: i for i, h in enumerate(unique)}
    probs = p[[lookup[h] for h in hashes]]
    arrays = dict(ids=np.asarray(ids, dtype=str), seeds=np.asarray(seeds, dtype=np.int64),
                  vote=probs.argmax(1), probs=probs, hashes=np.asarray(hashes, dtype=str))
    stats = dict(labels=labels, letter_tokens=letters, count=len(ids), unique_prompts=len(unique),
                 tokens=token_count, max_tokens_in=longest, seconds=time.perf_counter()-start,
                 batch_seconds=timings, votes_sha256=hashlib.sha256(arrays["vote"].tobytes()).hexdigest())
    return arrays, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--weights", type=Path, default=DEFAULT)
    ap.add_argument("--physical-gpu", type=int, choices=MAPPING, default=0)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--datasets", nargs="+", choices=TASKS)
    args = ap.parse_args()
    if args.batch <= 0:
        ap.error("batch must be positive")
    logical = MAPPING[args.physical_gpu]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(logical)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[var] = "1"
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    src = args.out / "reader_in"
    dest = args.out / "reader"
    dest.mkdir(exist_ok=True)
    weights = args.weights
    files = sorted(p for p in weights.iterdir() if p.suffix in (".safetensors", ".json", ".txt", ".jinja"))
    cfg = dict(model=str(weights.resolve()), fingerprints={p.name: sha(p) for p in files},
               script_sha256=sha(Path(__file__)), torch=torch.__version__, transformers=transformers.__version__,
               physical_gpu=args.physical_gpu, logical_gpu=logical, gpu=torch.cuda.get_device_name(0),
               batch=args.batch, attention="sdpa", precision="float16", seed=2026,
               temperature=0, top_p=1, max_tokens=1, examples=5, truncation=False,
               decision="greedy over class letters, one prediction per distinct full prompt")
    cfgfile = dest / "config.json"
    if cfgfile.exists():
        if json.loads(cfgfile.read_text()) != cfg:
            raise ValueError("Different configuration from prior invocation")
    else:
        metadata(cfgfile, cfg)
    model = None
    for ds in args.datasets or TASKS:
        source = src / (ds + ".jsonl")
        path, meta = dest / (ds + ".npz"), dest / (ds + ".json")
        fingerprint = sha(source)
        if meta.exists():
            old = json.loads(meta.read_text())
            if old["input_sha256"] != fingerprint or sha(path) != old["output_sha256"]:
                raise ValueError(f"Changed data in {ds}")
            print("Verified complete", ds, flush=True)
            continue
        if path.exists():
            raise FileExistsError(f"Incomplete metadata for {path}")
        if model is None:
            tick = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(weights, local_files_only=True, padding_side="left")
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            model = AutoModelForCausalLM.from_pretrained(weights, local_files_only=True,
                        dtype=torch.float16, attn_implementation="sdpa").eval().to("cuda:0")
            load_time = time.perf_counter() - tick
        torch.cuda.reset_peak_memory_stats()
        arrays, stats = predict(source, tok, model, args.batch)
        if sha(source) != fingerprint:
            raise ValueError(f"Input changed during inference for {ds}")
        publish(path, lambda fp: np.savez_compressed(fp, **arrays))
        metadata(meta, dict(task=ds, input_sha256=fingerprint, output_sha256=sha(path),
                            config_sha256=sha(cfgfile), peak_bytes=torch.cuda.max_memory_allocated(),
                            model_load_seconds=load_time, **stats))


if __name__ == "__main__":
    main()
