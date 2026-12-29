"""Historical replay: frozen 9B questions and returned excerpts, no routine feeds."""
import json
from time import monotonic

import numpy as np
from inputs import (OUT, ROOT, SOURCE, QUESTIONS, WINDOWS, WORDS, check_sources,
                    clean, digest, read, sha, publish, utc, SEED)

RESULT = ROOT / "timecap_event_only7_qwen35_9b_decode_h64_b2_tok48_s2022-26"
REF = ROOT / "timecap_event_route7_qwen35_9b_h64_b2_tok48_s2022-26"
SEEDS = [2022, 2024, 2026]
TASKS = {v["file"]: v for v in read(QUESTIONS)}
SEARCH = ("automatic", "blind", "agent")


def sealed(stage):
    path = OUT / stage
    record = read(path / "scored.json")
    assert record["stage"] == stage and record["seal"] == digest(read(path / "seal.json"))
    seal = read(path / "seal.json")
    assert seal["forecast"] == sha(path / "forecasts.json")
    assert seal["plan"] == sha(OUT / "plan.json")
    assert record["files"]["metrics.csv"] == sha(path / "metrics.csv")
    assert seal["n"] == record["n"] == {"cal": 1067, "history": 881}[stage]
    obj = read(path / "forecasts.json")
    assert list(obj) == list(TASKS)
    return obj


def archive(folder, task, key, fields):
    f = folder / (task + ".json")
    assert read(folder / "complete.json")["files"][task] == sha(f)
    note = read(f)
    assert note[key] == sha(f.with_suffix(".npz"))
    with np.load(f.with_suffix(".npz"), allow_pickle=False) as z:
        data = {v: z[v] for v in fields}
    return note, data


def articles(data, training):
    # Full cached vectors include the title. When an excerpt exceeds the
    # actual token budget of the direct run, only embed the displayed part.
    tick = monotonic()
    with (SOURCE / "public/pages/texts.jsonl").open() as stream:
        texts = [json.loads(line) for line in stream]
    vec = np.load(SOURCE / "public/vectors.npy", mmap_mode="r")
    clipped, used = {}, set()
    for t, g in data.items():
        for cut, row in zip(g["cutoffs"], g["trace"], strict=True):
            for arm in SEARCH:
                for a in row["articles"][arm]:
                    if a is None:
                        continue
                    j = a["token"]
                    full = clean(texts[j])
                    excerpt = " ".join(full.split()[:WORDS])
                    assert 0 < cut - a["timestamp"] <= 336 * 3600
                    assert len(excerpt.split()) == a["words"] and digest(excerpt) == a["text_hash"]
                    if a["source"] in training[t]["names"]:
                        used.add(j)
                        if full != excerpt:
                            clipped[j] = excerpt
    cache = RESULT / "excerpts.json"
    ext = {str(j): digest(clipped[j]) for j in sorted(clipped)}
    if not cache.exists():
        import torch
        from wire_vectors import Encoder
        torch.set_num_threads(1)
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        assert not torch.cuda.is_available()
        z = Encoder("cpu").encode([clipped[int(j)] for j in ext]) if ext else []
        publish(cache, dict(sha256=ext, vectors={j: v.tolist() for j, v in zip(ext, z, strict=True)},
                            model="Qwen3-Embedding-0.6B", device="cpu", seed=SEED,
                            utc=utc(), seconds=monotonic()-tick))
    saved = read(cache)
    assert saved["sha256"] == ext
    result = {i: np.asarray(saved["vectors"][str(i)], dtype=np.float32) if i in clipped else vec[i]
              for i in used}
    np.testing.assert_allclose(np.linalg.norm(list(result.values()), axis=1), 1., atol=1e-5)
    return result


def prepare():
    check_sources()
    history = sealed("history")
    values = {}
    for t in TASKS:
        note, part = archive(SOURCE / "value", t, "output", ("first", "second", "prior", "names", "mu", "w"))
        assert note["seeds"] == SEEDS
        values[t] = dict(**part, note=note)
    return history, values, articles(history, values)


if __name__ == "__main__":
    history, values, vectors = prepare()
    print("Matched excerpts", len(vectors), "fresh", len(read(RESULT / "excerpts.json")["sha256"]))
