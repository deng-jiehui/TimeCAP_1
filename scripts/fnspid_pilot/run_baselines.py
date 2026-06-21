import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import config
from utils import ensure_dirs, read_jsonl, tokenize, write_json


LABELS = ["down", "stable", "up"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}


def macro_f1(y_true, y_pred):
    scores = []
    for cls in range(len(LABELS)):
        tp = sum(1 for y, p in zip(y_true, y_pred) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(y_true, y_pred) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(y_true, y_pred) if y == cls and p != cls)
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        scores.append(score)
    return float(sum(scores) / len(scores))


def accuracy(y_true, y_pred):
    return float(sum(1 for y, p in zip(y_true, y_pred) if y == p) / len(y_true)) if y_true else 0.0


def nll(y_true, probs):
    if not y_true:
        return 0.0
    eps = 1e-12
    return float(-sum(math.log(max(float(probs[i, y]), eps)) for i, y in enumerate(y_true)) / len(y_true))


def expected_calibration_error(y_true, probs, bins=10):
    if not y_true:
        return 0.0
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    total = len(y_true)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == bins - 1 and c == hi)]
        if not idx:
            continue
        acc = sum(1 for i in idx if preds[i] == y_true[i]) / len(idx)
        conf = sum(float(confidences[i]) for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(acc - conf)
    return float(ece)


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def standardize(train_x, *arrays):
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return [(arr - mean) / std for arr in arrays]


def train_softmax(x_train, y_train, x_val=None, y_val=None, epochs=250, lr=0.08, reg=1e-4):
    n, d = x_train.shape
    k = len(LABELS)
    w = np.zeros((d, k), dtype=np.float64)
    b = np.zeros((1, k), dtype=np.float64)
    y_onehot = np.eye(k)[y_train]
    for _ in range(epochs):
        probs = softmax(x_train @ w + b)
        grad_logits = (probs - y_onehot) / n
        grad_w = x_train.T @ grad_logits + reg * w
        grad_b = grad_logits.sum(axis=0, keepdims=True)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def price_features(sample):
    rows = sample["x_price"]
    last = rows[-1]
    returns = [float(r.get("return_1d", 0.0) or 0.0) for r in rows]
    volumes = [float(r.get("volume_zscore_20d", 0.0) or 0.0) for r in rows]
    closes = [float(r.get("adj_close", 0.0) or r.get("close", 0.0) or 0.0) for r in rows]
    momentum_5 = sum(returns[-5:])
    momentum_20 = sum(returns)
    vol_20 = float(np.std(np.array(returns), ddof=1)) if len(returns) > 1 else 0.0
    range_last = 0.0
    if float(last.get("low", 0.0) or 0.0) > 0:
        range_last = (float(last.get("high", 0.0) or 0.0) - float(last.get("low", 0.0) or 0.0)) / float(last.get("low", 1.0))
    return [
        float(last.get("return_1d", 0.0) or 0.0),
        float(last.get("volatility_5d", 0.0) or 0.0),
        float(last.get("volume_zscore_20d", 0.0) or 0.0),
        momentum_5,
        momentum_20,
        vol_20,
        range_last,
        closes[-1] / closes[0] - 1.0 if closes and closes[0] else 0.0,
        float(sample.get("retrieved_news_count", 0)),
    ]


def news_text(sample):
    chunks = []
    for news in sample.get("news_texts", []):
        chunks.append(str(news.get("title", "")))
        chunks.append(str(news.get("text", "")))
    return " ".join(chunks)


def build_vocab(train_samples, max_vocab=1500):
    df = Counter()
    for sample in train_samples:
        terms = set(tokenize(news_text(sample)))
        for term in terms:
            df[term] += 1
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "from",
        "this",
        "are",
        "was",
        "were",
        "will",
        "stock",
        "stocks",
        "shares",
        "market",
    }
    vocab = [term for term, _ in df.most_common(max_vocab + len(stop)) if term not in stop][:max_vocab]
    idf = {term: math.log((1 + len(train_samples)) / (1 + df[term])) + 1 for term in vocab}
    return {term: idx for idx, term in enumerate(vocab)}, idf


def text_features(sample, vocab, idf):
    vec = np.zeros(len(vocab), dtype=np.float64)
    counts = Counter(tokenize(news_text(sample)))
    total = sum(counts.values()) or 1
    for term, count in counts.items():
        idx = vocab.get(term)
        if idx is not None:
            vec[idx] = (count / total) * idf.get(term, 1.0)
    return vec


def matrix(samples, use_text=False, vocab=None, idf=None):
    rows = []
    labels = []
    for sample in samples:
        feats = np.array(price_features(sample), dtype=np.float64)
        if use_text:
            feats = np.concatenate([feats, text_features(sample, vocab, idf)])
        rows.append(feats)
        labels.append(LABEL_TO_ID[sample["label"]])
    return np.vstack(rows) if rows else np.zeros((0, 0)), np.array(labels, dtype=np.int64)


def evaluate(name, samples, use_text=False):
    by_split = defaultdict(list)
    for sample in samples:
        by_split[sample["split"]].append(sample)
    train = by_split["train"]
    val = by_split["val"]
    test = by_split["test"]
    if not train or not test:
        raise ValueError("Need non-empty train and test splits.")

    vocab, idf = ({}, {})
    if use_text:
        vocab, idf = build_vocab(train)

    x_train, y_train = matrix(train, use_text, vocab, idf)
    x_val, y_val = matrix(val, use_text, vocab, idf)
    x_test, y_test = matrix(test, use_text, vocab, idf)

    arrays = [x_train]
    if len(val):
        arrays.append(x_val)
    arrays.append(x_test)
    standardized = standardize(x_train, *arrays)
    x_train = standardized[0]
    if len(val):
        x_val = standardized[1]
        x_test = standardized[2]
    else:
        x_test = standardized[1]

    w, b = train_softmax(x_train, y_train)
    result = {
        "model": name,
        "train_samples": len(train),
        "val_samples": len(val),
        "test_samples": len(test),
        "vocab_size": len(vocab),
    }
    for split_name, x, y in [("train", x_train, y_train), ("test", x_test, y_test)]:
        probs = softmax(x @ w + b)
        pred = probs.argmax(axis=1)
        result[f"{split_name}_accuracy"] = accuracy(list(y), list(pred))
        result[f"{split_name}_macro_f1"] = macro_f1(list(y), list(pred))
        result[f"{split_name}_nll"] = nll(list(y), probs)
        result[f"{split_name}_ece"] = expected_calibration_error(list(y), probs)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight sanity baselines on FNSPID pilot JSONL.")
    parser.add_argument("--dataset", type=Path, default=config.RETRIEVED_JSONL)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR / "baselines")
    args = parser.parse_args()

    ensure_dirs(args.out_dir)
    samples = list(read_jsonl(args.dataset))
    price_result = evaluate("price_softmax", samples, use_text=False)
    text_result = evaluate("price_tfidf_softmax", samples, use_text=True)
    results = [price_result, text_result]

    write_json(args.out_dir / "baseline_results.json", results)
    with (args.out_dir / "baseline_results.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = sorted({key for row in results for key in row})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote baseline results to {args.out_dir}")


if __name__ == "__main__":
    main()

