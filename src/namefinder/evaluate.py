"""Train the same model with and without links between labels, and compare whole names, not single words."""
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

from .crf import CRF
from .data import LABELS, read
from .features import Features


def names_in(labels):
    """[B-PER, I-PER, O] -> {(0, 2, "PER")}. An I with nothing to continue starts a new name, as in the usual scoring script."""
    out, start, kind = set(), None, None
    for i, tag in enumerate(list(labels) + ["O"]):
        prefix, _, k = tag.partition("-")
        if start is not None and (prefix != "I" or k != kind):
            out.add((start, i, kind))
            start = None
        if prefix == "B" or (prefix == "I" and start is None):
            start, kind = i, k
    return out


def score(truth, guess):
    right, want, got = Counter(), Counter(), Counter()
    for t, g in zip(truth, guess):
        t, g = names_in(t), names_in(g)
        for s, c in ((t, want), (g, got), (t & g, right)):
            c.update(k for *_, k in s)
            c["all"] += len(s)
    out = {}
    for k in ("all", "PER", "ORG", "LOC"):
        p, r = right[k] / max(got[k], 1), right[k] / max(want[k], 1)
        out[k] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
    return out


def broken(labels):
    """How many labels are impossible, such as I-PER straight after O?"""
    return sum(b[0] == "I" and (a == "O" or a[2:] != b[2:]) for a, b in zip(["O"] + list(labels), labels))


def batches(items, size, rng=None):
    """Sentences of the same length go together, so no padding is needed."""
    by_length = defaultdict(list)
    for i, (X, _) in enumerate(items):
        by_length[X.shape[0]].append(i)
    out = []
    for group in by_length.values():
        if rng is not None:
            rng.shuffle(group)
        out += [group[i:i + size] for i in range(0, len(group), size)]
    if rng is not None:
        rng.shuffle(out)
    return out


def predict(model, items):
    out = [None] * len(items)
    for ids in batches(items, 256):
        for i, path in zip(ids, model.predict(sparse.vstack([items[i][0] for i in ids]), items[ids[0]][0].shape[0])):
            out[i] = [LABELS[k] for k in path]
    return out


def train(items, val, n_features, links, rounds=8, rate=0.02, shrink=1e-5, seed=0):
    model, rng, best = CRF(n_features, len(LABELS), links), np.random.default_rng(seed), (-1, None, 0)
    truth = [[LABELS[k] for k in y] for _, y in val]
    for r in range(1, rounds + 1):
        loss = sum(model.step(sparse.vstack([items[i][0] for i in ids]), np.array([items[i][1] for i in ids]), rate, shrink)
                   for ids in batches(items, 64, rng))
        f1 = score(truth, predict(model, val))["all"]["f1"]
        print(f"links={links} round {r} loss {loss / len(items):.3f} validation F1 {f1:.4f}", flush=True)
        if f1 > best[0]:
            best = (f1, {k: v.copy() for k, v in model.p.items()}, r)
    model.p = best[1]
    return model, best[0], best[2]


def capitals(words):
    """Baseline: every run of capitalised words is a name. The type is always the most common one, place."""
    out = []
    for i, w in enumerate(words):
        out.append(("I-LOC" if out and out[-1] != "O" else "B-LOC") if w[:1].isupper() else "O")
    return out


def main():
    start = time.time()
    raw = {s: read(s) for s in ("train", "validation", "test")}
    f = Features().fit([w for w, _ in raw["train"]])
    items = {s: [(f.transform(w), y) for w, y in rows] for s, rows in raw.items()}
    truth = [[LABELS[k] for k in y] for _, y in raw["test"]]
    print(f"{len(f.names):,} features, {time.time() - start:.0f}s", flush=True)
    report = {"sentences": {s: len(r) for s, r in raw.items()}, "features": len(f.names), "test": {"every capitalised word is a place": score(truth, [capitals(w) for w, _ in raw["test"]])}}
    guesses = {}
    for name, links in (("one word at a time", False), ("CRF", True)):
        t = time.time()
        model, val_f1, rounds = train(items["train"], items["validation"], len(f.names), links)
        guesses[name] = predict(model, items["test"])
        report["test"][name] = {**score(truth, guesses[name]), "impossible_labels": sum(map(broken, guesses[name])), "validation_f1": val_f1,
                                "best_round": rounds, "train_seconds": round(time.time() - t)}
    report["impossible_labels_in_truth"] = sum(map(broken, truth))
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(300):  # is the gain real? redraw the test sentences many times
        pick = rng.integers(0, len(truth), len(truth))
        a, b = (score([truth[i] for i in pick], [guesses[n][i] for i in pick])["all"]["f1"] for n in ("CRF", "one word at a time"))
        gaps.append(a - b)
    report["gain_from_links_95ci"] = [round(float(x), 4) for x in np.percentile(gaps, (2.5, 97.5))]
    report["follow"] = [[round(float(x), 2) for x in row] for row in model.p["follow"]]
    report["start"] = [round(float(x), 2) for x in model.p["start"]]
    w = model.p["words"]
    report["strongest_clues"] = {LABELS[k]: [f.names[i] for i in np.argsort(-w[:, k])[:10]] for k in range(1, 7)}
    fixed = [i for i in range(len(truth)) if guesses["CRF"][i] == truth[i] != guesses["one word at a time"][i]]
    wrong = [i for i in range(len(truth)) if guesses["CRF"][i] != truth[i]]
    show = lambda i: {"words": raw["test"][i][0], "truth": truth[i], "one word at a time": guesses["one word at a time"][i], "CRF": guesses["CRF"][i]}
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/examples.json").write_text(json.dumps({"fixed": [show(i) for i in fixed[:60]], "wrong": [show(i) for i in wrong[:80]]}, ensure_ascii=False), encoding="utf-8")
    mix = Counter()
    for t, g in zip(truth, guesses["CRF"]):
        t, g = names_in(t), names_in(g)
        spans = {(a, b): k for a, b, k in t}
        for a, b, k in g - t:
            mix["right words, wrong type" if (a, b) in spans else "wrong edges" if any(a < d and c < b for c, d, _ in t) else "not a name"] += 1
        mix["missed completely"] += sum(not any(a < d and c < b for c, d, _ in g) for a, b, _ in t)
    report["kinds_of_mistake"] = dict(mix)
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("follow", "start")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
