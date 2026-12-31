"""Describe each word with simple facts about itself and its neighbours."""
import re
from collections import Counter

import numpy as np
from scipy import sparse


def shape(word):
    """Paris -> Xx, NASA -> X, 1990s -> dx, O'Neil -> X'Xx"""
    letters = re.sub(r"[^\W\d_]", lambda m: "X" if m[0].isupper() else "x", word)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"\d", "d", letters))  # digits last, or "d" would be read as a letter


def describe(words, i):
    w = words[i]
    low = w.lower()
    out = [f"word={low}", f"shape={shape(w)}", f"start={low[:3]}", f"end={low[-3:]}", f"end2={low[-2:]}", "always"]
    for name, j in (("before", i - 1), ("after", i + 1)):
        if 0 <= j < len(words):
            out += [f"{name}={words[j].lower()}", f"{name} shape={shape(words[j])}", f"shape pair {name}={shape(w)} {shape(words[j])}"]
        else:
            out.append(f"{name}=nothing")
    if i > 1:
        out.append(f"two before={words[i - 2].lower()}")
    if i + 2 < len(words):
        out.append(f"two after={words[i + 2].lower()}")
    return out


class Features:
    def fit(self, sentences, at_least=2):
        counts = Counter(f for words in sentences for i in range(len(words)) for f in describe(words, i))
        self.names = sorted(f for f, c in counts.items() if c >= at_least)
        self.index = {f: i for i, f in enumerate(self.names)}
        return self

    def transform(self, words):
        rows = [[self.index[f] for f in describe(words, i) if f in self.index] for i in range(len(words))]
        ends = np.cumsum([0] + [len(r) for r in rows])
        cols = np.array([c for r in rows for c in r], dtype=np.int64)
        return sparse.csr_matrix((np.ones(len(cols), np.float32), cols, ends), (len(words), len(self.names)))
