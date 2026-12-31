import os
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("DATA_DIR", "data"))
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]  # B = first word of a name, I = later word, O = not a name


def read(split):
    """Returns [(words, label numbers)]."""
    t = pd.read_parquet(DATA / f"wikiann_{split}.parquet")
    return [(list(w), [int(x) for x in n]) for w, n in zip(t["tokens"], t["ner_tags"])]
