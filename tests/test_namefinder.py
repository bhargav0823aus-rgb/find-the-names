from itertools import product

import numpy as np
import pytest
from scipy import sparse

from namefinder.crf import CRF, best_path, forward, loss_and_gradients
from namefinder.evaluate import broken, names_in, score
from namefinder.features import Features, describe, shape

RNG = np.random.default_rng(0)
K, N = 3, 4
FIT, FOLLOW, START, END = RNG.normal(size=(2, N, K)), RNG.normal(size=(K, K)), RNG.normal(size=K), RNG.normal(size=K)


def total(fit, path):
    return START[path[0]] + END[path[-1]] + sum(fit[t, k] for t, k in enumerate(path)) + sum(FOLLOW[a, b] for a, b in zip(path, path[1:]))


def test_forward_adds_up_every_possible_row_of_labels():
    _, z = forward(FIT, FOLLOW, START, END)
    for s in range(2):
        assert z[s] == pytest.approx(np.log(sum(np.exp(total(FIT[s], p)) for p in product(range(K), repeat=N))))


def test_viterbi_finds_the_best_of_them():
    for s, path in enumerate(best_path(FIT, FOLLOW, START, END)):
        assert tuple(path) == max(product(range(K), repeat=N), key=lambda p: total(FIT[s], p))


def test_gradients_match_small_nudges():
    y, eps = np.array([[0, 1, 2, 1], [2, 2, 0, 1]]), 1e-6
    args = [FIT, y, FOLLOW, START, END]
    _, g_fit, g_follow, g_start, g_end = loss_and_gradients(*args)
    for where, g in ((0, g_fit), (2, g_follow), (3, g_start), (4, g_end)):
        for i in np.ndindex(args[where].shape):
            up, down = list(args), list(args)
            up[where], down[where] = args[where].copy(), args[where].copy()
            up[where][i] += eps
            down[where][i] -= eps
            assert (loss_and_gradients(*up)[0] - loss_and_gradients(*down)[0]) / (2 * eps) == pytest.approx(g[i], abs=1e-5)


def test_without_links_it_is_an_ordinary_classifier():
    zero = np.zeros(K)
    loss, *_ = loss_and_gradients(FIT, np.zeros((2, N), int), np.zeros((K, K)), zero, zero)
    p = np.exp(FIT) / np.exp(FIT).sum(-1, keepdims=True)
    assert loss == pytest.approx(-np.log(p[..., 0]).sum())


def test_learns_a_rule_that_needs_links():
    """Every word looks the same. Only the pattern of labels (0, 1, 2, 0, 1, 2) can be learned."""
    X, y = sparse.csr_matrix(np.ones((6, 1), np.float32)), np.array([[0, 1, 2, 0, 1, 2]])
    with_links, without = CRF(1, 3), CRF(1, 3, links=False)
    for _ in range(300):
        with_links.step(X, y, 0.1, 0)
        without.step(X, y, 0.1, 0)
    assert (with_links.predict(X, 6) == y).all() and not (without.predict(X, 6) == y).all()


def test_names_and_scores():
    assert names_in(["B-PER", "I-PER", "O", "B-LOC"]) == {(0, 2, "PER"), (3, 4, "LOC")}
    assert names_in(["B-PER", "B-PER", "I-LOC"]) == {(0, 1, "PER"), (1, 2, "PER"), (2, 3, "LOC")}
    s = score([["B-PER", "I-PER", "O", "B-LOC"]], [["B-PER", "O", "O", "B-LOC"]])
    assert s["all"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5} and s["LOC"]["f1"] == 1  # half a name does not count
    assert broken(["I-PER", "I-PER", "O", "I-LOC", "B-LOC", "I-PER"]) == 3


def test_features():
    assert [shape(w) for w in ("Paris", "NASA", "1990s", "O'Neil", "the")] == ["Xx", "X", "dx", "X'Xx", "x"]
    assert "after=city" in describe(["York", "City"], 0) and "before=nothing" in describe(["York", "City"], 0)
    f = Features().fit([["New", "York"], ["New", "Delhi"]])
    assert f.transform(["New"]).shape == (1, len(f.names))
