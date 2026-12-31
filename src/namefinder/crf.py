"""A conditional random field (CRF): score a whole row of labels at once, not one word at a time.

    score(labels) = how well each label fits its word  +  how well each label follows the one before

A name like "New York City" should be B-LOC I-LOC I-LOC. The second part is what lets the model learn
that I-LOC cannot come straight after O.
"""
import numpy as np


def log_sum(x, axis):
    """log(sum(exp(x))) without the numbers getting too big for the computer."""
    top = x.max(axis=axis, keepdims=True)
    return (top + np.log(np.exp(x - top).sum(axis=axis, keepdims=True))).squeeze(axis)


def forward(fit, follow, start, end):
    """Add up the scores of every possible row of labels, without listing them.

    fit: (sentences, words, labels). before[:, t, k] covers all the ways to label words 0..t that end in label k.
    """
    before = np.empty_like(fit)
    before[:, 0] = start + fit[:, 0]
    for t in range(1, fit.shape[1]):
        before[:, t] = log_sum(before[:, t - 1, :, None] + follow, axis=1) + fit[:, t]
    return before, log_sum(before[:, -1] + end, axis=1)


def backward(fit, follow, end):
    """The same sum from the other side: all the ways to label the words after t."""
    after = np.empty_like(fit)
    after[:, -1] = end
    for t in range(fit.shape[1] - 2, -1, -1):
        after[:, t] = log_sum(follow + (fit[:, t + 1] + after[:, t + 1])[:, None, :], axis=2)
    return after


def loss_and_gradients(fit, y, follow, start, end):
    """Loss = -log P(right labels). Each gradient is (what the model expects) - (what is true)."""
    b, n, k = fit.shape
    s = np.arange(b)
    before, total = forward(fit, follow, start, end)
    after = backward(fit, follow, end)
    right = start[y[:, 0]] + end[y[:, -1]] + fit[s[:, None], np.arange(n), y].sum(1) + follow[y[:, :-1], y[:, 1:]].sum(1)
    chance = np.exp(before + after - total[:, None, None])  # P(word t has label k)
    truth = np.zeros_like(chance)
    truth[s[:, None], np.arange(n), y] = 1
    g_follow = np.zeros((k, k))
    for t in range(1, n):  # P(word t-1 has label i and word t has label j)
        g_follow += np.exp(before[:, t - 1, :, None] + follow + (fit[:, t] + after[:, t])[:, None, :] - total[:, None, None]).sum(0)
    np.add.at(g_follow, (y[:, :-1], y[:, 1:]), -1)
    return (total - right).sum(), chance - truth, g_follow, (chance[:, 0] - truth[:, 0]).sum(0), (chance[:, -1] - truth[:, -1]).sum(0)


def best_path(fit, follow, start, end):
    """Viterbi: like forward, but keep the best way to reach each label and not the sum of all ways."""
    b, n, _ = fit.shape
    score, back = start + fit[:, 0], np.empty(fit.shape, int)
    for t in range(1, n):
        ways = score[:, :, None] + follow
        back[:, t] = ways.argmax(1)
        score = ways.max(1) + fit[:, t]
    path = np.empty((b, n), int)
    path[:, -1] = (score + end).argmax(1)
    for t in range(n - 1, 0, -1):
        path[:, t - 1] = back[np.arange(b), t, path[:, t]]
    return path


class CRF:
    """With links=False the labels are chosen one by one. Everything else stays the same, which makes a fair comparison."""

    def __init__(self, n_features, n_labels, links=True):
        self.links = links
        self.p = {"words": np.zeros((n_features, n_labels), np.float32), "follow": np.zeros((n_labels, n_labels)),
                  "start": np.zeros(n_labels), "end": np.zeros(n_labels)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def step(self, X, y, rate, shrink):
        """X: rows of features for sentences of the same length, one after another. y: (sentences, words)."""
        fit = np.asarray(X @ self.p["words"]).reshape(*y.shape, -1).astype(float)
        loss, g_fit, g_follow, g_start, g_end = loss_and_gradients(fit, y, self.p["follow"], self.p["start"], self.p["end"])
        grads = {"words": X.T @ g_fit.reshape(-1, g_fit.shape[-1]).astype(np.float32)}
        if self.links:
            grads |= {"follow": g_follow, "start": g_start, "end": g_end}
        self.t += 1
        for k, g in grads.items():  # Adam
            g = g / len(y) + shrink * self.p[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            self.p[k] -= (rate * self.m[k] / (1 - 0.9 ** self.t) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)).astype(self.p[k].dtype)
        return loss

    def predict(self, X, n_words):
        fit = np.asarray(X @ self.p["words"]).reshape(-1, n_words, self.p["words"].shape[1])
        return best_path(fit, self.p["follow"], self.p["start"], self.p["end"])
