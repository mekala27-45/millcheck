"""Train Millcheck and export the weights and held-out replay. Only NumPy is needed."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Faults.NNA"
SHA256 = "33e52f6612e79431996b241399453f1687b08d73ff8b82fb584ee491f40c5678"
SEED = 198
CLASSES = 7


def load(path=DATA):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected Faults.NNA. Check the source file before retraining.")
    rows = np.loadtxt(io.BytesIO(raw), delimiter="\t")
    targets = rows[:, 27:]
    if (rows.shape != (1941, 34) or not np.isfinite(rows).all()
            or not np.isin(targets, [0, 1]).all() or not (targets.sum(axis=1) == 1).all()):
        raise ValueError("Expected 27 finite measurements and one of seven fault classes.")
    return rows[:, :27], targets.argmax(axis=1)


def split(x, seed=SEED):
    """Shuffle unique measurement vectors. Never use class-sorted row numbers."""
    unique, inverse = np.unique(x, axis=0, return_inverse=True)
    ids = np.random.default_rng(seed).permutation(len(unique))
    # Give all copies of a measurement the same assignment, independent of file order.
    rank = np.argsort(ids)[inverse.ravel()]
    n = len(ids) // 5
    order = np.argsort(rank, kind="stable")
    borders = np.searchsorted(rank[order], [len(ids) - 2 * n, len(ids) - n])
    return np.split(order, borders)


def standardize(x):
    scale = x.std(axis=0)
    return x.mean(axis=0), np.where(scale > 0, scale, 1.0)


def forward(x, layers):
    values = [x]
    for i, (w, b) in enumerate(layers):
        z = values[-1] @ w + b
        values.append(np.maximum(0.0, z) if i + 1 < len(layers) else z)
    return values


def log_probs(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def nll(logits, y):
    return float(-log_probs(logits)[np.arange(len(y)), y].mean())


def gradients(x, y, layers):
    values = forward(x, layers)
    error = np.exp(log_probs(values[-1]))
    error[np.arange(len(y)), y] -= 1.0
    error /= len(y)
    grads = []
    for i in reversed(range(len(layers))):
        grads.append((values[i].T @ error, error.sum(axis=0)))
        if i:
            error = (error @ layers[i][0].T) * (values[i] > 0)
    return grads[::-1]


def fit(x, y, hidden, *, epochs=60):
    """Adam over minibatches with an L2 penalty on weights only."""
    rng = np.random.default_rng(SEED)
    sizes = [x.shape[1], *hidden, CLASSES]
    layers = [(rng.normal(0, np.sqrt(2 / m), (m, n)), np.zeros(n))
              for m, n in zip(sizes, sizes[1:])]
    moments = [(np.zeros_like(p), np.zeros_like(p)) for layer in layers for p in layer]
    rate = 0.002 if hidden else 0.01
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            batch = order[start:start + 64]
            step += 1
            grads = gradients(x[batch], y[batch], layers)
            for i, (layer, pair) in enumerate(zip(layers, grads)):
                for j, (param, grad) in enumerate(zip(layer, pair)):
                    if j == 0:
                        grad += 0.0005 * param
                    m, v = moments[2 * i + j]
                    m[:] = 0.9 * m + 0.1 * grad
                    v[:] = 0.999 * v + 0.001 * grad ** 2
                    param -= rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    return layers


def temperature(z, y):
    """Calibration NLL is convex in inverse temperature. Bisect its derivative."""
    lo, hi = 0.05, 20.0
    observed = z[np.arange(len(y)), y]
    for _ in range(50):
        midpoint = (lo + hi) / 2
        expected = (np.exp(log_probs(z * midpoint)) * z).sum(axis=1)
        if (expected - observed).mean() > 0:
            hi = midpoint
        else:
            lo = midpoint
    candidate = 2 / (lo + hi)
    return candidate if nll(z / candidate, y) < nll(z, y) else 1.0


def metrics(z, y):
    p = np.exp(log_probs(z))
    pred = p.argmax(axis=1)
    correct = pred == y
    cm = np.zeros((CLASSES, CLASSES), dtype=int)
    np.add.at(cm, (y, pred), 1)
    f1 = 2 * np.diag(cm) / np.maximum(1, cm.sum(axis=0) + cm.sum(axis=1))
    confidence = p.max(axis=1)
    bins = np.minimum(9, (10 * confidence).astype(int))
    gaps = np.bincount(bins, weights=correct - confidence)
    return {
        "accuracy": float(correct.mean()), "macro_f1": float(f1.mean()),
        "log_loss": nll(z, y), "ece": float(np.abs(gaps).sum() / len(y)),
    }


def train(split_seed=SEED):
    x, y = load()
    train_ids, cal, test = split(x, split_seed)
    mean, scale = standardize(x[train_ids])
    features = (x - mean) / scale
    linear = fit(features[train_ids], y[train_ids], [])
    layers = fit(features[train_ids], y[train_ids], [48, 24])
    t = temperature(forward(features[cal], layers)[-1], y[cal])
    linear_t = temperature(forward(features[cal], linear)[-1], y[cal])

    # Neither the optimizer nor either calibration fit sees any test labels.
    logits = forward(features[test], layers)[-1]
    linear_logits = forward(features[test], linear)[-1]
    model = {
        "seed": split_seed, "source_sha256": SHA256,
        "mean": mean.tolist(), "scale": scale.tolist(),
        "layers": [{"w": w.tolist(), "b": b.tolist()} for w, b in layers],
        "temperature": t,
        "metrics": {
            "train": len(train_ids), "calibration": len(cal), "test": len(test),
            "baseline": metrics(linear_logits / linear_t, y[test]),
            "before": metrics(logits, y[test]), "after": metrics(logits / t, y[test]),
        },
    }
    probs = np.exp(log_probs(logits / t))
    baseline = np.exp(log_probs(linear_logits / linear_t))
    cases = [{"id": int(i + 1), "x": x[i].tolist(), "y": int(y[i]),
              "p": p.tolist(), "linear": linear_p.tolist()}
             for i, p, linear_p in zip(test, probs, baseline, strict=True)]
    return model, cases


def main():
    model, cases = train()
    folder = ROOT / "docs"
    folder.mkdir(exist_ok=True)
    for name, data in [("model", model), ("cases", cases)]:
        raw = json.dumps(data, allow_nan=False, separators=(",", ":"))
        (folder / f"{name}.json").write_text(raw + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(model["metrics"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
