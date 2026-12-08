"""Train the included character transformer on an original synthetic weather corpus."""
import argparse
import itertools
from pathlib import Path

import numpy as np


def make_reports():
    observations = ["the wind is light", "the sky is clear", "rain is likely",
                    "the air is cool", "fog is lifting", "clouds are gathering"]
    places = ["along the coast", "above the hills", "over the valley", "near the lake"]
    times = ["at dawn", "this evening", "by noon", "tonight"]
    return [f"{what} {where} {when}. " for what, where, when in
            itertools.product(observations, places, times)]


def softmax(scores):
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


def forward(p, tokens):
    length = tokens.shape[1]
    x = p["embedding"][tokens] + p["position"][:length]
    q, k, v = [x @ p[name].T for name in ("query", "key", "value")]
    scores = q @ k.swapaxes(1, 2) / np.sqrt(np.float32(q.shape[-1]))
    scores[:, np.triu_indices(length, 1)[0], np.triu_indices(length, 1)[1]] = -np.inf
    attention = softmax(scores)
    mix = attention @ v
    residual = x + mix @ p["output"].T
    hidden = np.maximum(residual @ p["up"].T, 0)
    state = residual + hidden @ p["down"].T
    return state @ p["head"].T, (x, q, k, v, attention, mix, residual, hidden, state)


def gradients(p, tokens, targets):
    logits, (x, q, k, v, att, mix, residual, hidden, state) = forward(p, tokens)
    probs = softmax(logits)
    batch, length = targets.shape
    index = (np.arange(batch)[:, None], np.arange(length), targets)
    loss = -np.log(np.maximum(probs[index], 1e-12)).mean()
    probs[index] -= 1
    probs /= targets.size

    def weight_grad(dy, inputs):
        return dy.reshape(-1, dy.shape[-1]).T @ inputs.reshape(-1, inputs.shape[-1])

    g = {"head": weight_grad(probs, state)}
    ds = probs @ p["head"]
    g["down"] = weight_grad(ds, hidden)
    dh = (ds @ p["down"]) * (hidden > 0)
    g["up"] = weight_grad(dh, residual)
    dr = ds + dh @ p["up"]
    g["output"] = weight_grad(dr, mix)
    dm = dr @ p["output"]
    dv = att.swapaxes(1, 2) @ dm
    da = dm @ v.swapaxes(1, 2)
    da = att * (da - (da * att).sum(axis=-1, keepdims=True)) / np.sqrt(np.float32(q.shape[-1]))
    dx = dr.copy()
    for name, delta in (("query", da @ k), ("key", da.swapaxes(1, 2) @ q), ("value", dv)):
        g[name] = weight_grad(delta, x)
        dx += delta @ p[name]
    g["position"] = dx.sum(axis=0)
    g["embedding"] = np.zeros_like(p["embedding"])
    np.add.at(g["embedding"], tokens, dx)
    return loss, g


def train(steps, destination):
    rng = np.random.default_rng(42)
    reports = make_reports()
    vocab = "".join(sorted(set("".join(reports))))
    stream = np.array([vocab.index(ch) for ch in "".join(rng.permutation(reports))])
    width, context = 24, 48
    shapes = {"embedding": (len(vocab), width), "position": (context, width),
              **{n: (width, width) for n in ("query", "key", "value", "output")},
              "up": (2 * width, width), "down": (width, 2 * width), "head": (len(vocab), width)}
    p = {k: rng.normal(0, 0.10, shape).astype("f") for k, shape in shapes.items()}
    m, v = ({k: np.zeros_like(w) for k, w in p.items()} for _ in range(2))
    for step in range(1, steps + 1):
        starts = rng.integers(0, len(stream) - context, size=(16, 1))
        ids = starts + np.arange(context)
        loss, grads = gradients(p, stream[ids], stream[ids + 1])
        for name, g in grads.items():
            m[name] = 0.9 * m[name] + 0.1 * g
            v[name] = 0.999 * v[name] + 0.001 * g * g
            p[name] -= 0.004 * (m[name] / (1 - 0.9 ** step)) / (np.sqrt(v[name] / (1 - 0.999 ** step)) + 1e-8)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "weather.model").open("w", encoding="ascii", newline="\n") as out:
        print("WEATHER1", len(vocab), context, width, file=out)
        print(*map(ord, vocab), file=out)
        for weights in p.values():
            np.savetxt(out, weights, fmt="%.8g")
    sample = np.array([[vocab.index(c) for c in "the "]])
    np.savetxt(destination / "reference.txt", forward(p, sample)[0][0, -1], fmt="%.8g")
    print(f"Trained {steps} steps, final batch cross-entropy {loss:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "model")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    train(args.steps, args.output)
