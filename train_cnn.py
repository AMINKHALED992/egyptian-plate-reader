#!/usr/bin/env python3
"""Train the glyph classifier on synthetic renderings.

    python3 train_cnn.py --per-class 400 --epochs 12

Training data is generated, never taken from the sample photos, so the accuracy
measured on samples/ is a fair test of the classifier.
"""
import argparse
import os
import time

import numpy as np

from anpr.cnn import GlyphCNN, softmax_xent
from anpr.synth import CLASSES, make_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="models/glyph_cnn.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    print("generating training glyphs ...")
    xtr, ytr = make_dataset(per_class=args.per_class, seed=args.seed)
    xva, yva = make_dataset(per_class=max(60, args.per_class // 5), seed=args.seed + 100)
    print(f"train {xtr.shape} val {xva.shape} classes {len(CLASSES)} ({time.time() - t0:.1f}s)")

    net = GlyphCNN(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    n = len(xtr)
    best = -1.0
    for ep in range(args.epochs):
        order = rng.permutation(n)
        lr = args.lr * (0.85 ** ep)
        losses = []
        for i in range(0, n, args.batch):
            idx = order[i:i + args.batch]
            cache = {}
            logits = net.forward(xtr[idx], cache)
            loss, dlog = softmax_xent(logits, ytr[idx])
            net.step(net.backward(dlog, cache), lr)
            losses.append(loss)
        acc = float((net.predict(xva) == yva).mean())
        print(f"epoch {ep + 1:2d}  loss {np.mean(losses):.3f}  val acc {acc:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            net.save(args.out)
    print(f"best val acc {best:.3f} -> {args.out} ({os.path.getsize(args.out) / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
