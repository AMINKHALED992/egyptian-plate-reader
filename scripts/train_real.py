#!/usr/bin/env python3
"""Train the glyph classifier on the EALPR real plate-crop characters.

Data: https://github.com/ahmedramadan96/EALPR  (academic use, cite the paper).
The crops are not redistributed with this project; clone the repo next to it and
point --data at it.

    python3 scripts/train_real.py --data ../EALPR

The split is by source plate id, so crops cut from the same plate never appear
in both train and test.
"""
import argparse
import collections
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anpr.cnn import GlyphCNN, softmax_xent
from anpr.synth import _fit

REAL_CLASSES = "أبجدرسصطعفقلمنھوى" + "١٢٣٤٥٦٧٨٩"
PAT = re.compile(r"^(.+?)-(.+?)-(\d+)\.png$")


def load(data_dir):
    d = os.path.join(data_dir, "EALPR- LP characters dataset", "Characters")
    X, y, groups = [], [], []
    for f in sorted(os.listdir(d)):
        m = PAT.match(f)
        if not m:
            continue
        ch = m.group(2)
        if ch not in REAL_CLASSES:
            continue
        g = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if g.mean() > 127:          # make the glyph bright, background dark
            g = 255 - g
        X.append(_fit(g, canvas=24).astype(np.float32) / 255.0)
        y.append(REAL_CLASSES.index(ch))
        groups.append(m.group(1))
    return np.stack(X)[:, None], np.array(y), np.array(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../EALPR")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--out", default="models/glyph_cnn_ealpr.npz")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(
            "EALPR data not found at %r. Clone it first (see README):\n"
            "  git clone --filter=blob:none --sparse https://github.com/ahmedramadan96/EALPR ../EALPR\n"
            "  cd ../EALPR && git sparse-checkout set \"EALPR- LP characters dataset\" \"EALPR- Plates dataset\""
            % args.data)

    X, y, g = load(args.data)
    plates = np.array(sorted(set(g)))
    rng = np.random.default_rng(0)
    rng.shuffle(plates)
    n_test = int(len(plates) * args.test_frac)
    test_plates = set(plates[:n_test])
    te = np.array([p in test_plates for p in g])
    xtr, ytr, xte, yte = X[~te], y[~te], X[te], y[te]
    print(f"crops {len(X)}  classes {len(REAL_CLASSES)}  plates {len(plates)}")
    print(f"train {len(xtr)} (plates {len(plates) - n_test})  test {len(xte)} (plates {n_test})")

    net = GlyphCNN(seed=0, n_classes=len(REAL_CLASSES))
    order = rng.permutation(len(xtr))
    for ep in range(args.epochs):
        lr = args.lr * (0.85 ** ep)
        losses = []
        for i in range(0, len(xtr), args.batch):
            idx = order[i:i + args.batch]
            cache = {}
            logits = net.forward(xtr[idx], cache)
            loss, dlog = softmax_xent(logits, ytr[idx])
            net.step(net.backward(dlog, cache), lr)
            losses.append(loss)
        acc = float((net.predict(xte) == yte).mean())
        print(f"epoch {ep + 1:2d}  loss {np.mean(losses):.3f}  held-out acc {acc:.4f}", flush=True)

    pred = net.predict(xte)
    print(f"\nheld-out glyph accuracy {float((pred == yte).mean()):.4f} on {len(yte)} crops")
    per = collections.defaultdict(lambda: [0, 0])
    for t, p in zip(yte, pred):
        per[REAL_CLASSES[t]][1] += 1
        per[REAL_CLASSES[t]][0] += int(t == p)
    for ch in REAL_CLASSES:
        c, n = per[ch]
        if n:
            print(f"  {ch}: {c}/{n} = {c / n:.2f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    net.save(args.out)
    json.dump({"classes": REAL_CLASSES, "source": "EALPR character crops",
               "test_plates": sorted(test_plates)},
              open(args.out.replace(".npz", ".json"), "w"), ensure_ascii=False, indent=1)
    print("saved", args.out, f"{os.path.getsize(args.out) / 1024:.0f} kB")


if __name__ == "__main__":
    main()
