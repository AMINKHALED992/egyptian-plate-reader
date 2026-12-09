#!/usr/bin/env python3
"""Glyph accuracy of every classifier on the held-out real EALPR crops.

    python3 scripts/eval_glyphs.py --data ../EALPR
"""
import argparse
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anpr.cnn import GlyphCNN
from anpr.ocr import EALPRCNNOCR, TemplateOCR
from anpr.synth import CLASSES, _fit

PAT = re.compile(r"^(.+?)-(.+?)-(\d+)\.png$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../EALPR")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(
            "EALPR data not found at %r. Clone it first (see README):\n"
            "  git clone --filter=blob:none --sparse https://github.com/ahmedramadan96/EALPR ../EALPR\n"
            "  cd ../EALPR && git sparse-checkout set \"EALPR- LP characters dataset\" \"EALPR- Plates dataset\""
            % args.data)
    real = json.load(open("models/glyph_cnn_ealpr.json", encoding="utf-8"))["classes"]
    held = set(json.load(open("models/glyph_cnn_ealpr.json", encoding="utf-8"))["test_plates"])
    d = os.path.join(args.data, "EALPR- LP characters dataset", "Characters")

    X, y = [], []
    for f in sorted(os.listdir(d)):
        m = PAT.match(f)
        if not m or m.group(1) not in held:
            continue
        ch = m.group(2)
        if ch not in real:
            continue
        g = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if g.mean() > 127:
            g = 255 - g
        X.append(_fit(g, canvas=24).astype(np.float32) / 255.0)
        y.append(ch)
    X = np.stack(X)[:, None]
    print(f"held-out real crops: {len(y)}")

    net = GlyphCNN(n_classes=len(real)).load("models/glyph_cnn_ealpr.npz")
    pred = [real[i] for i in net.predict(X)]
    print(f"  EALPR-trained CNN   {sum(p == t for p, t in zip(pred, y)) / len(y):.4f}")

    net2 = GlyphCNN(n_classes=len(CLASSES)).load("models/glyph_cnn.npz")
    pred2 = [CLASSES[i] for i in net2.predict(X)]
    print(f"  synthetic-trained   {sum(p == t for p, t in zip(pred2, y)) / len(y):.4f}")

    tpl = TemplateOCR()
    ok = 0
    for i, t in enumerate(y):
        ok += int(tpl.classify((X[i, 0] * 255).astype(np.uint8))["char"] == t)
    print(f"  template matcher    {ok / len(y):.4f}")


if __name__ == "__main__":
    main()
