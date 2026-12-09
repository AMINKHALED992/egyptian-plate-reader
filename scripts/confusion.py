#!/usr/bin/env python3
"""Confusion matrix of the EALPR-trained CNN on held-out real glyph crops.

    python3 scripts/confusion.py --data ../EALPR     # -> results/confusion_glyphs.png + .csv
"""
import argparse, csv, json, os, re, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anpr.cnn import GlyphCNN
from anpr.synth import _fit

PAT = re.compile(r"^(.+?)-(.+?)-(\d+)\.png$")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="../EALPR")
    a = ap.parse_args()
    meta = json.load(open("models/glyph_cnn_ealpr.json", encoding="utf-8"))
    cls, held = list(meta["classes"]), set(meta["test_plates"])
    d = os.path.join(a.data, "EALPR- LP characters dataset", "Characters")
    X, y = [], []
    for f in sorted(os.listdir(d)):
        m = PAT.match(f)
        if not m or m.group(1) not in held or m.group(2) not in cls: continue
        g = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
        if g is None: continue
        if g.mean() > 127: g = 255 - g
        X.append(_fit(g, canvas=24).astype(np.float32) / 255.0); y.append(cls.index(m.group(2)))
    net = GlyphCNN(n_classes=len(cls)).load("models/glyph_cnn_ealpr.npz")
    p = net.predict(np.stack(X)[:, None])
    n = len(cls); M = np.zeros((n, n), int)
    for t, q in zip(y, p): M[t, q] += 1
    os.makedirs("results", exist_ok=True)
    with open("results/confusion_glyphs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["true\\pred"] + cls); [w.writerow([cls[i]] + list(M[i])) for i in range(n)]
    acc = np.trace(M) / M.sum()
    print(f"held-out glyphs {M.sum()}  accuracy {acc:.4f}")
    off = [(M[i, j], cls[i], cls[j]) for i in range(n) for j in range(n) if i != j and M[i, j]]
    for c, t, q in sorted(off, reverse=True)[:8]: print(f"  true {t} read as {q}: {c}")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in fm.findSystemFonts():
        if "Arabic" in f or "Naskh" in f or "Kufi" in f: fm.fontManager.addfont(f)
    names = {f.name for f in fm.fontManager.ttflist}
    for fam in ("Noto Sans Arabic", "Noto Naskh Arabic", "Noto Kufi Arabic", "DejaVu Sans"):
        if fam in names: plt.rcParams["font.family"] = [fam, "DejaVu Sans"]; break
    R = M / np.maximum(M.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(cls); ax.set_yticklabels(cls)
    for i in range(n):
        for j in range(n):
            if M[i, j]: ax.text(j, i, M[i, j], ha="center", va="center", fontsize=6, color="white" if R[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true (EALPR label)")
    ax.set_title(f"EALPR CNN, held-out real glyphs (n={M.sum()}, accuracy {acc:.3f})\nrows normalised, cells show counts")
    fig.tight_layout(); fig.savefig("results/confusion_glyphs.png", dpi=130)
if __name__ == "__main__": main()
