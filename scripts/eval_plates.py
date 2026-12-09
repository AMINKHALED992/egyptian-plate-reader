#!/usr/bin/env python3
"""Evaluate the reader on EALPR plate crops, held-out plates only.

Ground truth is rebuilt from the YOLO character boxes: their class ids are
mapped to characters with models/ealpr_class_map.json (verified against the
filename labels of the character crops, 1923/1923 plates agree), the digit
boxes are sorted by x, and that order is the plate number.

Only plates held out of classifier training are used, because the character
crops were cut from the same plates.

    python3 scripts/eval_plates.py --data ../EALPR --ocr ealpr
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anpr import ocr as ocr_mod, segment

DIGITS = set("٠١٢٣٤٥٦٧٨٩")


def load_map(path):
    return {int(k): v for k, v in json.load(open(path, encoding="utf-8")).items()}


def build_ocr(kind):
    if kind == "template":
        return ocr_mod.TemplateOCR()
    if kind == "cnn":
        return ocr_mod.CNNOCR()
    return ocr_mod.EALPRCNNOCR()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../EALPR")
    ap.add_argument("--ocr", default="ealpr", choices=("ealpr", "cnn", "template"))
    ap.add_argument("--map", default="models/ealpr_class_map.json")
    ap.add_argument("--meta", default="models/glyph_cnn_ealpr.json")
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-gt-digits", type=int, default=3)
    ap.add_argument("--min-digits", type=int, default=3)
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(
            "EALPR data not found at %r. Clone it first (see README):\n"
            "  git clone --filter=blob:none --sparse https://github.com/ahmedramadan96/EALPR ../EALPR\n"
            "  cd ../EALPR && git sparse-checkout set \"EALPR- LP characters dataset\" \"EALPR- Plates dataset\""
            % args.data)

    cmap = load_map(args.map)
    held = set(json.load(open(args.meta, encoding="utf-8"))["test_plates"])
    plates_dir = os.path.join(args.data, "EALPR- Plates dataset")
    labels_dir = os.path.join(args.data, "EALPR- LP characters dataset", "Characters Labeling")
    ocr = build_ocr(args.ocr)

    rows = []
    for f in sorted(os.listdir(plates_dir)):
        if not f.endswith(".png"):
            continue
        pid = f[:-4]
        if pid not in held:
            continue
        tf = os.path.join(labels_dir, pid + ".txt")
        if not os.path.exists(tf):
            continue
        boxes = []
        for line in open(tf):
            p = line.split()
            if len(p) >= 5:
                boxes.append((int(float(p[0])), float(p[1])))
        gt = "".join(cmap[c] for c, _ in sorted(boxes, key=lambda b: b[1]) if cmap[c] in DIGITS)
        if len(gt) < args.min_gt_digits:
            continue
        img = cv2.imread(os.path.join(plates_dir, f))
        if img is None:
            continue
        if args.scale != 1.0:
            img = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
        seg = segment.segment(img)
        ocr_mod.classify_all(seg, ocr)
        rd = ocr_mod.pick_number(seg, min_digits=args.min_digits)
        got = rd["text_latin"] if rd else ""
        gt_latin = "".join(str("٠١٢٣٤٥٦٧٨٩".index(c)) for c in gt)
        rows.append((pid, gt_latin, got))
        if args.limit and len(rows) >= args.limit:
            break

    exact = sum(1 for _, g, p in rows if g == p)
    chars = sum(sum(1 for a, b in zip(p, g) if a == b) for _, g, p in rows)
    total = sum(len(g) for _, g, _ in rows)
    read = sum(1 for _, _, p in rows if p)
    print(f"classifier {args.ocr}: plates {len(rows)} (ground truth has >= {args.min_gt_digits} digits)  with a read {read}  "
          f"exact {exact} ({exact / max(1, len(rows)):.3f})  "
          f"chars {chars}/{total} ({chars / max(1, total):.3f})")
    for pid, g, p in rows[:12]:
        print(f"  {pid:28s} gt={g:8s} read={p}")


if __name__ == "__main__":
    main()
