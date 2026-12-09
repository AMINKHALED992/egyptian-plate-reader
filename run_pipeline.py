#!/usr/bin/env python3
"""Run the Egyptian plate reader over a folder of images.

    python run_pipeline.py                 # samples/ -> outputs/
    python run_pipeline.py --input mydir --output myout
    python run_pipeline.py --evaluate      # compare against samples/labels.csv
"""
import argparse
import csv
import glob
import json
import os
import sys

from anpr.ocr import CNNOCR, EALPRCNNOCR, TemplateOCR
from anpr.pipeline import process, save_outputs


def build_ocr(kind):
    if kind == "template":
        return TemplateOCR()
    if kind == "ealpr":
        try:
            return EALPRCNNOCR()
        except FileNotFoundError:
            print("models/glyph_cnn_ealpr.npz not found, falling back to the synthetic CNN")
            return CNNOCR()
    return CNNOCR()


def load_labels(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--labels", default="samples/labels.csv")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--ocr", default="ealpr", choices=("ealpr", "cnn", "template"))
    args = ap.parse_args()

    ocr = build_ocr(args.ocr)
    labels = load_labels(args.labels)
    files = sorted(f for f in glob.glob(os.path.join(args.input, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not files:
        print("no images in", args.input)
        return 1

    rows = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        res = process(f, ocr)
        paths = save_outputs(res, args.output, stem)
        read = res.get("read")
        got = read["text_latin"] if read else ""
        gt = labels.get(os.path.basename(f), {}).get("digits", "")
        row = {"file": os.path.basename(f), "detected": res["found"],
               "read": got, "gt": gt, "correct": bool(gt) and got == gt,
               "chars_correct": sum(1 for a, b in zip(got, gt) if a == b) if gt else 0,
               "min_score": read["min_score"] if read else "",
               "detect_score": res.get("detect_score", ""),
               "seconds": res.get("timing", {}).get("total", res.get("timing", {}).get("detect", ""))}
        rows.append(row)
        with open(os.path.join(args.output, stem + ".json"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in row.items()}, fh, ensure_ascii=False, indent=1)
        print(f"{row['file'][:44]:44s} read={got:8s} gt={gt:8s} "
              f"{'OK' if row['correct'] else '':3s} t={row['seconds']}s")

    if args.evaluate:
        n = len(rows)
        exact = sum(r["correct"] for r in rows)
        detected = sum(r["detected"] for r in rows)
        withgt = [r for r in rows if r["gt"]]
        print(f"\nimages: {n}  detected: {detected}/{n}  "
              f"exact digit match: {exact}/{len(withgt)}")
        with open(os.path.join(args.output, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
