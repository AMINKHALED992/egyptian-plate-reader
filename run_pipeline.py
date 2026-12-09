#!/usr/bin/env python3
"""Run the Egyptian plate reader over a folder of images (or a single photo).

    python run_pipeline.py                      # samples/ -> outputs/
    python run_pipeline.py --input mydir --output myout
    python run_pipeline.py --image car.jpg      # one photo
    python run_pipeline.py --db data/plates.csv # check the plates against my list
    python run_pipeline.py --evaluate           # compare against samples/labels.csv

Every output image gets the cropped plate in a corner of the photo with the
number under it and one of four words: IN MY LIST, NOT IN MY LIST, a close
entry when the reading is one character away from a plate you listed, or
NO LIST YET when there is no list file to check against.
"""
import argparse
import csv
import glob
import json
import os
import sys

from anpr import platelist
from anpr.ocr import CNNOCR, EALPRCNNOCR, TemplateOCR
from anpr.pipeline import process, save_outputs

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(HERE, "data", "plates.csv")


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


def find_images(target):
    if os.path.isfile(target):
        return [target]
    return sorted(f for f in glob.glob(os.path.join(target, "*"))
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))


def list_note(plate_list):
    """One line saying which list the verdicts come from, or that there is none."""
    if len(plate_list) == 0:
        return ("no plate list yet: %s is missing or empty, so every image says NO LIST YET"
                % (os.path.relpath(DEFAULT_DB, HERE)))
    return "plate list: %d plate%s from %s" % (
        len(plate_list), "" if len(plate_list) == 1 else "s",
        os.path.relpath(plate_list.source, HERE) if plate_list.source else "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="samples", help="folder of photos, or one photo")
    ap.add_argument("--image", default=None, help="a single photo (same as --input FILE)")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--labels", default="samples/labels.csv")
    ap.add_argument("--db", default=None,
                    help="your list of plates (CSV or TXT); defaults to data/plates.csv")
    ap.add_argument("--corner", default="tr", choices=("tr", "tl", "br", "bl"),
                    help="corner of the photo the cropped plate goes in (default tr)")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--ocr", default="ealpr", choices=("ealpr", "cnn", "template"))
    args = ap.parse_args()

    ocr = build_ocr(args.ocr)
    labels = load_labels(args.labels)

    db_path = args.db or (DEFAULT_DB if os.path.exists(DEFAULT_DB) else None)
    try:
        plate_list = platelist.load(db_path)
    except FileNotFoundError:
        print("plate list not found:", db_path)
        return 2
    print(list_note(plate_list))

    target = args.image or args.input
    files = find_images(target)
    if not files:
        print("no images in", target)
        return 1

    rows = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        res = process(f, ocr, plate_list=plate_list)
        save_outputs(res, args.output, stem, corner=args.corner)
        read = res.get("read")
        verdict = res.get("verdict") or {}
        got = read["text_latin"] if read else ""
        gt = labels.get(os.path.basename(f), {}).get("digits", "")
        row = {"file": os.path.basename(f), "detected": res["found"],
               "read": got, "gt": gt, "correct": bool(gt) and got == gt,
               "chars_correct": sum(1 for a, b in zip(got, gt) if a == b) if gt else 0,
               "list_state": verdict.get("state", "no_plate"),
               "min_score": read["min_score"] if read else "",
               "detect_score": res.get("detect_score", ""),
               "seconds": res.get("timing", {}).get("total", res.get("timing", {}).get("detect", ""))}
        rows.append(row)
        print(f"{row['file'][:40]:40s} read={got:8s} gt={gt:8s} "
              f"{'OK' if row['correct'] else '':3s} list={row['list_state']:11s} t={row['seconds']}s")

    # One table for the whole run; the per-photo X.json is written by save_outputs.
    with open(os.path.join(args.output, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if args.evaluate:
        n = len(rows)
        exact = sum(r["correct"] for r in rows)
        detected = sum(r["detected"] for r in rows)
        withgt = [r for r in rows if r["gt"]]
        print(f"\nimages: {n}  detected: {detected}/{n}  "
              f"exact digit match: {exact}/{len(withgt)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
