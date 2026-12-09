"""Evaluate the reader against samples/labels.csv and write outputs/."""
import csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default="ealpr", choices=("ealpr", "cnn", "template"))
    ap.add_argument("--output", default="outputs")
    args = ap.parse_args()
    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)
    labels = {r["file"]: r for r in csv.DictReader(open("samples/labels.csv", encoding="utf-8"))}
    ocr = build_ocr(args.ocr)
    print("classifier:", args.ocr)
    rows, ok, chars, ctot, det = [], 0, 0, 0, 0
    for f in sorted(glob.glob("samples/*.jpg")):
        stem = os.path.splitext(os.path.basename(f))[0]
        res = process(f, ocr)
        save_outputs(res, out_dir, stem)
        read = res.get("read")
        got = read["text_latin"] if read else ""
        gt = labels.get(os.path.basename(f), {}).get("digits", "")
        row = {"file": os.path.basename(f), "detected": int(res["found"]),
               "read": got, "gt": gt,
               "exact": int(bool(gt) and got == gt),
               "chars_correct": sum(1 for a, b in zip(got, gt) if a == b),
               "gt_chars": len(gt),
               "min_score": read["min_score"] if read else "",
               "detect_score": res.get("detect_score", ""),
               "seconds": res.get("timing", {}).get("total", "")}
        rows.append(row)
        det += res["found"]
        if gt:
            ok += row["exact"]; chars += row["chars_correct"]; ctot += row["gt_chars"]
        print(f"{row['file'][:42]:42s} det={row['detected']} gt={gt:8s} read={got:8s} {row['seconds']}s")
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\ndetected {det}/{len(rows)}   exact {ok}/{len(rows)}   chars {chars}/{ctot}")

if __name__ == "__main__":
    main()
