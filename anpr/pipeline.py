"""The full ANPR pipeline: detect -> rectify -> segment -> classify -> annotate."""
import json
import os
import time

import cv2
import numpy as np

from . import annotate, detect, ocr as ocr_mod, preprocess, rectify, segment


def process(path, ocr, digit_threshold=0.40):
    t0 = time.time()
    img = preprocess.load(path)
    gray = preprocess.gray_clahe(img)
    cands = detect.detect(img, gray, top_k=3)
    t_detect = time.time() - t0
    if not cands:
        return {"path": path, "found": False, "stage": "detection",
                "img": img, "timing": {"detect": round(t_detect, 3)}}

    # Verification stage: the top few candidates are all read, and the one
    # whose reading looks most like a plate number wins.  Detection alone
    # often ranks a strip of a plate above the whole plate.
    trials = []
    for cand in cands:
        warped = rectify.warp(img, cand["quad"])
        if warped is None:
            continue
        seg = segment.segment(warped)
        ocr_mod.classify_all(seg, ocr)
        read = ocr_mod.pick_number(seg)
        trials.append({"cand": cand, "warped": warped, "seg": seg, "read": read,
                       "key": (read["key"] if read else 0.0) + 0.1 * cand["score"]})
    if not trials:
        return {"path": path, "found": False, "stage": "rectify", "img": img}
    best = max(trials, key=lambda t: t["key"])
    return {"path": path, "found": True, "img": img, "quad": best["cand"]["quad"],
            "candidates": len(cands), "detect_score": round(best["cand"]["score"], 3),
            "warped": best["warped"], "seg": best["seg"], "read": best["read"],
            "timing": {"detect": round(t_detect, 3), "total": round(time.time() - t0, 3)}}


def save_outputs(res, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    if not res["found"]:
        img = res["img"]
        cv2.putText(img, "no plate found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        p = os.path.join(out_dir, stem + "_annotated.png")
        cv2.imwrite(p, img)
        paths["annotated"] = p
        with open(os.path.join(out_dir, stem + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"file": stem, "found": False, "text": "", "min_score": None,
                       "detect_score": res.get("detect_score"), "digits": [],
                       "timing": {k: round(float(v), 4) for k, v in (res.get("timing") or {}).items()}},
                      fh, ensure_ascii=False, indent=2)
        return paths
    canvas = annotate.annotated(res["img"], res["quad"], res["warped"], res["read"], stem)
    p = os.path.join(out_dir, stem + "_annotated.png")
    cv2.imwrite(p, canvas)
    paths["annotated"] = p
    p = os.path.join(out_dir, stem + "_plate.png")
    cv2.imwrite(p, res["warped"])
    paths["plate"] = p
    strip = annotate.glyph_strip(res["seg"], res["read"])
    if strip is not None:
        p = os.path.join(out_dir, stem + "_glyphs.png")
        cv2.imwrite(p, strip)
        paths["glyphs"] = p
    read = res.get("read") or {}
    rec = {
        "file": stem,
        "found": bool(res["found"]),
        "text": read.get("text_latin", ""),
        "text_arabic": read.get("text_arabic", ""),
        "min_score": read.get("min_score"),
        "detect_score": res.get("detect_score"),
        "digits": [{"char": g.get("digit_latin"), "arabic": g.get("digit_char"),
                    "score": round(float(g.get("digit_score", 0.0)), 4),
                    "letter_score": round(float(g.get("letter_score", 0.0)), 4)}
                   for g in read.get("digits", [])],
        "timing": {k: round(float(v), 4) for k, v in (res.get("timing") or {}).items()},
    }
    p = os.path.join(out_dir, stem + ".json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=2)
    paths["json"] = p
    return paths
