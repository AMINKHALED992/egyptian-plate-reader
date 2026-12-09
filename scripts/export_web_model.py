"""Export the glyph CNN to docs/model.json for the browser app.

    python3 scripts/export_web_model.py

The site runs the same network as the Python pipeline: 24x24 glyph in, one of
26 classes out.  Weights are written as base64 float32 so the page needs no
libraries, and the class list and the Latin/English mapping travel with them.
"""
import base64
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ = os.path.join(HERE, "models", "glyph_cnn_ealpr.npz")
META = os.path.join(HERE, "models", "glyph_cnn_ealpr.json")
OUT = os.path.join(HERE, "docs", "model.json")

DIGITS = "١٢٣٤٥٦٧٨٩"


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode("ascii")


def main():
    meta = json.load(open(META, encoding="utf-8"))
    classes = meta["classes"]
    latin = {d: str(i + 1) for i, d in enumerate(DIGITS)}
    with np.load(NPZ) as z:
        w = {k: z[k] for k in z.files}
    out = {
        "classes": classes,
        "latin": latin,
        "digits": DIGITS,
        "size": 24,
        "margin": 8,            # synth._fit(canvas=24): the glyph fits in 24-8 pixels
        "source": meta.get("source", ""),
        "w1": b64(w["w1"]), "b1": b64(w["b1"]),
        "w2": b64(w["w2"]), "b2": b64(w["b2"]),
        "w3": b64(w["w3"]), "b3": b64(w["b3"]),
        "w4": b64(w["w4"]), "b4": b64(w["b4"]),
        "shapes": {k: list(w[k].shape) for k in w},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
