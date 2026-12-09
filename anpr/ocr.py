"""Stage 5 - glyph classification by template matching (normalised cross correlation)."""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL_DIR = os.path.join(HERE, "templates")
GLYPH_W, GLYPH_H = 34, 46


def normalise_glyph(glyph):
    """Scale a binary glyph to a fixed canvas by height, keeping its width.

    Width matters: on Egyptian plates ٢ has a wide foot while ٦ does not.
    """
    h, w = glyph.shape[:2]
    s = min((GLYPH_H - 4) / h, (GLYPH_W - 4) / w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((GLYPH_H, GLYPH_W), np.uint8)
    out[(GLYPH_H - nh) // 2:(GLYPH_H - nh) // 2 + nh,
        (GLYPH_W - nw) // 2:(GLYPH_W - nw) // 2 + nw] = r
    return out


def _ncc(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6
    return float((a * b).sum() / den)


class TemplateOCR:
    def __init__(self, tpl_dir=TPL_DIR):
        meta = json.load(open(os.path.join(tpl_dir, "digit_templates.json")))
        sheet = cv2.imread(os.path.join(tpl_dir, "digit_templates.png"), cv2.IMREAD_GRAYSCALE)
        cw, ch, cols = meta["cell_w"], meta["cell_h"], meta["cols"]
        self.templates = []
        for i, cell in enumerate(meta["cells"]):
            x, y = (i % cols) * cw, (i // cols) * ch
            t = cv2.resize(sheet[y:y + ch, x:x + cw], (GLYPH_W, GLYPH_H),
                           interpolation=cv2.INTER_AREA)
            self.templates.append((cell["class"], cell["latin"], cell.get("type", "digit"), t))

    def classify(self, glyph):
        """Return the best digit and best letter hypothesis for one glyph.

        Both hypotheses are kept because the number block is chosen at the row
        level: a single glyph that leans letter can still sit inside a number.
        """
        q = normalise_glyph(glyph)
        best = {}
        for cls, latin, kind, t in self.templates:
            sc = _ncc(q, t)
            if cls not in best or sc > best[cls][0]:
                best[cls] = (sc, latin, kind)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
        digits = [(v[0], k, v[1]) for k, v in best.items() if v[2] == "digit"]
        letters = [(v[0], k, v[1]) for k, v in best.items() if v[2] == "letter"]
        d = max(digits) if digits else (0.0, "", "")
        l = max(letters) if letters else (0.0, "", "")
        cls, (score, latin, kind) = ranked[0]
        return {"char": cls, "latin": latin, "type": kind, "score": round(score, 3),
                "digit_char": d[1], "digit_latin": d[2], "digit_score": round(d[0], 3),
                "letter_char": l[1], "letter_score": round(l[0], 3),
                "margin": round(score - ranked[1][1][0], 3) if len(ranked) > 1 else None}


class CNNOCR:
    """Glyph classifier backed by the small numpy CNN trained on synthetic glyphs.

    It exposes the same interface as TemplateOCR so the pipeline can use either.
    """

    def __init__(self, model_path=None):
        from .cnn import GlyphCNN, SIZE
        from .synth import CLASSES, DIGITS, LATIN
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = model_path or os.path.join(here, "models", "glyph_cnn.npz")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"{self.model_path} not found - run: python3 train_cnn.py")
        self.net = GlyphCNN().load(self.model_path)
        self.classes = CLASSES
        self.digits = DIGITS
        self.latin = LATIN
        self.size = SIZE
        self.digit_idx = [i for i, c in enumerate(self.classes) if c in self.digits]
        self.letter_idx = [i for i, c in enumerate(self.classes) if c not in self.digits]

    @staticmethod
    def _prep(glyph):
        """Same normalisation as the training data: fit inside the box, keep the aspect ratio."""
        from .synth import _fit
        g = cv2.GaussianBlur(glyph, (3, 3), 0)
        g = _fit(g, canvas=24).astype(np.float32) / 255.0
        return g[None, None, :, :]

    def classify(self, glyph):
        p = self.net.forward(self._prep(glyph))[0]
        p = np.exp(p - p.max())
        p /= p.sum()
        di = max(self.digit_idx, key=lambda i: p[i])
        li = max(self.letter_idx, key=lambda i: p[i])
        best = int(p.argmax())
        cls = self.classes[best]
        kind = "digit" if cls in self.digits else "letter"
        return {"char": cls, "latin": self.latin.get(cls, ""), "type": kind,
                "score": round(float(p[best]), 3),
                "digit_char": self.classes[di], "digit_latin": self.latin.get(self.classes[di], ""),
                "digit_score": round(float(p[di]), 3),
                "letter_char": self.classes[li], "letter_score": round(float(p[li]), 3),
                "margin": round(float(p[best] - np.partition(p, -2)[-2]), 3)}


class EALPRCNNOCR:
    """Glyph classifier trained on the real EALPR character crops.

    Same interface as TemplateOCR and CNNOCR.  The class list comes with the
    model because the EALPR set has no ٠ crop, so this model cannot output zero.
    """

    def __init__(self, model_path=None):
        from .cnn import GlyphCNN
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = model_path or os.path.join(here, "models", "glyph_cnn_ealpr.npz")
        meta_path = self.model_path.replace(".npz", ".json")
        if not os.path.exists(self.model_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"{self.model_path} missing - run: python3 scripts/train_real.py")
        self.classes = json.load(open(meta_path, encoding="utf-8"))["classes"]
        self.net = GlyphCNN(n_classes=len(self.classes)).load(self.model_path)
        self.digits = "١٢٣٤٥٦٧٨٩"
        self.latin = {d: str(i + 1) for i, d in enumerate(self.digits)}
        self.digit_idx = [i for i, c in enumerate(self.classes) if c in self.digits]
        self.letter_idx = [i for i, c in enumerate(self.classes) if c not in self.digits]

    def classify(self, glyph):
        from .synth import _fit
        # same normalisation the model was trained with: one fit, no blur
        g = _fit(glyph, canvas=24).astype(np.float32) / 255.0
        p = self.net.forward(g[None, None, :, :])[0]
        p = np.exp(p - p.max())
        p /= p.sum()
        di = max(self.digit_idx, key=lambda i: p[i])
        li = max(self.letter_idx, key=lambda i: p[i])
        best = int(p.argmax())
        cls = self.classes[best]
        kind = "digit" if cls in self.digits else "letter"
        return {"char": cls, "latin": self.latin.get(cls, ""), "type": kind,
                "score": round(float(p[best]), 3),
                "digit_char": self.classes[di], "digit_latin": self.latin.get(self.classes[di], ""),
                "digit_score": round(float(p[di]), 3),
                "letter_char": self.classes[li], "letter_score": round(float(p[li]), 3),
                "margin": round(float(p[best] - np.partition(p, -2)[-2]), 3)}


def classify_all(seg, ocr):
    """Attach a classification to every segmented glyph.

    Template matching normalises each glyph to the same box, which throws away
    size.  On these plates zero is a small dot, so a component that is much
    shorter than its row neighbours is read as ٠ regardless of its shape.
    """
    for row in seg["rows"]:
        glyphs = [g for group in row["groups"] for g in group]
        if not glyphs:
            continue
        med_h = float(np.median([g["h"] for g in glyphs]))
        med_w = float(np.median([g["w"] for g in glyphs]))
        for g in glyphs:
            res = ocr.classify(g["crop"])
            aspect = g["w"] / float(max(1, g["h"]))
            if g["h"] < 0.45 * med_h and 0.5 < aspect < 1.8 and g["w"] < 0.55 * med_w:
                res = dict(res, char="٠", latin="0", type="digit", digit_char="٠",
                           digit_latin="0", score=round(max(res["digit_score"], 0.5), 3),
                           digit_score=round(max(res["digit_score"], 0.5), 3), size_prior=True)
            g.update(res)
    return seg


def pick_number(seg, min_digits=3, max_digits=6, min_mean_score=0.35):
    """Read the plate number: one block of 3-6 digits, not the letter block.

    Glyphs are grouped into blocks by the gaps between them; an Egyptian plate
    has one number block next to one letter block.  A block is scored by how
    strongly its glyphs read as digits and by how regular their widths and
    heights are.  Inside the chosen block every glyph is read as the best digit,
    even when a letter shape scores slightly higher for it (the circle 5 is the
    same shape as the letter ه, and only the block decides which one it is).
    """
    best = None
    for ri, row in enumerate(seg["rows"]):
        for gi, group in enumerate(row["groups"]):
            cand = group if len(group) <= max_digits else _best_window(group, max_digits)
            if len(cand) < min_digits:
                continue
            scores = np.array([g["digit_score"] for g in cand], dtype=float)
            edge = np.array([g["digit_score"] - g["letter_score"] for g in cand], dtype=float)
            if scores.mean() < min_mean_score:
                continue
            widths = np.array([g["w"] for g in cand], dtype=float)
            heights = np.array([g["h"] for g in cand], dtype=float)
            w_cv = float(widths.std() / (widths.mean() + 1e-6))
            h_cv = float(heights.std() / (heights.mean() + 1e-6))
            key = (float(edge.sum()) + 0.30 * len(cand) * (1 - min(1.0, w_cv))
                   + 0.20 * len(cand) * (1 - min(1.0, h_cv)))
            item = {"row_index": ri, "group_index": gi, "group": cand, "digits": cand,
                    "key": key, "mean_digit_score": round(float(scores.mean()), 3),
                    "width_cv": round(w_cv, 3), "height_cv": round(h_cv, 3)}
            if best is None or key > best["key"]:
                best = item
    if best is None:
        return None
    best["text_arabic"] = "".join(g["digit_char"] for g in best["digits"])
    best["text_latin"] = "".join(g["digit_latin"] for g in best["digits"])
    best["min_score"] = round(min(g["digit_score"] for g in best["digits"]), 3)
    return best


def _best_window(group, max_len):
    best, best_key = None, -1e9
    for i in range(0, len(group) - max_len + 1):
        w = group[i:i + max_len]
        key = float(np.sum([g["digit_score"] for g in w]))
        if key > best_key:
            best, best_key = w, key
    return best or group
