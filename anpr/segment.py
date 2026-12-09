"""Stage 4 - character segmentation inside the rectified plate.

Working on the rectified plate makes this tractable: the glyphs are dark on a
bright background, roughly one text height, and arranged in one or two rows.
"""
import cv2
import numpy as np

UPSCALE = 2


def binarize(plate):
    g = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    g = cv2.medianBlur(g, 3)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Egyptian plates are bright with dark glyphs.  If Otsu produced mostly
    # "ink" the polarity is wrong (rare: heavily shadowed photo), so flip.
    H, W = th.shape
    if (th > 0).mean() > 0.55:
        th = cv2.bitwise_not(th)
    # close small gaps so chipped paint does not break a glyph in two
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # clear the frame itself so it is not segmented as a glyph
    m = max(2, int(0.03 * min(H, W)))
    th[:m, :] = 0
    th[-m:, :] = 0
    th[:, :m] = 0
    th[:, -m:] = 0
    return g, th


def _valleys(col, min_gap):
    """Indexes of local minima of a column profile, strongest first, spaced apart."""
    w = len(col)
    cand = []
    for x in range(1, w - 1):
        if col[x] <= col[x - 1] and col[x] <= col[x + 1]:
            cand.append((col[x], x))
    cand.sort()
    picked = []
    for _, x in cand:
        if all(abs(x - p) >= min_gap for p in picked):
            picked.append(x)
    return sorted(picked)


def _split_blob(blob, med_w):
    """Split a blob wider than one character at its weakest vertical valleys.

    Egyptian plate glyphs have an even pitch, so a blob of width w is assumed
    to hold round(w / med_w) characters and is cut at the deepest projection
    valleys, keeping every piece at least half a pitch wide.
    """
    h, w = blob.shape
    if med_w <= 0 or w < 1.45 * med_w:
        return [blob]
    k = int(round(w / med_w))
    if k < 2:
        return [blob]
    col = (blob > 0).sum(axis=0).astype(float)
    col = np.convolve(col, np.ones(3) / 3.0, mode="same")
    cuts = _valleys(col, max(3, int(0.55 * med_w)))[: k - 1]
    if not cuts:
        return [blob]
    pieces, prev = [], 0
    for c in sorted(cuts):
        pieces.append(blob[:, prev:c])
        prev = c
    pieces.append(blob[:, prev:])
    pieces = [p for p in pieces if p.shape[1] >= 3]
    # reject a cut that produces slivers: those are stroke fragments, not glyphs
    if len(pieces) < 2 or min(p.shape[1] for p in pieces) < 0.35 * med_w:
        return [blob]
    return pieces


def _components(th):
    H, W = th.shape
    n, lab, stats, cent = cv2.connectedComponentsWithStats(th, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 25 or h < 0.12 * H:
            continue
        if w > 0.55 * W or h > 0.95 * H:      # plate frame / huge blob
            continue
        comps.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h),
                      "cx": float(cent[i][0]), "cy": float(cent[i][1]), "label": i})
    return comps, lab


def _cluster_rows(comps):
    """Group components into text rows by vertical overlap (not centre distance)."""
    if not comps:
        return []
    comps = sorted(comps, key=lambda c: c["y"])
    rows = []
    for c in comps:
        placed = False
        for row in rows:
            y0 = min(r["y"] for r in row)
            y1 = max(r["y"] + r["h"] for r in row)
            overlap = min(y1, c["y"] + c["h"]) - max(y0, c["y"])
            if overlap > 0.55 * min(c["h"], y1 - y0):
                row.append(c)
                placed = True
                break
        if not placed:
            rows.append([c])
    return rows


def _group_row(glyphs, row_w):
    gaps = [glyphs[i + 1]["x"] - (glyphs[i]["x"] + glyphs[i]["w"])
            for i in range(len(glyphs) - 1)]
    if not gaps:
        return [glyphs]
    med = float(np.median(gaps))
    thr = max(2.2 * med, 0.02 * row_w)
    groups, cur = [], [glyphs[0]]
    for i, g in enumerate(gaps):
        if g > thr:
            groups.append(cur)
            cur = [glyphs[i + 1]]
        else:
            cur.append(glyphs[i + 1])
    groups.append(cur)
    return groups


def segment(plate):
    g, th = binarize(plate)
    comps, lab = _components(th)
    rows = []
    for comp_row in _cluster_rows(comps):
        max_h = max(c["h"] for c in comp_row)
        keep = [c for c in comp_row if c["h"] >= 0.55 * max_h]
        if len(keep) < 2:
            continue
        widths = np.array([c["w"] for c in keep], dtype=float)
        # character pitch: typical width of the narrow (unmerged) components
        narrow = widths[widths <= np.median(widths)]
        med_w = float(np.median(narrow)) if len(narrow) else float(np.median(widths))
        glyphs = []
        for c in keep:
            mask = (lab == c["label"]).astype(np.uint8) * 255
            crop = mask[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
            pieces = _split_blob(crop, med_w)
            offset = 0
            for p in pieces:
                glyphs.append({"crop": p, "x": c["x"] + offset, "y": c["y"],
                               "w": p.shape[1], "h": p.shape[0]})
                offset += p.shape[1]
        glyphs.sort(key=lambda d: d["x"])
        rows.append({"y0": min(g["y"] for g in glyphs),
                     "y1": max(g["y"] + g["h"] for g in glyphs),
                     "groups": _group_row(glyphs, th.shape[1])})
    return {"gray": g, "binary": th, "rows": rows}
