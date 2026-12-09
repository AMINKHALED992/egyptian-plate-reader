"""Stage 2 - plate candidate detection (classic contour + rule based scoring)."""
import cv2
import numpy as np

from .preprocess import edge_mask, white_mask

MIN_ASPECT, MAX_ASPECT = 1.7, 7.0


def _quad_from_contour(c):
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            return ap.reshape(4, 2).astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)


def _candidates(mask, shape):
    H, W = shape
    img_area = float(H * W)
    out = []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.0015 * img_area or area > 0.95 * img_area:
            continue
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        if rw < 8 or rh < 8:
            continue
        long_side, short_side = max(rw, rh), min(rw, rh)
        aspect = long_side / short_side
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue
        rect_area = rw * rh
        if rect_area <= 0:
            continue
        rectangularity = area / rect_area
        if rectangularity < 0.35:
            continue
        quad = _quad_from_contour(c)
        out.append({"quad": quad, "aspect": aspect, "area": area,
                    "rect": (cx, cy, rw, rh, ang), "rectangularity": rectangularity})
    return out


def _text_score(gray, quad):
    """How much does the region look like a plate: several dark glyphs, tall relative to the plate."""
    x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
    if w < 20 or h < 8:
        return 0.0, 0
    roi = gray[max(0, y):y + h, max(0, x):x + w]
    if roi.size == 0:
        return 0.0, 0
    roi = cv2.resize(roi, (240, max(1, int(240 * roi.shape[0] / roi.shape[1]))))
    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    H, W = roi.shape
    good = 0
    for i in range(1, n):
        gx, gy, gw, gh, ga = stats[i]
        if gh < 0.28 * H or gh > 0.95 * H:
            continue
        if gw > 0.30 * W or ga < 12:
            continue
        good += 1
    return min(good / 8.0, 1.0), good


def _score(gray, cand, shape):
    H, W = shape
    quad = cand["quad"]
    text, nglyph = _text_score(gray, quad)
    if nglyph < 2:
        return -1.0
    aspect_prior = float(np.exp(-0.5 * ((cand["aspect"] - 3.3) / 1.3) ** 2))
    x, y, w, h = cv2.boundingRect(quad.astype(np.int32))
    roi = gray[max(0, y):y + h, max(0, x):x + w]
    if roi.size == 0:
        return -1.0
    contrast = float(np.std(roi)) / 64.0
    contrast = min(contrast, 1.0)
    whiteness = float((roi > 110).mean())
    size = min(1.0, (w * h) / (0.25 * W * H))
    return (0.45 * text + 0.20 * aspect_prior + 0.15 * contrast
            + 0.12 * whiteness + 0.08 * size)


def _iou(a, b):
    x1, y1, w1, h1 = cv2.boundingRect(a.astype(np.int32))
    x2, y2, w2, h2 = cv2.boundingRect(b.astype(np.int32))
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    inter = (xi2 - xi1) * (yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / float(union)


def detect(img, gray, top_k=3):
    """Return a ranked list of plate candidates (best first)."""
    shape = gray.shape[:2]
    cands = _candidates(edge_mask(img), shape) + _candidates(white_mask(img), shape)
    for c in cands:
        c["score"] = _score(gray, c, shape)
    cands = [c for c in cands if c["score"] > 0]
    cands.sort(key=lambda c: -c["score"])
    kept = []
    for c in cands:
        if all(_iou(c["quad"], k["quad"]) < 0.4 for k in kept):
            kept.append(c)
        if len(kept) >= top_k:
            break
    return kept
