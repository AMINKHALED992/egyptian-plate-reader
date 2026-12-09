"""Synthetic glyph training data.

The classifier is trained only on rendered glyphs, never on the sample photos.
Each sample starts as a character drawn with a real font, then gets the damage
a plate suffers: rotation, perspective, blur, noise, erosion/dilation, uneven
light.  That is what makes it work on painted plate digits.
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DIGITS = "٠١٢٣٤٥٦٧٨٩"
# letters used on Egyptian plates (isolated forms)
LETTERS = "أبجد رسطعقكلمنهوى".replace(" ", "")
CLASSES = DIGITS + LETTERS
LATIN = {d: str(i) for i, d in enumerate(DIGITS)}
SIZE = 24

_FONT_PATHS = None


def fonts():
    global _FONT_PATHS
    if _FONT_PATHS is None:
        found = sorted(glob.glob("/usr/share/fonts/**/*Arabic*.ttf", recursive=True))
        found += sorted(glob.glob("/usr/share/fonts/**/*Arabic*.otf", recursive=True))
        found += [f for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
                  if os.path.exists(f)]
        _FONT_PATHS = found or sorted(glob.glob("/usr/share/fonts/**/*.ttf", recursive=True))[:4]
    return _FONT_PATHS


def render(ch, font_path, px):
    font = ImageFont.truetype(font_path, px)
    img = Image.new("L", (px * 2, px * 2), 0)
    ImageDraw.Draw(img).text((px // 2, px // 2), ch, fill=255, font=font)
    a = np.array(img)
    ys, xs = np.where(a > 30)
    if len(ys) == 0:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _fit(glyph, canvas=40):
    h, w = glyph.shape
    s = min((canvas - 8) / h, (canvas - 8) / w)
    r = cv2.resize(glyph, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((canvas, canvas), np.uint8)
    y = (canvas - r.shape[0]) // 2
    x = (canvas - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def augment(g, rng):
    """Damage one glyph the way a real plate glyph is damaged.

    Plate glyphs are painted: thick strokes, rounded ends, low resolution, then
    wear.  The augmentations follow that order.
    """
    h, w = g.shape
    if rng.random() < 0.75:  # painted stroke weight
        it = int(rng.integers(1, 4))
        g = cv2.dilate(g, np.ones((2, 2), np.uint8), iterations=it)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        g = (g > 60).astype(np.uint8) * 255
    if rng.random() < 0.7:  # low resolution of the source photo
        s = rng.uniform(0.45, 0.85)
        small = cv2.resize(g, (max(6, int(w * s)), max(6, int(h * s))), interpolation=cv2.INTER_AREA)
        g = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    # small perspective / shear
    if rng.random() < 0.8:
        d = 0.10 * w
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[rng.uniform(0, d), rng.uniform(0, d)],
                          [w - rng.uniform(0, d), rng.uniform(0, d)],
                          [w - rng.uniform(0, d), h - rng.uniform(0, d)],
                          [rng.uniform(0, d), h - rng.uniform(0, d)]])
        M = cv2.getPerspectiveTransform(src, dst)
        g = cv2.warpPerspective(g, M, (w, h), borderValue=0)
    if rng.random() < 0.7:
        ang = rng.uniform(-9, 9)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, rng.uniform(0.9, 1.1))
        g = cv2.warpAffine(g, M, (w, h), borderValue=0)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        g = cv2.GaussianBlur(g, (k, k), 0)
    if rng.random() < 0.5:
        it = rng.integers(1, 3)
        if rng.random() < 0.5:
            g = cv2.erode(g, np.ones((2, 2), np.uint8), iterations=int(it))
        else:
            g = cv2.dilate(g, np.ones((2, 2), np.uint8), iterations=int(it))
    if rng.random() < 0.5:  # chipped paint
        m = (rng.random(g.shape) < rng.uniform(0.01, 0.06)).astype(np.uint8)
        m = cv2.dilate(m, np.ones((2, 2), np.uint8))
        g = g * (1 - m)
    if rng.random() < 0.6:  # uneven lighting
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        shade = 0.65 + 0.35 * np.sin(np.pi * (xx / max(1, w - 1)) * rng.uniform(0.5, 1.5) + rng.uniform(0, 3))
        g = np.clip(g.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    g = g.astype(np.float32) / 255.0
    g += rng.normal(0, rng.uniform(0.0, 0.06), g.shape).astype(np.float32)
    g = np.clip(g, 0, 1)
    return cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def make_dataset(per_class=600, seed=0):
    """Return X (N,SIZE,SIZE) float32 in [0,1] and y (N,) class indices."""
    rng = np.random.default_rng(seed)
    fs = fonts()
    X, y = [], []
    for ci, ch in enumerate(CLASSES):
        made = 0
        while made < per_class:
            f = fs[rng.integers(0, len(fs))]
            px = int(rng.integers(44, 96))
            g = render(ch, f, px)
            if g is None:
                continue
            X.append(augment(_fit(g), rng))
            y.append(ci)
            made += 1
    return np.stack(X)[:, None, :, :], np.array(y)
