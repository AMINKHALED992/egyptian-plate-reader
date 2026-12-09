"""Render the digit template bank used by the OCR stage.

Run once:  python build_templates.py
It writes templates/digit_templates.png (a sprite sheet) and
templates/digit_templates.json (cell -> class map).  Templates are shipped
as files so the OCR does not depend on which fonts are installed.
"""
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DIGITS = "٠١٢٣٤٥٦٧٨٩"
# Arabic letters as they appear (isolated forms) on Egyptian plates.  They are
# in the bank so the reader can tell a letter from a digit instead of forcing
# every glyph into a digit class.
LETTERS = "أإآءبةتثجحخدذرزسشصضطظعغفقكلمنهويىئؤ"
CELL_W, CELL_H = 40, 52
COLS = 12

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-SemiBold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Black.ttf",
    "/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoKufiArabic-Black.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def available_fonts():
    """Every Arabic face on the system, so the bank covers several weights."""
    fonts = sorted(glob.glob("/usr/share/fonts/**/*Arabic*.ttf", recursive=True))
    fonts += [f for f in FONT_CANDIDATES if os.path.exists(f)]
    seen, out = set(), []
    for f in fonts:
        if f not in seen:
            seen.add(f); out.append(f)
    return out


def render(ch, font_path, px=64):
    font = ImageFont.truetype(font_path, px)
    img = Image.new("L", (px * 2, px * 2), 0)
    ImageDraw.Draw(img).text((px // 2, px // 2), ch, fill=255, font=font)
    a = np.array(img)
    ys, xs = np.where(a > 40)
    if len(ys) == 0:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def normalise(glyph, size=(CELL_W - 6, CELL_H - 6)):
    """Scale the glyph to fit the cell while keeping its aspect ratio."""
    h, w = glyph.shape
    s = min(size[0] / h, size[1] / w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = Image.fromarray(glyph).resize((nw, nh), Image.LANCZOS)
    cell = Image.new("L", (CELL_W, CELL_H), 0)
    cell.paste(r, ((CELL_W - nw) // 2, (CELL_H - nh) // 2))
    return cell


def main():
    fonts = available_fonts()
    print("fonts:", fonts)
    cells, index = [], []
    for f in fonts:
        for size in (48, 60, 74):
            for kind, alphabet in (("digit", DIGITS), ("letter", LETTERS)):
                for di, ch in enumerate(alphabet):
                    g = render(ch, f, size)
                    if g is None:
                        continue
                    cells.append(normalise(g))
                    index.append({"class": ch, "latin": str(di) if kind == "digit" else "",
                                  "type": kind, "font": os.path.basename(f), "px": size})
    rows = (len(cells) + COLS - 1) // COLS
    sheet = Image.new("L", (COLS * CELL_W, rows * CELL_H), 0)
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % COLS) * CELL_W, (i // COLS) * CELL_H))
    os.makedirs("templates", exist_ok=True)
    sheet.save("templates/digit_templates.png")
    json.dump({"cell_w": CELL_W, "cell_h": CELL_H, "cols": COLS, "cells": index},
              open("templates/digit_templates.json", "w"), indent=1, ensure_ascii=False)
    print("wrote", len(cells), "templates ->", sheet.size)


if __name__ == "__main__":
    main()
