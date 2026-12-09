"""Stage 6 - draw the result so a human can check it at a glance."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _panel(w, h, bg=(28, 28, 32)):
    return np.full((h, w, 3), bg, np.uint8)


def annotated(img, quad, warped, read, title, panel_w=900):
    """Left: photo with the plate box.  Right: warped plate + glyph strip + text."""
    H, W = img.shape[:2]
    scale = min(1.0, panel_w / float(W))
    photo = cv2.resize(img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    q = (quad * scale).astype(np.int32)
    cv2.polylines(photo, [q], True, (0, 255, 0), 3)
    x, y, w, h = cv2.boundingRect(q)
    cv2.putText(photo, "plate", (x, max(20, y - 8)), FONT, 0.7, (0, 255, 0), 2)

    right_w = 460
    canvas = _panel(photo.shape[1] + right_w, max(photo.shape[0], 420))
    canvas[:photo.shape[0], :photo.shape[1]] = photo

    ox = photo.shape[1] + 12
    cv2.putText(canvas, title[:44], (ox, 26), FONT, 0.55, (220, 220, 220), 1)
    if warped is not None:
        ww = right_w - 24
        wp = cv2.resize(warped, (ww, max(1, int(ww * warped.shape[0] / warped.shape[1]))))
        y0 = 40
        if y0 + wp.shape[0] < canvas.shape[0]:
            canvas[y0:y0 + wp.shape[0], ox:ox + wp.shape[1]] = wp
        y0 += wp.shape[0] + 14
    else:
        y0 = 60

    if read:
        text = read["text_latin"] or "-"
        cv2.putText(canvas, "read: " + text, (ox, y0 + 18), FONT, 0.85, (0, 255, 255), 2)
        cv2.putText(canvas, "min glyph score %.2f" % read["min_score"], (ox, y0 + 42),
                    FONT, 0.5, (200, 200, 200), 1)
        # glyph strip
        xs = ox
        for g in read["group"]:
            cv2.putText(canvas, g["char"], (xs, y0 + 72), FONT, 0.5, (255, 255, 255), 1)
            cv2.putText(canvas, "%.2f" % g["score"], (xs, y0 + 88), FONT, 0.35, (160, 160, 160), 1)
            xs += 26
    else:
        cv2.putText(canvas, "no plate number read", (ox, y0 + 18), FONT, 0.7, (0, 0, 255), 2)
    return canvas


def glyph_strip(seg, chosen, height=64):
    """Every segmented glyph with its class and score; chosen digits are green."""
    cells = [g for row in seg["rows"] for group in row["groups"] for g in group]
    if not cells:
        return None
    chosen_ids = {id(g) for g in chosen["digits"]} if chosen else set()
    widths = [max(10, int(g["crop"].shape[1] * height / g["crop"].shape[0])) for g in cells]
    strip = _panel(sum(widths) + 8 * len(widths) + 10, height + 40)
    x = 8
    for g, w in zip(cells, widths):
        im = cv2.resize(g["crop"], (w, height), interpolation=cv2.INTER_NEAREST)
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        strip[4:4 + height, x:x + w] = im
        colour = (0, 255, 0) if id(g) in chosen_ids else (170, 170, 170)
        cv2.putText(strip, g.get("char", "?"), (x, height + 20), FONT, 0.55, colour, 1)
        cv2.putText(strip, "%.2f" % g.get("score", 0), (x, height + 36), FONT, 0.38, colour, 1)
        x += w + 8
    return strip
