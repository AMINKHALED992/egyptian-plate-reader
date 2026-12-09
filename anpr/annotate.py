"""Stage 6 - draw the result so a human can check it at a glance."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours for the list verdict.
GREEN = (0, 210, 0)
RED = (0, 0, 255)
AMBER = (0, 190, 255)
GREY = (185, 185, 185)


def _panel(w, h, bg=(28, 28, 32)):
    return np.full((h, w, 3), bg, np.uint8)


def verdict_label(verdict):
    """The words and the colour the verdict is shown with."""
    state = (verdict or {}).get("state", "no_list")
    if state == "in_list":
        return "IN MY LIST", GREEN
    if state == "close":
        near = verdict.get("near") or []
        hint = near[0]["digits"] if near else ""
        return ("NOT IN LIST - CLOSE: " + hint) if hint else "NOT IN LIST", AMBER
    if state == "not_in_list":
        return ("NOT IN LIST - UNSURE READ" if verdict.get("unsure") else "NOT IN MY LIST"), RED
    if state == "no_read":
        return "NO NUMBER READ", RED
    if state == "no_plate":
        return "NO PLATE FOUND", RED
    return "NO LIST YET", GREY


def _fit_text(text, max_w, scale, thickness=1):
    """Shrink a caption until it fits the box it sits in."""
    while scale > 0.28:
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
        if tw <= max_w:
            break
        scale -= 0.04
    return scale


def draw_plate_inset(photo, warped, read, verdict, corner="tr", width_frac=0.32, margin=12):
    """Crop of the plate in a corner of the photo, with the number and the verdict under it.

    This is the picture the owner asked for: photograph the car, and the plate
    itself is in the corner with the answer to "is this one of mine".
    """
    if warped is None or getattr(warped, "size", 0) == 0:
        return photo
    H, W = photo.shape[:2]
    number = (read or {}).get("text_latin") or ""
    pad, text_h = 7, (52 if number else 30)
    box_w = int(W * width_frac)
    box_w = max(150, min(box_w, int(W * 0.5)))
    ar = warped.shape[0] / float(max(1, warped.shape[1]))

    def _sizes(bw):
        plate_w = max(1, bw - 2 * pad)
        plate_h = max(1, int(round(plate_w * ar)))
        return plate_w, plate_h, plate_h + text_h + 2 * pad

    plate_w, plate_h, box_h = _sizes(box_w)
    if box_h > H - 2 * margin:                     # tiny photo: shrink the whole inset
        scale = max(0.2, (H - 2 * margin) / float(box_h))
        box_w = int(box_w * scale)
        plate_w, plate_h, box_h = _sizes(box_w)
    if box_w >= W - 2 * margin or plate_h < 8:
        return photo

    x0 = margin if corner in ("tl", "bl") else W - box_w - margin
    y0 = margin if corner in ("tl", "tr") else H - box_h - margin
    region = photo[y0:y0 + box_h, x0:x0 + box_w]
    region[:] = (region * 0.22).astype(region.dtype)          # dark backing so white text reads
    plate = cv2.resize(warped, (plate_w, plate_h), interpolation=cv2.INTER_AREA)
    photo[y0 + pad:y0 + pad + plate_h, x0 + pad:x0 + pad + plate_w] = plate

    label, colour = verdict_label(verdict)
    ty = y0 + pad + plate_h + (24 if number else 20)
    if number:
        cv2.putText(photo, number, (x0 + pad, ty), FONT,
                    _fit_text(number, plate_w, 0.72, 2), (255, 255, 255), 2, cv2.LINE_AA)
        ty += 22
    cv2.putText(photo, label, (x0 + pad, ty), FONT,
                _fit_text(label, plate_w, 0.46, 1), colour, 1, cv2.LINE_AA)
    cv2.rectangle(photo, (x0, y0), (x0 + box_w - 1, y0 + box_h - 1), colour, 2)
    return photo


def annotated(img, quad, warped, read, title, panel_w=900, verdict=None, corner="tr"):
    """Left: photo with the plate box and the plate in a corner.  Right: warped plate + glyphs + text."""
    H, W = img.shape[:2]
    scale = min(1.0, panel_w / float(W))
    photo = cv2.resize(img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    q = (quad * scale).astype(np.int32)
    cv2.polylines(photo, [q], True, (0, 255, 0), 3)
    x, y, w, h = cv2.boundingRect(q)
    cv2.putText(photo, "plate", (x, max(20, y - 8)), FONT, 0.7, (0, 255, 0), 2)
    photo = draw_plate_inset(photo, warped, read, verdict, corner=corner)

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
            cv2.putText(canvas, g["char"], (xs, y0 + 124), FONT, 0.5, (255, 255, 255), 1)
            cv2.putText(canvas, "%.2f" % g["score"], (xs, y0 + 140), FONT, 0.35, (160, 160, 160), 1)
            xs += 26
    else:
        cv2.putText(canvas, "no plate number read", (ox, y0 + 18), FONT, 0.7, (0, 0, 255), 2)

    lines = _list_lines(verdict)
    colour = verdict_label(verdict)[1]
    ly = y0 + (66 if read else 44)
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (ox, ly + i * 22), FONT, 0.5,
                    colour if i == 1 else (210, 210, 210), 1, cv2.LINE_AA)
    return canvas


def _list_lines(verdict):
    """Two short lines describing the list check, for the side panel."""
    if not verdict:
        return []
    state = verdict.get("state")
    size = verdict.get("list_size", 0)
    if state == "no_list":
        return ["list: no list file yet", "add one and this becomes a check"]
    head = "list: %d plate%s" % (size, "" if size == 1 else "s")
    if state == "in_list":
        m = (verdict.get("matches") or [{}])[0]
        tail = "in my list" + ((" (" + m["note"] + ")") if m.get("note") else "")
        return [head, tail]
    if state == "close":
        near = verdict.get("near") or []
        return [head, "not in list, closest: " + ", ".join(e["digits"] for e in near)]
    if state == "no_read":
        return [head, "no number to compare"]
    if state == "not_in_list" and verdict.get("unsure"):
        return [head, "not in my list, but this read is unsure"]
    if state == "no_plate":
        return [head, "no plate in this photo"]
    return [head, "not in my list"]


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
