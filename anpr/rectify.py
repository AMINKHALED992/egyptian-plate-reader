"""Stage 3 - perspective correction of the plate quadrilateral."""
import cv2
import numpy as np

OUT_W = 480


def order_points(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def warp(img, quad, out_w=OUT_W):
    src = order_points(quad)
    w = (np.linalg.norm(src[2] - src[3]) + np.linalg.norm(src[1] - src[0])) / 2.0
    h = (np.linalg.norm(src[1] - src[2]) + np.linalg.norm(src[0] - src[3])) / 2.0
    if h < 1:
        return None
    aspect = float(np.clip(w / h, 1.8, 6.0))
    out_h = int(round(out_w / aspect))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (out_w, out_h), flags=cv2.INTER_CUBIC)
