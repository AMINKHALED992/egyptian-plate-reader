"""Preprocessing: image loading, resizing, contrast normalisation, edge maps."""
import cv2
import numpy as np

MAX_SIDE = 1000  # work at a fixed size so timings and thresholds stay comparable


def load(path, max_side=MAX_SIDE):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return resize(img, max_side)


def resize(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    s = min(1.0, max_side / float(max(h, w)))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def gray_clahe(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(g)


def edge_mask(img):
    """Vertical-edge map: plates are full of strong vertical strokes."""
    g = cv2.bilateralFilter(gray_clahe(img), 7, 50, 50)
    sx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    sx = cv2.convertScaleAbs(sx)
    _, th = cv2.threshold(sx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    return th


def white_mask(img):
    """Bright, low-saturation pixels: Egyptian plates are white with dark glyphs."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    m = ((v > 95) & (s < 70)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (13, 9)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)))
    return m
