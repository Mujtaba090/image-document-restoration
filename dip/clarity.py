"""
Extra steps that make the final page easier to read:
  1. enlarge pages with very small text
  2. sharpen the letters (unsharp masking)
  3. remove paper edges, creases and stray dots
  4. draw the letters from their own gray tones on white paper
"""
import cv2
import numpy as np
from .features import component_table
from .parts import label_parts


def text_height(gray, binarize):
    """Typical letter height in pixels, measured on a quick text mask."""
    t = component_table(binarize(gray))
    h = t[(t[:, 3] >= 5) & (t[:, 4] >= 8) & (t[:, 2] < 15 * t[:, 3]), 3]
    return float(np.median(h)) if len(h) >= 10 else 0.0


def enlarge_factor(height, shape, target, max_side=3600):
    """How much to enlarge so that small letters reach the target height."""
    if not target or height == 0 or height >= 0.85 * target:
        return 1.0
    return float(max(1.0, min(target / height, 3.0, max_side / max(shape))))


def enlarge(gray, factor):
    if factor <= 1.0:
        return gray
    return cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def sharpen(gray, amount, sigma):
    """Unsharp masking: g + amount * (g - blurred g)."""
    if amount <= 0 or sigma <= 0:
        return gray
    g = gray.astype(np.float32)
    out = g + amount * (g - cv2.GaussianBlur(g, (0, 0), sigma))
    return np.clip(out, 0, 255).astype(np.uint8)


def remove_marks(mask, height=0):
    """
    Keep text and drawings, remove paper edges, creases and stray dots.
    Letters have neighbours of similar size on the same line. A mark that has
    no such neighbours is removed if it is at the page edge or very small.
    """
    n, labels, st = label_parts(mask)
    if n < 12:
        return mask
    H, W = mask.shape
    x, y, w, h, area = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
    body = (h >= 5) & (area >= 12) & (w < 15 * h)
    body[0] = False
    if body.sum() < 10:
        return mask
    typical = max(np.median(h[body]), 0.9 * height)
    letter = body & (h > 0.45 * typical) & (h < 4 * typical) & (w > 0.2 * h)

    # pieces lying completely in a thin strip at the page edge are paper, not text
    strip = ((y + h < 0.02 * H) | (y > 0.98 * H) | (x + w < 0.02 * W) | (x > 0.98 * W))
    letter &= ~strip

    # Join letters sideways; a group with 3 or more letters is a piece of text
    boxes = np.zeros_like(mask)
    for i in np.flatnonzero(letter):
        boxes[y[i]:y[i] + h[i], x[i]:x[i] + w[i]] = 255
    reach = int(2.5 * typical) | 1
    joined = cv2.morphologyEx(boxes, cv2.MORPH_CLOSE, np.ones((1, reach), np.uint8))
    m, group = cv2.connectedComponents(joined, connectivity=8)
    cy, cx = np.clip(y + h // 2, 0, H - 1), np.clip(x + w // 2, 0, W - 1)
    count = np.bincount(group[cy[letter], cx[letter]], minlength=m)
    good = count >= 3
    good[0] = False
    zone = np.where(good[group], 255, 0).astype(np.uint8)
    pad = int(0.5 * typical) | 1
    zone = cv2.dilate(zone, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    text = np.zeros(n, bool)
    text[np.unique(labels[(zone > 0) & (mask > 0)])] = True

    touch, band = 0.015, 0.06              # shares of the page size
    near = ((x < touch * W) | (y < touch * H) |
            (x + w > (1 - touch) * W) | (y + h > (1 - touch) * H))
    inside_band = ((x + w < band * W) | (y + h < band * H) |
                   (x > (1 - band) * W) | (y > (1 - band) * H))
    speck = (h < 0.7 * typical) & (w < 1.5 * typical)
    # a long line that leaves the text zone and runs along the edge is paper
    along_edge = near & ((w > 12 * typical) | (h > 6 * typical))
    drop = (~text & (near | inside_band | speck)) | along_edge
    drop[0] = True
    return np.where(drop[labels], 0, 255).astype(np.uint8)


def clear_page(gray, mask, height, lo=1.0, hi=0.9):
    """
    Divide by the paper brightness, then stretch the letters to full contrast.
    The mask only tells where text is, so the holes inside a, e and o stay open.
    """
    k = int(max(15, 1.5 * height)) | 1
    s = 0.25                               # the paper changes slowly: work small
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ks = max(3, int(k * s)) | 1
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ks + 1, 2 * ks + 1)))
    paper = cv2.GaussianBlur(paper, (0, 0), ks)
    paper = cv2.resize(paper, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    flat = gray.astype(np.float32) / np.maximum(paper.astype(np.float32), 1)
    if not mask.any():
        return np.full(gray.shape, 255, np.uint8)

    # Local ink level, so that faint words become as dark as strong ones
    ink = (mask > 0).astype(np.float32)
    size = (0, 0)
    sig = max(3.0, 1.2 * height)
    weight = cv2.GaussianBlur(ink, size, sig)
    level = cv2.GaussianBlur(flat * ink, size, sig) / np.maximum(weight, 1e-4)
    dark = np.clip(level - lo * (1 - level), 0, 0.9)
    light = level + (1 - level) * hi
    t = np.clip((flat - dark) / np.maximum(light - dark, 0.02), 0, 1)
    r = max(1, int(round(height / 12)))
    zone = cv2.dilate(mask, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    zone = cv2.GaussianBlur(zone, (0, 0), max(0.6, r / 2)).astype(np.float32) / 255
    return np.clip(255 * (1 - zone * (1 - t)), 0, 255).astype(np.uint8)
