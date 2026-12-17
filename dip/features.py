"""Feature extraction: shape features of characters, text lines and words."""
import cv2
import numpy as np
from .parts import label_parts


def component_table(mask):
    """One row per connected part: x, y, w, h, area."""
    _, _, stats = label_parts(mask)
    return stats[1:]                       # skip the background


def text_components(mask):
    """
    Keep only the parts that look like characters, using simple shape rules:
    height near the typical height, not extremely long and not a solid block.
    """
    t = component_table(mask)
    h_img, w_img = mask.shape
    t = t[(t[:, 3] >= 6) & (t[:, 4] >= 12)]
    if len(t) == 0:
        return t, 0.0
    typical = float(np.median(t[:, 3]))    # median character height
    w, h, area = t[:, 2], t[:, 3], t[:, 4]
    aspect = w / h
    extent = area / (w * h)                # how full the bounding box is
    ok = ((h > 0.4 * typical) & (h < 4 * typical) & (aspect < 15) &
          (extent > 0.08) & (w < 0.6 * w_img) & (h < 0.5 * h_img))
    return t[ok], typical


def stroke_width(mask):
    """Mean stroke width = 2 x ink area / ink outline length."""
    if not mask.any():
        return 0.0
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[-2]
    outline = sum(cv2.arcLength(c, True) for c in contours)
    return 2.0 * np.count_nonzero(mask) / max(outline, 1.0)


def find_lines(mask, comps, typical):
    """Text lines = runs of rows with ink in the horizontal projection."""
    if len(comps) == 0:
        return []
    clean = np.zeros(mask.shape, np.uint8)
    for x, y, w, h, _ in comps:
        if h < 2.2 * typical:
            clean[y:y + h, x:x + w] = mask[y:y + h, x:x + w]
    profile = (clean > 0).sum(1).astype(np.float32)
    k = max(3, int(typical * 0.4) | 1)
    profile = cv2.GaussianBlur(profile[:, None], (1, k), 0).ravel()
    if profile.max() == 0:
        return []
    inked = profile > 0.12 * np.percentile(profile[profile > 0], 90)
    change = np.flatnonzero(np.diff(np.r_[0, inked.astype(np.int8), 0]))
    lines = []
    for top, bottom in change.reshape(-1, 2):
        if bottom - top < 0.5 * typical:
            continue
        cols = np.flatnonzero(clean[top:bottom].any(0))
        if len(cols):
            lines.append((int(cols[0]), int(top),
                          int(cols[-1] - cols[0] + 1), int(bottom - top)))
    return lines


def find_words(mask, lines, typical):
    """Close the gaps between letters, then take the outer contours."""
    words = []
    gap = max(3, int(typical * 0.55))
    for x, y, w, h in lines:
        strip = mask[y:y + h, x:x + w]
        joined = cv2.morphologyEx(
            cv2.copyMakeBorder(strip, 0, 0, gap, gap, cv2.BORDER_CONSTANT),
            cv2.MORPH_CLOSE, np.ones((h | 1, gap), np.uint8))
        contours = cv2.findContours(joined, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[-2]
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw * bh > 0.3 * typical ** 2:
                words.append((x + bx - gap, y + by, bw, bh))
    return words


def extract_features(mask):
    """All features of the final page, plus the boxes for drawing."""
    comps, typical = text_components(mask)
    lines = find_lines(mask, comps, typical)
    words = find_words(mask, lines, typical)
    numbers = {
        "characters": int(len(comps)),
        "words": len(words),
        "lines": len(lines),
        "median_char_height": round(typical, 1),
        "stroke_width": round(stroke_width(mask), 2),
        "ink_percent": round(100 * float(np.mean(mask > 0)), 2),
    }
    return numbers, {"characters": comps, "words": words, "lines": lines}


def draw_features(mask, boxes):
    """Draw word boxes (green) and line boxes (red) on the final page."""
    out = cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR)
    t = max(1, round(max(mask.shape) / 900))             # line thickness
    for x, y, w, h in boxes["words"]:
        cv2.rectangle(out, (x - 3, y - 4), (x + w + 2, y + h + 3), (60, 170, 60), t)
    for x, y, w, h in boxes["lines"]:
        cv2.rectangle(out, (x - 7, y - 7), (x + w + 6, y + h + 6), (40, 40, 220), t)
    return out
