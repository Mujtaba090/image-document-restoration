"""Step 7: find the tilt of the text lines with the Hough transform."""
import cv2
import numpy as np
from .features import text_components


def baseline_points(mask):
    """Bottom-centre point of every character. These lie on the text lines."""
    comps, _ = text_components(mask)
    if len(comps) == 0:
        return np.empty((0, 2), np.float32)
    x, y, w, h = comps[:, 0], comps[:, 1], comps[:, 2], comps[:, 3]
    return np.column_stack([x + w / 2, y + h]).astype(np.float32)


def estimate_skew(mask, max_angle=20.0, step=0.1):
    """
    Hough transform written with NumPy.
    Each point votes for rho = y*cos(a) + x*sin(a) for every angle a.
    At the correct angle all points of one text line fall in the same bin,
    so the votes are concentrated and the sum of squared votes is largest.
    Returns the angle in degrees (positive = page turned anticlockwise).
    """
    pts = baseline_points(mask)
    if len(pts) < 10:                      # not enough text to decide
        return 0.0
    _, typical = text_components(mask)
    bin_size = max(2.0, typical / 8)
    angles = np.arange(-max_angle, max_angle + step / 2, step)
    score = np.empty(len(angles))
    for i, a in enumerate(np.deg2rad(angles)):
        rho = pts[:, 1] * np.cos(a) + pts[:, 0] * np.sin(a)
        bins = ((rho - rho.min()) / bin_size).astype(np.int64)
        votes = np.bincount(bins).astype(np.float64)
        # neighbouring bins are added so a line on a bin border is not split
        votes[:-1] += votes[1:].copy()
        score[i] = np.sum(votes ** 2)
    score = np.convolve(np.pad(score, 2, mode="edge"), np.ones(5) / 5, "valid")
    return round(float(angles[int(score.argmax())]), 2)


def estimate_skew_opencv(mask, max_angle=20.0):
    """Same job with cv2.HoughLinesP, kept for comparison."""
    _, typical = text_components(mask)
    if typical == 0:
        return 0.0
    k = max(3, int(typical))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
    edges = cv2.Canny(joined, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, 80,
                            minLineLength=mask.shape[1] // 6, maxLineGap=k)
    if lines is None:
        return 0.0
    l = np.asarray(lines, np.float64).reshape(-1, 4)
    ang = np.rad2deg(np.arctan2(-(l[:, 3] - l[:, 1]), l[:, 2] - l[:, 0]))
    ang = ang[np.abs(ang) <= max_angle]
    return float(np.median(ang)) if len(ang) else 0.0


def rotate(img, angle, border=255):
    """Rotate anticlockwise by angle degrees; the canvas grows to fit."""
    if abs(angle) < 0.15:
        return img.copy()
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(round(h * s + w * c)), int(round(h * c + w * s))
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    value = border if img.ndim == 2 else (border,) * 3
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=value)
