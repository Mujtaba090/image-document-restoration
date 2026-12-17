"""Step 6: clean the text mask with morphological operations."""
import cv2
import numpy as np
from .parts import label_parts


def kernel(size):
    """Square structuring element."""
    return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))


def erode(mask, k):
    """Shrink the text. The anchor is written out for the reason given below."""
    return cv2.erode(mask, kernel(k), anchor=(k // 2, k // 2), borderValue=255)


def dilate(mask, k):
    """
    Grow the text. An even kernel (2x2) has no centre pixel, so erosion and
    dilation with the same anchor move the whole mask by one pixel.
    The mirrored anchor cancels that shift.
    """
    a = k - 1 - k // 2
    return cv2.dilate(mask, kernel(k), anchor=(a, a), borderValue=0)


def remove_small_parts(mask, min_area):
    """
    Delete connected groups of pixels smaller than min_area.
    Dots of i / j and full stops are small too, so a small part is kept when
    it has at least 4 pixels and lies close to a real character.
    """
    if min_area <= 1:
        return mask
    n, labels, stats = label_parts(mask)
    area = stats[:, cv2.CC_STAT_AREA]
    big = area >= min_area
    big[0] = False                         # label 0 is the background
    if not big.any():
        return np.zeros_like(mask)
    # "close" = within about half of the normal character height
    reach = int(np.clip(np.median(stats[big, cv2.CC_STAT_HEIGHT]) / 2, 2, 12))
    text = np.where(big[labels], 255, 0).astype(np.uint8)
    near = cv2.dilate(text, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
    touches = np.zeros(n, bool)
    touches[np.unique(labels[near > 0])] = True
    keep = big | (touches & (area >= 4))
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def clean_mask(mask, p):
    """Opening (erode, dilate) -> closing (dilate, erode) -> area filter."""
    if p["open_ksize"] > 1:
        mask = dilate(erode(mask, p["open_ksize"]), p["open_ksize"])
    if p["close_ksize"] > 1:
        mask = erode(dilate(mask, p["close_ksize"]), p["close_ksize"])
    return remove_small_parts(mask, p["min_area"])
