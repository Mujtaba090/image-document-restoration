"""Steps 1 and 2: loading, colour conversion, page detection, noise removal."""
import cv2
import numpy as np


# ---------------------------------------------------------------- Step 1
def load_image(path):
    """Read a JPG / JPEG / PNG file as an 8-bit BGR image."""
    # imdecode is used because cv2.imread fails on some non-English paths
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def resize_max(img, max_side):
    """Shrink the image so its longer side is at most max_side pixels."""
    if not max_side or max(img.shape[:2]) <= max_side:
        return img
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def to_gray(img):
    """Gray = 0.299 R + 0.587 G + 0.114 B."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def colour_channels(img):
    """Single-channel versions used to compare the colour spaces."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    return {"Gray": to_gray(img), "Red (RGB)": img[:, :, 2],
            "V (HSV)": hsv[:, :, 2], "L (LAB)": lab[:, :, 0]}


def normalize(gray):
    """Stretch the 1st-99th percentile range to 0-255."""
    lo, hi = np.percentile(gray, (1, 99))
    if hi - lo < 10:                       # nearly blank image, leave it
        return gray.copy()
    out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def detect_page(img):
    """
    Find the sheet of paper (a large bright four-sided contour) and
    straighten it with a perspective transform.
    Returns (image, found). If no clear page is found, the input is returned.
    """
    h, w = img.shape[:2]
    s = 500.0 / max(h, w)
    small = cv2.resize(to_gray(img), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return img, False
    page = max(contours, key=cv2.contourArea)
    ratio = cv2.contourArea(page) / mask.size
    quad = cv2.approxPolyDP(page, 0.02 * cv2.arcLength(page, True), True)
    if len(quad) != 4 or not cv2.isContourConvex(quad) or not 0.25 < ratio < 0.95:
        return img, False
    # A real sheet has its corners inside the photo. A bright area next to a
    # shadow reaches the photo border, so it must not be taken as a page.
    q = quad.reshape(4, 2)
    sh, sw = small.shape
    at_border = ((q[:, 0] < 4) | (q[:, 1] < 4) | (q[:, 0] > sw - 5) | (q[:, 1] > sh - 5))
    if at_border.sum() > 1:
        return img, False

    # Order the corners: top-left, top-right, bottom-right, bottom-left
    p = quad.reshape(4, 2).astype(np.float32) / s
    total, diff = p.sum(1), p[:, 0] - p[:, 1]
    src = np.float32([p[total.argmin()], p[diff.argmax()],
                      p[total.argmax()], p[diff.argmin()]])
    if len(np.unique(src, axis=0)) < 4:
        return img, False
    tl, tr, br, bl = src
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    H = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC)
    m = max(2, int(0.008 * max(W, H)))     # trim the thin dark rim
    return out[m:-m, m:-m], True


# ---------------------------------------------------------------- Step 2
def impulse_ratio(gray):
    """Share of pixels that are isolated black or white dots."""
    ring = np.ones((3, 3), np.uint8)
    ring[1, 1] = 0                         # the 8 neighbours, not the centre
    low = cv2.erode(gray, ring).astype(np.int16)
    high = cv2.dilate(gray, ring).astype(np.int16)
    g = gray.astype(np.int16)
    return float(np.mean((g < low - 60) | (g > high + 60)))


def noise_sigma(gray, block=16):
    """
    Estimate the standard deviation of Gaussian noise.
    A mask that cancels edges and smooth areas is applied (Immerkaer, 1996).
    Only the calmest 20 % of blocks is trusted, so text is not counted as noise.
    """
    kernel = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    r = np.abs(cv2.filter2D(gray.astype(np.float32), -1, kernel))
    h, w = (gray.shape[0] // block) * block, (gray.shape[1] // block) * block
    if h == 0 or w == 0:
        blocks = r
    else:
        blocks = r[:h, :w].reshape(h // block, block, w // block, block).mean((1, 3))
    return float(np.sqrt(np.pi / 2) / 6 * np.percentile(blocks, 20))


def choose_filter(gray, p):
    """
    Pick the filter that suits the noise found in the image.
    The proposal planned the Gaussian filter for Gaussian noise. Our tests showed
    that it blurs small letters, so a stronger bilateral filter is used instead.
    """
    imp, sig = impulse_ratio(gray), noise_sigma(gray)
    if imp > p["impulse_limit"]:
        name = "median"
    elif sig > p["sigma_limit"]:
        name = "bilateral_strong"
    else:
        name = "bilateral"
    return name, {"impulse_ratio": imp, "noise_sigma": sig}


def denoise(gray, method, p):
    """Apply the chosen noise filter."""
    if method == "gaussian":
        k = p["gaussian_ksize"]
        return cv2.GaussianBlur(gray, (k, k), p["gaussian_sigma"])
    if method == "median":
        return cv2.medianBlur(gray, p["median_ksize"])
    if method in ("bilateral", "bilateral_strong"):
        key = "bilateral_sigma_color" + ("_strong" if method.endswith("strong") else "")
        return cv2.bilateralFilter(gray, p["bilateral_d"], p[key],
                                   p["bilateral_sigma_space"])
    if method == "none":
        return gray.copy()
    raise ValueError(f"Unknown denoise method: {method}")
