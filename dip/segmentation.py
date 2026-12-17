"""Step 5: separate text from paper. Text = 255 and paper = 0 in every mask."""
import cv2
import numpy as np


def sauvola_threshold(gray, window=35, k=0.2, R=128.0):
    """
    Sauvola local threshold:  T = m * (1 + k * (s / R - 1))
    m and s are the mean and standard deviation inside the window.
    On plain paper s is small, so T drops and stains are not taken as ink.
    """
    g = gray.astype(np.float32)
    size = (window, window)
    m = cv2.boxFilter(g, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(g * g, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT)
    s = np.sqrt(np.maximum(m2 - m * m, 0))
    return m * (1 + k * (s / R - 1))


def binarize(gray, method, p):
    """Return the text mask for the chosen threshold method."""
    if method == "global":
        return cv2.threshold(gray, p["global_value"], 255, cv2.THRESH_BINARY_INV)[1]
    if method == "otsu":
        return cv2.threshold(gray, 0, 255,
                             cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if method in ("mean", "gaussian"):
        kind = (cv2.ADAPTIVE_THRESH_MEAN_C if method == "mean"
                else cv2.ADAPTIVE_THRESH_GAUSSIAN_C)
        return cv2.adaptiveThreshold(gray, 255, kind, cv2.THRESH_BINARY_INV,
                                     p["window"], p["C"])
    if method == "sauvola":
        t = sauvola_threshold(gray, p["window"], p["sauvola_k"])
        return np.where(gray < t, 255, 0).astype(np.uint8)
    raise ValueError(f"Unknown threshold method: {method}")


def edge_maps(gray):
    """Sobel, Laplacian and Canny edges, used for comparison in the report."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = np.clip(cv2.magnitude(gx, gy) / 4, 0, 255).astype(np.uint8)
    lap = np.clip(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), 0, 255).astype(np.uint8)
    return {"Sobel": sobel, "Laplacian": lap, "Canny": cv2.Canny(gray, 80, 180)}
