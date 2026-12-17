"""Steps 3 and 4: illumination correction and contrast enhancement."""
import cv2
import numpy as np
from scipy import fft


def homomorphic_transfer(shape, gamma_low, gamma_high, d0, c):
    """
    High-emphasis Gaussian filter
        H(u,v) = (gH - gL) * (1 - exp(-c * D^2 / D0^2)) + gL
    D is measured in cycles across the longer side, so the same D0 works
    for images of any size or shape.
    """
    h, w = shape
    side = max(h, w)
    v = fft.fftfreq(h)[:, None] * side
    u = fft.rfftfreq(w)[None, :] * side
    d2 = u ** 2 + v ** 2
    H = (gamma_high - gamma_low) * (1 - np.exp(-c * d2 / d0 ** 2)) + gamma_low
    return H.astype(np.float32)


def homomorphic_filter(gray, gamma_low=0.2, gamma_high=1.0, d0=10, c=1.0):
    """
    image = illumination x reflectance, so log(image) = log(i) + log(r).
    The illumination changes slowly (low frequency) and is reduced;
    the reflectance (text) is high frequency and is kept.
    """
    h, w = gray.shape
    ph, pw = h // 4, w // 4                # mirror border stops edge artefacts
    z = np.log1p(gray.astype(np.float32))
    z = cv2.copyMakeBorder(z, ph, ph, pw, pw, cv2.BORDER_REFLECT)
    fh, fw = fft.next_fast_len(z.shape[0]), fft.next_fast_len(z.shape[1], real=True)
    z = cv2.copyMakeBorder(z, 0, fh - z.shape[0], 0, fw - z.shape[1],
                           cv2.BORDER_REFLECT)
    H = homomorphic_transfer((fh, fw), gamma_low, gamma_high, d0, c)
    out = fft.irfft2(fft.rfft2(z) * H, s=(fh, fw))
    out = np.expm1(out[ph:ph + h, pw:pw + w])
    # Bring the result back to the 0-255 range, ignoring extreme pixels
    lo, hi = np.percentile(out, (0.5, 99.5))
    out = (out - lo) * (255.0 / max(hi - lo, 1e-6))
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance_contrast(gray, method="clahe", clip_limit=0.5, tile_grid=4):
    """CLAHE (local), plain histogram equalisation (global) or nothing."""
    if method == "clahe":
        return cv2.createCLAHE(clip_limit, (tile_grid, tile_grid)).apply(gray)
    if method == "equalize":
        return cv2.equalizeHist(gray)
    if method == "none":
        return gray.copy()
    raise ValueError(f"Unknown contrast method: {method}")
