"""Joins all the steps. The output of each step is the input of the next one."""
import time
import cv2
import numpy as np
from config import get_params
from . import preprocessing as pre
from . import enhancement as enh
from . import segmentation as seg
from . import morphology as morph
from . import skew as sk
from . import features as feat
from . import clarity


def restore_gray(enhanced, mask):
    """
    Final grey page: keep the enhanced pixels on and around the text and make
    the rest of the paper white. The soft edge avoids a cut-out look.
    """
    near = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(near, (3, 3), 0).astype(np.float32) / 255.0
    return (enhanced * alpha + 255.0 * (1 - alpha)).astype(np.uint8)


def run_pipeline(image, params=None):
    """
    image  : BGR or gray uint8 array
    returns: dictionary with stages (images in order), mask, final, enhanced,
             features, boxes, info (decisions taken) and times (ms per step)
    """
    p = params or get_params()
    stages, times, info = {}, {}, {}
    clock = [time.perf_counter()]

    def done(name):
        now = time.perf_counter()
        times[name] = (now - clock[0]) * 1000
        clock[0] = now

    # Step 1 - acquisition
    img = pre.resize_max(image, p["max_side"])
    stages["1 Original"] = img
    info["page_found"] = False
    if p["detect_page"]:
        img, info["page_found"] = pre.detect_page(img)
    gray = pre.normalize(pre.to_gray(img))
    stages["2 Grayscale"] = gray
    done("acquisition")

    # Step 2 - noise
    method = p["denoise"]
    if method == "auto":
        method, noise = pre.choose_filter(gray, p)
        info.update(noise)
    info["filter"] = method
    clean = pre.denoise(gray, method, p)
    # Enlarge after the noise filter: enlarging first would smear the dots
    height = clarity.text_height(clean, lambda g: seg.binarize(g, "sauvola", p))
    factor = clarity.enlarge_factor(height, clean.shape, p["enlarge_to"])
    clean = clarity.enlarge(clean, factor)
    height *= factor
    info["enlarged"] = round(factor, 2)
    if factor > 1:                         # the window must grow with the letters
        p = {**p, "window": int(p["window"] * max(1.0, height / 25)) | 1}
    clean = clarity.sharpen(clean, p["sharpen"], max(1.0, height / 10))
    stages[f"3 Denoised ({method})"] = clean
    done("denoise")

    # Step 3 - illumination
    light = clean
    if p["homomorphic"]:
        light = enh.homomorphic_filter(clean, p["gamma_low"], p["gamma_high"],
                                       p["d0"], p["c"])
    stages["4 Homomorphic"] = light
    done("homomorphic")

    # Step 4 - contrast
    contrast = enh.enhance_contrast(light, p["contrast"], p["clip_limit"],
                                    p["tile_grid"])
    stages[f"5 Contrast ({p['contrast']})"] = contrast
    done("contrast")

    # Step 5 - segmentation
    raw_mask = seg.binarize(contrast, p["threshold"], p)
    stages[f"6 Threshold ({p['threshold']})"] = 255 - raw_mask
    done("threshold")

    # Step 6 - morphology
    mask = morph.clean_mask(raw_mask, p)
    if p["remove_marks"]:
        mask = clarity.remove_marks(mask, height)
    stages["7 Morphology"] = 255 - mask
    done("morphology")

    # Step 7 - skew
    if p["clear_tones"]:
        final = clarity.clear_page(clean, mask, max(height, 8))
    else:
        final = restore_gray(contrast, mask)
    aligned_mask = mask                    # same geometry as the input image
    info["skew_angle"] = 0.0
    if p["deskew"]:
        angle = sk.estimate_skew(mask, p["max_angle"], p["angle_step"])
        info["skew_angle"] = angle
        final = sk.rotate(final, -angle, 255)
        mask = sk.rotate(mask, -angle, 0)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    stages["8 Final page"] = final
    done("skew")

    numbers, boxes = feat.extract_features(mask)
    done("features")
    times["total"] = sum(times.values())
    return {"stages": stages, "mask": mask, "aligned_mask": aligned_mask,
            "enhanced": contrast, "final": final, "features": numbers,
            "boxes": boxes, "info": info, "times": times}
