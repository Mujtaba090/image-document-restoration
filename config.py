"""
config.py - every tunable parameter of the project lives here.

During the demo, change a value in this file, save, and run main.py again.
Kernel and window sizes must be ODD numbers.
"""

PARAMS = {
    # --- Step 1: acquisition ---------------------------------------------
    "max_side": 1800,          # longer side is reduced to this (None = keep size)
    "detect_page": True,       # find the sheet of paper and crop the desk away

    # --- Step 2: noise detection and removal -----------------------------
    "denoise": "auto",         # auto / gaussian / median / bilateral /
                               # bilateral_strong / none
    "impulse_limit": 0.002,    # isolated dots above 0.2 % -> salt-and-pepper
    "sigma_limit": 6.0,        # noise sigma above this    -> Gaussian noise
    "gaussian_ksize": 5,
    "gaussian_sigma": 1.0,
    "median_ksize": 3,
    "bilateral_d": 7,
    "bilateral_sigma_color": 30,        # normal images
    "bilateral_sigma_color_strong": 50, # images with Gaussian noise
    "bilateral_sigma_space": 5,

    # --- Step 3: homomorphic filter --------------------------------------
    "homomorphic": True,
    "gamma_low": 0.2,          # < 1 pushes slow light changes (shadows) down
    "gamma_high": 1.0,         # 1 = keep fine detail (text) as it is
    "d0": 10,                  # cut-off: cycles across the longer image side
    "c": 1.0,                  # slope of the filter

    # --- Step 4: contrast ------------------------------------------------
    "contrast": "clahe",       # clahe / equalize / none
    "clip_limit": 0.5,         # gentle; high values also boost paper texture
    "tile_grid": 4,

    # --- Step 5: thresholding --------------------------------------------
    "threshold": "sauvola",    # global / otsu / mean / gaussian / sauvola
    "global_value": 127,
    "window": 25,              # neighbourhood size of the local methods
    "C": 35,                   # constant subtracted in mean / gaussian
    "sauvola_k": 0.4,          # bigger k -> less ink is accepted

    # --- Step 6: morphology ----------------------------------------------
    "open_ksize": 1,           # 1 = off; 2 or 3 removes thin specks
    "close_ksize": 2,          # 1 = off; 2 or 3 joins broken strokes
    "min_area": 12,            # smaller isolated parts are removed

    # --- Step 7: skew ----------------------------------------------------
    "deskew": True,
    "max_angle": 20.0,         # search range in degrees, both directions
    "angle_step": 0.1,

    # --- Extra steps for a clearer final page (dip/clarity.py) ------------
    "enlarge_to": 30,          # small letters are enlarged to this height (0 = off)
    "sharpen": 0.5,            # 0 = off, 0.5 light, 1.5 strong
    "remove_marks": True,      # delete paper edges, creases and stray dots
    "clear_tones": True,       # keep the gray tones inside the letters
}


def get_params(**changes):
    """Return a copy of PARAMS with some values replaced."""
    unknown = set(changes) - set(PARAMS)
    if unknown:
        raise KeyError(f"Unknown parameter(s): {sorted(unknown)}")
    return {**PARAMS, **changes}
