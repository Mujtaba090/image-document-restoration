"""
Web interface: upload a document photo and get a clear page back.

    python app.py          then open http://127.0.0.1:5001

It runs only on this computer. Uploaded files are processed in memory and are
not saved anywhere.
"""
import base64
import io
import threading
import webbrowser

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageOps

from config import PARAMS, get_params
from dip.features import draw_features
from dip.pipeline import run_pipeline

PORT = 5001                                # 5000 is used by AirPlay on a Mac
MAX_PAGES = 20
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024        # 50 MB

# Allowed settings from the page: name -> (type, smallest, largest) or choices
NUMBERS = {"window": (int, 3, 151), "sauvola_k": (float, 0.05, 0.9),
           "min_area": (int, 1, 300), "sharpen": (float, 0, 2)}
CHOICES = {"threshold": ["sauvola", "gaussian", "mean", "otsu", "global"],
           "denoise": ["auto", "gaussian", "median", "bilateral",
                       "bilateral_strong", "none"]}
SWITCHES = ["detect_page", "deskew", "homomorphic", "remove_marks"]


class UserError(Exception):
    """A problem that is explained to the user on the page."""


def read_upload():
    """Return (image of the wanted page, page number, page count, raw bytes)."""
    f = request.files.get("file")
    data = f.read() if f else b""
    if not data:
        raise UserError("Please choose a file first.")
    if data[:5] == b"%PDF-":
        count = pdf_pages(data)
        page = min(max(request.form.get("page", 1, type=int), 1), count)
        return pdf_image(data, page), page, count, data
    return photo(data), 1, 1, data


def photo(data):
    """Decode a photo. Pillow is the second choice (needed for iPhone HEIC)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    try:
        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise UserError("This file cannot be read. Use JPG, PNG, HEIC or PDF.")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def open_pdf(data):
    import pypdfium2
    try:
        return pypdfium2.PdfDocument(data)
    except pypdfium2.PdfiumError:
        raise UserError("This PDF cannot be opened. It may be damaged or locked.")


def pdf_pages(data):
    doc = open_pdf(data)
    n = len(doc)
    doc.close()
    if n == 0:
        raise UserError("This PDF has no pages.")
    return n


def pdf_image(data, page):
    """Draw one PDF page as an image about 1800 pixels long."""
    doc = open_pdf(data)
    p = doc[page - 1]
    scale = 1800 / max(p.get_size())
    img = p.render(scale=scale).to_numpy()[:, :, :3].copy()
    doc.close()
    return img


def read_settings():
    """Take the settings from the form and keep them inside safe limits."""
    out = {}
    for name, (kind, low, high) in NUMBERS.items():
        v = request.form.get(name, type=kind)
        if v is not None:
            out[name] = min(max(v, low), high)
    if "window" in out:
        out["window"] |= 1                 # window must be odd
    for name, allowed in CHOICES.items():
        if request.form.get(name) in allowed:
            out[name] = request.form[name]
    for name in SWITCHES:
        if name in request.form:
            out[name] = request.form[name] == "1"
    if out.get("threshold") in ("mean", "gaussian"):
        out["window"] = 75                 # best value for these in our tests
        out["C"] = 45
    return get_params(**out)


def result_page(r):
    """The gray page or the pure black and white page."""
    return 255 - r["mask"] if request.form.get("style") == "bw" else r["final"]


def as_url(img, longest=None, jpeg=False):
    """Pack an image into text that the browser can show directly."""
    if longest and max(img.shape[:2]) > longest:
        s = longest / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ext, kind = (".jpg", "jpeg") if jpeg else (".png", "png")
    data = cv2.imencode(ext, img)[1].tobytes()
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


@app.get("/")
def home():
    return render_template("index.html", p=PARAMS)


@app.post("/process")
def process():
    img, page, count, _ = read_upload()
    r = run_pipeline(img, read_settings())
    info, feat = r["info"], r["features"]
    return jsonify(
        original=as_url(img, 1400, jpeg=True), result=as_url(result_page(r)),
        boxes=as_url(draw_features(r["mask"], r["boxes"]), 1200),
        stages=[{"name": n[2:], "image": as_url(i, 700, jpeg=True)}
                for n, i in r["stages"].items()],
        page=page, pages=count, filter=info["filter"].replace("_", " "),
        angle=info["skew_angle"], cropped=info["page_found"], enlarged=info["enlarged"],
        words=feat["words"], lines=feat["lines"], ms=round(r["times"]["total"]))


@app.post("/pdf")
def make_pdf():
    """Clean every page of the upload and return one PDF."""
    img, _, count, data = read_upload()
    if count > MAX_PAGES:
        raise UserError(f"This PDF has {count} pages. The limit is {MAX_PAGES}.")
    params, pages = read_settings(), []
    for n in range(1, count + 1):
        src = pdf_image(data, n) if data[:5] == b"%PDF-" else img
        pages.append(Image.fromarray(result_page(run_pipeline(src, params))))
    out = io.BytesIO()
    pages[0].save(out, "PDF", save_all=True, append_images=pages[1:], resolution=150)
    out.seek(0)
    return send_file(out, "application/pdf", as_attachment=True,
                     download_name="clean_document.pdf")


@app.errorhandler(UserError)
def user_error(e):
    return jsonify(error=str(e)), 400


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="The file is larger than 50 MB."), 413


@app.errorhandler(500)
def failed(_):
    return jsonify(error="Something went wrong while cleaning this file."), 500


if __name__ == "__main__":
    print(f"\nOpen http://127.0.0.1:{PORT} in your browser. Press Ctrl+C to stop.\n")
    threading.Timer(1.2, webbrowser.open, [f"http://127.0.0.1:{PORT}"]).start()
    app.run(host="127.0.0.1", port=PORT)
