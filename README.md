# Smart Document Image Enhancement and Restoration System

A web page that turns a dark, noisy or tilted photo of a document into a clear page.

CEN 444 Digital Image Processing Lab, Fall 2026, Bahria University Islamabad (H-11 Campus)
Team: Fasih ud Din (01-134232-214), Mujtaba Shabir (01-134232-260)

## Run it

Python 3.9 or newer is needed. In the project folder:

    python3 -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python app.py

The browser opens at http://127.0.0.1:5001. Upload a JPG, PNG, HEIC or PDF file, compare before and after, adjust the settings and download the result as an image or PDF. Files are processed on your own computer and are not saved.

## How it works

Grayscale -> noise removal (median / bilateral, chosen automatically) -> homomorphic filter -> CLAHE -> Sauvola threshold -> morphology -> skew correction (Hough transform) -> clear page

## Files

| File | Content |
|---|---|
| `app.py` | Web server: upload, settings, download |
| `templates/index.html` | The web page |
| `config.py` | Default values of all parameters |
| `dip/pipeline.py` | Runs all the steps in order |
| `dip/preprocessing.py` | Page detection, grayscale, noise filters |
| `dip/enhancement.py` | Homomorphic filter, CLAHE |
| `dip/segmentation.py` | Global, Otsu, adaptive and Sauvola thresholds |
| `dip/morphology.py` | Erosion, dilation, opening, closing, area filter |
| `dip/skew.py` | Hough transform for the page angle |
| `dip/features.py` | Characters, words and lines |
| `dip/clarity.py` | Enlarging small text, sharpening, removing paper edges and dots |
| `dip/parts.py` | Connected-component labelling |
