"""Web UI: python app.py, then open the printed link."""
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from enhance import enhance, load_model, save

models = {}  # loaded on first use, then kept in memory


def detail_crop(src, out, size=512):
    """The most detailed ~size px patch of `out`, next to the same patch of a plain resize (a 100% zoom view)."""
    s = out.size[0] / src.size[0]
    grey = np.asarray(src.convert("L"), np.float32)
    edges = np.abs(np.diff(grey, axis=1, append=grey[:, -1:]))
    kh, kw = min(max(int(size / s), 1), grey.shape[0]), min(max(int(size / s), 1), grey.shape[1])
    ii = np.pad(edges, ((1, 0), (1, 0))).cumsum(0).cumsum(1)  # integral image: sum of any window in O(1)
    sums = ii[kh:, kw:] - ii[:-kh, kw:] - ii[kh:, :-kw] + ii[:-kh, :-kw]
    y, x = np.unravel_index(sums.argmax(), sums.shape)
    box = (round(x * s), round(y * s), round((x + kw) * s), round((y + kh) * s))
    before = src.convert("RGB").crop((x, y, x + kw, y + kh)).resize((box[2] - box[0], box[3] - box[1]), Image.BICUBIC)
    return before, out.convert("RGB").crop(box)


def run(path, preset, scale, strength, lock):
    if not path:
        raise gr.Error("Upload an image first.")
    if preset not in models:
        models[preset] = load_model(preset)
    src = Image.open(path)
    out = enhance(src, models[preset], float(scale), strength, lock)
    dst = Path(tempfile.mkdtemp()) / f"{Path(path).stem}_x{scale}.png"
    save(out, src, dst)
    info = f"{src.size[0]}×{src.size[1]} → {out.size[0]}×{out.size[1]}"
    return (path, str(dst)), detail_crop(src, out), str(dst), info


with gr.Blocks(title="Faithful Image Enhancer") as demo:
    gr.Markdown(
        "# Faithful Image Enhancer\n"
        "Upscales with AI detail while the **fidelity lock** keeps colours, faces and shapes exactly as in your original."
    )
    with gr.Row():
        with gr.Column(scale=1):
            # gr.File keeps the original bytes (colour profile + EXIF) instead of re-encoding the upload
            inp = gr.File(label="Image", file_types=["image"], type="filepath")
            preset = gr.Radio(
                [("Faithful - accurate, never invents detail", "faithful"), ("Sharp - crisper, may repaint fine texture", "sharp")],
                value="faithful", label="Model",
            )
            scale = gr.Radio(["2", "3", "4"], value="4", label="Upscale")
            strength = gr.Slider(0, 1, value=1, step=0.05, label="AI detail strength")
            lock = gr.Radio(
                [("Balanced - true colours and shapes, cleans blur and JPEG grain", "balanced"),
                 ("Strict - pixel-exact to the original, keeps its grain", "strict"),
                 ("Colour only - cleanest, most AI-looking", "colour"),
                 ("Off - raw AI output, may shift colours", "off")],
                value="balanced", label="Fidelity lock",
            )
            btn = gr.Button("Enhance", variant="primary")
        with gr.Column(scale=2):
            zoom = gr.ImageSlider(label="100% zoom on the most detailed area: plain resize / enhanced", type="pil")
            view = gr.ImageSlider(label="Whole image: original / enhanced (shrunk to fit, so zoom above shows the detail)", type="filepath")
            info = gr.Markdown()
            file_out = gr.File(label="Download full-resolution PNG")
    btn.click(run, [inp, preset, scale, strength, lock], [view, zoom, file_out, info])

if __name__ == "__main__":
    demo.launch()
