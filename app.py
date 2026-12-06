"""Web UI: python app.py, then open the printed link."""
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

from enhance import enhance, load_model, save

models = {}  # loaded on first use, then kept in memory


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
    return (path, str(dst)), str(dst), info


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
            lock = gr.Checkbox(value=True, label="Fidelity lock (keep the picture exactly the same)")
            btn = gr.Button("Enhance", variant="primary")
        with gr.Column(scale=2):
            view = gr.ImageSlider(label="Before / after", type="filepath")
            info = gr.Markdown()
            file_out = gr.File(label="Download full-resolution PNG")
    btn.click(run, [inp, preset, scale, strength, lock], [view, file_out, info])

if __name__ == "__main__":
    demo.launch()
