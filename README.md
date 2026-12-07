# Faithful Image Enhancer

Upscale photos 2×, 3× or 4× with AI **without changing what is in them**.
No new faces, no rewritten text, no colour shift, no "AI look". Just more resolution.

Free, open source (MIT), runs on your own computer. Nothing is uploaded anywhere.

## Why other enhancers change your picture, and how this one doesn't

Most AI upscalers use GAN models, which *paint* detail they think should be there.
That is why letters turn into gibberish, skin turns plastic and colours drift.

This tool does two things differently:

1. **Faithful model by default.** It uses RealESRNet, a model trained for accuracy, not looks.
   It sharpens what is really there and does not make up texture.
2. **Fidelity lock.** After the AI upscales, the result is corrected (back-projection) until
   shrinking it back down gives your original image again. Colours, tones, shapes and
   composition are therefore pinned to your original; the AI can only add fine detail.

The lock has four levels. Pick how closely the result must match the original:

| Lock                   | Matches the original at | Result                                                        |
|------------------------|-------------------------|---------------------------------------------------------------|
| `balanced` (default)   | half resolution         | True colours and shapes; blur and JPEG grain get cleaned up.  |
| `strict`               | every pixel             | Closest to the original, but keeps its grain and softness.    |
| `colour`               | quarter resolution      | Only colours and tones locked. Cleanest, most "AI" look.      |
| `off`                  | not checked             | Raw AI output. Can shift colours. For comparison only.        |

It also keeps your image's **colour profile (ICC)** and **EXIF**, and **transparency**, and saves
lossless **PNG**, so the result displays exactly like the original, only bigger.

On a test image, a typical GAN enhancer strayed from the original by 10 levels (out of 255)
on average and rewrote text. This tool with `--lock strict` stays within 0.1 levels.

## Install

Needs Python 3.10+.

```bash
git clone https://github.com/Muhammad-Fahad-Khan/Image-Enhancer.git
cd Image-Enhancer
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**NVIDIA GPU?** Install the CUDA build of PyTorch first (it is 10–50× faster than CPU):
see <https://pytorch.org/get-started/locally/>. Apple Silicon uses the GPU automatically.

The model (~64 MB) downloads into `models/` the first time you run it.

## Use it

### In the browser

```bash
python app.py
```

Open the link it prints (usually <http://127.0.0.1:7860>), drop in an image, press **Enhance**,
and download the full-resolution PNG.

The page shows two comparisons. The **100% zoom** slider picks the most detailed part of your image
and shows a plain resize next to the enhanced version. That is where you see the difference. The
**whole image** slider is shrunk to fit your screen, so at that size the two look almost the same.

### From the command line

```bash
python enhance.py photo.jpg                      # 4x, saved as photo_x4.png next to it
python enhance.py photo.jpg --scale 2            # 2x
python enhance.py holiday_folder/ -o upscaled/   # a whole folder
python enhance.py photo.jpg --model sharp        # crisper, but may repaint fine texture
python enhance.py photo.jpg --strength 0.6       # less AI detail, closer to a plain resize
python enhance.py photo.jpg --lock strict        # pixel-exact to the original
```

| Option          | What it does                                                                     |
|-----------------|----------------------------------------------------------------------------------|
| `--scale`       | 2, 3 or 4 (any value above 1 up to 4 works). Default 4.                           |
| `--model`       | `faithful` (default), `sharp`, or a path to any model file (see below).           |
| `--strength`    | 0–1. How much AI detail to add. 1 = full, 0 = plain resize.                       |
| `--lock`        | `balanced` (default), `strict`, `colour` or `off`. See the table above.           |
| `--tile`        | Image piece size (default 512). Lower it, e.g. 256, if you run out of memory.     |
| `-o`            | Output folder.                                                                    |

### Other models

`--model` accepts any super-resolution model that [spandrel](https://github.com/chaiNNer-org/spandrel)
can load (`.pth` / `.safetensors`): Real-ESRGAN, SwinIR, HAT, DAT, OmniSR and more. The fidelity
lock works with all of them. Browse community models at <https://openmodeldb.info>. Check each
model's license before you use it commercially.

### As a Python library

```python
from PIL import Image
from enhance import load_model, enhance, save

model = load_model()                      # or load_model("sharp") / load_model("my_model.pth")
src = Image.open("photo.jpg")
save(enhance(src, model, scale=2), src, "photo_x2.png")
```

## Limits

- It cannot recover detail that isn't in the image at all. A face that is 10 pixels wide stays
  a vague face. That is the honest outcome, because the alternative is inventing a different face.
- Output is 8 bits per channel PNG.
- Speed: on a 6-core CPU it takes about 3–4 minutes per megapixel of input
  (a 512×512 image took 56 s). An NVIDIA GPU takes seconds.
- Very large outputs need memory: a 4000×3000 photo at 4× becomes 16000×12000 pixels and
  needs several GB of RAM. Use `--scale 2` for huge photos.

## Run the tests

```bash
pip install pytest
pytest
```

## Credits and license

- Code: MIT, see [LICENSE](LICENSE).
- Models: [Real-ESRGAN / RealESRNet](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang et al., BSD-3-Clause.
- Model loading: [spandrel](https://github.com/chaiNNer-org/spandrel), MIT.
