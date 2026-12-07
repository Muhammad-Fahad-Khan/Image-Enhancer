"""Faithful image upscaler: an AI model adds detail, the fidelity lock keeps the original picture.

Usage:  python enhance.py photo.jpg [more files or folders] [--scale 2] [--strength 0.8] [-o outdir]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from spandrel import ModelLoader

# "faithful" is trained for accuracy (no GAN), so it does not invent letters or textures.
# "sharp" is the GAN version: crisper, but it repaints detail. Both are BSD-3 licensed.
MODELS = {
    "faithful": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
    "sharp": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}
MODEL_DIR = Path(__file__).parent / "models"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(name="faithful", device=None):
    """Load a preset from MODELS, or a file path to any model spandrel supports (SwinIR, HAT, DAT, ...)."""
    path = Path(name)
    if name in MODELS:
        path = MODEL_DIR / Path(MODELS[name]).name
        if not path.exists():
            MODEL_DIR.mkdir(exist_ok=True)
            torch.hub.download_url_to_file(MODELS[name], str(path))
    elif not path.is_file():
        raise FileNotFoundError(f"--model {name}: not a preset ({', '.join(MODELS)}) nor an existing file")
    model = ModelLoader().load_from_file(str(path))
    model.to(device or pick_device()).eval()
    if model.device.type == "cuda" and model.supports_half:
        model.half()
    return model


def _forward(model, x):
    """Run the model on one tile, padding it to the size the architecture requires."""
    req = model.size_requirements
    h, w = x.shape[-2:]
    H, W = max(h, req.minimum), max(w, req.minimum)
    if req.square:
        H = W = max(H, W)
    m = req.multiple_of
    H, W = -(-H // m) * m, -(-W // m) * m
    x = F.pad(x, (0, W - w, 0, H - h), mode="replicate")
    return model(x)[..., : h * model.scale, : w * model.scale]


@torch.inference_mode()
def run_model(model, lr, tile=512, overlap=32):
    """Upscale a 1x3xHxW float tensor in tiles so large photos fit in memory. Result stays on CPU."""
    s = model.scale
    _, c, h, w = lr.shape
    out = torch.zeros(1, c, h * s, w * s)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(y - overlap, 0), max(x - overlap, 0)
            y1, x1 = min(y + tile + overlap, h), min(x + tile + overlap, w)
            ty, tx = min(y + tile, h), min(x + tile, w)
            patch = lr[..., y0:y1, x0:x1].to(model.device, model.dtype)
            res = _forward(model, patch).float().cpu()
            out[..., y * s : ty * s, x * s : tx * s] = res[..., (y - y0) * s : (ty - y0) * s, (x - x0) * s : (tx - x0) * s]
    return out


# Fidelity lock levels: the resolution (1/n of the input) at which the result must match the original.
#   strict   - matches the input pixel for pixel, so it also keeps JPEG grain and blur
#   balanced - matches at half resolution: colours, shapes and layout fixed; pixel-level blur and noise cleaned
#   colour   - matches at quarter resolution: only colour and tone fixed; the cleanest, most AI-looking
LOCKS = {"strict": 1, "balanced": 2, "colour": 4, "off": 0}


def lock_to_original(sr, lr, coarse=1, iters=5):
    """Back-projection: correct sr until downscaling it to lr's size / coarse reproduces lr at that size.

    Colour, tone, shapes and composition then come from the original; the model only adds detail.
    """
    small = (max(lr.shape[-2] // coarse, 1), max(lr.shape[-1] // coarse, 1))
    target, big = F.interpolate(lr, size=small, mode="area"), sr.shape[-2:]
    for _ in range(iters):
        err = target - F.interpolate(sr, size=small, mode="area")
        sr = sr + F.interpolate(err, size=big, mode="bicubic", align_corners=False)
    return sr.clamp(0, 1)


def enhance(img, model, scale=None, strength=1.0, lock="balanced", tile=512):
    """Return `img` upscaled by `scale` (default: the model's native scale) as a PIL image."""
    if lock not in LOCKS:
        raise ValueError(f"lock must be one of {', '.join(LOCKS)}")
    scale = scale or model.scale
    if not 1 < scale <= model.scale:
        raise ValueError(f"scale must be above 1 and at most {model.scale} for this model")
    has_alpha = "A" in img.getbands() or "transparency" in img.info
    alpha = img.convert("RGBA").getchannel("A") if has_alpha else None

    if img.mode in ("I", "I;16"):  # 16-bit greyscale; PIL's own RGB conversion clips it to white
        rgb = np.repeat(np.asarray(img, dtype=np.float32)[..., None] / 65535, 3, axis=2).clip(0, 1)
    else:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255
    lr = torch.from_numpy(rgb).permute(2, 0, 1)[None]
    h, w = lr.shape[-2:]
    H, W = round(h * scale), round(w * scale)

    sr = run_model(model, lr, tile)
    if sr.shape[-2:] != (H, W):
        sr = F.interpolate(sr, size=(H, W), mode="area")
    if strength < 1:
        base = F.interpolate(lr, size=(H, W), mode="bicubic", align_corners=False)
        sr = base + strength * (sr - base)
    sr = lock_to_original(sr, lr, LOCKS[lock]) if LOCKS[lock] else sr.clamp(0, 1)

    # shortcut: output is always 8 bits per channel; add a 16-bit PNG path if pro users need it
    out = Image.fromarray((sr[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    if img.mode in ("L", "LA", "I", "I;16"):
        out = out.convert("L")
    if alpha is not None:
        out.putalpha(alpha.resize((W, H), Image.LANCZOS))
    return out


def save(out, src, path):
    """Save as lossless PNG, keeping the source's colour profile and EXIF so it displays the same."""
    meta = {k: src.info[k] for k in ("icc_profile", "exif") if src.info.get(k)}
    out.save(path, "PNG", **meta)


def _inputs(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        else:
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Upscale images without changing what is in them.")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("-o", "--outdir", type=Path, help="output folder (default: next to each input)")
    ap.add_argument("--scale", type=float, help="upscale factor, e.g. 2 (default: model's native, 4)")
    ap.add_argument("--strength", type=float, default=1.0, help="AI detail amount 0-1 (default 1)")
    ap.add_argument("--lock", choices=LOCKS, default="balanced",
                    help="fidelity lock: balanced (default), strict (keeps JPEG grain), colour (cleanest), off")
    ap.add_argument("--model", default="faithful", help="faithful (default), sharp, or a .pth/.safetensors path")
    ap.add_argument("--tile", type=int, default=512, help="tile size; lower it if you run out of memory")
    a = ap.parse_args(argv)

    model = load_model(a.model)
    print(f"model: {model.architecture.name} x{model.scale} on {model.device}")
    failed = 0
    for src_path in _inputs(a.inputs):
        try:
            src = Image.open(src_path)
            out = enhance(src, model, a.scale, a.strength, a.lock, a.tile)
            dst = (a.outdir or src_path.parent) / f"{src_path.stem}_x{a.scale or model.scale:g}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            save(out, src, dst)
            print(f"{src_path} {src.size[0]}x{src.size[1]} -> {dst} {out.size[0]}x{out.size[1]}")
        except Exception as e:  # keep going through a batch, report at the end
            failed += 1
            print(f"FAILED {src_path}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
