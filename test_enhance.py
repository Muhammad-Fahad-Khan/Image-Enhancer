"""Tests that need no model download: a stand-in model exercises tiling and the fidelity lock."""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from enhance import enhance, lock_to_original, run_model


class FakeModel:
    """Nearest-neighbour 4x upscaler plus noise, so the lock has something to correct."""

    scale = 4
    device = torch.device("cpu")
    dtype = torch.float32
    size_requirements = SimpleNamespace(minimum=8, multiple_of=8, square=False)

    def __call__(self, x):
        h, w = x.shape[-2:]
        assert h % 8 == 0 and w % 8 == 0 and h >= 8 and w >= 8
        up = F.interpolate(x, scale_factor=4, mode="nearest")
        return up + 0.1 * torch.sin(up * 40)  # value-based, so tiles can't change it


def test_tiles_match_whole_image():
    lr = torch.rand(1, 3, 37, 53)
    tiled = run_model(FakeModel(), lr, tile=16, overlap=4)
    whole = run_model(FakeModel(), lr, tile=1000)
    assert tiled.shape == (1, 3, 148, 212)
    assert torch.equal(tiled, whole)


def test_lock_restores_original():
    lr = torch.rand(1, 3, 40, 30) * 0.8 + 0.1
    wrong = F.interpolate(lr, scale_factor=4, mode="bicubic") * 0.7 + 0.2  # colour shift
    for coarse in (1, 2, 4):  # strict, balanced, colour: each must match the original at its own resolution
        size = (40 // coarse, 30 // coarse)
        target = F.interpolate(lr, size=size, mode="area")
        locked = lock_to_original(wrong, lr, coarse)
        drift_before = (F.interpolate(wrong, size=size, mode="area") - target).abs().mean()
        drift_after = (F.interpolate(locked, size=size, mode="area") - target).abs().mean()
        assert drift_after < drift_before / 20 and drift_after < 0.005, coarse


def test_enhance_sizes_modes_and_alpha():
    rgba = Image.fromarray(np.random.randint(0, 256, (21, 17, 4), dtype=np.uint8), "RGBA")
    out = enhance(rgba, FakeModel(), scale=2)
    assert out.size == (34, 42) and out.mode == "RGBA"
    grey16 = Image.fromarray(np.full((10, 10), 30000, dtype=np.uint16))
    out = enhance(grey16, FakeModel())
    assert out.mode == "L" and abs(np.asarray(out).mean() - 30000 / 65535 * 255) < 3


def test_save_keeps_colour_profile_and_exif(tmp_path):
    from PIL import ImageCms

    from enhance import save

    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    exif = Image.Exif()
    exif[0x010F] = "TestCam"  # camera make
    src_path = tmp_path / "in.jpg"
    Image.new("RGB", (8, 8), "red").save(src_path, icc_profile=icc, exif=exif)
    src = Image.open(src_path)
    save(enhance(src, FakeModel(), scale=2), src, tmp_path / "out.png")
    out = Image.open(tmp_path / "out.png")
    assert out.info["icc_profile"] == icc and out.getexif()[0x010F] == "TestCam"


def test_detail_crop_finds_the_detailed_area():
    from app import detail_crop

    src = Image.new("RGB", (100, 80), "grey")
    src.paste(Image.fromarray(np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)), (70, 50))
    out = src.resize((400, 320))
    before, after = detail_crop(src, out, size=80)
    assert before.size == after.size == (80, 80)
    assert np.asarray(after).std() > 20  # landed on the noisy patch, not the flat grey
