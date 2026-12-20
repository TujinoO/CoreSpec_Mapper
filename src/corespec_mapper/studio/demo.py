"""Small deterministic, labelled synthetic exercise; never treated as field validation."""

from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .engine import library, resample
from .project import inspect, new_project, atomic
from ..envi import write_envi


def make_demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    p = new_project()
    p.update(targets=["calcite", "gypsum", "chlorite", "muscovite"], demo=True)
    wave = np.linspace(1000, 2490, 204)
    names = p["targets"]
    bank = []
    for k in names:
        possible = [resample(w, y, wave) for _, __, w, y in library(k)]
        bank.append(next(x for x in possible if x is not None))
    for i in range(2):
        rng = np.random.default_rng(410 + i)
        y, x = np.indices((324, 240))
        slot = x // 48
        dx = x % 48 - 24
        texture = ndi.gaussian_filter(rng.normal(size=x.shape), 1.6)
        rock = (
            (abs(dx + np.sin(y * 0.04)) < 17 + texture * 3)
            & (y > 6)
            & (y < 317)
            & ((y + slot * 23 + dx * 0.25) % 102 > 3)
        )
        mineral = (slot + i) % 4
        mineral[np.abs(np.sin(y / 19 + slot) + dx / 18) < 0.14] = 0
        brightness = (
            0.75 + 0.12 * np.sin(y / 25) + texture * 0.4 - 0.32 * (dx / 20) ** 2
        ).clip(0.24, 1)
        cube = np.where(
            rock[..., None], np.array(bank)[mineral] * brightness[..., None], 0.015
        )
        cube += rng.normal(0, 0.002, cube.shape)
        path = folder / f"DEMO-{i + 1:02d}-SWIR-REF.dat"
        write_envi(
            np.moveaxis(cube.astype("f4"), 2, 0),
            path,
            metadata={"wavelength": wave.tolist(), "wavelength units": "Nanometers"},
        )
        s = inspect(path)
        s.update(
            hole="演示孔 A01",
            cuts=[48, 96, 144, 192],
            start=i * 5,
            end=i * 5 + 5,
            depth="估深",
            note="合成教学数据 · 不用于地质验证",
        )
        p["scenes"].append(s)
    dest = folder / "教学示例.csm6"
    atomic(dest, p)
    return dest
