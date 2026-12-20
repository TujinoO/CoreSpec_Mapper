"""Offline CPU execution of the project's CoreMask V2, only on camera RGB."""

import sys
from functools import lru_cache
from pathlib import Path
import uuid
import numpy as np
from scipy import ndimage as ndi
from scipy.special import softmax
from .project import inspect, preview, read, Stopped
from .registration import project


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort

    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3] / "tools"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(
        str(root / "studio-model.onnx"), options, providers=["CPUExecutionProvider"]
    )


def segment(rgb, progress=lambda *a: None, stop=lambda: False):
    manifest = read(
        Path(__file__).parents[1] / "resources/core_mask_model_v2/model_manifest.json"
    )
    cfg = manifest["input"]
    inf = manifest["inference"]
    n = inf["tile_size"]
    stride = int(n * (1 - inf["overlap"]))
    h, w = rgb.shape[:2]
    H, W = max(n, h), max(n, w)
    data = (rgb.astype("f4") - np.array(cfg["mean"], "f4")) / np.array(cfg["std"], "f4")
    data = np.pad(data, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
    window = np.outer(np.hanning(n), np.hanning(n)).astype("f4")
    window[window == 0] = window[window > 0].min()
    total = np.zeros((H, W), "f4")
    weights = np.zeros_like(total)

    def offsets(v):
        return sorted({*range(0, v - n + 1, stride), v - n})

    patches = [(y, x) for y in offsets(H) for x in offsets(W)]
    for i, (y, x) in enumerate(patches):
        if stop():
            raise Stopped()
        progress(i / len(patches), f"RGB 岩面分割  ·  {i + 1}/{len(patches)}")
        cut = np.s_[y : y + n, x : x + n]
        image = data[cut].transpose(2, 0, 1)[None]
        pred = session().run(None, {"x": np.ascontiguousarray(image)})[0]
        total[cut] += softmax(pred, axis=1)[0, 1] * window
        weights[cut] += window
    lab, _ = ndi.label((total / weights)[:h, :w] >= inf["threshold"])
    count = np.bincount(lab.ravel())
    count[0] = 0
    return count[lab] >= manifest["postprocess"]["minimum_component_pixels"]


def infer(s, root, progress, stop):
    if s["kind"] == "RGB":
        rgb, ok = preview(s)[0], True
    elif s.get("companion") and inspect(s["companion"])["kind"] == "RGB":
        rgb, ok = project(s)
    else:
        raise ValueError(
            "请先在「同位配准」指定相机 RGB。不能把 SWIR 伪彩色当作相机图。"
        )
    mask = segment(rgb, progress, stop) & ok
    if stop():
        raise Stopped()
    if not mask.any():
        raise ValueError("模型未检出岩面，已保留原设置。请核对 RGB 通道、亮度和配准。")
    folder = Path(root) / "masks"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / ("CoreMaskV2-" + uuid.uuid4().hex + ".npy")
    np.save(path, mask)
    return str(path)


def local_surface(s, lum):
    """Per-lane row background and centre contrast; no smoothing of diagnostic spectra."""
    from .project import lanes

    if s["kind"] == "分类" or len(lanes(s)) < 2:
        raise ValueError("请先应用隔板，并确认每一槽的槽心位置。")
    channels = [lum]
    common = None
    if s.get("companion") and inspect(s["companion"])["kind"] == "RGB":
        registered, common = project(s)
        channels.append(registered.mean(axis=2) / 255)
    out = np.zeros_like(lum, dtype=bool)
    for _, a, b, _ in lanes(s):
        w = b - a
        if w < 9:
            continue
        scores = []
        for ch in channels:
            arr = ch[:, a:b]
            border = max(1, w // 10)
            bg = np.nanpercentile(
                np.hstack([arr[:, :border], arr[:, -border:]]), 30, axis=1
            )
            core = np.nanpercentile(arr[:, w // 3 : 2 * w // 3], 70, axis=1)
            bg = ndi.median_filter(np.nan_to_num(bg), size=9)
            core = ndi.median_filter(np.nan_to_num(core), size=9)
            floor = max(
                1e-7,
                float(np.nanpercentile(arr, 90) - np.nanpercentile(arr, 10)) * 0.12,
            )
            scores.append((arr - bg[:, None]) / np.maximum(core - bg, floor)[:, None])
        q = scores[0] > 0.22
        if len(scores) == 2:
            joint = (q & (scores[1] > 0.09)) | ((scores[0] > 0.08) & (scores[1] > 0.36))
            q = np.where(common[:, a:b], joint, q)
        labels, _ = ndi.label(q, np.ones((3, 3)))
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        middle = np.unique(labels[:, w // 4 : 3 * w // 4])
        out[:, a:b] = (counts[labels] >= 25) & np.isin(labels, middle)
    out[:, s["bad"]] = False
    return out & np.isfinite(lum)
