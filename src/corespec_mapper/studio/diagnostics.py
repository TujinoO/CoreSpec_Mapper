"""Read-only diagnostic experiments. Never promote a fitted fraction to an abundance."""

from copy import deepcopy
import numpy as np
from scipy import ndimage as ndi
from .engine import RULES, models, templates, score, params
from .project import EnviDataset, calibration, read_block, lanes, Stopped


def blend(observed, background, reference):
    # Constrained least squares, coefficients sum to one after brightness normalization.
    values = np.asarray([observed, background, reference], dtype="f8")
    if not np.isfinite(values).all() or np.min(values) <= 0:
        raise ValueError("所选位置的诊断带无效")
    y, b, t = values / values.mean(axis=1, keepdims=True)
    d = t - b
    den = d @ d
    if den < 1e-10:
        raise ValueError("参考与围岩不可分")
    fraction = float(np.clip((y - b) @ d / den, 0, 1))
    error = float(np.sqrt(np.mean((y - b - fraction * d) ** 2)))
    return fraction, error


def flanks(s, recipe, key, xy, v):
    if not xy:
        raise ValueError("先点选一处脉心，再比较同槽两侧围岩。")
    x, y = xy
    fam = RULES[key][2]
    _, l, h, _ = next(lane for lane in lanes(s) if lane[1] <= x < lane[2])
    out = []
    if not v[y, x]:
        raise ValueError("选点不在岩面内。")
    with EnviDataset(s["path"]) as ds:
        w = ds.info.wavelengths_nm
        bank, miss = models(recipe, s, w)
        if key in miss:
            raise ValueError(miss[key])
        m = bank[fam]
        ix = m["ix"]
        a = max(0, y - 6)
        b = min(len(v), y + 7)
        cube = read_block(
            s, ds, s["y0"] + a, s["y0"] + b, calibration(s, ds), ix.tolist()
        )
        center = cube[y - a, x]
        refs = {}
        for k, names in m["bank"].items():
            refs[k] = [
                r for n, r, _ in templates(recipe, s, k, m["x"], w[ix]) if n in names
            ]
        for side, dx, dy in [
            ("左右", 1, 0),
            ("上下", 0, 1),
            ("左上/右下", 1, 1),
            ("左下/右上", 1, -1),
        ]:
            pairs = []
            for sign in [-1, 1]:
                points = [(y + sign * i * dy, x + sign * i * dx) for i in (3, 4, 5, 6)]
                values = [
                    cube[j - a, i]
                    for j, i in points
                    if a <= j < b and l <= i < h and v[j, i]
                ]
                if len(values) >= 2:
                    pairs.append(np.median(values, axis=0))
            if len(pairs) < 2:
                continue
            bg = np.mean(pairs, axis=0)
            fits = {}
            for k, refs_k in refs.items():
                for r in refs_k:
                    try:
                        f, e = blend(center, bg, r)
                    except ValueError:
                        continue
                    if k not in fits or e < fits[k][0]:
                        fits[k] = (e, f)
            if key not in fits or len(fits) < 2:
                continue
            rival = min((k for k in fits if k != key), key=fits.get)
            e, f = fits[key]
            other = fits[rival][0]
            baseline = np.sqrt(np.mean((center / center.mean() - bg / bg.mean()) ** 2))
            out.append(
                f"{side}取围岩 · 仅围岩误差 {baseline:.5f}\n加{RULES[key][0]} {e:.5f}（拟合权重 {f:.2f}） · 加{RULES[rival][0]} {other:.5f} · 对手误差减目标 {other - e:+.5f}"
            )
    if not out:
        raise ValueError("同槽两侧缺有效围岩或参考不可分。")
    return (
        "\n\n".join(out)
        + "\n\n取样距离为 3–6 点。正差只表示当前模型拟合更好，权重不是含量。请对照无矿白纹，不自动扩图。"
    )


def sweep(s, recipe, key, rect, v, lum, progress=lambda *a: None, stop=lambda: False):
    if not rect:
        raise ValueError("请在原图框选样板或反例。")
    x, y, u, b = rect
    if (b - y) * s["w"] * s["bands"] > 60000000:
        raise ValueError("请缩小框选范围。")
    if not v[y:b, x:u].any():
        raise ValueError("框内无岩面")
    p = deepcopy(recipe)
    fam = RULES[key][2]
    records = []
    aa, dd, mm = params(p, key)
    with EnviDataset(s["path"]) as ds:
        w = ds.info.wavelengths_nm
        raw = read_block(s, ds, s["y0"] + y, s["y0"] + b, calibration(s, ds))[:, x:u][
            v[y:b, x:u]
        ]
        shifts = sorted(set([float(p["shift"]), -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]))
        for i, shift in enumerate(shifts):
            if stop():
                raise Stopped()
            progress(i / len(shifts), f"固定移位 {shift:+g} 带")
            p["shift"] = shift
            bank, miss = models(p, s, w)
            if key in miss:
                records.append(f"{shift:+g} 带 · " + miss[key])
                continue
            k, ok, angle, dep, adv, _, rival = next(
                vals for vals in score(raw, fam, bank[fam]) if vals[0] == key
            )
            response = ok & (angle <= aa) & (dep >= dd) & (adv >= mm)
            if not ok.any():
                records.append(f"{shift:+g} 带 · 无可评像元")
                continue
            top = list(RULES)[np.bincount(rival[ok]).argmax()]
            records.append(
                f"{shift:+g} 带 · 通过 {response.sum():,} / {ok.sum():,} · 优势中位 {np.median(adv[ok]):+.2f}° · 常见对手 {RULES[top][0]}"
            )
    return (
        "\n".join(records)
        + "\n\n固定同一框，目标与对手共用移位。只比较谱学判据，不含面积和脉段辅助。不能按命中最多自动选档。"
    )


def stripe_report(eligible, mask):
    n = eligible.sum(0)
    hits = mask.sum(0)
    rate = np.divide(hits, n, out=np.zeros(len(n)), where=n > 0)
    local = ndi.median_filter(rate, size=9, mode="nearest")
    delta = rate - local
    idx = np.flatnonzero((n >= max(15, len(mask) * 0.25)) & (delta > 0.12))
    return [
        (int(i), int(hits[i]), int(n[i]), float(delta[i]))
        for i in idx[np.argsort(-delta[idx])]
    ]
