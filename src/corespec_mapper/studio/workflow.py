"""Immutable per-window evidence, checkpoint recovery and scoped acceptance."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from datetime import datetime
from functools import lru_cache
import numpy as np

from .engine import RULES, HIST, run_native, decide, params
from .project import (
    VERSION,
    Stopped,
    atomic,
    read,
    digest,
    sha,
    geometry_key,
    preview,
    validate,
    identity,
)
from ..spectral_db import default_v5_database_path


@lru_cache(maxsize=1)
def library_version():
    return sha(default_v5_database_path())


def recipe(p):
    return {
        k: p[k]
        for k in ("targets", "shift", "tier", "area", "vein", "tuning", "references")
    }


def model_key(p, s):
    held = {a["hole"] for a in p.get("scenes", []) if a.get("holdout")}
    if any(
        r.get("origin") and r.get("hole") in held and not r.get("disabled")
        for r in p["references"]
    ):
        raise ValueError("已有端元来自留出孔，请在项目端元中停用后再试。")
    return digest(
        [
            geometry_key(s),
            s["hole"],
            s["holdout"],
            library_version(),
            p["targets"],
            p["shift"],
            p["references"],
        ]
    )


def run_key(p, s):
    return digest([model_key(p, s), recipe(p)])


def scope_key(p, scenes):
    return digest(
        [[s["id"], run_key(p, s), s["start"], s["end"], s["depth"]] for s in scenes]
    )


def store(project_path):
    return Path(project_path).with_suffix(".work")


def checked_folder(root, key):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("无效运行标识")
    return Path(root) / key


def palette(p, keys):
    return np.array(
        [(0, 0, 0)]
        + [
            tuple(bytes.fromhex(p["colors"].get(k, RULES[k][1]).lstrip("#")))
            for k in keys
        ],
        dtype="u1",
    )


def compose(masks, keys, shape, order=None):
    out = np.zeros(shape, "u1")
    for k in order or sorted(masks, key=lambda k: (-int(masks[k].sum()), k)):
        if k in masks:
            out[masks[k]] = keys.index(k) + 1
    return out


def check_result(root, key, deep=False):
    folder = checked_folder(root, key)
    if not (folder / "run.json").is_file():
        return False
    try:
        meta = read(folder / "run.json")
        return (
            meta["key"] == key
            and meta["bytes"] == (folder / "layers.npz").stat().st_size
            and (not deep or sha(folder / "layers.npz") == meta["sha256"])
        )
    except (ValueError, OSError, KeyError):
        return False


def unpack(z, key, width):
    return np.unpackbits(z[key], axis=-1, count=width).astype(bool)


def result(root, key, details=None):
    folder = checked_folder(root, key)
    meta = read(folder / "run.json")
    w = meta["width"]
    with np.load(folder / "layers.npz", allow_pickle=False) as z:
        masks = {k: unpack(z, "M_" + k, w) for k in meta["names"]}
        data = dict(
            meta=meta,
            masks=masks,
            v=unpack(z, "V", w),
            rgb=z["rgb"],
            labels=z["labels"],
        )
        if details in masks:
            data.update(
                e=[z[f"{details}_{j}"] for j in range(5)],
                extra=unpack(z, "X_" + details, w),
            )
        data["eligible"] = {k: unpack(z, "E_" + k, w) for k in masks}
    return data


def compute(root, p, s, progress=lambda *a: None, stop=lambda: False):
    validate(s)
    key = run_key(p, s)
    folder = checked_folder(root, key)
    model = model_key(p, s)
    if check_result(root, key, True):
        return read(folder / "run.json")
    if folder.exists():
        raise ValueError("结果文件不完整或校验失败，请将旧缓存移出后重试，未覆盖。")
    Path(root).mkdir(exist_ok=True, parents=True)
    pixels = s["w"] * (s["y1"] - s["y0"])
    need = pixels * (12 + len(p["targets"]) * 18)
    if pixels * (20 + len(p["targets"]) * 19) > 1_450_000_000:
        raise ValueError("本窗超出内存安全限额；请分箱或拆分行范围。")
    if shutil.disk_usage(root).free < need:
        raise ValueError("工作区空间不足，请换盘或切分任务")
    rgb, v, lum, threshold = preview(s)
    ev = None
    for old in reversed(s["results"]):
        if not check_result(root, old):
            continue
        prev = checked_folder(root, old)
        info = read(prev / "run.json")
        if info["model"] == model and check_result(root, old, True):
            progress(0.4, "复用同一原生光谱证据，重新应用判据")
            names = info["names"]
            miss = info["miss"]
            with np.load(prev / "layers.npz", allow_pickle=False) as z:
                ev = {k: [z[f"{k}_{i}"] for i in range(5)] for k in names}
            break
    if ev is None:
        ev, names, miss = run_native(s, p, v, lum, progress, stop)
    if stop():
        raise Stopped()
    progress(0.9, "核对可评区与独立响应")
    masks = {}
    stats = {}
    arrays = {"V": np.packbits(v, axis=-1), "rgb": rgb}
    for k, values in ev.items():
        m, extra = decide(p, s, k, values, lum)
        masks[k] = m
        E = np.isfinite(values[0])
        aa, dd, mm = params(p, k)
        if (m & ~E).any() or (E & ~v).any():
            raise ValueError("原生响应超出可评范围")
        for prefix, layer in [("E", E), ("M", m), ("X", extra)]:
            arrays[prefix + "_" + k] = np.packbits(layer, axis=-1)
        for j, val in enumerate(values):
            arrays[f"{k}_{j}"] = val
        steps = [E, values[0] <= aa, values[1] >= dd, values[2] >= mm]
        q = E.copy()
        flow = []
        for test in steps:
            q &= test
            flow.append(int(q.sum()))
        stats[k] = dict(
            E=int(E.sum()),
            M=int(m.sum()),
            aux=int(extra.sum()),
            flow=flow,
            alone=[
                int(
                    (~t & np.logical_and.reduce([r for r in steps if r is not t])).sum()
                )
                for t in steps[1:]
            ],
        )
    labels = compose(masks, p["targets"], v.shape)
    arrays["labels"] = labels
    for k in masks:
        stats[k]["visible"] = int((labels == p["targets"].index(k) + 1).sum())
    if run_key(p, s) != key:
        raise ValueError("输入已变化，请复核后重算")
    temp = Path(root) / (".part-" + uuid.uuid4().hex)
    temp.mkdir()
    out = temp / "layers.npz"
    np.savez_compressed(out, **arrays)
    meta = dict(
        key=key,
        model=model,
        version=VERSION,
        created=datetime.now().isoformat(timespec="seconds"),
        sources=identity(s),
        stats=stats,
        names=names,
        miss=miss,
        recipe=recipe(p),
        width=s["w"],
        surface=int(v.sum()),
        geometry=geometry_key(s),
        threshold=float(threshold),
        union=int((labels != 0).sum()),
        sha256=sha(out),
        bytes=out.stat().st_size,
    )
    atomic(temp / "run.json", meta)
    temp.rename(folder)
    return meta


def batch(path, p, scenes, progress=lambda *a: None, stop=lambda: False, trial=False):
    if not scenes or not p["targets"]:
        raise ValueError("请选择窗口及目标矿物")
    if not trial and p["approved"] != scope_key(p, scenes):
        raise ValueError("判据或批量范围已变化，请重新确认 B。")
    errors = []
    done = []
    for i, s in enumerate(scenes):
        if stop():
            break
        try:
            if s["confirmed"] != geometry_key(s):
                raise ValueError("尚未确认 A 或几何、岩面、输入有变化")
            meta = compute(
                store(path),
                p,
                s,
                lambda f, t: progress(
                    (i + f) / len(scenes), f"{s['hole']}  {i + 1}/{len(scenes)} · {t}"
                ),
                stop,
            )
            if meta["key"] not in s["results"]:
                s["results"].append(meta["key"])
            s["error"] = ""
            done.append(meta["key"])
        except Stopped:
            break
        except Exception as ex:
            s["error"] = str(ex)
            errors.append(f"{s['hole']} · {ex}")
        atomic(path, p)
    return dict(done=done, errors=errors, stopped=stop())


def history_npz(s):
    with np.load(s["mask"], allow_pickle=False) as z:
        w = s["w"]
        v = z["slot"] > 0
        old = unpack(z, "v0", w)
        m = unpack(z, "m", w)
        if (
            v.shape != (s["y1"] - s["y0"], w)
            or m.shape != (9, *v.shape)
            or (m & ~v[None]).any()
        ):
            raise ValueError("历史窗口的尺寸或位图不符")
        return dict(
            v=v, old=old, masks=dict(zip(HIST, m)), union=m.any(0), slot=z["slot"]
        )


def changes(base, after, k, rect=None):
    if base["v"].shape != after["v"].shape:
        raise ValueError("网格不同，不能直接相减")
    a, b = base["masks"][k], after["masks"][k]
    sel = np.ones(a.shape, bool)
    if rect:
        x, y, u, v = rect
        sel[:] = False
        sel[y:v, x:u] = True
    both = base["v"] & after["v"] & sel
    return dict(
        新增=int((~a & b & sel).sum()),
        撤销=int((a & ~b & sel).sum()),
        保留=int((a & b & sel).sum()),
        共同岩面新增=int((~a & b & both).sum()),
        新增岩面响应=int((b & ~base["v"] & sel).sum()),
    )


def stability(rows):
    def rate(rs):
        den = sum(r["E"] for r in rs)
        return sum(r["M"] for r in rs) / den if den else None

    if not rows:
        return []
    hole = max(
        sorted({r["hole"] for r in rows}),
        key=lambda h: sum(x["M"] for x in rows if x["hole"] == h),
    )
    peak = max(rows, key=lambda r: r["M"])
    return [
        rate(rows),
        peak["name"],
        rate([r for r in rows if r is not peak]),
        hole,
        rate([r for r in rows if r["hole"] != hole]),
    ]
