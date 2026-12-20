"""Read-only sensor adapters, native-coordinate windows and project persistence."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ..envi import EnviDataset
from . import VERSION


class Stopped(Exception):
    pass


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def sha(path):
    with open(path, "rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def new_project():
    return dict(
        schema="corespec/studio-1",
        version=VERSION,
        scenes=[],
        references=[],
        logs=[],
        targets=["calcite", "chlorite", "epidote", "muscovite", "gypsum"],
        shift=0,
        tier=1,
        area=5,
        vein=False,
        tuning={},
        colors={},
        approved="",
        history=[],
    )


def load_project(path):
    obj = read(path)
    if obj.get("schema") != "corespec/studio-1":
        raise ValueError("请选择工作台项目 .csm6；旧版 .csmproj 请用「导入旧项目」。")
    for s in obj["scenes"]:
        if not re.fullmatch("[a-f0-9]{32}", s["id"]):
            raise ValueError("项目窗口编号不合法")
    if len({s["id"] for s in obj["scenes"]}) != len(obj["scenes"]):
        raise ValueError("项目窗口编号重复")
    if not obj["targets"] or not 0 <= obj["tier"] <= 2 or obj["area"] < 1:
        raise ValueError("项目判据不合法。")
    return obj


def safe_name(text):
    return "CS_" + re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", str(text)).strip(" .")[:80]


def stamp(path):
    p = Path(path)
    st = p.stat()
    return [st.st_size, st.st_mtime_ns]


def identity(s):
    files = [
        s[k]
        for k in (
            "path",
            "data",
            "mask",
            "dark",
            "white",
            "rgb",
            "companion",
            "source_map",
        )
        if s.get(k)
    ]
    for name in list(files):
        if name.lower().endswith((".hdr", ".img", ".dat")) and name != s.get("data"):
            with EnviDataset(name) as d:
                files.extend([str(d.info.header_path), str(d.info.data_path)])
    return {
        p: stamp(p) + ([sha(p)] if p.lower().endswith(".hdr") else [])
        for p in set(files)
    }


def _name(path):
    name = Path(path).stem
    m = re.search(
        r"(?i)(?:\d+FK\d+|F?ZK[\w一-龥]*?(?:\d+)(?:-\d+[A-Z]?)?|EQ-?\d+|NC-?\d+)", name
    )
    return m[0] if m else name[:48]


def inspect(path):
    p = Path(path).resolve()
    s = dict(
        id=uuid.uuid4().hex,
        path=str(p),
        hole=_name(p),
        start=None,
        end=None,
        depth="待核",
        y0=0,
        cuts=[],
        reverse=[],
        rtl=False,
        patches=[],
        bad=[],
        cutoff=0.0,
        confirmed="",
        note="",
        holdout=False,
        factor=1.0,
        mask="",
        results=[],
        markers=[],
    )
    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        with Image.open(p) as im:
            s.update(w=im.width, h=im.height, bands=3, kind="RGB", unit="RGB")
    else:
        with EnviDataset(p) as d:
            a = d.info
            if (
                min(a.lines, a.samples, a.bands) < 1
                or a.byte_order not in (0, 1)
                or a.header_offset < 0
            ):
                raise ValueError("非法尺寸、偏移或字节序")
            if "spectral library" in a.file_type.lower():
                raise ValueError("这是谱库，请在选矿页导入。")
            w = a.wavelengths_nm
            if "classification" in a.file_type.lower() and a.bands == 1:
                kind = "分类"
                unit = kind
            elif a.bands == 3:
                kind = unit = "RGB"
            elif (
                w is not None
                and np.isfinite(w).all()
                and np.all(np.diff(w) > 0)
                and w[0] > 180
                and w[-1] < 4000
            ):
                kind = "VNIR" if w[-1] < 1500 else "SWIR" if w[0] > 760 else "全谱"
                unit = (
                    "REF"
                    if (
                        "REF" in p.stem.upper()
                        or "reflectance scale factor" in a.metadata
                        or "reflectance"
                        in str(a.metadata.get("z plot titles", "")).lower()
                    )
                    else "待核"
                )
                if "RAW" in p.stem.upper() or re.search(r"\bDN\b", p.stem.upper()):
                    unit = "DN"
                s.update(
                    wave=[round(float(w[0]), 2), round(float(w[-1]), 2)],
                    warn=a.wavelength_warning or "",
                )
            else:
                raise ValueError(
                    "缺失、非递增或不支持的波长轴；请核对 HDR 和数据类型。"
                )
            s.update(
                path=str(a.header_path),
                data=str(a.data_path),
                w=a.samples,
                h=a.lines,
                bands=a.bands,
                kind=kind,
                unit=unit,
                factor=float(a.metadata.get("reflectance scale factor", 1)),
            )
            limits = str(a.metadata.get("sample deep", "")).split("_")
            if len(limits) == 2:
                try:
                    s.update(
                        start=float(limits[0]), end=float(limits[1]), depth="头文件待核"
                    )
                except ValueError:
                    pass
    s["y1"] = s["h"]
    return s


def depth(s):
    f = lambda d: "?" if d is None else f"{d:.2f}"
    if s["start"] is None and s["end"] is None:
        return "深度待核"
    return f"{f(s['start'])}–{f(s['end'])} m · {s['depth']}"


def validate(s):
    if s["depth"] == "已核" and None in (s["start"], s["end"]):
        raise ValueError("已核孔深必须有完整起止值。")
    if (
        not 0 <= s["y0"] < s["y1"] <= s["h"]
        or not np.isfinite(s["factor"])
        or s["factor"] <= 0
    ):
        raise ValueError("行范围或反射率除数无效")
    if any(i < 0 or i >= s["w"] for i in s["bad"]):
        raise ValueError("异常列号越界")
    if sorted(set(s["cuts"])) != s["cuts"] or any(
        not 0 < i < s["w"] for i in s["cuts"]
    ):
        raise ValueError("隔板须为从左到右、递增且位于图内的列号")
    if any(not 1 <= i <= len(s["cuts"]) + 1 for i in s["reverse"]):
        raise ValueError("翻转槽号越界")
    if any(
        v is not None and (not np.isfinite(v) or v < 0) for v in (s["start"], s["end"])
    ):
        raise ValueError("深度须为非负有限值")
    if s["start"] is not None and s["end"] is not None and s["start"] >= s["end"]:
        raise ValueError("起深须小于止深")
    if not str(s["hole"]).strip():
        raise ValueError("孔号不能为空")


def geometry_key(s):
    keys = "path y0 y1 cuts reverse rtl patches bad cutoff mask factor unit dark white rgb companion source_map registration bgr".split()
    if s["kind"] == "分类":
        keys.append("background")
    return digest([VERSION, {k: s.get(k) for k in keys}, identity(s)])


def lanes(s):
    bounds = [0] + s["cuts"] + [s["w"]]
    items = [
        (i + 1, a, b, i + 1 in s["reverse"])
        for i, (a, b) in enumerate(zip(bounds, bounds[1:]))
    ]
    return items[::-1] if s["rtl"] else items


def column(arr, s, width=None):
    regions = lanes(s)
    h = arr.shape[0]
    width = width or max(b - a for _, a, b, _ in regions)
    out = np.zeros((h * len(regions), width, *arr.shape[2:]), arr.dtype)
    for i, (_, a, b, flip) in enumerate(regions):
        offset = (width - b + a) // 2
        out[i * h : (i + 1) * h, offset : offset + b - a] = arr[
            :: -1 if flip else 1, a:b
        ]
    return out


def locate(s, x, y, width=None):
    h = s["y1"] - s["y0"]
    j, row = divmod(y, h)
    regions = lanes(s)
    if not 0 <= j < len(regions):
        return None
    _, a, b, rev = regions[j]
    width = width or max(r - l for _, l, r, _ in regions)
    xx = x - (width - b + a) // 2 + a
    if not a <= xx < b:
        return None
    return xx, s["y1"] - row - 1 if rev else s["y0"] + row


def normalize(a):
    a = np.asarray(a, dtype="f4")
    v = a[np.isfinite(a)]
    if not len(v):
        return np.zeros(a.shape, "u1")
    lo, hi = np.percentile(v[:: max(1, len(v) // 150000)], [2, 98])
    return (255 * np.clip(np.nan_to_num((a - lo) / max(1e-7, hi - lo)), 0, 1)).astype(
        "u1"
    )


def calibration(s, ds):
    if s["unit"] != "DN":
        return None
    if not s.get("dark") or not s.get("white"):
        raise ValueError("DN 数据须先指定对应黑、白参考与相同曝光条件。")
    frames = []
    for k in ("dark", "white"):
        with EnviDataset(s[k]) as ref:
            if (
                ref.info.samples != s["w"]
                or ref.info.bands != s["bands"]
                or ref.info.wavelengths_nm is None
                or not np.allclose(
                    ref.info.wavelengths_nm, ds.info.wavelengths_nm, atol=0.1
                )
            ):
                raise ValueError("黑白参考与影像的波长或列不一致")
            for key in ("exposure", "integration time"):
                if (
                    key in ref.info.metadata
                    and key in ds.info.metadata
                    and ref.info.metadata[key] != ds.info.metadata[key]
                ):
                    raise ValueError("参考曝光条件不一致")
            frames.append(
                np.nanmedian(
                    ref.read_rows(0, min(128, ref.info.lines)).astype("f4"), axis=0
                )
            )
    return frames


def read_block(s, d, a, b, cal=None, bands=None):
    cube = d.read_rows(a, b, bands).astype("f4", copy=True)
    ignore = d.info.metadata.get("data ignore value")
    if ignore is not None:
        cube[cube == float(ignore)] = np.nan
    if cal is not None:
        black, white = (v if bands is None else v[:, bands] for v in cal)
        cube = (cube - black) / np.where(white > black + 1e-6, white - black, np.nan)
    else:
        cube /= s["factor"]
    bbl = d.info.metadata.get("bbl")
    if isinstance(bbl, list) and len(bbl) == s["bands"]:
        ok = np.array(bbl, dtype=bool)
        cube[..., ~(ok if bands is None else ok[bands])] = np.nan
    return cube


def load_mask(s):
    p = Path(s["mask"])
    h = s["y1"] - s["y0"]
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            key = (
                "slot"
                if "slot" in z
                else "mask"
                if "mask" in z
                else "V"
                if "V" in z
                else "v"
            )
            m = z[key]
    elif p.suffix.lower() == ".npy":
        m = np.load(p, allow_pickle=False)
    elif p.suffix.lower() in [".hdr", ".dat", ".img"]:
        with EnviDataset(p) as ds:
            if ds.info.bands != 1:
                raise ValueError("掩膜必须是单带")
            m = ds.read_rows(0, ds.info.lines)[..., 0].copy()
    else:
        with Image.open(p) as im:
            m = np.array(im.convert("L"))
    if m.shape == (s["h"], s["w"]):
        m = m[s["y0"] : s["y1"]]
    if m.shape != (h, s["w"]):
        raise ValueError("掩膜尺寸与原生窗口不同，不自动拉伸。")
    return np.isfinite(m) & (m > 0)


def suggest_cuts(brightness):
    from scipy.signal import find_peaks

    width = brightness.shape[1]
    med = ndi.gaussian_filter1d(np.nanmedian(brightness, axis=0), max(0.7, width / 320))
    peaks, _ = find_peaks(
        med, distance=max(5, width // 10), prominence=max(1e-5, np.ptp(med) * 0.22)
    )
    return [int(a + np.argmin(med[a:b])) for a, b in zip(peaks, peaks[1:])]


def surface(s, bright):
    finite = np.isfinite(bright)
    v = bright[finite]
    if not v.size:
        raise ValueError("无有效观测，请检查标定、坏带或数据范围。")
    lo, hi = np.percentile(v, [5, 87])
    threshold = s["cutoff"] or float(lo + 0.29 * (hi - lo))
    m = finite & (bright > threshold)
    if s["kind"] != "RGB" and s["unit"] != "待核":
        m &= bright < 1.4
    if s.get("mask"):
        m = load_mask(s) & finite
    else:
        for _, a, b, _ in lanes(s):
            q = m[:, a:b]
            lab, n = ndi.label(q)
            counts = np.bincount(lab.ravel())
            counts[0] = 0
            m[:, a:b] = counts[lab] >= max(6, min(65, q.size // 600))
    for x, y, u, v, mode in s["patches"]:
        y = max(y, s["y0"])
        v = min(v, s["y1"])
        if v > y:
            m[y - s["y0"] : v - s["y0"], x:u] = mode
    m[:, s["bad"]] = False
    m &= finite
    return m, threshold


def preview(s):
    validate(s)
    a, b = s["y0"], s["y1"]
    p = Path(s["path"])
    if (b - a) * s["w"] > 35_000_000:
        raise ValueError("单窗过大，请用行范围切分或先导入窗口台账。")
    if not s.get("data"):
        with Image.open(p) as im:
            rgb = np.array(im.crop((0, a, s["w"], b)).convert("RGB"))
        lum = rgb.mean(2).astype("f4") / 255
    else:
        with EnviDataset(p) as d:
            if s["kind"] == "分类":
                idx = d.read_rows(a, b)[..., 0].astype(int)
                pal = np.array(d.info.metadata.get("class lookup", []), "u1").reshape(
                    -1, 3
                )
                if idx.min() < 0 or idx.max() >= len(pal):
                    raise ValueError("分类值越界或缺少颜色表")
                rgb = pal[idx]
                valid = idx != s.get("background", 0)
                if "background" in s:
                    rgb[~valid] = 0
                return rgb, valid, idx, 0.0
            if s["kind"] == "RGB":
                rgb = d.read_rows(a, b).copy()
                if s.get("bgr"):
                    rgb = rgb[..., ::-1].copy()
                if rgb.dtype != np.uint8:
                    rgb = np.stack([normalize(x) for x in rgb.transpose(2, 0, 1)], 2)
                lum = rgb.mean(2).astype("f4") / 255
            else:
                wave = d.info.wavelengths_nm
                idx = [
                    int(abs(wave - w).argmin())
                    for w in (
                        [1576, 1298, 1144] if s["kind"] == "SWIR" else [650, 550, 465]
                    )
                ]
                bands = (
                    idx
                    + np.linspace(3, len(wave) - 4, 7, dtype=int)
                    .clip(0, len(wave) - 1)
                    .tolist()
                )
                cal = (
                    calibration(s, d)
                    if s["unit"] == "DN" and s.get("white") and s.get("dark")
                    else None
                )
                sub = read_block(s, d, a, b, cal, bands)
                lum = np.nanmedian(sub[..., 3:], axis=-1)
                rgb = np.stack([normalize(sub[..., i]) for i in range(3)], 2)
    v, t = surface(s, lum)
    return rgb, v, lum, t


def split_windows(s, gap=12):
    _, v, _, _ = preview(s)
    profile = v.mean(1)
    q = profile > max(0.025, np.quantile(profile, 0.85) * 0.20)
    q = ndi.binary_closing(q, structure=np.ones(gap, bool), border_value=1)
    edges = np.flatnonzero(np.diff(np.r_[False, q, False].astype(int))).reshape(-1, 2)
    return [
        (int(i + s["y0"]), int(j + s["y0"]))
        for i, j in edges
        if j - i >= max(16, gap * 2)
    ]


def table(path):
    if Path(path).suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        w = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = iter(w.active.values)
            keys = next(rows)
            return [dict(zip(keys, row)) for row in rows if any(row)]
        finally:
            w.close()
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ledger(path, root):
    rows = read(path) if str(path).lower().endswith(".json") else table(path)
    scenes = []
    base = Path(root).resolve()
    for row in rows:
        p = (base / (row.get("swir") or row["path"])).resolve()
        if not p.is_relative_to(base):
            raise ValueError("台账路径不在选定的来源目录内")
        s = inspect(p)
        s.update(
            y0=int(row["y0"]),
            y1=int(row["y1"]),
            hole=str(row.get("hole") or s["hole"]),
            note=str(row.get("note") or ""),
            depth="台账待核",
        )
        for k in ("start", "end"):
            q = row.get(k + "_m")
            s[k] = None if q in ("", None) else float(q)
        if row.get("cuts"):
            s["cuts"] = [int(n) for n in str(row["cuts"]).split(";")]
        elif row.get("top"):
            c = (np.mean(row["top"], 1) + np.mean(row["bottom"], 1)) / 2
            s["cuts"] = np.rint((c[1:] + c[:-1]) / 2).astype(int).tolist()
        if row.get("mask"):
            mp = (base / row["mask"]).resolve()
            if not mp.is_relative_to(base):
                raise ValueError("外部掩膜路径越界")
            s["mask"] = str(mp)
        validate(s)
        scenes.append(s)
    return scenes
