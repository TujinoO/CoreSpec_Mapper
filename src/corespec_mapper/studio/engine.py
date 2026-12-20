"""Native spectral evidence. Thresholds are exploratory, not assay probabilities."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from ..spectral_db import V5SpectralDatabase
from ..envi import SpectralLibrary, EnviDataset
from .project import read_block, calibration, lanes, Stopped, sha

# Family members share processing, valid bands and one signed wavelength displacement.
RULES = {
    "calcite": ("方解石", "24b2eb", "carbonate", [2334]),
    "chlorite": ("绿泥石", "168978", "silicate", [2245, 2321]),
    "epidote": ("绿帘石", "9cce37", "silicate", [2259, 2334]),
    "muscovite": ("白云母", "c075d8", "aloh", [2203]),
    "actinolite": ("阳起石", "e55757", "silicate", [2314, 2383]),
    "dickite": ("地开石", "f4d453", "clay", [2176, 2203]),
    "montmorillonite": ("蒙脱石", "e16aab", "water", [1900, 2210]),
    "talc": ("滑石", "93aae2", "silicate", [2307, 2383]),
    "gypsum": ("石膏", "f38236", "gypsum", [1490, 1750, 1930]),
    "hematite": ("赤铁矿", "c83c14", "iron", [870]),
    "dolomite": ("白云石", "6ca9bf", "carbonate", [2321]),
    "kaolinite": ("高岭石", "f8a8bf", "clay", [2162, 2203]),
    "pyrophyllite": ("叶蜡石", "a9ac47", "clay", [2162, 2307]),
    "illite": ("伊利石", "8256bc", "aloh", [2210]),
    "alunite": ("明矾石", "ed9066", "clay", [2169, 2321, 2411]),
    "goethite": ("针铁矿", "d29421", "iron", [920]),
    "bastnaesite": ("氟碳矿", "ffc400", "rare", [1230, 1558]),
    "aegirine": ("霓辉石", "42c9b4", "rare", [1412, 2208, 2383]),
    "riebeckite": ("钠铁闪石", "4070cb", "carbonate", [2293, 2337]),
    "fluorite": ("萤石", "b078ef", "fluorite", [590]),
    "barite": ("重晶石", "f9c58b", "rare", [1413, 1913, 2207]),
    "pyrite": ("黄铁矿", "b8a567", "rare", []),
    "anhydrite": ("硬石膏", "907e60", "gypsum", [2210]),
    "siderite": ("菱铁矿", "aa6372", "carbonate", [2330]),
    "tremolite": ("透闪石", "6cb3c9", "silicate", [2314, 2383]),
    "jarosite": ("黄钾铁矾", "c98d46", "iron", [910]),
    "buddingtonite": ("铵长石", "9393d0", "clay", [2120]),
    "biotite": ("黑云母", "985738", "silicate", [2250, 2350]),
    "nontronite": ("绿脱石", "74984c", "water", [1910, 2290]),
    "sepiolite": ("海泡石", "e9e387", "silicate", [2310]),
    "phlogopite": ("金云母", "dc987e", "silicate", [2350]),
    "vermiculite": ("蛭石", "859cab", "water", [1910, 2310]),
}
HIST = list(RULES)[:9]
SWIR = list(RULES)[:9] + list(RULES)[10:15]
WINDOWS = {
    "carbonate": [(2250, 2425)],
    "silicate": [(2130, 2445)],
    "aloh": [(2125, 2280), (2290, 2420)],
    "clay": [(2090, 2255), (2260, 2440)],
    "water": [(1820, 2050), (2125, 2420)],
    "gypsum": [(1320, 1630), (1665, 1830), (1810, 2095), (2120, 2273), (2273, 2420)],
    "rare": [(1190, 1290), (1350, 1600), (1830, 2040), (2130, 2430)],
    "iron": [(455, 725), (700, 978)],
    "fluorite": [(475, 715)],
}
RIVALS = {
    "carbonate": ["calcite", "dolomite", "epidote", "chlorite"],
    "silicate": ["chlorite", "epidote", "calcite", "actinolite", "talc"],
    "aloh": ["illite", "muscovite", "montmorillonite", "kaolinite"],
    "clay": ["dickite", "kaolinite", "muscovite", "pyrophyllite", "alunite"],
    "water": ["montmorillonite", "illite", "muscovite"],
    "gypsum": ["gypsum", "muscovite", "montmorillonite", "calcite", "alunite"],
    "iron": ["hematite", "goethite"],
    "rare": ["calcite", "chlorite", "muscovite", "aegirine"],
    "fluorite": ["hematite", "goethite"],
}
TIERS = [(22.0, 0.035, 4.0), (32.0, 0.018, 2.0), (44.0, 0.009, 0.6)]


def params(p, k):
    a, b, c = TIERS[p["tier"]]
    return p["tuning"].get(k, [a, b, c])


def ref_record(key, name, w, r, **more):
    x = np.asarray(w, "f8")
    y = np.asarray(r, "f8")
    if x.max() < 20:
        x = x * 1000
    if (
        len(x) < 10
        or not np.isfinite([x, y]).all()
        or not np.all(np.diff(x) > 0)
        or y.max() > 2
        or y.min() < -0.2
    ):
        raise ValueError("参考谱须为递增波长、反射率小数，至少 10 个有限点。")
    return dict(key=key, name=name, w=x.tolist(), r=y.tolist(), **more)


def import_library(path, k):
    path = Path(path)
    source = sha(path)
    extra = dict(source=source)
    if path.suffix.lower() in (".hdr", ".sli"):
        lib = SpectralLibrary.open(path)
        return [
            ref_record(k, n, lib.wavelengths_nm, y, **extra)
            for n, y in zip(lib.names, lib.spectra)
        ]
    lines = path.read_text("utf-8-sig").strip().splitlines()
    delimiter = "," if "," in lines[0] else None
    try:
        float(lines[0].split(delimiter)[0])
        header = False
    except ValueError:
        header = True
    a = np.loadtxt(lines[int(header) :], delimiter=delimiter, ndmin=2)
    names = lines[0].split(delimiter)[1:] if header else []
    alias = {r[0]: x for x, r in RULES.items()}
    alias["那铁闪石"] = "riebeckite"
    if a.shape[1] < 2:
        raise ValueError("需要波长列和反射率列")
    out = []
    for j in range(1, a.shape[1]):
        name = names[j - 1].strip() if len(names) >= j else f"{path.stem}-{j}"
        key = alias.get(name, name if name in RULES else k)
        out.append(ref_record(key, name, a[:, 0], a[:, j], **extra))
    return out


@lru_cache(maxsize=40)
def library(k):
    out = []
    with V5SpectralDatabase() as db:
        for ref in db.iter_spectra(k):
            if (
                ref.purity_status != "declared_pure"
                or ref.data_physics != "reflectance"
            ):
                continue
            if k == "illite" and "GDS4" in ref.raw_name.upper():
                continue
            w, y = ref.wavelengths_nm, ref.values
            ok = np.isfinite(w) & np.isfinite(y) & (y > 0) & (y < 1.6)
            ix = np.where(ok)[0]
            ix = ix[np.argsort(w[ix])]
            if ix.size > 15:
                out.append(
                    (
                        ref.raw_name + " #" + str(ref.measurement_id),
                        ref.sample_id,
                        w[ix],
                        y[ix],
                    )
                )
    return out


def resample(w, y, x):
    if len(w) < 2 or x[0] < w[0] or x[-1] > w[-1]:
        return None
    j = np.searchsorted(w, x).clip(1, len(w) - 1)
    if np.max(w[j] - w[j - 1]) > 35:
        return None
    return np.interp(x, w, y).astype("f4")


def templates(p, s, key, x, observed=None):
    # Keep independent samples; remove all derivatives of a held-out source.
    refs = []
    seen = set()
    for r in p["references"]:
        if r["key"] != key or r.get("disabled"):
            continue
        if r.get("origin") and (
            r["origin"] == s["path"] or r.get("hole") == s["hole"] and s.get("holdout")
        ):
            continue
        y = resample(
            np.asarray(r["w"]),
            np.asarray(r["r"]),
            observed if observed is not None and r.get("origin") else x,
        )
        if y is not None:
            refs.append((r["name"], y, True))
    for name, ident, w, r in library(key):
        if ident in seen:
            continue
        y = resample(w, r, x)
        if y is None:
            continue
        seen.add(ident)
        refs.append((name, y, False))
    return refs


def features(r, spans, iron=False):
    parts = []
    for seg in spans:
        u = r[:, seg]
        l = max(1, min(3, u.shape[1] // 5))
        a = u[:, :l].mean(1, keepdims=True)
        b = u[:, -l:].mean(1, keepdims=True)
        line = a + (b - a) * np.linspace(0, 1, u.shape[1], dtype="f4")
        d = (line - u) / np.maximum(line, 0.02)
        if iron:
            d = u / np.maximum(u.mean(1, keepdims=True), 0.01) - 1
        parts.append(d / np.sqrt(np.float32(u.shape[1])))
    return np.concatenate(parts, axis=1)


def unit(r):
    return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-8)


def models(p, s, w):
    models = {}
    missing = {}
    for fam, windows in WINDOWS.items():
        targets = [k for k in p["targets"] if RULES[k][2] == fam]
        if not targets:
            continue
        bands = [np.flatnonzero((w >= l) & (w <= r)) for l, r in windows]
        ix = np.unique(np.concatenate(bands))
        spans = [np.searchsorted(ix, t) for t in bands]
        if any(
            len(t) < 4 or w[t[0]] - l > 18 or r - w[t[-1]] > 18
            for (l, r), t in zip(windows, bands)
        ):
            missing.update({k: "本镜头缺少诊断波段" for k in targets})
            continue
        shift = float(p["shift"]) * float(np.median(np.diff(w)))
        x = w[ix] - shift
        bank = {}
        fp = {}
        peaks = {}
        ident = {}
        for key in sorted(set(targets + RIVALS[fam])):
            refs = templates(p, s, key, x, w[ix])
            if not refs:
                continue
            f = features(np.stack([v for _, v, _ in refs]), spans, fam == "iron")
            norm = unit(f)
            center = unit(np.median(norm, axis=0)[None, :])[0]
            order = np.argsort(-(norm @ center), kind="stable")
            # Include up to three distinct library samples plus reviewed project spectra.
            ids = [j for j in order if not refs[j][2]][:3] + [
                j for j in order if refs[j][2]
            ][:6]
            ids = [j for j in ids if np.linalg.norm(f[j]) > 0.0001]
            if not ids:
                continue
            bank[key] = [refs[j][0] for j in ids]
            fp[key] = norm[ids]
            for j in ids:
                code = np.round(refs[j][1], 5).tobytes()
                if ident.setdefault(code, key) != key:
                    raise ValueError(
                        f"不同矿名使用同谱：{key} / {ident[code]}，请核对谱库"
                    )
        valid = []
        for k in targets:
            if not RULES[k][3]:
                missing[k] = "未建立可靠的诊断判据，仅作参考"
                continue
            if k not in bank or len(bank) < 2:
                missing[k] = "无合适的目标或对手参考谱"
                continue
            valid.append(k)
            peaks[k] = []
            for l in RULES[k][3]:
                span = (
                    55 if fam == "iron" else 32 if fam == "fluorite" or l < 2000 else 11
                )
                peaks[k].append(np.where(abs(x - l) <= span)[0])
            if any(not len(q) for q in peaks[k]):
                valid.pop()
                missing[k] = "实际波长轴未覆盖全部必要吸收峰"
        if valid:
            models[fam] = dict(
                ix=ix, spans=spans, bank=bank, fp=fp, targets=valid, peaks=peaks, x=x
            )
    return models, missing


def smooth_bands(r, ix):
    # Smooth only physically adjacent channels; never mix separated diagnostic windows.
    from scipy.ndimage import gaussian_filter1d

    return np.concatenate(
        [
            gaussian_filter1d(q, 0.55, axis=1)
            for q in np.split(r, np.flatnonzero(np.diff(ix) > 1) + 1, axis=1)
        ],
        axis=1,
    )


def score(r, fam, model):
    r = r[:, model["ix"]]
    ok = np.all(np.isfinite(r) & (r > 0.001) & (r <= 1.5), axis=1)
    r = np.where(ok[:, None], r, 0.1).astype("f4")
    sm = smooth_bands(r, model["ix"])
    feat = features(sm, model["spans"], fam == "iron")
    u = unit(feat)
    angles = {}
    matches = {}
    for key, t in model["fp"].items():
        # Small template banks: an explicit contraction avoids threaded BLAS oversubscription.
        corr = np.einsum("ij,kj->ik", u, t)
        matches[key] = np.argmax(corr, axis=1)
        angles[key] = np.degrees(np.arccos(np.clip(corr.max(1), -1, 1)))
    for k in model["targets"]:
        others = [a for a in angles if a != k]
        other = np.stack([angles[a] for a in others])
        adv = other.min(0) - angles[k]
        depths = []
        x = model["x"]
        for center, band in zip(RULES[k][3], model["peaks"][k]):
            if not len(band):
                continue
            radius = 112 if fam == "iron" else 91 if center < 2000 else 33
            l = int(abs(x - (center - radius)).argmin())
            h = int(abs(x - (center + radius)).argmin())
            if h <= l:
                continue
            w = ((x[band] - x[l]) / (x[h] - x[l])).astype("f4")
            cont = sm[:, l, None] * (1 - w) + sm[:, h, None] * w
            depths.append(np.max(1 - sm[:, band] / np.maximum(cont, 0.01), axis=1))
        dep = np.min(depths, axis=0) if depths else np.zeros(len(r), "f4")
        if fam == "iron":
            dep = np.minimum(
                dep,
                1
                - sm[:, abs(x - 530).argmin()]
                / np.maximum(0.01, sm[:, abs(x - 650).argmin()]),
            )
        yield (
            k,
            ok,
            angles[k],
            dep,
            adv,
            matches[k],
            np.array([list(RULES).index(a) for a in others], dtype="u1")[
                other.argmin(0)
            ],
        )


def along_vein(s, lum, dep, eligible, weak):
    """Bilateral ridge support with observations before and after the centre; no seam crossing."""
    supported = np.zeros_like(eligible)
    lum = np.nan_to_num(lum)
    dep = np.nan_to_num(dep)
    for _, a, b, _ in lanes(s):
        q = lum[:, a:b]
        d = dep[:, a:b]
        ok = eligible[:, a:b]
        out = supported[:, a:b]
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for radius in (2, 4):

                def move(arr, sign):
                    return ndi.shift(
                        arr, (sign * dx * radius, -sign * dy * radius), order=0, cval=0
                    )

                pair = ok & move(ok, 1) & move(ok, -1)
                ridge = (q > np.maximum(move(q, 1), move(q, -1)) + 0.005) & (
                    d > np.maximum(move(d, 1), move(d, -1)) + 0.002
                )
                seed = pair & ridge & weak[:, a:b]

                def half(sign):
                    return sum(
                        ndi.shift(
                            seed.astype("u1"), (sign * i * dy, sign * i * dx), order=0
                        )
                        for i in (1, 2, 3)
                    )

                left, right = half(-1), half(1)
                out |= seed & (left > 0) & (right > 0) & (left + right >= 3)
    return supported


def decide(p, s, k, values, lum):
    ang, dep, adv = values[:3]
    ok = np.isfinite(ang)
    aa, dd, mm = params(p, k)
    direct = ok & (ang <= aa) & (dep >= dd) & (adv >= mm)
    extra = np.zeros_like(ok)
    if p["vein"] and k in ("calcite", "dolomite", "gypsum"):
        extra = (
            along_vein(
                s, lum, dep, ok, ok & (ang <= aa + 5) & (dep >= dd * 0.65) & (adv >= mm)
            )
            & ~direct
        )
    mask = np.zeros_like(ok)
    for _, a, b, _ in lanes(s):
        lab, _ = ndi.label((direct | extra)[:, a:b], np.ones((3, 3)))
        count = np.bincount(lab.ravel())
        count[0] = 0
        mask[:, a:b] = count[lab] >= p["area"]
    return mask, extra & mask


def run_native(s, p, v, lum, progress=lambda *a: None, stop=lambda: False):
    if s["kind"] in ("分类", "RGB") or s["unit"] not in ("REF", "DN"):
        raise ValueError("请选择已确认的反射率或提供 DN 黑白参考；底图不能代替光谱。")
    if not v.any():
        raise ValueError("有效岩面为空，请先核对轮廓或掩膜。")
    with EnviDataset(s["path"]) as d:
        w = d.info.wavelengths_nm
        cal = calibration(s, d)
        bank, miss = models(p, s, w)
        evidence = {
            k: [np.full(v.shape, np.nan, "f4") for _ in range(3)]
            + [np.zeros(v.shape, "u1") for _ in range(2)]
            for m in bank.values()
            for k in m["targets"]
        }
        if not evidence:
            raise ValueError(
                "本窗口没有可执行的目标：" + "；".join(sorted(set(miss.values())))
            )
        for y in range(0, len(v), max(1, 20000 // v.shape[1])):
            if stop():
                raise Stopped()
            b = min(y + max(1, 20000 // v.shape[1]), len(v))
            rows, cols = np.where(v[y:b])
            progress(y / len(v), f"原生光谱  {y:,} / {len(v):,} 行")
            if not len(rows):
                continue
            r = read_block(s, d, s["y0"] + y, s["y0"] + b, cal)[rows, cols]
            for fam, m in bank.items():
                for k, ok, *vals in score(r, fam, m):
                    for dest, val in zip(evidence[k], vals):
                        dest[y + rows[ok], cols[ok]] = val[ok]
    names = {k: m["bank"][k] for m in bank.values() for k in m["targets"]}
    return evidence, names, miss


def explain(values, mask, extra, p, k, x, y, names):
    a, d, m, ref, rival = [r[y, x].item() for r in values]
    aa, dd, mm = params(p, k)
    if not np.isfinite(a):
        return "不可评 · 坏带、过暗、饱和或反射率无效"
    fails = [
        name
        for test, name in [(a > aa, "谱角"), (d < dd, "谷深"), (m < mm, "竞争优势")]
        if test
    ]
    state = (
        ("脉段辅助" if extra[y, x] else "独立响应")
        if mask[y, x]
        else ("未过：" + "、".join(fails) if fails else "斑块过小")
    )
    return f"{state}\n谱角 {a:.2f}°（上限 {aa:g}°）  ·  谷深 {d:.4f}（下限 {dd:g}）\n对手：{RULES[list(RULES)[rival]][0]}  ·  优势 {m:+.2f}°（下限 {mm:g}°）\n参考：{names[ref]}"
