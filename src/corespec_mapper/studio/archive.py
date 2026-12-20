"""Read-only historical adapters; never substitute historical labels for new inference."""

from pathlib import Path
import numpy as np
from .project import Stopped, table
from .workflow import unpack
from .engine import HIST, RULES


def audit21(root, progress=lambda *a: None, stop=lambda: False):
    root = Path(root)
    files = sorted(root.glob("*/*.npz"))
    rows = []
    warnings = []
    index = {}
    if not files:
        raise ValueError("请选择第 21 阶段的「原网格逐窗」目录。")
    for f in (root.parent / "统计缓存").glob("*/逐窗岩面与矿物.csv"):
        for item in table(f):
            index[item["钻孔"], item["窗口"]] = item
    for i, path in enumerate(files):
        if stop():
            raise Stopped()
        hole, n = path.parent.name, path.stem
        ref = index.get((hole, n), {})
        progress(i / len(files), f"复核历史位图 · {hole} · {i + 1}/{len(files)}")
        with np.load(path, allow_pickle=False) as z:
            v = z["slot"] > 0
            old = unpack(z, "v0", 320)
            m = unpack(z, "m", 320)
            prior = z["old"] > 0
        if v.shape != old.shape or v.shape != prior.shape or m.shape != (9, *v.shape):
            raise ValueError("非第 21 阶段数据：" + str(path))
        if (hole, n) == ("32FK1", "001"):
            # Exact row spans of the archived pack21.py sample-tag polygon, right exclusive.
            for a, b, l, r in [
                (28, 29, 110, 129),
                (29, 38, 91, 129),
                (38, 47, 90, 129),
                (47, 54, 90, 128),
                (54, 63, 89, 128),
                (63, 64, 99, 128),
                (64, 65, 118, 128),
            ]:
                v[a:b, l:r] = False
                m[:, a:b, l:r] = False
        if (m & ~v).any():
            raise ValueError("历史独立层越界：" + str(path))
        new = v & ~old
        both = v & old
        counts = dict(zip([RULES[k][0] for k in HIST], map(int, m.sum((1, 2)))))
        counts.update(
            前版有效岩面=int(old.sum()),
            本版有效岩面=int(v.sum()),
            新增有效岩面=int(new.sum()),
            剔除旧有效岩面=int((old & ~v).sum()),
            旧矿物覆盖去重=int(prior.sum()),
            本版矿物覆盖去重=int(m.any(0).sum()),
        )
        if not ref or any(int(ref[key]) != value for key, value in counts.items()):
            warnings.append(f"{hole}/{n}")
        rows.append(
            dict(
                hole=hole,
                id=n,
                name=ref.get("岩心段", f"{hole} / {n}"),
                **counts,
                保留岩面=int(both.sum()),
                新增域地开石=int((m[5] & new).sum()),
                保留域地开石=int((m[5] & both).sum()),
            )
        )

    def total(sub):
        return {
            k: sum(r[k] for r in sub)
            for k in rows[0]
            if k not in ["hole", "id", "name"]
        }

    peak = max(rows, key=lambda r: r["地开石"])
    hole = max(
        sorted(set(r["hole"] for r in rows)),
        key=lambda h: sum(r["地开石"] for r in rows if r["hole"] == h),
    )
    subsets = {
        "全批": total(rows),
        "去最大窗": total([r for r in rows if r is not peak]),
        "去最大孔": total([r for r in rows if r["hole"] != hole]),
    }
    for rec in subsets.values():
        for k, d in [("新增域", "新增有效岩面"), ("保留域", "保留岩面")]:
            rec[k + "每百万地开石"] = (
                rec[k + "地开石"] * 1e6 / rec[d] if rec[d] else None
            )
    return dict(
        windows=len(rows),
        unmatched=warnings,
        missing=sorted(set(index) - {(r["hole"], r["id"]) for r in rows}),
        peak=peak,
        max_hole=hole,
        summary=subsets,
        rows=rows,
    )


def describe(report):
    t = report["summary"]["全批"]
    peak = report["peak"]
    unverified = len(report["unmatched"]) + len(report["missing"])
    text = [
        f"历史存档复算 · {report['windows']} 窗 · 缺表、缺窗或不一致 {unverified} 项",
        f"岩面 {t['前版有效岩面']:,} → {t['本版有效岩面']:,}；新增 {t['新增有效岩面']:,}，撤销 {t['剔除旧有效岩面']:,}",
        f"九矿去重 {t['旧矿物覆盖去重']:,} → {t['本版矿物覆盖去重']:,}",
        f"地开石最大窗 {peak['name']}：{peak['地开石']:,} / {t['地开石']:,}；最大孔 {report['max_hole']}",
    ]
    for label, row in report["summary"].items():
        rate = lambda key: "无分母" if row[key] is None else f"{row[key]:.2f}"
        text.append(
            f"{label} · 地开石 / 百万岩面：新增域 {rate('新增域每百万地开石')}，保留域 {rate('保留域每百万地开石')}"
        )
    return "\n".join(text)


def native_grid(path, dtype="u1"):
    from ..envi import EnviDataset

    with EnviDataset(path) as ds:
        info = ds.info
        if (
            info.bands != 1
            or ds.dtype != np.dtype(dtype)
            or info.header_offset != 0
            or info.data_path.stat().st_size
            != info.lines * info.samples * ds.dtype.itemsize
        ):
            raise ValueError(f"历史单带类型、字节或尺寸不符：{path}")
        return ds.read_rows(0, info.lines)[..., 0].copy()


def bins(arr, n):
    h = np.bincount(arr.ravel(), minlength=n + 1)
    if len(h) > n + 1:
        raise ValueError("历史分类码超出约定范围。")
    return h[1:]


def audit_m(root, progress=lambda *a: None, stop=lambda: False):
    root = Path(root)
    holes = root / "按钻孔整理结果"
    groups = root / "按扫描组整理结果"
    index = table(holes / "槽位坐标索引.csv")
    by = {}
    for row in index:
        by.setdefault((row["钻孔"], int(row["影像组"])), []).append(row)
    files = sorted(groups.glob("*/*整组分类*ENVI.dat"))
    ordered = sorted(by, key=lambda t: t[1])
    names = sorted({k[0] for k in by})
    if not files or len(files) != len(ordered):
        raise ValueError("扫描组与槽表不配套。")
    results = []
    totals = np.zeros((3, 6), "i8")
    diff = 0
    for i, hole in enumerate(names):
        progress(i / len(names), "牦牛坪 · " + hole)
        dst = native_grid(holes / hole / (hole + "_整孔六矿分类图.dat"))
        totals[1] += bins(dst, 6)
        mapped = np.zeros_like(dst, bool)
        for (h, no), path in zip(ordered, files):
            if stop():
                raise Stopped()
            if h != hole:
                continue
            if not path.name.startswith(h + "_"):
                raise ValueError("时间顺序、组号或孔名不匹配：" + path.name)
            src = native_grid(path)
            taken = np.zeros_like(src, bool)
            totals[0] += bins(src, 6)
            errors = 0
            for row in by[h, no]:

                def field(k):
                    return int(row[k]) - 1

                u, v = field("原SWIR起行_1基"), field("原SWIR止行_1基")
                a, b = field("原SWIR首列_1基"), field("原SWIR末列_含")
                y, z = field("整孔首行_1基"), field("整孔末行_含")
                x, w = field("整孔首列_1基"), field("整孔末列_含")
                if not (
                    0 <= min(u, v) <= max(u, v) < len(src)
                    and 0 <= a <= b < src.shape[1]
                    and 0 <= y <= z < len(dst)
                    and 0 <= x <= w < dst.shape[1]
                ):
                    raise ValueError("历史槽位越界：" + h)
                sl = np.s_[min(u, v) : max(u, v) + 1, a : b + 1]
                target = np.s_[y : z + 1, x : w + 1]
                q = src[sl][:: -1 if v < u else 1]
                if q.shape != dst[target].shape or mapped[target].any():
                    raise ValueError("槽位尺寸或重叠异常：" + h)
                errors += int(np.count_nonzero(q != dst[target]))
                mapped[target] = True
                taken[sl] = True
            outside = bins(src[~taken], 6)
            totals[2] += outside
            diff += errors
            results.append(
                dict(
                    hole=h,
                    group=no,
                    source=path.parent.name,
                    outside=outside.tolist(),
                    differences=errors,
                )
            )
        if np.any(dst[~mapped]):
            raise ValueError("补边区存在有色点：" + hole)
    return dict(
        groups=len(results),
        holes=len(names),
        slots=len(index),
        source=totals[0].tolist(),
        column=totals[1].tolist(),
        outside=totals[2].tolist(),
        differences=diff,
        balanced=bool(np.array_equal(totals[0] - totals[1], totals[2])),
        rows=results,
    )


def audit_s(root, progress=lambda *a: None, stop=lambda: False):
    import gzip, csv
    from .project import read

    root = Path(root)
    holes = sorted((root / "按钻孔整理结果").glob("*/逐孔验收.json"))
    groups = root / "按扫描组整理结果"
    if not holes:
        raise ValueError("未找到逐孔验收文件，请选择第二次成果根目录。")
    bits = (np.arange(1024)[:, None] >> np.arange(10)) & 1
    rows = []
    nlines = 0
    names = []
    for i, f in enumerate(holes):
        hole = f.parent.name
        progress(i / len(holes), "石家庄 · " + hole)
        ref = read(f)
        current = list(ref["counts"])
        if len(current) != 10 or (names and current != names) or ref["hole"] != hole:
            raise ValueError("十矿顺序或孔名不一致：" + hole)
        names = current
        dst = native_grid(f.parent / "整孔十矿分类.dat")
        roll = np.zeros((2, 10), "i8")
        if bins(dst, 10).tolist() != [ref["visible"][k] for k in names]:
            raise ValueError("显色统计不符：" + hole)
        ix = np.empty((len(dst), 7), "i4")
        count = 0
        with gzip.open(
            f.parent / "逐行深度反查.csv.gz", "rt", encoding="utf-8-sig"
        ) as stream:
            reader = csv.reader(stream)
            header = next(reader)
            fields = [
                header.index(k)
                for k in (
                    "组",
                    "柱行_0基",
                    "原SWIR行_0基",
                    "柱左缘对应原SWIR列_0基",
                    "槽首列_0基",
                    "槽末列_0基",
                    "来自已核选段",
                )
            ]
            for rec in reader:
                if count % 4096 == 0 and stop():
                    raise Stopped()
                if count >= len(ix) or rec[0] != hole:
                    raise ValueError("反查索引孔号或行数有误：" + hole)
                ix[count] = [int(rec[k]) for k in fields]
                count += 1
        if count != len(dst) or not np.array_equal(ix[:, 1], np.arange(count)):
            raise ValueError("整孔行索引不连续：" + hole)
        nlines += count
        for seq in np.unique(ix[:, 0]):
            if stop():
                raise Stopped()
            group = f"{hole}_{seq:02d}"
            folder = groups / group
            t = ix[ix[:, 0] == seq]
            m, e = [
                native_grid(folder / (k + ".dat"), "<u2")
                for k in ("独立矿物响应位图", "矿物可评价位图")
            ]
            v = native_grid(folder / "岩心前景掩膜.dat") > 0
            if (
                m.shape != v.shape
                or e.shape != v.shape
                or m.shape[1] != 320
                or np.any(m & ~e)
                or e.max() >= 1024
                or np.any(m[~v])
            ):
                raise ValueError("原生位图异常：" + group)
            if (
                t[:, 2].min() < 0
                or t[:, 2].max() >= len(v)
                or np.any(t[:, 4] > t[:, 5])
                or not np.isin(t[:, 6], [0, 1]).all()
            ):
                raise ValueError("原行或选段标识异常：" + group)
            take = np.zeros_like(v)
            sel = np.zeros_like(v)
            for block in range(0, len(t), 2048):
                u = t[block : block + 2048]
                x = u[:, 3, None] + np.arange(dst.shape[1])
                ok = (x >= u[:, 4, None]) & (x <= u[:, 5, None])
                y = u[:, 2, None]
                if np.any(ok & ((x < 0) | (x >= 320))):
                    raise ValueError("反查列越界：" + group)
                cv = dst[u[:, 1]]
                a = m[y, x.clip(0, 319)] * ok
                if np.any((a > 0) != (cv > 0)) or np.any(
                    (cv > 0) & ((a >> np.maximum(cv.astype("i2") - 1, 0) & 1) == 0)
                ):
                    raise ValueError("同位分类不属于原始响应：" + group)
                j, k = np.nonzero(ok)
                take[u[j, 2], x[j, k]] = True
                idx = u[j, 6] == 1
                sel[u[j[idx], 2], x[j[idx], k[idx]]] = True
            counts = np.array(
                [
                    [
                        np.bincount(grid[region], minlength=1024) @ bits
                        for grid in (m, e)
                    ]
                    for region in (sel, take & ~sel)
                ]
            )
            roll += counts.sum(axis=0)
            rows.append(dict(group=group, counts=counts.tolist()))
        if roll.tolist() != [
            [ref[key][name] for name in names] for key in ("counts", "evaluable")
        ]:
            raise ValueError("原生独立或可评计数不符：" + hole)
    metrics = paired_metrics(rows, names)
    return dict(
        holes=len(holes), groups=len(rows), lines=nlines, minerals=metrics, rows=rows
    )


def paired_metrics(rows, names):
    # Force int64 before cross multiplication: NumPy 1.x defaults to int32 on Windows.
    values = np.asarray([r["counts"] for r in rows], dtype=np.int64)
    metrics = {}
    for i, name in enumerate(names):
        a = values[:, :, :, i]
        paired = a[(a[:, :, 1] > 0).all(1)]
        summed = paired.sum(0)
        metrics[name] = dict(
            pairs=len(paired),
            selected=summed[0].tolist(),
            continued=summed[1].tolist(),
            rates=(summed[:, 0] / summed[:, 1]).tolist() if len(paired) else None,
            higher=int(
                np.sum(
                    paired[:, 0, 0] * paired[:, 1, 1]
                    > paired[:, 1, 0] * paired[:, 0, 1]
                )
            ),
        )
    return metrics


def describe_other(r):
    if "minerals" in r:
        lines = [
            f"石家庄 · {r['holes']} 孔 / {r['groups']} 个入柱组 / {r['lines']:,} 行。两区均可评的组内汇总 M/E。"
        ]
        for k, v in r["minerals"].items():
            if not v["pairs"]:
                lines.append(k + "：无可配对组")
                continue
            a, b = v["rates"]
            lines.append(
                f"{k} · 已核 {a:.5%}  /  续算 {b:.5%}  ·  已核较高 {v['higher']}/{v['pairs']} 组"
            )
        return "\n".join(lines)
    lines = [
        f"牦牛坪 · {r['holes']} 孔 / {r['groups']} 组 / {r['slots']:,} 槽 · 同位分类差异 {r['differences']:,}",
        f"组图 {sum(r['source']):,} / 孔柱 {sum(r['column']):,} ，按类别对账{'一致' if r['balanced'] else '不一致'}",
        f"未取区 {sum(r['outside']):,} 点：{r['outside']}",
    ]
    return "\n".join(
        lines
        + [
            f"{i['source']} · 未取区 {i['outside']}，差异 {i['differences']}"
            for i in r["rows"]
            if sum(i["outside"]) or i["differences"]
        ]
    )
