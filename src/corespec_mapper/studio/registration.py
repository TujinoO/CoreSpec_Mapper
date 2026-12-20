"""Pairwise same-object lookup. No spectrum is inferred from a display pixel."""

from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .project import inspect, preview, read, EnviDataset


def affine(points):
    data = np.array(points, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != 4
        or len(data) < 3
        or not np.isfinite(data).all()
    ):
        raise ValueError("至少需 3 个有效同名点，每行 x,y,X,Y。")
    a = np.column_stack((data[:, :2], np.ones(len(data))))
    b = data[:, 2:]
    m, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank < 3 or abs(np.linalg.det(m[:2])) < 1e-9:
        raise ValueError("控制点共线或退化，请重新选择。")
    residual = np.linalg.norm(a @ m - b, axis=1)
    return m, residual


def project(s):
    source = inspect(s["companion"])
    w = s["w"]
    if s.get("source_map"):
        if Path(s["source_map"]).suffix.lower() == ".json":
            reg = read(s["source_map"])
            if (
                source["kind"] != "RGB"
                or s["kind"] != "SWIR"
                or reg["hole"] != s["hole"]
                or Path(reg["name"]).name != Path(s["path"]).parent.name
                or Path(source["path"]).parent != Path(s["path"]).parent
            ):
                raise ValueError("历史配准组须与同目录 SWIR、RGB 及孔号匹配。")
            m = np.asarray(reg["M"])
            p = np.asarray(reg["knots"])
            rx, ry = reg["rk"]
            if abs(rx * w - source["w"]) > 1 or abs(ry * s["h"] - source["h"]) > 1:
                raise ValueError("两镜头原始尺寸与配准组不符。")
            yy, xx = np.ogrid[s["y0"] : s["y1"], :w]
            x = (
                xx * m[0, 0]
                + yy * m[0, 1]
                + m[0, 2]
                + np.interp(yy, p[:, 0], p[:, 1])
                + 0.5
            ) * rx - 0.5
            y = (
                xx * m[1, 0]
                + yy * m[1, 1]
                + m[1, 2]
                + np.interp(yy, p[:, 0], p[:, 2])
                + 0.5
            ) * ry - 0.5
            source["bgr"] = True
        else:
            xy = np.load(s["source_map"], mmap_mode="r", allow_pickle=False)
            if xy.shape != (s["h"], w, 2):
                raise ValueError("映射应为主镜头全幅 [行,列,2]，值为原生 x,y")
            xy = xy[s["y0"] : s["y1"]]
            x, y = xy[..., 0], xy[..., 1]
    else:
        m, _ = affine(s["registration"])
        yy, xx = np.ogrid[s["y0"] : s["y1"], :w]
        x = xx * m[0, 0] + yy * m[1, 0] + m[2, 0]
        y = xx * m[0, 1] + yy * m[1, 1] + m[2, 1]
    ok = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0)
        & (y >= 0)
        & (x < source["w"])
        & (y < source["h"])
    )
    if not ok.any():
        raise ValueError("两镜头没有共同有效区域，请重核映射方向。")
    source["y0"] = int(y[ok].min())
    source["y1"] = min(source["h"], int(y[ok].max()) + 2)
    # A single RGB box can exceed 100 MP. Gather just the four neighbours per location.
    if source["kind"] == "RGB" and source.get("data"):
        with EnviDataset(source["path"]) as ds:
            if ds.dtype == np.uint8:
                a = ds.read_rows(source["y0"], source["y1"])
                u = x[ok]
                v = y[ok] - source["y0"]
                i = u.astype(int)
                j = v.astype(int)
                f = (u - i)[:, None]
                g = (v - j)[:, None]
                ii = np.minimum(i + 1, a.shape[1] - 1)
                jj = np.minimum(j + 1, a.shape[0] - 1)
                samples = (1 - g) * ((1 - f) * a[j, i] + f * a[j, ii]) + g * (
                    (1 - f) * a[jj, i] + f * a[jj, ii]
                )
                mapped = np.zeros((*ok.shape, 3), "u1")
                mapped[ok] = np.rint(
                    samples[:, ::-1] if source.get("bgr") else samples
                ).astype("u1")
                return mapped, ok
    rgb = preview(source)[0]
    coords = np.stack([np.where(ok, y - source["y0"], -1), np.where(ok, x, -1)])
    mapped = np.stack(
        [
            ndi.map_coordinates(a, coords, order=1, mode="nearest")
            for a in rgb.transpose(2, 0, 1)
        ],
        axis=2,
    )
    mapped[~ok] = 0
    return mapped, ok
