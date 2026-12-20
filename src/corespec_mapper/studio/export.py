"""Checked, immutable publication: source-box, box strip, borehole strip, offline reader and ledgers."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path
import shutil
from datetime import datetime

import numpy as np
from PIL import Image

from ..envi import EnviDataset, write_envi
from .engine import RULES
from .workflow import (
    palette,
    result,
    check_result,
    run_key,
    scope_key,
    compose,
    store,
    stability,
)
from .project import (
    depth,
    atomic,
    safe_name,
    preview,
    geometry_key,
    column,
    lanes,
    sha,
    Stopped,
)


def pair(folder, rgb, labels, names, colors):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data, options in [
        ("底图", np.moveaxis(rgb, 2, 0), {"band_names": ["R", "G", "B"]}),
        (
            "矿物分类",
            labels,
            dict(class_names=names, class_lookup=colors.ravel().tolist()),
        ),
    ]:
        if data is None:
            continue
        path, hdr = write_envi(data, folder / (name + ".dat"), **options)
        with EnviDataset(hdr) as d:
            if d.info.interleave != "bsq" or d.dtype != np.uint8:
                raise ValueError("输出类型或交错不符")
            if options.get("class_names") and (
                d.info.metadata["class names"] != names
                or d.info.metadata["class lookup"] != colors.ravel().tolist()
                or d.info.bands != 1
                or labels.max() >= len(names)
            ):
                raise ValueError("分类图例、类别或色表回读失败")
            for y in range(0, d.info.lines, 2048):
                q = d.read_rows(y, min(d.info.lines, y + 2048))
                if not np.array_equal(
                    q,
                    rgb[y : y + 2048]
                    if name == "底图"
                    else labels[y : y + 2048, :, None],
                ):
                    raise ValueError("输出数据回读不一致")


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


PAGE = """<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>岩心成果 · CoreSpec Mapper</title>
<style>*{box-sizing:border-box}body{background:#f2f5f4;color:#183937;font:15px/1.6 "Microsoft YaHei",sans-serif;margin:0}header{position:sticky;top:0;background:#113f3e;color:white;padding:12px 3%;z-index:3}button,input,select{padding:7px;font:inherit;border:1px solid #ccd9d5;border-radius:6px;max-width:100%}button{cursor:pointer}main{padding:14px 3%}#tools{display:flex;align-items:center;flex-wrap:wrap;gap:9px;margin:12px 0}#legend label{display:inline-block;margin:5px 14px 5px 0}i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:4px}#pane{background:#142527;overflow:auto;height:66vh;text-align:center;border-radius:9px}canvas{vertical-align:top;image-rendering:pixelated}small{color:#506760}h3{margin:8px 0}</style>
<header><b>CoreSpec Mapper　/　岩心成果浏览</b>　 ·　离线版</header><main><div id="tools"><button id="prev">上窗</button><select id="list"></select><button id="next">下窗</button><input id="filter" placeholder="输入孔号或深度"><button id="find">定位</button><label>缩放 <input type="range" id="zoom" min="20" max="450" value="100"></label><label>叠加 <input id="alpha" type="range" min="0" max="100" value="76"></label></div><h3 id="title"></h3><div id="legend"></div><div id="pane"><canvas id="scene"></canvas></div><div id="msg">点选图像，查看原生行列及显色类别。</div><small>按当前判据输出的岩面光谱响应，非品位或实物鉴定。区间深度不等于逐点实测深度。隐藏类别只显示底图，不重排其余类别。</small></main>
<script>const D=DATA_HERE,$=id=>document.getElementById(id),c=$('scene'),ctx=c.getContext('2d',{willReadFrequently:true}),l=$('list');let bg,lab,token=0;const on=D.names.map(()=>true);D.items.forEach((v,i)=>l.add(new Option(v.name,i)));D.names.slice(1).forEach((n,j)=>{let b=document.createElement('label'),ck=document.createElement('input'),dot=document.createElement('i');ck.type='checkbox';ck.checked=true;ck.onchange=()=>{on[j+1]=ck.checked;paint()};dot.style.background='rgb('+D.colors[j+1].join(',')+')';b.append(ck,dot,n);$('legend').append(b)});function paint(){if(!bg)return;const dst=new ImageData(new Uint8ClampedArray(bg.data),bg.width,bg.height),a=+$('alpha').value/100;for(let i=0;i<dst.data.length;i+=4){let k=lab?lab[i]:0;if(k&&on[k])for(let j=0;j<3;j++)dst.data[i+j]=Math.round((1-a)*dst.data[i+j]+a*D.colors[k][j])}ctx.putImageData(dst,0,0);c.style.width=c.width*$('zoom').value/100+'px'}async function show(){let id=++token,r=D.items[l.selectedIndex];$('title').textContent=r.name;bg=lab=null;ctx.clearRect(0,0,c.width,c.height);let pics=await Promise.all([r.rgb,r.lab].map(async x=>{if(!x)return null;let im=new Image;im.src='data:image/png;base64,'+x;await im.decode();return im}));if(id!==token)return;c.width=pics[0].width;c.height=pics[0].height;ctx.drawImage(pics[0],0,0);bg=ctx.getImageData(0,0,c.width,c.height);if(pics[1]){ctx.drawImage(pics[1],0,0);lab=ctx.getImageData(0,0,c.width,c.height).data}paint();$('pane').scrollTop=0;$('msg').textContent='点选图像查看来源'}l.onchange=show;$('alpha').oninput=$('zoom').oninput=paint;function go(i){l.selectedIndex=(i+D.items.length)%D.items.length;show()}$('prev').onclick=()=>go(l.selectedIndex-1);$('next').onclick=()=>go(l.selectedIndex+1);$('find').onclick=()=>{let q=$('filter').value.trim(),i=D.items.findIndex(r=>r.name.toLowerCase().includes(q.toLowerCase())||q!==''&&r.a!=null&&r.b!=null&&+q>=r.a&&+q<r.b);if(i>=0)go(i);else $('msg').textContent='没有匹配的窗口'};c.onclick=e=>{if(!bg)return;let x=Math.floor(e.offsetX*c.width/c.clientWidth),y=Math.floor(e.offsetY*c.height/c.clientHeight),r=D.items[l.selectedIndex];$('msg').textContent='原生零基行 '+(y+r.y)+' · 列 '+x+' · '+(lab?D.names[lab[(y*c.width+x)*4]]:'底图')};show()</script></html>"""


def validate_scope(p, scenes, only):
    if not scenes:
        raise ValueError("没有待导出的窗口")
    if not only and p["approved"] != scope_key(p, scenes):
        raise ValueError("当前范围与确认 B 不一致，请重新确认并运行。")
    last = {}
    for i, s in enumerate(scenes):
        group = (s["hole"], s["kind"])
        if s["start"] is not None and s["end"] is not None:
            if s["start"] < last.get(group, 0):
                raise ValueError(
                    f"{s['hole']} 同镜头深度重复或倒序，请核对重扫、孔深及项目树顺序。"
                )
            last[group] = s["end"]
        if s["confirmed"] != geometry_key(s):
            raise ValueError("须确认当前范围的几何与岩面 A")
        for old in scenes[:i]:
            if old["data" if "data" in old else "path"] == s.get(
                "data", s["path"]
            ) and max(s["y0"], old["y0"]) < min(s["y1"], old["y1"]):
                raise ValueError("选定窗口存在重复原始行，不能重复入柱。")


def publish(
    path, p, scenes, output, only=False, progress=lambda *a: None, stop=lambda: False
):
    validate_scope(p, scenes, only)
    root = store(path)
    keys = [] if only else p["targets"]
    names = ["未分类"] + [RULES[k][0] for k in keys]
    pal = palette(p, keys)
    if len(np.unique(pal, axis=0)) != len(pal):
        raise ValueError("存在同色类别，请先调整图例")
    version = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = Path(output) / ("岩心成果_" + version)
    temp = folder.with_name(folder.name + ".partial")
    refs = {}
    holes = {}
    indexes = []
    rows = []
    meta = []
    totals = {}
    ids = {}
    for s in scenes:
        group = (s["hole"], s["kind"])
        holes.setdefault(group, []).append(s)
        if not only:
            key = run_key(p, s)
            if not check_result(root, key, True):
                raise ValueError(
                    s["hole"] + " 尚未完成本版计算或成果已损坏，请先重算。"
                )
            info = read_meta(root, key)
            refs[s["id"]] = key
            for k, r in info["stats"].items():
                a = totals.setdefault(group, {})
                a[k] = a.get(k, 0) + r["M"]
    temp.mkdir(parents=True)
    data = temp / "图文浏览.html"
    counter = 0
    with data.open("w", encoding="utf8") as f:
        front, end = PAGE.split("DATA_HERE")
        f.write(
            front
            + json.dumps(dict(names=names, colors=pal.tolist()), ensure_ascii=False)[
                :-1
            ]
            + ',"items":['
        )
        for no, ((hole, kind), items) in enumerate(holes.items(), 1):
            code = f"{no:03d}_" + safe_name(hole) + "_" + kind
            width = max(b - a for s in items for _, a, b, _ in lanes(s))
            height = sum((s["y1"] - s["y0"]) * len(lanes(s)) for s in items)
            if shutil.disk_usage(temp).free < width * height * 14:
                raise ValueError("输出盘空间不足")
            order = sorted(
                totals.get((hole, kind), {}),
                key=lambda k: (-totals[(hole, kind)][k], k),
            )
            ids[code] = order
            whole = np.memmap(
                temp / "rgb.tmp", mode="w+", shape=(height, width, 3), dtype="u1"
            )
            cls = (
                np.memmap(
                    temp / "cls.tmp", mode="w+", shape=(height, width), dtype="u1"
                )
                if not only
                else None
            )
            row = 0
            for index, s in enumerate(items, 1):
                if stop():
                    raise Stopped()
                progress(counter / len(scenes), f"回读核验 · {hole} 窗口 {index}")
                name = f"{hole} · {kind} · {index:03d} · {depth(s)}"
                leaf = f"{index:03d}_" + safe_name(depth(s))
                run = refs.get(s["id"])
                label = None
                if only:
                    rgb = preview(s)[0]
                else:
                    d = result(root, run)
                    rgb = d["rgb"]
                    label = compose(d["masks"], keys, d["v"].shape, order)
                    if np.count_nonzero(label) != d["meta"]["union"]:
                        raise ValueError("显色位置与独立并集不符")
                    for j, k in enumerate(keys, 1):
                        stat = d["meta"]["stats"].get(k)
                        v = d["meta"]["surface"]
                        vis = int((label == j).sum())
                        why = d["meta"]["miss"].get(k, "")
                        n = stat["M"] if stat else None
                        e = stat["E"] if stat else None
                        if not e and stat:
                            why = "无可评像元"
                        if stat and (n > e or e > v or vis > n):
                            raise ValueError("分母或可见数不符")
                        rows.append(
                            [
                                name,
                                s["kind"],
                                RULES[k][0],
                                v,
                                e,
                                n,
                                n / e if e else None,
                                vis if stat else None,
                                n - vis if stat else None,
                                why or "已计算",
                                run,
                            ]
                        )
                        if stat:
                            evidence = temp / "04_独立响应与可评区" / code / leaf
                            evidence.mkdir(parents=True, exist_ok=True)
                            planes = np.stack(
                                [d["v"], d["eligible"][k], d["masks"][k]]
                            ).astype("u1")
                            _, hdr = write_envi(
                                planes,
                                evidence / (RULES[k][0] + ".dat"),
                                band_names=["V", "E", "M"],
                            )
                            with EnviDataset(hdr) as check:
                                if not np.array_equal(
                                    check.read_rows(0, len(label)),
                                    np.moveaxis(planes, 0, 2),
                                ):
                                    raise ValueError("独立位图核验失败")
                box = column(rgb, s, width)
                strip = column(label, s, width) if not only else None
                pair(temp / "01_岩心箱原始排列版" / code / leaf, rgb, label, names, pal)
                pair(temp / "02_岩心箱单柱排列版" / code / leaf, box, strip, names, pal)
                whole[row : row + len(box)] = box
                if not only:
                    cls[row : row + len(box)] = strip
                h = len(rgb)
                for idx, a, b, flip in lanes(s):
                    offset = (width - b + a) // 2
                    chunk = whole[row : row + h, offset : offset + b - a]
                    chunk = chunk[::-1] if flip else chunk
                    if not np.array_equal(chunk, rgb[:, a:b]):
                        raise ValueError("底图槽位反查失败")
                    if not only and not np.array_equal(
                        cls[row : row + h, offset : offset + b - a][
                            :: -1 if flip else 1
                        ],
                        label[:, a:b],
                    ):
                        raise ValueError("分类槽位反查失败")
                    indexes.append(
                        [
                            hole,
                            kind,
                            index,
                            idx,
                            row,
                            row + h,
                            offset,
                            a,
                            b,
                            s["y0"],
                            s["y1"],
                            int(flip),
                            s["start"],
                            s["end"],
                            s["depth"],
                            Path(s["path"]).name,
                            s["note"],
                        ]
                    )
                    row += h
                data_row = dict(
                    name=name,
                    rgb=png(rgb),
                    lab=None if only else png(label),
                    y=s["y0"],
                    a=s["start"],
                    b=s["end"],
                )
                f.write(
                    ("," if counter else "")
                    + json.dumps(data_row, ensure_ascii=False).replace("<", "\\u003c")
                )
                counter += 1
                meta.append(
                    dict(
                        id=s["id"],
                        name=name,
                        key=run,
                        kind=kind,
                        source=Path(s["path"]).name,
                        geometry=geometry_key(s),
                        note=s["note"],
                    )
                )
            pair(temp / "03_钻孔单柱排列版" / code, whole, cls, names, pal)
            del chunk, whole, cls
            (temp / "rgb.tmp").unlink()
            if not only:
                (temp / "cls.tmp").unlink()
        f.write("]}" + end)
    columns = [
        "孔号",
        "镜头",
        "窗序",
        "物理槽号",
        "单柱起行0",
        "单柱止行不含",
        "左补边",
        "源起列0",
        "源止列不含",
        "源起行0",
        "源止行不含",
        "翻转",
        "起深m",
        "止深m",
        "深度依据",
        "源文件",
        "说明",
    ]
    heads = [
        "范围",
        "网格",
        "矿物",
        "岩面V",
        "可评E",
        "独立M",
        "M/E",
        "显色",
        "遮挡",
        "执行状态",
        "版本",
    ]
    tables = [("槽位坐标索引", columns, indexes)]
    if not only:
        tables.append(("分矿物统计", heads, rows))
        for kind in sorted({s["kind"] for s in scenes}):
            # Never combine different native sensors into a common pixel denominator.
            subset = [r for r in rows if r[1] == kind and r[4]]
            metrics = []
            for k in keys:
                vals = [
                    dict(name=r[0], hole=r[0].split(" · ")[0], E=r[4], M=r[5])
                    for r in subset
                    if r[2] == RULES[k][0]
                ]
                if vals:
                    metrics.append([RULES[k][0], *stability(vals)])
            tables.append(
                (
                    kind + "稳定性",
                    ["目标", "全批M/E", "最大窗", "去窗M/E", "最大孔", "去孔M/E"],
                    metrics,
                )
            )
    if not only:
        from .engine import params
        from .workflow import library_version
        from . import VERSION

        settings = dict(
            software=VERSION,
            library_sha256=library_version(),
            scope=p["approved"],
            targets=keys,
            shift=p["shift"],
            min_area=p["area"],
            vein=p["vein"],
            tier=p["tier"],
            limits={k: params(p, k) for k in keys},
            references=[
                dict(
                    name=r["name"],
                    key=r["key"],
                    disabled=r.get("disabled", False),
                    source=r.get("source", "项目取样"),
                )
                for r in p["references"]
            ],
        )
        atomic(temp / "判据与来源.json", settings)
        tables.append(
            (
                "判据表",
                [
                    "目标",
                    "谱角上限°",
                    "谷深下限",
                    "竞争优势下限°",
                    "共同移位(带)",
                    "最小斑点数",
                ],
                [[RULES[k][0], *params(p, k), p["shift"], p["area"]] for k in keys],
            )
        )
    write_reports(temp, tables, meta, only, keys, rows)
    if stop():
        raise Stopped()
    validate_scope(p, scenes, only)
    atomic(
        temp / "交付清单.json",
        dict(
            version=version,
            product="仅底图" if only else "光谱响应试填",
            windows=meta,
            order=ids,
            colors=pal.tolist(),
            names=names,
            hashes={
                str(a.relative_to(temp)): sha(a)
                for a in sorted(temp.rglob("*"))
                if a.is_file()
            },
        ),
    )
    temp.rename(folder)
    return str(folder)


def read_meta(root, key):
    return json.loads((root / key / "run.json").read_text("utf8"))


def write_reports(folder, tables, meta, only, keys, rows):
    from docx import Document
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font

    book = Workbook()
    book.remove(book.active)

    def safe(x):
        return (
            "'" + x
            if isinstance(x, str) and x.startswith(("=", "+", "-", "@", "\t", "\r"))
            else x
        )

    for title, cols, data in tables:
        sh = book.create_sheet(title)
        sh.append(cols)
        sh.freeze_panes = "B2"
        with (folder / (title + ".csv")).open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            w = csv.writer(f)
            w.writerow(cols)
            for row in data:
                row = [safe(x) for x in row]
                w.writerow(row)
                sh.append(row)
        sh.auto_filter.ref = sh.dimensions
        for cell in sh[1]:
            cell.fill = PatternFill("solid", fgColor="175B53")
            cell.font = Font(color="FFFFFF", bold=True)
            sh.column_dimensions[cell.column_letter].width = (
                42 if cell.column == 1 or "窗" in str(cell.value) else 18
            )
    book.save(folder / "岩心台账与统计.xlsx")
    doc = Document()
    doc.add_heading("岩心整理与光谱响应报告" if not only else "岩心单柱整理说明", 0)
    doc.add_paragraph(
        f"本批共 {len(meta)} 个窗口。每孔按镜头分别排列，按项目树顺序排布，坐标采用零基、右端不含。缺失深度不插值，待核范围不作为已核孔深。"
    )
    if not only:
        doc.add_paragraph(
            "按本次工作台判据生成的候选光谱响应。逐矿独立层允许重叠，综合图按孔内独立数由多到少自底向上显示。不可评和未执行不作为阴性。比例不等于含量、品位或识别精度。"
        )
        t = doc.add_table(rows=1, cols=5)
        t.style = "Table Grid"
        for c, v in zip(t.rows[0].cells, ["目标", "镜头", "可评", "独立", "显色"]):
            c.text = v
        for k in keys:
            for typ in sorted({r[1] for r in rows}):
                a = [r for r in rows if r[2] == RULES[k][0] and r[1] == typ and r[4]]
                vals = [sum(r[j] for r in a) for j in (4, 5, 7)] if a else ["—"] * 3
                for c, v in zip(t.add_row().cells, [RULES[k][0], typ, *vals]):
                    c.text = str(v)
    doc.add_heading("范围与备注", 1)
    for m in meta:
        doc.add_paragraph(m["name"] + "　" + m["note"])
    doc.save(folder / "技术说明.docx")


def verify_delivery(root, progress=lambda *args: None, stop=lambda: False):
    root = Path(root).resolve()
    manifest = root / "交付清单.json"
    if not manifest.is_file():
        raise ValueError("未找到交付清单，请选择成果根目录。")
    hashes = json.loads(manifest.read_text("utf-8-sig"))["hashes"]
    if not hashes:
        raise ValueError("交付清单为空。")
    errors = []
    for i, (name, expected) in enumerate(hashes.items()):
        if stop():
            raise Stopped()
        progress(i / len(hashes), "复验 " + Path(name).name)
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("清单包含外部路径。")
        if not path.is_file() or sha(path) != expected:
            errors.append(name)
    if errors:
        raise ValueError(
            f"缺失或摘要不符：{len(errors)} 项。\n" + "\n".join(errors[:12])
        )
    return len(hashes)
