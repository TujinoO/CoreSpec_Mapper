"""CoreSpec Mapper Studio – offline geological desktop, no browser or server required."""

from __future__ import annotations

import copy
import sys
import traceback
from datetime import datetime
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QThread, Signal, QUrl, QLockFile, QTimer
from PySide6.QtGui import (
    QPixmap,
    QIcon,
    QDesktopServices,
    QColor,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QListWidgetItem,
    QCheckBox,
    QVBoxLayout,
    QFormLayout,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
    QColorDialog,
    QPlainTextEdit,
)
from .design import STYLE, button, spin
from .desk import Desk
from .project import (
    inspect,
    depth,
    validate,
    geometry_key,
    lanes,
    column,
    locate,
    ledger,
    load_project,
    preview,
    new_project,
    read,
    atomic,
    table,
    split_windows,
    suggest_cuts,
    calibration,
    read_block,
    Stopped,
)
from .engine import (
    RULES,
    SWIR,
    explain,
    params,
    import_library,
    ref_record,
    models,
    decide,
    unit,
    features,
)
from .workflow import (
    run_key,
    store,
    scope_key,
    check_result,
    batch,
    history_npz,
    result,
    changes,
    palette,
    recipe,
)
from .export import publish
from .demo import make_demo
from ..envi import EnviDataset


def ints(text):
    return [int(v.strip()) for v in text.replace("，", ",").split(",") if v.strip()]


def prompt(parent, title, fields):
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setMinimumWidth(450)
    layout = QFormLayout(dlg)
    for n, w in fields:
        layout.addRow(n, w)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("采用")
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    layout.addRow(buttons)
    return dlg.exec() == QDialog.DialogCode.Accepted


class Job(QThread):
    progress = Signal(float, str)

    def __init__(self, func):
        super().__init__()
        self.stop = Event()
        self.func = func
        self.error = ""
        self.value = None

    def run(self):
        try:
            self.value = self.func(self.progress.emit, self.stop.is_set)
        except Stopped:
            self.error = "已停止，未发布不完整成果。"
        except Exception as e:
            self.error = str(e)
            self.detail = traceback.format_exc()


class Studio(Desk, QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle("CoreSpec Mapper  ·  岩心高光谱工作台")
        self.setWindowIcon(
            QIcon(str(Path(__file__).parents[1] / "resources/corespec_logo.ico"))
        )
        self.resize(1480, 930)
        self.setMinimumSize(1040, 660)
        self.resize(
            self.size().boundedTo(self.screen().availableGeometry().size() * 0.94)
        )
        self.setStyleSheet(STYLE)
        self.p = new_project()
        self.path = None
        self.lock = None
        self.s = None
        self.job = None
        self.data = None
        self.base = None
        self.selected = None
        self.rect = None
        self.spec = None
        self.loading = False
        self.hist = None
        self.prev = None
        self.displayed = None
        self._resuming = False
        self.build()
        self.switch(0)
        self.show_blank()
        if path:
            self.open_project(path)

    def notify(self, title, text):
        QMessageBox.information(self, title, str(text))

    def confirm(self, title, text):
        return (
            QMessageBox.question(self, title, str(text))
            == QMessageBox.StandardButton.Yes
        )

    def need(self):
        if self.s is None:
            raise ValueError("请先导入影像或打开教学示例。")
        return self.s

    def show_blank(self):
        self.s = None
        self.workspace(False)
        self.base = self.data = self.hist = None
        self.prev = self.other = None
        self.caption.setText("岩心视图")
        self.trace.series = []
        self.trace.update()
        self.view.clip = None
        self.layer.setCurrentIndex(0)
        self.dual.setChecked(False)
        self.wipe.setChecked(False)
        self.view.wipe = 0.5
        self.find_target.clear()
        self.chosen.setChecked(False)
        self.set_resource(0)
        self.view.scene().clear()
        self.file_info.setText("支持 ENVI 数据体、反射率影像、相机图和分类图。")
        self.summary.setText("等待导入扫描资料。")
        self.metrics.setText("未执行")
        self.version.clear()
        self.reason.setText("先选择实扫窗。")
        self.surface_info.setText("未选择")
        self.sync_rules()

    def save(self):
        if self.path:
            atomic(self.path, self.p)
            self.status.setText(f"已保存  ·  {self.path.name}")
        elif not self.s:
            self.new()

    def attach(self, path, p):
        path = Path(path).resolve()
        self.persist()
        if self.path != path:
            lock = QLockFile(str(path) + ".lock")
            lock.setStaleLockTime(0)
            if not lock.tryLock(50):
                raise ValueError("该项目被其他进程占用或目录不可写。")
            if self.lock:
                self.lock.unlock()
            self.lock = lock
        self.p = p
        self.path = path
        self.title.setText(
            ("教学示例  ·  合成数据" if p.get("demo") else path.stem)[:38]
        )
        self.show_blank()
        self.filter.clear()
        cfg = self.session(path)
        self._views = cfg.get("views", {})
        self._resuming = True
        try:
            self.only.setChecked(bool(cfg.get("only")))
            page = cfg.get("page", 0)
            self.switch(page if type(page) == int and page in range(6) else 0)
            scope = cfg.get("scope", 0)
            self.scope.setCurrentIndex(
                scope if type(scope) == int and scope in range(5) else 0
            )
            self.relist(
                next(
                    (
                        i
                        for i, s in enumerate(p["scenes"])
                        if s["id"] == cfg.get("active")
                    ),
                    0,
                )
            )
        finally:
            self._resuming = False

    def new(self):
        name, _ = QFileDialog.getSaveFileName(
            self,
            "新建工作台项目（使用新文件名）",
            "岩心工程.csm6",
            "工作台项目 (*.csm6)",
        )
        if not name:
            return False
        path = Path(name).with_suffix(".csm6")
        if path.exists():
            raise ValueError("为保护已有版本，请另选未使用的项目名。")
        self.attach(path, new_project())
        self.save()
        return True

    def open_project(self, path=None):
        if not path:
            path = QFileDialog.getOpenFileName(self, "打开项目", "", "工作台 (*.csm6)")[
                0
            ]
        if path:
            self.attach(path, load_project(path))

    def demo(self):
        root = QFileDialog.getExistingDirectory(
            self, "选择教学项目存放位置，将新建独立目录"
        )
        if root:
            self.open_project(
                make_demo(
                    Path(root) / datetime.now().strftime("教学示例_%Y%m%d_%H%M%S_%f")
                )
            )

    def add(self, items):
        if not items:
            return
        if not self.path and not self.new():
            return
        at = len(self.p["scenes"])
        known = {(s["path"], s["y0"], s["y1"]) for s in self.p["scenes"]}
        for s in items:
            k = (s["path"], s["y0"], s["y1"])
            if k not in known:
                self.p["scenes"].append(s)
                known.add(k)
        self.filter.clear()
        self.save()
        self.relist(min(at, len(self.p["scenes"]) - 1))
        self.switch(0)

    def add_files(self):
        paths = QFileDialog.getOpenFileNames(
            self,
            "选择影像或 ENVI 头文件",
            "",
            "影像 (*.hdr *.dat *.img *.jpg *.jpeg *.png *.bmp *.tif *.tiff)",
        )[0]
        if paths:
            self.scan(paths)

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "扫描数据文件夹及子目录")
        if not folder:
            return
        kind, ok = QInputDialog.getItem(
            self,
            "导入范围",
            "按镜头筛选；多镜头原始数据分窗管理",
            ["SWIR", "VNIR", "RGB", "全谱", "分类", "全部"],
            0,
            False,
        )
        if ok:
            self.scan(sorted(Path(folder).rglob("*.hdr")), kind)

    def scan(self, paths, kind="全部"):
        def work(signal, stop):
            good = []
            bad = []
            for i, path in enumerate(paths):
                if stop():
                    raise Stopped()
                signal(
                    i / max(len(paths), 1),
                    f"核对 {i + 1}/{len(paths)}　{Path(path).name[:48]}",
                )
                try:
                    s = inspect(path)
                    if kind == "全部" or kind == s["kind"]:
                        good.append(s)
                except Exception as e:
                    bad.append(str(e))
            return good, bad

        def done(pair):
            good, bad = pair
            self.add(good)
            if bad or not good:
                self.details(
                    "影像检查",
                    f"匹配 {len(good)} 个，异常 {len(bad)} 个。\n" + "\n".join(bad),
                )

        self.start_job(work, done)

    def add_ledger(self):
        path = QFileDialog.getOpenFileName(
            self,
            "打开窗口表：path,hole,y0,y1,start_m,end_m,cuts",
            "",
            "窗口表 (*.json *.csv *.xlsx)",
        )[0]
        if not path:
            return
        root = QFileDialog.getExistingDirectory(
            self, "选择台账内相对路径的原始数据根目录"
        )
        if root:
            self.start_job(lambda *_: ledger(path, root), self.add)

    def legacy(self):
        path = QFileDialog.getOpenFileName(
            self,
            "读取旧工程的主影像（不转换旧算法结果）",
            "",
            "旧工程 (*.csmproj *.json)",
        )[0]
        if path:
            obj = read(path)
            name = obj.get("inputs", {}).get("analysis_image")
            if not name:
                raise ValueError(
                    "旧配置未提供 inputs.analysis_image，请直接打开原始影像。"
                )
            self.add([inspect(Path(path).parent / name)])

    def relink(self):
        old, ok = QInputDialog.getText(
            self, "重新定位来源", "原根目录", text=str(Path(self.need()["path"]).parent)
        )
        if not ok or not old:
            return
        target = QFileDialog.getExistingDirectory(self, "选择新根目录")
        if not target:
            return
        updated = copy.deepcopy(self.p)
        count = 0
        for s in updated["scenes"]:
            for k in (
                "path",
                "data",
                "mask",
                "white",
                "dark",
                "source_map",
                "companion",
            ):
                if s.get(k) and Path(s[k]).is_relative_to(Path(old)):
                    name = Path(target) / Path(s[k]).relative_to(Path(old))
                    if not name.is_file():
                        raise FileNotFoundError(str(name))
                    s[k] = str(name)
                    s["confirmed"] = ""
                    count += 1
            meta = inspect(s["path"])
            if [meta[x] for x in ("w", "h", "bands", "kind")] != [
                s[x] for x in ("w", "h", "bands", "kind")
            ]:
                raise ValueError("文件规格不一致，已取消")
        if count and self.confirm(
            "重新连接",
            f"{count} 个路径将改变。尺寸一致不能证明内容一致；重新确认几何并计算，原端元将停用。",
        ):
            for ref in updated["references"]:
                if ref.get("origin"):
                    ref["disabled"] = True
            self.p = updated
            self.save()
            self.relist(0)

    def logs(self):
        self.need()
        path = QFileDialog.getOpenFileName(
            self, "导入编录 · hole,start_m,end_m,text", "", "表格 (*.csv *.xlsx)"
        )[0]
        if not path:
            return
        rows = table(path)
        vals = []
        for r in rows:
            pick = lambda a, b: r.get(a) if r.get(a) is not None else r.get(b)
            vals.append(
                dict(
                    hole=str(pick("hole", "钻孔")),
                    a=float(pick("start_m", "起深_m")),
                    b=float(pick("end_m", "止深_m")),
                    text=str(pick("text", "编录")),
                    source=path,
                )
            )
        if any(
            r["hole"] == "None" or r["text"] == "None" or r["b"] <= r["a"] for r in vals
        ):
            raise ValueError("请核对编录字段或深度")
        self.p["logs"] = vals
        self.save()
        self.fill()

    def move(self, d):
        self.need()
        a = self.items.currentRow()
        b = a + d
        ls = self.p["scenes"]
        if 0 <= b < len(ls):
            ls.insert(b, ls.pop(a))
            self.save()
            self.relist(b)

    def drop(self):
        self.need()
        i = self.items.currentRow()
        if self.confirm("移出窗口", "仅从项目移出本窗，原始影像和版本缓存均保留。"):
            self.p["scenes"].pop(i)
            self.save()
            self.relist(min(i, len(self.p["scenes"]) - 1))

    def relist(self, index):
        if self.s and not self._resuming:
            self.snapshot()
        self.items.blockSignals(True)
        self.items.clear()
        ls = self.p["scenes"]
        for i, s in enumerate(ls):
            flag = (
                "异常"
                if s.get("error")
                else "有记录"
                if s["results"]
                else "已核面"
                if s["confirmed"]
                else "待核面"
            )
            hole = " ".join(s["hole"].splitlines())
            item = QListWidgetItem(f"{hole}   {s['kind']}   {flag}\n{depth(s)}")
            item.setToolTip(s["path"] + "\n" + s["note"] + "\n" + s.get("error", ""))
            self.items.addItem(item)
        self.items.blockSignals(False)
        self.count.setText(f"实扫窗口  ·  {len(ls)}")
        self.filter_list(self.filter.text())
        self._baseline = None
        self.items.setCurrentRow(index)
        if ls and self.items.item(index).isHidden():
            self.filter.clear()
        if not ls:
            self.show_blank()
        self.summary.setText(
            f"{len({s['hole'] for s in ls})} 孔  ·  {len(ls)} 窗\n有计算记录 {sum(bool(s['results']) for s in ls)}  ·  异常 {sum(bool(s.get('error')) for s in ls)}"
        )

    def select(self, i):
        if i < 0:
            return
        self._view_geometry = None
        self.other = None
        self.s = self.p["scenes"][i]
        self.data = self.hist = self.prev = self.displayed = self.base = None
        self.rect = self.spec = self.selected = None
        self.view.box = self.view.pin = None
        self.trace.series = []
        self.trace.update()
        self.reason.setText("点选岩面查看判据。")
        self.roi.setText("框选复核区域，核对前后变化。")
        self.mode.setCurrentIndex(0)
        self.fill()
        self.version.clear()
        self.version.addItem("当前判据")
        self.caption.setText(f"{self.s['hole']}   /   {depth(self.s)}")
        self.sync_rules()
        self.workspace(True)
        self.view.clip = None
        self.view.scene().clear()
        self.metrics.setText("等待试填")
        try:
            self.base = preview(self.s)
            self.view.auto = True
            self.update_surface()
            self.list_versions()
            self.refresh_evidence()
        except Exception as e:
            self.status.setText("无法预览 · " + str(e)[:150])
            self.surface_info.setText(str(e)[:220])
            self.draw()

    def fill(self):
        s = self.s
        self.codes.setVisible(s["kind"] == "分类")
        self.hole.setText(s["hole"])
        self.start.setText("" if s["start"] is None else str(s["start"]))
        self.end.setText("" if s["end"] is None else str(s["end"]))
        self.depth_type.setCurrentText(s["depth"])
        self.note.setText(s["note"])
        self.hold.setChecked(s["holdout"])
        self.y0.setValue(s["y0"])
        self.y1.setValue(s["y1"])
        self.factor.setValue(s["factor"])
        self.unit.setCurrentText(s["unit"])
        for k, w in [("cuts", self.cuts), ("reverse", self.reverse), ("bad", self.bad)]:
            w.setText(",".join(map(str, s[k])))
        self.rtl.setChecked(s["rtl"])
        self.cutoff.setValue(s["cutoff"])
        source = Path(s["path"]).name
        self.file_info.setToolTip(s["path"])
        wrapped = "\u200b".join(source[i : i + 16] for i in range(0, len(source), 16))
        self.file_info.setText(
            f"{wrapped}\n{s['w']} 列 × {s['h']:,} 行  ·  {s['bands']} 带  ·  {s['kind']}"
            + ("\n" + str(s["wave"]) + " nm" if "wave" in s else "")
            + ("\n波长单位待核" if s.get("warn") else "")
        )
        logs = [
            r["text"]
            for r in self.p["logs"]
            if s["hole"] == r["hole"]
            and s["start"] is not None
            and s["end"] is not None
            and r["a"] < s["end"]
            and r["b"] > s["start"]
        ]
        self.logs_label.setText(
            "同段编录 · " + ("；".join(logs) or "暂无匹配，仍可盲填")
        )

    def class_code(self):
        s = self.need()
        with EnviDataset(s["path"]) as d:
            names = d.info.metadata.get("class names", [])
        if not names:
            raise ValueError("缺少原类别表，不自动推断。")
        items = [f"{i} · {name}" for i, name in enumerate(names)]
        choice, ok = QInputDialog.getItem(
            self,
            "原图类别语义",
            "请选择原产品背景码，仅控制预览及底图。不会修改原文件。",
            items,
            s.get("background", 0),
            False,
        )
        if ok:
            self.edit_scene(background=items.index(choice))

    def edit_scene(self, **kwargs):
        if not kwargs:
            return super().update()
        if all(self.need().get(k) == v for k, v in kwargs.items()):
            self.fill()
            self.baseline()
            return
        new = dict(self.need(), **kwargs)
        validate(new)
        if geometry_key(new) != self._view_geometry:
            new["confirmed"] = ""
        new["error"] = ""
        if any(k != "note" and self.s.get(k) != v for k, v in kwargs.items()):
            self.p["approved"] = ""
        self.s.update(new)
        self.save()
        self.relist(self.items.currentRow())

    def apply_files(self, advance=True):
        s = self.need()
        conv = lambda w: float(w.text()) if w.text().strip() else None
        if (s["kind"] in ("RGB", "分类") and self.unit.currentText() != s["kind"]) or (
            s["kind"] not in ("RGB", "分类")
            and self.unit.currentText() in ("RGB", "分类")
        ):
            raise ValueError("信号类型与影像不一致")
        if self.hold.isChecked() and any(
            r.get("origin")
            and not r.get("disabled")
            and (
                r.get("hole") == self.hole.text().strip()
                or r.get("origin") == s["path"]
            )
            for r in self.p["references"]
        ):
            raise ValueError("此孔已有端元，请在端元管理中先停用。")
        self.edit_scene(
            hole=self.hole.text().strip(),
            start=conv(self.start),
            end=conv(self.end),
            depth=self.depth_type.currentText(),
            note=self.note.text(),
            holdout=self.hold.isChecked(),
            y0=self.y0.value(),
            y1=self.y1.value(),
            factor=self.factor.value(),
            unit=self.unit.currentText(),
        )
        if advance:
            self.switch(1)

    def dark_white(self):
        self.need()
        d = QFileDialog.getOpenFileName(self, "同曝光暗场", "", "ENVI (*.hdr)")[0]
        if not d:
            return
        w = QFileDialog.getOpenFileName(
            self, "同曝光白板 · 按理想白板校正", "", "ENVI (*.hdr)"
        )[0]
        if w:
            self.edit_scene(unit="DN", dark=d, white=w)

    def split_auto(self):
        s = self.need()
        ranges = split_windows(s)
        if len(ranges) < 2:
            raise ValueError("未找到可靠的箱间空隙，请按台账或手动行范围划窗。")
        if not self.confirm(
            "分箱建议",
            f"{len(ranges)} 个候选窗口（原行，右端不含）\n{ranges[:20]}\n用这些窗口替换本项？空隙不入柱，需重新核对深度及岩面。",
        ):
            return
        import uuid

        i = self.items.currentRow()
        self.p["scenes"][i : i + 1] = [
            dict(
                copy.deepcopy(s),
                y0=a,
                y1=b,
                id=uuid.uuid4().hex,
                results=[],
                start=None,
                end=None,
                depth="待核",
                confirmed="",
                mask="",
                patches=[],
                markers=[],
            )
            for a, b in ranges
        ]
        self.save()
        self.relist(i)

    def pick_divider(self, x, y):
        if (
            not self.base
            or self.pages.currentIndex() != 1
            or self.layer.currentIndex() != 1
        ):
            self.status.setText("请先切换到岩面任务和岩面轮廓图。")
            return
        pos = self.xy(x, y)
        if not pos or not 0 < pos[0] < self.s["w"]:
            return
        columns = ints(self.cuts.text())
        x = pos[0]
        nearest = min(columns, key=lambda v: abs(v - x), default=None)
        if nearest is not None and abs(nearest - x) <= max(
            1, 4 / self.view.transform().m11()
        ):
            columns.remove(nearest)
        else:
            columns.append(x)
        self.cuts.setText(",".join(str(v) for v in sorted(set(columns))))
        self.draw()
        self.status.setText("隔板预览已变更，请核对翻转槽号，再应用或确认。")

    def auto_lanes(self):
        self.need()
        self.cuts.setText(",".join(map(str, suggest_cuts(self.base[2]))))
        self.reverse.clear()
        self.apply_surface()

    def snake(self):
        self.reverse.setText(
            ",".join(map(str, range(2, len(ints(self.cuts.text())) + 2, 2)))
        )

    def undo(self):
        self.edit_scene(patches=self.need()["patches"][:-1])

    def mask_file(self):
        self.need()
        name = QFileDialog.getOpenFileName(
            self,
            "仅载入已对准的同网格非零掩膜",
            "",
            "掩膜 (*.png *.tif *.hdr *.npy *.npz)",
        )[0]
        if name:
            self.edit_scene(mask=name, patches=[])
            self.layer.setCurrentIndex(1)

    def adaptive(self):
        from .surface_model import local_surface

        s = self.need()
        if not self.base:
            raise ValueError("请先检查原图。")

        def done(m):
            import uuid

            if not m.any():
                raise ValueError("没有得到候选岩面，请检查槽心与隔板。")
            old = self.base[1]
            if self.confirm(
                "分槽岩面建议",
                f"基于每槽两侧背景及槽心亮度，若有同位相机则联合判断。\n新增 {(m & ~old).sum():,}，撤销 {(old & ~m).sum():,} 点。\n替换掩膜并重置框改？请检查暗岩、标签及空槽。",
            ):
                folder = store(self.path) / "masks"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / ("local-" + uuid.uuid4().hex + ".npy")
                np.save(path, m)
                self.edit_scene(mask=str(path), patches=[])
                self.layer.setCurrentIndex(1)

        self.start_job(lambda *_: local_surface(s, self.base[2]), done)

    def model_mask(self):
        from .surface_model import infer

        s = self.need()

        def accept(name):
            m = np.load(name, allow_pickle=False)
            if self.confirm(
                "模型建议 · 需复核",
                f"预测覆盖 {m.mean():.1%}。替换当前掩膜并清除人工框改？请逐槽检查暗部、边缘和标签。",
            ):
                self.edit_scene(mask=name, patches=[])
                self.layer.setCurrentIndex(1)

        self.start_job(
            lambda signal, stop: infer(s, store(self.path), signal, stop), accept
        )

    def unmask(self):
        self.edit_scene(mask="", patches=[])

    def apply_surface(self):
        self.edit_scene(
            cuts=ints(self.cuts.text()),
            reverse=ints(self.reverse.text()),
            rtl=self.rtl.isChecked(),
            bad=ints(self.bad.text()),
            cutoff=self.cutoff.value(),
        )
        self.layer.setCurrentIndex(1)

    def update_surface(self):
        s = self.s
        v = self.base[1]
        t = self.base[3]
        q = np.median(v.sum(1))
        flag = "已确认 A" if s["confirmed"] == geometry_key(s) else "待核对"
        method = "外部同网格掩膜" if s["mask"] else f"亮度阈值 {t:.4f}"
        self.surface_info.setText(
            f"{flag}　·　{len(lanes(s))} 槽　·　{method}\n有效 {v.sum():,} 点（{v.mean():.1%}） · 行宽中位 {q:.0f}\n人工修订 {len(s['patches'])} 处  ·  红色为排除区"
        )

    def approve_a(self):
        if self._view_geometry != geometry_key(self.need()):
            self.relist(self.items.currentRow())
            raise ValueError("来源文件已变化，请重新检查预览。")
        self.apply_surface()
        s = self.need()
        if s["kind"] == "分类" and "background" not in s:
            raise ValueError("请先到资料页确认旧图背景码。")
        if not self.base or not self.base[1].any():
            raise ValueError("暂无可用岩面，不能确认。")
        s["confirmed"] = geometry_key(s)
        self.save()
        self.update_surface()
        current = self.items.currentItem()
        if "   待核面\n" in current.text():
            current.setText(current.text().replace("   待核面\n", "   已核面\n"))
        self.switch(5 if self.only.isChecked() or s["kind"] in ("RGB", "分类") else 2)

    def bulk_a(self):
        self.need()
        scenes = self.p["scenes"]

        def work(signal, stop):
            out = []
            for i, s in enumerate(scenes):
                if stop():
                    raise Stopped()
                signal(i / len(scenes), "核对 " + s["hole"])
                rgb, v, lum, t = preview(s)
                out.append((geometry_key(s), v.mean(), suggest_cuts(lum)))
            return out

        def done(out):
            txt = "\n".join(
                f"{s['hole']}  {depth(s)}  ·  岩面 {a:.1%}  ·  现有 {len(s['cuts']) + 1} 槽 / 建议 {len(c) + 1} 槽"
                for s, (_, a, c) in zip(scenes, out)
            )
            self.details("窗口检查 · 建议不自动覆盖人工设置", txt)
            if self.confirm(
                "确认当前各窗几何？",
                "仅确认当前设置中岩面在 1%–98% 且槽数与建议一致的窗口。请先逐项核看异常。",
            ):
                for s, (key, a, c) in zip(scenes, out):
                    if (
                        0.01 < a < 0.98
                        and len(s["cuts"]) == len(c)
                        and s["kind"] != "分类"
                    ):
                        s["confirmed"] = key
                self.save()
                self.relist(self.items.currentRow())

        self.start_job(work, done)

    def register(self):
        from .registration import affine, project

        s = self.need()
        name = QFileDialog.getOpenFileName(
            self,
            "选择伴随镜头（只对照，不替换原谱）",
            "",
            "影像 (*.hdr *.png *.jpg *.tif)",
        )[0]
        if not name:
            return
        mode, ok = QInputDialog.getItem(
            self,
            "同位对照",
            "请核对来源与方向",
            ["同名控制点 / 仿射", "已有原生 XY 映射", "解除伴随关系"],
            0,
            False,
        )
        if not ok:
            return
        if mode.startswith("解除"):
            self.edit_scene(companion="", source_map="", registration=[])
            return
        data = dict(companion=name, registration=[], source_map="")
        if mode.startswith("同名"):
            text, ok = QInputDialog.getMultiLineText(
                self, "零基原图坐标", "每行填主图列,行,伴随列,行。至少 3 个非共线点。"
            )
            if not ok:
                return
            pts = [
                [float(q) for q in line.replace("，", ",").split(",")]
                for line in text.splitlines()
                if line.strip()
            ]
            _, err = affine(pts)
            data["registration"] = pts
            message = (
                f"拟合残差 P95：{np.percentile(err, 95):.2f} 伴随像元（非独立精度）"
            )
        else:
            field = QFileDialog.getOpenFileName(
                self, "主镜头 → 伴随镜头 原生 xy", "", "映射 (*.npy *.json)"
            )[0]
            if not field:
                return
            data["source_map"] = field
            message = "已加载外部坐标，需另核影像身份。"
        _, valid = project(dict(s, **data))
        if self.confirm(
            "保存同位对照",
            f"{message}\n共同范围 {valid.mean():.2%}。请拖动透明度核对断口及裂隙。",
        ):
            self.edit_scene(**data)
            self.layer.setCurrentIndex(9)

    def native(self):
        self.view.auto = False
        self.view.resetTransform()
        if self.selected and self.layer.currentIndex() != 2:
            self.view.centerOn(*self.selected)

    def mode_change(self, i):
        self.view.mode = i
        if i and self.layer.currentIndex() == 2:
            self.layer.setCurrentIndex(1)

    def xy(self, x, y):
        if not self.s:
            return None
        if self.paired:
            w = self.s["w"]
            if w <= x < w + 8:
                return None
            if x >= w + 8:
                x -= w + 8
        pos = (
            locate(self.s, x, y)
            if self.layer.currentIndex() == 2
            else (x, y + self.s["y0"])
        )
        self.point.setText(
            f"原行 {pos[1]}  ·  列 {pos[0]}  /  零基" if pos else "补边 · 无原始观测"
        )
        return pos

    def clear_selection(self):
        self.rect = self.selected = self.spec = None
        self.trace.series = []
        self.trace.update()
        self.roi.setText("框选复核区域，核对前后变化。")
        self.reason.setText("点击岩面查看判据。")
        self.draw()

    def pick(self, x, y):
        if not self.base:
            return
        pos = self.xy(x, y)
        if not pos:
            return
        self.selected = (pos[0], pos[1] - self.s["y0"])
        self.rect = None
        self.read_spectrum()
        self.explain_selected()
        self.draw()

    def box_selection(self, x, y, u, v):
        if self.mode.currentIndex() >= 2 and self.dirty() is not None:
            if self.resolve():
                self.status.setText("请核对新的轮廓后重新框选。")
            return
        if not self.base or u <= x or v <= y or self.layer.currentIndex() == 2:
            return
        s = self.s
        if self.paired:
            w = s["w"]
            if x >= w + 8:
                x -= w + 8
                u -= w + 8
            elif u > w:
                self.status.setText("请只框选一侧图像。")
                return
        if self.mode.currentIndex() >= 2:
            self.edit_scene(
                patches=s["patches"]
                + [[x, y + s["y0"], u, v + s["y0"], self.mode.currentIndex() == 2]]
            )
            self.layer.setCurrentIndex(1)
            return
        self.rect = (x, y, u, v)
        self.selected = None
        self.read_spectrum()
        self.explain_selected()
        self.draw()

    def focus_plot(self, on):
        self.trace.focus = on
        self.trace.update()

    def read_spectrum(self):
        s = self.s
        self.spec = None
        self.trace.series = []
        self.trace.update()
        if s["kind"] in ("RGB", "分类") or s["unit"] == "待核":
            return
        if self.rect:
            x, y, u, v = self.rect
        elif self.selected:
            x, y = self.selected
            u = x + 1
            v = y + 1
        else:
            return
        if (v - y) * s["w"] * s["bands"] > 60000000:
            raise ValueError("框选范围过大，请缩小框。")
        with EnviDataset(s["path"]) as d:
            r = read_block(s, d, s["y0"] + y, s["y0"] + v, calibration(s, d))[:, x:u]
            valid = self.base[1][y:v, x:u]
            if self.rect and not valid.any():
                return
            yval = np.nanmedian(r[valid], axis=0) if self.rect else r[0, 0]
            self.spec = (d.info.wavelengths_nm.copy(), yval)
            self.trace.series = [(*self.spec, "#315dec")]
            self.trace.update()

    def hist_data(self):
        if self.hist is None:
            self.hist = history_npz(self.s)
        return self.hist

    def draw(self, *args):
        if not self.base or self.loading:
            return
        rgb, v, lum, t = self.base
        s = self.s
        k = self.mineral.currentData()
        mode = self.layer.currentIndex()
        a = self.opacity.value() / 100.0
        out = rgb.copy()
        cuts = []
        self.view.pin = self.selected
        self.view.box = None
        if self.rect:
            x, y, u, b = self.rect
            self.view.box = (x, y, u - x, b - y)

        def tint(m, color):
            out[m] = np.uint8((1 - a) * out[m] + a * np.array(color))

        try:
            if mode == 1:
                from scipy.ndimage import binary_erosion

                tint(~v, [100, 37, 43])
                out[v & ~binary_erosion(v)] = [53, 236, 172]
                cuts = s["cuts"]
                if self.pages.currentIndex() == 1 and self.dirty() == 1:
                    try:
                        cuts = [x for x in ints(self.cuts.text()) if 0 < x < s["w"]]
                    except ValueError:
                        pass
            elif mode == 2:
                if self.data:
                    lab = self.data["labels"]
                    cols = palette(self.p, self.data["meta"]["recipe"]["targets"])
                    out[lab > 0] = (
                        (1 - a) * out[lab > 0] + a * cols[lab[lab > 0]]
                    ).astype("u1")
                out = column(out, s)
                self.view.box = self.view.pin = None
            elif mode in (3, 4, 5, 6):
                if not self.data:
                    raise ValueError("当前判据未运行，请先试填或选择历史版本。")
                keys = self.data["meta"]["recipe"]["targets"]
                lab = self.data["labels"]
                cols = palette(self.p, keys)
                if mode == 3:
                    out[lab > 0] = (
                        (1 - a) * out[lab > 0] + a * cols[lab[lab > 0]]
                    ).astype("u1")
                elif k not in self.data["masks"]:
                    raise ValueError("此矿物在当前版本未执行。")
                elif mode == 4:
                    tint(self.data["masks"][k], cols[keys.index(k) + 1])
                elif mode == 5:
                    tint(self.data["eligible"][k], [37, 193, 161])
                else:
                    if not self.prev or k not in self.prev["masks"]:
                        raise ValueError("请先点击「与同窗另一版对照」。")
                    old, new = self.prev["masks"][k], self.data["masks"][k]
                    tint(new & ~old, [45, 233, 158])
                    tint(old & ~new, [255, 90, 81])
            elif mode in (7, 8):
                if not s["mask"].lower().endswith(".npz"):
                    raise ValueError("请先载入对应的历史逐窗 NPZ。")
                hist = self.hist_data()
                if mode == 7:
                    tint(hist["v"] & ~hist["old"], [32, 209, 161])
                    tint(hist["old"] & ~hist["v"], [225, 86, 54])
                elif k in hist["masks"]:
                    tint(hist["masks"][k], palette(self.p, [k])[1])
                else:
                    raise ValueError("历史九矿位图没有该矿物。")
            elif mode == 9:
                if not s.get("companion"):
                    raise ValueError("请先指定控制点或映射文件。")
                if self.other is None:
                    from .registration import project

                    self.other = project(s)
                img, ok = self.other
                out[ok] = ((1 - a) * out[ok] + a * img[ok]).astype("u1")
            self.status.setText(
                (
                    "左：原图  /  右："
                    if self.dual.isChecked() and mode not in (0, 2)
                    else ""
                )
                + f"{self.layer.currentText()}   ·   {out.shape[1]} × {out.shape[0]}    ·    {s['kind']}    /    本地处理"
            )
        except Exception as e:
            self.status.setText(str(e))
            self.layer.blockSignals(True)
            self.layer.setCurrentIndex(0)
            self.layer.blockSignals(False)
        self.paired = self.dual.isChecked() and self.layer.currentIndex() not in (0, 2)
        if self.paired:
            out = np.concatenate(
                [rgb, np.full((len(rgb), 8, 3), [32, 39, 53], dtype="u1"), out], axis=1
            )
            cuts = [*cuts, *[x + s["w"] + 8 for x in cuts]]
        if self.layer.currentIndex() == 0:
            for toggle in (self.wipe, self.dual):
                toggle.blockSignals(True)
                toggle.setChecked(False)
                toggle.blockSignals(False)
        if self.wipe.isChecked():
            self.status.setText(
                "卷帘：左原图 / 右"
                + self.layer.currentText()
                + "   ·   拖动分界线或按住 Alt 拖动"
            )
        for n, b in self.review_tabs:
            b.setChecked(self.layer.currentIndex() == n)
            b.setEnabled(
                n < 3 or bool(self.data and (n == 3 or k in self.data["masks"]))
            )
        self.view.display(
            out,
            cuts,
            offset=s["w"] + 8 if self.paired else 0,
            original=rgb if self.wipe.isChecked() else None,
        )
        self.opacity.setEnabled(self.layer.currentIndex() != 0)

    def list_versions(self):
        s = self.s
        self.version.clear()
        self.version.addItem("当前判据")
        key = run_key(self.p, s)
        root = store(self.path)
        current_geometry = geometry_key(s)
        for old in reversed(s["results"]):
            if not check_result(root, old):
                continue
            meta = read(root / old / "run.json")
            if meta["geometry"] == current_geometry:
                self.version.addItem(f"{meta['created']}  ·  {old[:6]}", old)
        self.displayed = key if check_result(root, key) else None

    def old_version(self, i):
        self.displayed = self.version.itemData(i) if i else run_key(self.p, self.need())
        self.prev = None
        if self.layer.currentIndex() == 6:
            self.layer.setCurrentIndex(3)
        if self.selected is None and not self.rect:
            self.roi.setText("框选复核区域，核对前后变化。")
        self.refresh_evidence()

    def refresh_evidence(self, *args):
        if self.loading or not self.base:
            return
        k = self.mineral.currentData()
        self.data = None
        if self.displayed and check_result(store(self.path), self.displayed):
            self.data = result(store(self.path), self.displayed, k)
            meta = self.data["meta"]
            stat = meta["stats"].get(k)
            if stat:
                e, m = stat["E"], stat["M"]
                rate = self.rate(m, e)
                self.metrics.setText(
                    f"{RULES[k][0]}  ·  {rate}  ·  {self.displayed[:7]}\n岩面 {meta['surface']:,}   可评 {e:,}\n独立 {m:,}   显色 {stat['visible']:,}   脉段辅助 {stat['aux']:,}\n可评 → 角度 → 谷深 → 对手\n"
                    + " → ".join(map(str, stat["flow"]))
                )
            else:
                self.metrics.setText(
                    "未执行 · " + meta["miss"].get(k, "本次未选该矿物")
                )
        else:
            self.metrics.setText("未执行 · 选择判据后试填。")
        self.explain_selected()
        self.draw()
        self.update_legend()

    def explain_selected(self):
        s = self.s
        k = self.mineral.currentData()
        d = self.data
        if not self.base:
            return
        if self.spec:
            self.trace.series = [(*self.spec, "#315dec")]
            self.trace.update()
        if self.rect:
            x, y, u, b = self.rect
            v = self.base[1][y:b, x:u]
            txt = f"原框  ·  {u - x} × {b - y}  ·  岩面 {v.sum():,} 点"
            if d and k in d["masks"]:
                txt += f"\n独立响应 {d['masks'][k][y:b, x:u].sum()} / 可评 {d['eligible'][k][y:b, x:u].sum()}"
                if self.prev and k in self.prev["masks"]:
                    txt += "\n" + self.change_summary(
                        changes(self.prev, d, k, self.rect)
                    )
            self.roi.setText(txt)
            self.reason.setText("框中岩面中位谱 · 非实测单像元")
            return
        if self.selected is None:
            return
        x, y = self.selected
        if s["kind"] == "分类":
            with EnviDataset(s["path"]) as ds:
                i = int(self.base[2][y, x])
                names = ds.info.metadata.get("class names", [])
                name = names[i] if i < len(names) else "无名称"
                self.reason.setText(
                    f"旧图显色 {i} · {name} · 本窗可见 {(self.base[2] == i).sum():,} 点\n缺原谱，不能推断独立响应。"
                )
        elif not self.base[1][y, x]:
            self.reason.setText("不在有效岩面内 · 请先核对前景或坏列。")
        elif not d or k not in d["masks"]:
            self.reason.setText("当前矿物未执行，不能记为未检出。")
        else:
            cfg = d["meta"]["recipe"]
            values = d["e"]
            reason = explain(
                values, d["masks"][k], d["extra"], cfg, k, x, y, d["meta"]["names"][k]
            )
            lab = int(d["labels"][y, x])
            visible = cfg["targets"][lab - 1] if lab else None
            if d["masks"][k][y, x] and visible != k:
                reason += "\n被 " + RULES[visible][0] + " 遮挡"
            self.reason.setText(reason.replace("  ·  谷深", "\n谷深"))
            if self.spec and d["eligible"][k][y, x]:
                from .engine import templates, smooth_bands

                wave, r = self.spec
                m = models(cfg, s, wave)[0][RULES[k][2]]
                ix = m["ix"]
                rival = list(RULES)[int(values[4][y, x])]
                u = unit(
                    features(
                        smooth_bands(r[ix][None, :], ix),
                        m["spans"],
                        RULES[k][2] == "iron",
                    )
                )[0]
                for key, j, color in [
                    (k, int(values[3][y, x]), "#c07a23"),
                    (rival, int((m["fp"][rival] @ u).argmax()), "#7c89a5"),
                ]:
                    name = m["bank"][key][j]
                    ref = next(
                        (
                            a
                            for n, a, _ in templates(cfg, s, key, m["x"], wave[ix])
                            if name == n
                        ),
                        None,
                    )
                    if ref is not None:
                        a = np.full(len(wave), np.nan)
                        a[ix] = ref
                        self.trace.series.append((wave, a, color))
                self.trace.update()
        self.roi.setText(f"原图 · 行 {s['y0'] + y}，列 {x}（零基）")

    def sync_rules(self):
        self.loading = True
        p = self.p
        key = self.mineral.currentData()
        self.mineral.clear()
        for k, c in self.check.items():
            c.setChecked(k in p["targets"])
            if c.isChecked():
                swatch = QPixmap(14, 14)
                swatch.fill(QColor("#" + p["colors"].get(k, RULES[k][1])))
                self.mineral.addItem(QIcon(swatch), RULES[k][0], k)
        self.mineral.setCurrentIndex(max(0, self.mineral.findData(key)))
        self.preset.setCurrentIndex(0)
        self.tier.setCurrentIndex(p["tier"])
        self.area.setValue(p["area"])
        self.shift.setValue(p["shift"])
        self.vein.setChecked(p["vein"])
        self.loading = False
        if self._baseline:
            self._baseline[2] = self.fields()[2]
        self.changed()

    def set_preset(self, i):
        if not i:
            return
        keys = [
            [],
            ["calcite", "dolomite", "epidote", "chlorite", "actinolite", "gypsum"],
            ["muscovite", "illite", "kaolinite", "dickite", "montmorillonite"],
            SWIR + ["hematite"],
            ["hematite", "goethite"],
            ["calcite", "bastnaesite", "aegirine", "riebeckite", "fluorite", "barite"],
            [],
        ][i]
        for k, c in self.check.items():
            c.setChecked(k in keys)

    def apply_rules(self):
        self.need()
        keys = [k for k, w in self.check.items() if w.isChecked()]
        if not keys:
            raise ValueError("请选择至少一种目标。")
        if any(
            r.get("origin")
            and not r.get("disabled")
            and r.get("hole") in {a["hole"] for a in self.p["scenes"] if a["holdout"]}
            for r in self.p["references"]
        ):
            raise ValueError("留出孔包含已启用端元，请先停用。")
        before = recipe(self.p)
        self.p.update(
            targets=keys,
            tier=self.tier.currentIndex(),
            area=self.area.value(),
            shift=self.shift.value(),
            vein=self.vein.isChecked(),
        )
        if before != recipe(self.p):
            self.p["approved"] = ""
        self.sync_rules()
        self.save()
        self.prev = None
        self.list_versions()
        self.refresh_evidence()

    def tune(self):
        self.apply_rules()
        k = self.mineral.currentData()
        aa, dd, mm = params(self.p, k)
        a = spin(1, 90, aa, 1)
        d = spin(0.0001, 1, dd, 4)
        m = spin(0, 80, mm, 1)
        reset = QCheckBox("撤销专用设置，恢复跟随档位")
        if prompt(
            self,
            RULES[k][0] + " · 本项目专用阈值",
            [("谱角上限 °", a), ("最小谷深", d), ("最小优势 °", m), ("", reset)],
        ):
            if reset.isChecked():
                self.p["tuning"].pop(k, None)
            else:
                self.p["tuning"][k] = [a.value(), d.value(), m.value()]
            self.apply_rules()

    def add_library(self):
        self.need()
        k = self.mineral.currentData()
        path = QFileDialog.getOpenFileName(
            self, "导入参考光谱 · 反射率 0–1", "", "光谱 (*.csv *.txt *.hdr *.sli)"
        )[0]
        if not path or not k:
            return
        refs = import_library(path, k)
        names = "\n".join(f"{r['name']} → {RULES[r['key']][0]}" for r in refs[:18])
        if len(refs) > 18 and len({r["key"] for r in refs}) == 1:
            raise ValueError("大谱库未区分矿物，请分矿种导入。")
        if self.confirm(
            "请核实每一条谱的矿名",
            f"{names}\n共 {len(refs)} 条。未识别的名称将归入当前目标；请勿将混合库归入同一矿名。",
        ):
            self.p["references"] += refs
            self.apply_rules()

    def take_ref(self):
        s = self.need()
        k = self.mineral.currentData()
        if not self.spec or not k:
            raise ValueError("请先点选有光谱的岩面，并选择目标。")
        if any(a["holdout"] and a["hole"] == s["hole"] for a in self.p["scenes"]):
            raise ValueError("留出孔不得提取项目端元。")
        if self.selected and not self.base[1][self.selected[1], self.selected[0]]:
            raise ValueError("该点不在岩面上")
        if self.confirm(
            "保存已复核端元",
            RULES[k][0] + " · 排除本扫描文件和留出孔来源。请确认已核对同色反例。",
        ):
            r = ref_record(
                k,
                s["hole"]
                + " "
                + str(self.rect or self.selected)
                + " "
                + ("中位谱" if self.rect else "单点"),
                *self.spec,
                origin=s["path"],
                hole=s["hole"],
                offset=s["y0"],
                roi=self.rect or self.selected,
            )
            self.p["references"].append(r)
            self.apply_rules()

    def refs(self):
        items = [
            f"{i + 1} · {RULES[r['key']][0]} · {r['name']} · "
            + ("已停用" if r.get("disabled") else "已启用")
            for i, r in enumerate(self.p["references"])
        ]
        if not items:
            return self.notify(
                "端元管理", "暂无项目端元。可导入标准谱，或在复核页取实测谱。"
            )
        text, ok = QInputDialog.getItem(
            self, "项目端元", "选中并确认，切换启用 / 停用", items, 0, False
        )
        if ok:
            r = self.p["references"][items.index(text)]
            r["disabled"] = not r.get("disabled")
            self.apply_rules()

    def show_bank(self):
        self.apply_rules()
        if self.s["kind"] in ("RGB", "分类"):
            raise ValueError("此影像没有可判别的光谱轴")
        with EnviDataset(self.s["path"]) as d:
            bank, miss = models(self.p, self.s, d.info.wavelengths_nm)
        out = [f"{RULES[k][0]} · {why}" for k, why in miss.items()]
        for fam, m in bank.items():
            out.append("\n" + fam + "  ·  本批共同位移 " + str(self.p["shift"]) + " 带")
            for k, names in m["bank"].items():
                out.append(f"{RULES[k][0]}：" + "；".join(names))
            for k in m["targets"]:
                scores = {
                    j: np.degrees(np.arccos(np.clip((m["fp"][k] @ f.T).max(), -1, 1)))
                    for j, f in m["fp"].items()
                    if j != k
                }
                j = min(scores, key=scores.get)
                out.append(
                    f"{RULES[k][0]} 最近对手 {RULES[j][0]} · 最小参考角 {scores[j]:.2f}°"
                )
        self.details("本批参考与对手 · 非鉴定准确率", "\n".join(out))

    def feedback(self):
        s = self.need()
        text, ok = QInputDialog.getMultiLineText(
            self, "反馈记录", "在原位保存问题、对照、决定及理由。"
        )
        if ok and text:
            s["markers"].append(
                dict(
                    text=text,
                    version=self.displayed,
                    point=self.selected,
                    rect=self.rect,
                    offset=s["y0"],
                    key=self.mineral.currentData(),
                    time=datetime.now().isoformat(),
                )
            )
            self.save()

    def compare(self):
        k = self.mineral.currentData()
        d = self.data
        if not d or k not in d["masks"]:
            raise ValueError("请先运行当前矿物")
        cfg = copy.deepcopy(d["meta"]["recipe"])
        cfg["tuning"].pop(k, None)
        out = ["固定本次光谱证据，三档均不使用专用覆盖阈值。"]
        for i, name in enumerate(["严格", "建议", "探索"]):
            cfg["tier"] = i
            m, aux = decide(cfg, self.s, k, d["e"], self.base[2])
            v = d["masks"][k]
            text = f"{name} · {m.sum():,} 点，新增 {(~v & m).sum():,}，撤销 {(v & ~m).sum():,}"
            if self.rect:
                x, y, u, b = self.rect
                text += f"；框内 {m[y:b, x:u].sum()} 点"
            out.append(text)
        out.append(
            "仅因角度、谷深、竞争差未通过（各项独立撤除前）："
            + str(d["meta"]["stats"][k]["alone"])
        )
        self.details("三档原位比较 · " + RULES[k][0], "\n\n".join(out))

    def diagnostic(self):
        k = self.mineral.currentData()
        if not self.data or k not in self.data["masks"]:
            raise ValueError("请先试填该矿物并选择有结果的窗口。")
        return self.data["meta"]["recipe"], k

    def sweep(self):
        from .diagnostics import sweep

        p, k = self.diagnostic()
        s = self.s
        rect = self.rect
        self.start_job(
            lambda signal, stop: sweep(
                s, p, k, rect, self.base[1], self.base[2], signal, stop
            ),
            lambda out: self.details("原框峰移试验 · " + RULES[k][0], out),
        )

    def mix(self):
        from .diagnostics import flanks

        p, k = self.diagnostic()
        self.details(
            "双侧围岩混合 · " + RULES[k][0],
            flanks(self.s, p, k, self.selected, self.base[1]),
        )

    def stripes(self):
        from .diagnostics import stripe_report

        _, k = self.diagnostic()
        rows = stripe_report(self.data["eligible"][k], self.data["masks"][k])
        self.details(
            "异常列候选 · " + RULES[k][0],
            "按原列响应率较邻域中位值高 12 个百分点筛查，不自动剔除。请跨段检查固定坏列与真实脉体，再到岩面页屏蔽。\n\n"
            + (
                "\n".join(f"列 {x}：{a}/{e}，高出 {q:.1%}" for x, a, e, q in rows)
                or "未发现达到试验条件的列。"
            ),
        )

    def short_layer(self, n):
        if self.layer.currentIndex() == n:
            self.draw()
        else:
            self.layer.setCurrentIndex(n)

    @staticmethod
    def change_summary(delta):
        return "   ".join(f"{name} {value:,}" for name, value in delta.items())

    def compare_prev(self):
        self.need()
        k = self.mineral.currentData()
        if not self.data or k not in self.data["masks"]:
            raise ValueError("请先选择一个已执行该矿物的版本。")
        options = {}
        for i in range(1, self.version.count()):
            key = self.version.itemData(i)
            if (
                key != self.displayed
                and k in read(store(self.path) / key / "run.json")["names"]
            ):
                options[self.version.itemText(i)] = key
        if not options:
            raise ValueError("没有同几何、同矿物的对照版本。请调整判据后再试填。")
        name = next(iter(options))
        if len(options) > 1:
            name, ok = QInputDialog.getItem(
                self,
                "选择对照版本",
                f"查看版 {self.displayed[:7]}  相对以下哪一版？",
                list(options),
                0,
                False,
            )
            if not ok:
                return
        key = options[name]
        self.prev = result(store(self.path), key)
        delta = changes(self.prev, self.data, k, self.rect)
        self.short_layer(6)
        self.roi.setText(
            f"相对 {key[:7]}  ·  绿色新增，红色撤销\n" + self.change_summary(delta)
        )

    def restore_recipe(self):
        if not self.data or self.version.currentIndex() <= 0:
            raise ValueError("请先在顶部版本框选择同几何历史结果。")
        if self.confirm(
            "恢复判据",
            "用该次的目标、阈值、移位及项目端元替换当前判据？历史结果保留，批量须重新确认。",
        ):
            original = copy.deepcopy(self.data["meta"]["recipe"])
            run_key(dict(self.p, **original), self.s)
            self.p.update(original)
            self.p["approved"] = ""
            self.sync_rules()
            self.apply_rules()

    def archive_audit(self):
        from .archive import audit21, audit_s, audit_m, describe, describe_other

        modes = [
            "牦牛坪 · 第二次成果根目录",
            "石家庄 · 第二次成果根目录",
            "天堂 · 第 21 阶段原网格逐窗",
        ]
        label, ok = QInputDialog.getItem(
            self, "只读历史复算", "选择原产品格式", modes, 0, False
        )
        if not ok:
            return
        folder = QFileDialog.getExistingDirectory(self, label)
        if not folder:
            return
        dest = QFileDialog.getExistingDirectory(self, "选择新核验记录的保存目录")
        if not dest:
            return
        fn = [audit_m, audit_s, audit21][modes.index(label)]

        def done(r):
            path = Path(dest) / datetime.now().strftime(
                "历史核账_%Y%m%d_%H%M%S_%f.json"
            )
            atomic(path, r)
            summary = describe(r) if fn is audit21 else describe_other(r)
            self.details(
                "历史复算 · 不是新识别", summary + "\n\n核对记录：" + str(path)
            )

        self.start_job(lambda signal, stop: fn(folder, signal, stop), done)

    def history_check(self):
        if not self.need()["mask"].lower().endswith(".npz"):
            raise ValueError("请在岩面页加载对应窗口的历史九矿 NPZ。")
        hist = self.hist_data()
        self.layer.setCurrentIndex(7)
        txt = (
            f"原岩面 {hist['old'].sum():,}  →  修正岩面 {hist['v'].sum():,}\n九矿去重 {hist['union'].sum():,} 点\n绿色补入，红色撤销。\n"
            + "\n".join(f"{RULES[k][0]}：{m.sum():,}" for k, m in hist["masks"].items())
        )
        k = self.mineral.currentData()
        if self.data and k in hist["masks"] and k in self.data["masks"]:
            self.prev = hist
            self.layer.setCurrentIndex(6)
            self.draw()
            txt += (
                "\n\n当前版相对历史位图 · "
                + RULES[k][0]
                + "（绿增红减）\n"
                + str(changes(hist, self.data, k, self.rect))
            )
        self.details("历史存档与新试填 · 分开计数", txt)

    def selection(self):
        s = self.need()
        idx = self.scope.currentIndex()
        return (
            [s]
            if idx == 0
            else [
                a
                for a in self.p["scenes"]
                if (idx in (2, 4) or a["hole"] == s["hole"])
                and (idx < 3 or a["kind"] == s["kind"])
            ]
        )

    def approve_b(self):
        self.apply_rules()
        scenes = self.selection()
        root = store(self.path)
        keys = []
        for s in scenes:
            if s["confirmed"] != geometry_key(s):
                raise ValueError(s["hole"] + " 的几何或岩面需要确认 A。")
            keys.append(run_key(self.p, s))
        for kind in {s["kind"] for s in scenes}:
            if kind in ("RGB", "分类"):
                raise ValueError(
                    "矿物计算须选光谱数据，请改用同镜头范围或单独导出底图。"
                )
            if not any(
                s["kind"] == kind and check_result(root, key, True)
                for s, key in zip(scenes, keys)
            ):
                raise ValueError(kind + " 至少需完成一个同版试填。")
        text = (
            f"{self.scope.currentText()}  ·  {len(scenes)} 窗  ·  {len(self.p['targets'])} 种目标\n"
            + "、".join(RULES[k][0] for k in self.p["targets"])
            + "\n请确认已经检查样板、普通段、反例和适用区域。证据不足的对象仅作候选。"
        )
        if self.confirm("确认 B · 批量采用", text):
            self.p["approved"] = scope_key(self.p, scenes)
            self.p["history"].append(
                dict(
                    scope=self.p["approved"],
                    time=datetime.now().isoformat(),
                    recipe=copy.deepcopy(recipe(self.p)),
                )
            )
            self.save()
            self.scope_info()

    def trial(self):
        self.apply_rules()
        s = self.need()
        if s["confirmed"] != geometry_key(s):
            self.switch(1)
            raise ValueError("请核对原位轮廓和槽位，然后确认 A。")
        self.start_job(
            lambda signal, stop: batch(self.path, self.p, [s], signal, stop, True),
            lambda res: self.after_run(res, True),
        )

    def run_all(self):
        scenes = self.selection()
        self.start_job(
            lambda signal, stop: batch(self.path, self.p, scenes, signal, stop),
            lambda res: self.after_run(res, False),
        )

    def after_run(self, res, trial):
        rect = self.rect
        pt = self.selected
        idx = self.items.currentRow()
        self.relist(idx)
        if trial and not res["errors"]:
            self.switch(3)
            self.layer.setCurrentIndex(3)
            self.rect = rect
            self.selected = pt
            self.read_spectrum()
            self.explain_selected()
            self.draw()
        self.status.setText(
            ("已停止，保留完成窗口" if res["stopped"] else "计算结束")
            + f"　·　完成 {len(res['done'])} 窗　·　异常 {len(res['errors'])} 窗"
        )
        if res["errors"]:
            self.details("未计算窗口 · 修复后可再次运行", "\n".join(res["errors"]))

    def queue(self):
        out = []
        for s in self.selection():
            try:
                status = (
                    "几何待确认"
                    if geometry_key(s) != s["confirmed"]
                    else "本版已完成"
                    if check_result(store(self.path), run_key(self.p, s))
                    else "待计算"
                )
            except Exception as e:
                status = str(e)
            out.append(f"{s['hole']}   {depth(s)}   {status}   {s.get('error', '')}")
            for m in s["markers"]:
                out.append("      " + str(m))
        self.details("队列与原位反馈", "\n".join(out))

    def color(self):
        k = self.mineral.currentData()
        if not k:
            return
        color = QColorDialog.getColor(
            QColor("#" + self.p["colors"].get(k, RULES[k][1])),
            self,
            "选择 " + RULES[k][0] + " 的显示颜色",
        )
        if color.isValid():
            self.p["colors"][k] = color.name()[1:]
            self.save()
            self.sync_rules()
            self.update_legend()
            self.draw()

    def export(self, only):
        scenes = (
            self.selection() if self.pages.currentIndex() in (4, 5) else [self.need()]
        )
        dest = QFileDialog.getExistingDirectory(
            self, "选择输出位置 · 新建带时间的版本目录"
        )
        if not dest:
            return
        if any(s["depth"] != "已核" for s in scenes) and not self.confirm(
            "深度提示", "包含未核或估计孔深。是否按项目树顺序入柱并保留深度说明？"
        ):
            return
        self.start_job(
            lambda signal, stop: publish(
                self.path, self.p, scenes, dest, only, signal, stop
            ),
            self.published,
        )

    def published(self, path):
        self.delivery_path = path
        self.last_folder.show()
        self.status.setText("回读通过 · " + str(path))
        if self.confirm("导出完成", f"已保存至：\n{path}\n是否打开目录？"):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def verify_package(self):
        from .export import verify_delivery

        root = QFileDialog.getExistingDirectory(self, "选择含交付清单.json 的目录")
        if root:
            self.start_job(
                lambda signal, stop: verify_delivery(root, signal, stop),
                lambda n: self.notify(
                    "复验完成",
                    f"清单中的 {n} 个文件与本版 SHA-256 一致。这不代表矿物种级判定通过。",
                ),
            )

    def open_folder(self):
        if self.path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent)))

    def details(self, title, text):
        dlg = QDialog(self)
        dlg.resize(710, 490)
        dlg.setWindowTitle(title)
        lay = QVBoxLayout(dlg)
        v = QPlainTextEdit()
        v.setReadOnly(True)
        v.setPlainText(text)
        lay.addWidget(v)
        lay.addWidget(button("关闭", dlg.accept))
        dlg.exec()

    def start_job(self, fn, done):
        if self.job:
            return
        self.work.setEnabled(False)
        self.cancel.show()
        self.progress.show()
        self.progress.setValue(0)
        self.status.setText("准备中…")
        w = Job(fn)
        self.job = w
        w.progress.connect(self.on_progress)
        self.done = done
        w.finished.connect(self.finish)
        w.start()

    def on_progress(self, f, text):
        self.progress.setValue(int(f * 100))
        self.status.setText(text)

    def stop(self):
        if self.job:
            self.job.stop.set()
            self.status.setText("当前安全检查点后停止…")

    def finish(self):
        w = self.job
        self.job = None
        self.cancel.hide()
        self.progress.hide()
        self.work.setEnabled(True)
        self.progress.setValue(0 if w.error else 100)
        w.deleteLater()
        if w.error:
            self.status.setText("任务未完成")
            self.notify("任务未完成", w.error)
            return
        self.done(w.value)

    def closeEvent(self, e):
        if self.job:
            self.stop()
            e.ignore()
            return
        e.ignore()
        if not self.resolve():
            return
        self.persist()
        if self.lock:
            self.lock.unlock()
        e.accept()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("CoreSpec Mapper Studio")

    def err(kind, value, tb):
        if sys.stderr:
            traceback.print_exception(kind, value, tb)
        QMessageBox.warning(None, "请检查当前操作", str(value) or str(kind))

    sys.excepthook = err
    win = Studio()
    win.show()
    if len(sys.argv) > 1 and sys.argv[1].endswith(".csm6"):
        QTimer.singleShot(0, lambda: win.open_project(sys.argv[1]))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
