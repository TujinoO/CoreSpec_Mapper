"""Desktop shell. The canvas remains mounted when the active task changes."""

from pathlib import Path
from PySide6.QtCore import Qt, QSize, QUrl, QTimer
from PySide6.QtGui import (
    QShortcut,
    QKeySequence,
    QColor,
    QPixmap,
    QIcon,
    QDesktopServices,
)
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QToolButton,
    QStackedWidget,
    QSplitter,
    QSlider,
    QProgressBar,
    QSizePolicy,
    QMessageBox,
    QDialog,
    QTextBrowser,
    QVBoxLayout,
)
from .design import (
    ResourceRow,
    UI_VERSION,
    icon,
    tool,
    heading,
    button,
    label,
    combo,
    box,
    row,
    menu,
    divider,
    tabs,
    Strata,
)
from .inspectors import Inspectors, TASKS
from .widgets import Canvas, Trace
from .project import depth, geometry_key, read, atomic
from .engine import RULES
from .workflow import scope_key, check_result, run_key, store


class Desk(Inspectors):
    def build(self):
        self.setWindowTitle("CoreSpec Mapper  6.1   |   岩心高光谱工作站")
        self.setAcceptDrops(True)
        self.setWindowIcon(icon("logo", "#315dec", 48))
        self._baseline = None
        self._moving = False
        self._focus = False
        self._views = {}
        self._compact = False
        self._scope_ok = False
        shell, l = box(space=0, name="shell")
        self.setCentralWidget(shell)
        self.work = QStackedWidget()
        l.addWidget(self.work, 1)
        self.title = heading("未命名工程", "head")
        self.title.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        screen, s = box(True, space=0)
        self.work.addWidget(screen)
        rail, r = box(pad=8, space=5, name="rail")
        rail.setFixedWidth(82)
        s.addWidget(rail)
        self.steps = []
        mark = heading("")
        mark.setPixmap(icon("logo", "#9db9ff", 34).pixmap(34, 34))
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFixedHeight(54)
        r.addWidget(mark)
        r.addSpacing(6)
        for i, (key, name, tip) in enumerate(TASKS):
            b = QToolButton()
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setText(name)
            b.setIcon(icon(key, "#dfebff", 23))
            b.setIconSize(QSize(23, 23))
            b.setFixedSize(66, 63)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(tip + f"  Alt+{i + 1}")
            b.clicked.connect(lambda _, i=i: self.go(i))
            r.addWidget(b)
            self.steps.append(b)
        r.addStretch()
        help_btn = QToolButton()
        help_btn.setIcon(icon("book", "#d5e2ff"))
        help_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        help_btn.setText("指南")
        help_btn.setFixedSize(66, 58)
        help_btn.clicked.connect(self.help)
        r.addWidget(help_btn)
        body, bb = box(space=0)
        s.addWidget(body, 1)
        top, t = box(True, space=8, name="top")
        t.setContentsMargins(14, 10, 15, 10)
        bb.addWidget(top)
        t.addWidget(heading("CoreSpec Mapper", "brand"))
        t.addSpacing(10)
        t.addWidget(
            menu(
                "项目",
                [
                    ("新建工程", self.guard(self.new)),
                    ("打开工程    Ctrl+O", self.guard(self.open_project)),
                    ("打开工程目录", self.open_folder),
                    ("教学示例", self.guard(self.demo)),
                    ("历史核账", self.archive_audit),
                    ("关闭工程", self.close_project),
                ],
                "files",
            )
        )
        t.addWidget(heading("/", "fine"))
        t.addWidget(self.title, 1)
        self.saved = heading("已保存", "positive")
        t.addWidget(self.saved)
        t.addWidget(tool("save", "应用设置并保存  Ctrl+S", self.commit))
        t.addWidget(
            menu(
                "导入",
                [
                    ("影像文件    Ctrl+I", self.guard(self.add_files)),
                    ("扫描目录", self.guard(self.add_folder)),
                    ("窗口台账", self.guard(self.add_ledger)),
                    ("旧项目", self.guard(self.legacy)),
                ],
                "add",
            )
        )
        self.browse_btn = tool("side", "显示或收起资源栏", self.toggle_left)
        t.addWidget(self.browse_btn)
        self.full = tool("expand", "专注看图  F11", self.focus_view, "专注")
        t.addWidget(self.full)
        self.split = QSplitter()
        bb.addWidget(self.split, 1)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(2)
        self.browser()
        self.viewer()
        self.inspectors()
        for w in [self.left, self.main, self.pages]:
            self.split.addWidget(w)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([221, 818, 353])
        self.work.addWidget(self.home())
        footer, f = box(True, space=10, name="dock")
        l.addWidget(footer)
        f.setContentsMargins(16, 5, 16, 5)
        self.status = heading("本地离线   ·   原始影像只读", "fine")
        self.status.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        f.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(156)
        self.progress.setTextVisible(False)
        self.progress.hide()
        f.addWidget(self.progress)
        self.cancel = button("安全停止", self.stop)
        self.cancel.hide()
        f.addWidget(self.cancel)
        f.addWidget(heading(UI_VERSION, "fine"))
        for key, fn in [
            ("Ctrl+S", self.commit),
            ("Ctrl+O", self.guard(self.open_project)),
            ("Ctrl+I", self.guard(self.add_files)),
            ("F1", self.help),
            ("Ctrl+F", self.find_scene),
            ("PgUp", lambda: self.step_scene(-1)),
            ("PgDown", lambda: self.step_scene(1)),
            ("F11", self.focus_view),
            ("Ctrl+0", self.view.fit),
            ("Ctrl+1", self.native),
            ("Esc", self.escape),
            *[(f"Alt+{i + 1}", lambda i=i: self.go(i)) for i in range(6)],
        ]:
            keybind = QShortcut(QKeySequence(key), self)
            keybind.activated.connect(lambda fn=fn: None if self.job else fn())

    def home(self):
        home, l = box(True, space=0)
        panel, p = box(pad=0, space=14)
        l.addWidget(panel, 11)
        l.addWidget(Strata(), 10)
        p.setContentsMargins(0, 28, 0, 24)
        core, c = box(space=14)
        core.setMinimumWidth(415)
        core.setMaximumWidth(500)
        logo = heading("")
        logo.setPixmap(icon("logo", "#315dec", 32).pixmap(32, 32))
        c.addWidget(
            row(
                logo,
                heading("CoreSpec Mapper", "brand"),
                None,
                tool("book", "离线使用指南  F1", self.help, "使用指南"),
            )
        )
        c.addStretch(2)
        self.welcome = heading("岩心高光谱工作站", "hero")
        c.addWidget(self.welcome)
        self.welcome_text = label("整理岩心、试填矿物，或继续上次的复核。", "intro")
        c.addWidget(self.welcome_text)
        c.addSpacing(10)
        for name, key, fn in [
            ("新建矿物填图", "gem", lambda: self.begin(False)),
            ("整理岩心单柱", "column", lambda: self.begin(True)),
            ("打开已有工程", "open", self.open_project),
        ]:
            b = tool(key, name, fn, "   " + name, "choice", "#315dec")
            b.setIconSize(QSize(24, 24))
            c.addWidget(b)
            if key == "gem":
                self.start_btn = b
        c.addWidget(label("可直接拖入 .csm6 工程、ENVI 头文件或相机影像。"))
        c.addStretch(2)
        divider(c)
        c.addWidget(
            row(
                tool(
                    "play", "创建两箱合成数据", self.demo, "教学示例", "link", "#315dec"
                ),
                menu(
                    "更多导入",
                    [
                        ("扫描目录", self.add_folder),
                        ("窗口台账", self.add_ledger),
                        ("导入旧项目", self.legacy),
                    ],
                    "add",
                ),
                button("历史核账", self.archive_audit, "flat"),
                None,
            )
        )
        p.addWidget(core, 1, Qt.AlignmentFlag.AlignHCenter)
        return home

    def browser(self):
        self.left, l = box(pad=12, space=10)
        self.left.setMinimumWidth(204)
        self.left.setMaximumWidth(365)
        self.resources = QStackedWidget()
        switcher, self.set_resource = tabs(
            ["岩心窗口", "矿物图例"], self.resources.setCurrentIndex
        )
        l.addWidget(switcher)
        l.addWidget(self.resources, 1)
        scenes, s = box(space=9)
        self.resources.addWidget(scenes)
        self.filter = QLineEdit()
        self.filter.setClearButtonEnabled(True)
        self.filter.setPlaceholderText("搜索孔号、深度或备注")
        self.filter.textChanged.connect(self.filter_list)
        s.addWidget(self.filter)
        self.count = heading("", "head")
        s.addWidget(
            row(
                self.count,
                None,
                tool("left", "上一窗  PageUp", lambda: self.step_scene(-1)),
                tool("next", "下一窗  PageDown", lambda: self.step_scene(1)),
            )
        )
        self.items = QListWidget()
        self.items.setItemDelegate(ResourceRow(self.items))
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.items.currentRowChanged.connect(self.choose)
        self.items.setUniformItemSizes(True)
        s.addWidget(self.items, 1)
        self.empty = label("没有匹配窗口，请清除搜索条件。")
        self.empty.hide()
        s.addWidget(self.empty)
        divider(s)
        self.summary = label("")
        s.addWidget(self.summary)
        s.addWidget(
            row(
                menu(
                    "调整顺序",
                    [
                        ("上移当前窗", self.guard(lambda: self.move(-1))),
                        ("下移当前窗", self.guard(lambda: self.move(1))),
                        ("从工程移出", self.guard(self.drop)),
                    ],
                ),
                None,
                tool(
                    "add",
                    "导入影像",
                    self.guard(self.add_files),
                    "导入",
                    "link",
                    "#315dec",
                ),
            )
        )
        minerals, m = box()
        self.resources.addWidget(minerals)
        m.addWidget(heading("矿物响应率"))
        m.addWidget(label("点击矿名查看独立响应。分母为本窗可评价像元。"))
        self.legend = QListWidget()
        self.legend.setItemDelegate(ResourceRow(self.legend))
        self.legend.itemClicked.connect(self.pick_mineral)

        m.addWidget(self.legend, 1)
        m.addWidget(button("修改当前颜色", self.guard(self.color)))

    def viewer(self):
        self.main, l = box(space=0)
        self.main.setMinimumWidth(460)
        top, t = box(True, space=8)
        t.setContentsMargins(16, 11, 13, 9)
        l.addWidget(top)
        self.caption = heading("", "caption")
        self.caption.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        t.addWidget(self.caption, 1)
        self.sensor = heading("", "badge")
        t.addWidget(self.sensor)
        self.run_label = heading("", "fine")
        t.addWidget(self.run_label)
        toolbar, t = box(True, space=7)
        t.setContentsMargins(13, 0, 13, 11)
        l.addWidget(toolbar)
        self.layer = combo(
            [
                "原始底图",
                "岩面轮廓",
                "单柱排列",
                "综合叠图",
                "独立响应",
                "可评价区",
                "前后差异",
                "历史补回区",
                "历史独立层",
                "同位对照",
            ]
        )
        self.layer.setMinimumWidth(111)
        self.layer.currentIndexChanged.connect(self.change_layer)
        t.addWidget(self.layer, 1)
        self.mineral = combo([])
        self.mineral.setMinimumWidth(112)
        self.mineral.currentIndexChanged.connect(self.refresh_evidence)
        t.addWidget(self.mineral, 1)
        self.dual = tool(
            "compare", "左侧原图，右侧当前图层，双侧可点查", lambda: None, "对照"
        )
        self.dual.setCheckable(True)
        self.dual.toggled.connect(self.compare_toggle)
        self.paired = False
        t.addWidget(self.dual)
        self.wipe = button("卷帘", lambda: None, "flat")
        self.wipe.setCheckable(True)
        self.wipe.setToolTip("左原图，右当前层。拖动分界线，或 Alt 加拖动。")
        self.wipe.toggled.connect(self.wipe_toggle)
        t.addWidget(self.wipe)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(10, 100)
        self.opacity.setValue(78)
        self.opacity.valueChanged.connect(self.draw)
        self.opacity.setMaximumWidth(90)
        self.opacity.setMinimumWidth(47)
        self.opacity.setToolTip("图层不透明度")
        t.addWidget(self.opacity)
        self.vertical = QSplitter(Qt.Orientation.Vertical)
        self.vertical.setHandleWidth(3)
        self.vertical.setChildrenCollapsible(False)
        l.addWidget(self.vertical, 1)
        image, v = box(space=0)
        self.vertical.addWidget(image)
        self.view = Canvas()
        self.view.setBackgroundBrush(QColor("#202735"))
        v.addWidget(self.view, 1)
        self.view.dividerPicked.connect(self.pick_divider)
        self.view.picked.connect(self.pick)
        self.view.boxed.connect(self.box_selection)
        self.view.moved.connect(self.xy)
        strip, k = box(True, space=4, name="tool")
        k.setContentsMargins(9, 5, 9, 5)
        v.addWidget(strip)
        self.mode = combo(["点查 / 平移", "框选复核", "补入岩面", "剔除背景"])
        self.mode.currentIndexChanged.connect(self.mode_change)
        self.mode.setFixedWidth(112)
        k.addWidget(self.mode)
        k.addWidget(
            tool("close", "清除选区  Esc", self.clear_selection, "", "dark", "#dbe6fa")
        )
        self.point = heading("滚轮缩放  ·  拖动平移", "fine")
        self.point.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        k.addWidget(self.point, 1)
        k.addWidget(
            tool("fit", "适应窗口  Ctrl+0", self.view.fit, "适应", "dark", "#dbe6fa")
        )
        k.addWidget(button("1:1", self.native, "dark"))
        self.plot_button = tool(
            "probe", "展开或收起光谱", self.toggle_plot, "光谱", "dark", "#dbe6fa"
        )
        self.plot_button.setCheckable(True)
        k.addWidget(self.plot_button)
        self.plot, g = box(space=2)
        self.vertical.addWidget(self.plot)
        g.setContentsMargins(12, 5, 12, 8)
        self.focus = QCheckBox("诊断窗")
        self.focus.toggled.connect(self.focus_plot)
        self.trace = Trace()
        self.trace.setMinimumHeight(82)
        self.curves = heading("", "fine")
        self.curves.setTextFormat(Qt.TextFormat.RichText)
        self.curves.setText(
            '<b style="color:#315dec">━ 实测</b>　<b style="color:#be7215">━ 参考</b>　<b style="color:#7989a9">━ 对手</b>'
        )
        g.addWidget(
            row(heading("反射率 / nm", "head"), None, self.curves, None, self.focus)
        )
        g.addWidget(self.trace, 1)
        self.vertical.setSizes([630, 163])
        self.vertical.setStretchFactor(0, 1)

    def help(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("CoreSpec Mapper  ·  离线指南")
        dlg.resize(810, 660)
        l = QVBoxLayout(dlg)
        v = QTextBrowser()
        v.setMarkdown(Path(__file__).with_name("guide.md").read_text("utf-8-sig"))
        l.addWidget(v)
        l.addWidget(button("返回工作站", dlg.accept))
        dlg.exec()

    def begin(self, only):
        if self.path or self.new():
            self.only.setChecked(only)
            self.add_files()

    def close_project(self):
        if not self.resolve():
            return
        self.persist()
        if self.lock:
            self.lock.unlock()
            self.lock = None
        from .project import new_project

        self.path = None
        self.p = new_project()
        self._views = {}
        self._baseline = None
        self.items.blockSignals(True)
        self.items.clear()
        self.items.blockSignals(False)
        self.show_blank()
        self.status.setText("工程已关闭")

    def dragEnterEvent(self, event):
        if (
            not self.job
            and event.mimeData().hasUrls()
            and all(u.isLocalFile() for u in event.mimeData().urls())
        ):
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self.job or not self.resolve():
            return
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls()]
        if not paths:
            return
        if len(paths) == 1 and paths[0].suffix.lower() == ".csm6":
            self.open_project(paths[0])
        elif all(
            p.suffix.lower()
            in (
                ".hdr",
                ".dat",
                ".img",
                ".jpg",
                ".jpeg",
                ".bmp",
                ".png",
                ".tif",
                ".tiff",
            )
            for p in paths
        ):
            self.scan(paths)
        else:
            self.notify(
                "拖入资料", "请单独拖入一个工程或一组影像。目录请用“扫描目录”。"
            )
            return
        event.acceptProposedAction()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not hasattr(self, "left"):
            return
        small = self.width() < 1170
        if small != self._compact:
            self._compact = small
            self.left.setVisible(not small and not self._focus)

    def toggle_left(self):
        if self._focus:
            self.focus_view()
            self.left.show()
        else:
            self.left.setVisible(self.left.isHidden())

    def focus_view(self):
        if not self.s:
            return
        if not self._focus:
            self._before_focus = not self.left.isHidden()
        self._focus = not self._focus
        self.pages.setVisible(not self._focus)
        self.left.setVisible(not self._focus and self._before_focus)
        self.full.setText("返回" if self._focus else "专注")

    def escape(self):
        if self._focus:
            self.focus_view()
        elif self.s:
            self.mode.setCurrentIndex(0)
            self.clear_selection()

    def toggle_plot(self):
        self.set_plot(self.plot_button.isChecked())

    def set_plot(self, on):
        ok = bool(self.s and self.s["kind"] not in ("RGB", "分类"))
        self.plot_button.setVisible(ok)
        self.plot.setVisible(ok and on)
        self.plot_button.setChecked(ok and on)

    def wipe_toggle(self, on):
        if on:
            self.dual.blockSignals(True)
            self.dual.setChecked(False)
            self.dual.blockSignals(False)
        if on and self.layer.currentIndex() in (0, 2):
            self.layer.setCurrentIndex(3 if self.data else 1)
        else:
            self.draw()

    def compare_toggle(self, on):
        if on:
            self.wipe.blockSignals(True)
            self.wipe.setChecked(False)
            self.wipe.blockSignals(False)
        if on and self.layer.currentIndex() in (0, 2):
            self.layer.setCurrentIndex(3 if self.data else 1)
        else:
            self.draw()

    def change_layer(self, n):
        if n == 2:
            self.mode.setCurrentIndex(0)
        if n in (0, 2):
            self.wipe.blockSignals(True)
            self.wipe.setChecked(False)
            self.wipe.blockSignals(False)
            self.dual.blockSignals(True)
            self.dual.setChecked(False)
            self.dual.blockSignals(False)
        self.draw()

    def edit_mode(self, n):
        if self.resolve():
            self.layer.setCurrentIndex(1)
            self.mode.setCurrentIndex(n)
            self.status.setText("在一侧图像上拖框修改岩面，完成后按 Esc 退出。")

    def reset_mask(self):
        if self.confirm("恢复自动前景", "将移除外部掩膜和本窗全部框改，是否继续？"):
            self.unmask()

    def preview_column(self):
        if self.dirty() == 1:
            self.apply_surface()
        self.layer.setCurrentIndex(2)

    def find_scene(self):
        if not self.s:
            return
        if self._focus:
            self.focus_view()
        self.left.show()
        self.set_resource(0)
        self.filter.setFocus()
        self.filter.selectAll()

    def step_scene(self, step):
        if not self.s:
            return
        i = self.items.currentRow() + step
        while 0 <= i < self.items.count():
            if not self.items.item(i).isHidden():
                self.items.setCurrentRow(i)
                return
            i += step

    def filter_list(self, text):
        visible = 0
        for i, s in enumerate(self.p["scenes"]):
            item = self.items.item(i)
            if item:
                match = (
                    text.strip().casefold()
                    in (item.text() + s["note"] + s.get("error", "")).casefold()
                )
                item.setHidden(not match)
                visible += int(match)
        self.count.setText(f"{visible} 个窗口")
        self.empty.setVisible(not visible)

    @staticmethod
    def rate(m, e):
        if not e:
            return "不可评"
        if m and m / e < 0.00005:
            return "<0.005%"
        return f"{m / e:.2%}"

    def update_legend(self):
        self.legend.clear()
        d = self.data
        stats = d["meta"]["stats"] if d else {}
        self.run_label.setText(
            ("历史 " if self.version.currentIndex() > 0 else "版本 ")
            + self.displayed[:7]
            if d and self.displayed
            else ""
        )
        for k in self.p["targets"]:
            if k not in RULES:
                continue
            a = stats.get(k)
            v = self.rate(a["M"], a["E"]) if a else "未执行"
            pix = QPixmap(12, 12)
            pix.fill(QColor("#" + self.p["colors"].get(k, RULES[k][1])))
            item = QListWidgetItem(QIcon(pix), f"{RULES[k][0]}    {v}")
            item.setData(Qt.ItemDataRole.UserRole, k)
            self.legend.addItem(item)
            if k == self.mineral.currentData():
                self.legend.setCurrentItem(item)

    def pick_mineral(self, item):
        key = item.data(Qt.ItemDataRole.UserRole)
        if not self.resolve() or self.mineral.findData(key) < 0:
            return
        self.mineral.setCurrentIndex(self.mineral.findData(key))
        if self.data and key in self.data["masks"]:
            self.layer.setCurrentIndex(4)
        if self.pages.currentIndex() != 3:
            self.go(3)

    def fields(self):
        def value(w):
            if isinstance(w, QCheckBox):
                return w.isChecked()
            if isinstance(w, QComboBox):
                return w.currentIndex()
            if isinstance(w, QLineEdit):
                return w.text()
            return w.value()

        return [
            tuple(map(value, group))
            for group in (self.files_fields, self.geo_fields, self.rules_fields)
        ]

    def dirty(self):
        if self.s and self._baseline and not self._moving and not self.loading:
            for i, (now, old) in enumerate(zip(self.fields(), self._baseline)):
                if now != old:
                    return i
        return None

    def changed(self, *args):
        if self._moving or self.loading or not self.s:
            return
        i = self.dirty()
        self.saved.setText("待应用 · " + TASKS[i][1] if i is not None else "已保存")
        self.saved.setObjectName("blue" if i is not None else "positive")
        self.saved.style().polish(self.saved)

    def baseline(self):
        self._baseline = self.fields() if self.s else None
        self.changed()

    def commit(self):
        i = self.dirty()
        if i is None:
            self.save()
        elif i == 0:
            self.apply_files(advance=False)
        elif i == 1:
            self.apply_surface()
        else:
            self.apply_rules()
        self.persist()

    def resolve(self):
        i = self.dirty()
        if i is None:
            return True
        dlg = QMessageBox(self)
        dlg.setWindowTitle("有尚未应用的设置")
        dlg.setText("是否保存本次修改？")
        dlg.setInformativeText(
            f"{self.s['hole']}  /  {TASKS[i][2]}\n应用后按新设置重新核对受影响的结果。"
        )
        yes = dlg.addButton("应用并继续", QMessageBox.ButtonRole.AcceptRole)
        no = dlg.addButton("放弃修改", QMessageBox.ButtonRole.DestructiveRole)
        dlg.addButton("返回编辑", QMessageBox.ButtonRole.RejectRole)
        dlg.setDefaultButton(yes)
        dlg.exec()
        if dlg.clickedButton() == yes:
            self.commit()
            return True
        if dlg.clickedButton() == no:
            self.fill()
            self.sync_rules()
            self.baseline()
            self.draw()
            return True
        return False

    def guard(self, fn):
        def run():
            if not self.job and self.resolve():
                return fn()

        return run

    def choose(self, i):
        if not 0 <= i < len(self.p["scenes"]) or self._moving:
            return
        scene = self.p["scenes"][i]
        if (
            self.s is not None
            and self.s is not scene
            and any(self.s is item for item in self.p["scenes"])
        ):
            old = next(j for j, item in enumerate(self.p["scenes"]) if self.s is item)
            self.items.blockSignals(True)
            self.items.setCurrentRow(old)
            self.items.blockSignals(False)
            if not self.resolve():
                return
            self.snapshot()
            self.items.blockSignals(True)
            self.items.setCurrentRow(i)
            self.items.blockSignals(False)
        self._moving = True
        try:
            self.select(i)
            self.sensor.setText(self.s["kind"])
            self.caption.setToolTip(self.caption.text())
            self.point.setText("滚轮缩放  ·  拖动平移")
            self.update_legend()
            spectral = self.s["kind"] not in ("RGB", "分类")
            self.retry.setVisible(spectral)
            self.steps[2].setEnabled(spectral)
            self.steps[4].setEnabled(spectral)
            self.mineral.setEnabled(spectral)
            self.only.setVisible(spectral)
            self.out_kind.setCurrentIndex(int(self.only.isChecked() or not spectral))
            self.out_kind.setEnabled(spectral)
            self.mode.setCurrentIndex(0)
            self.switch(
                0
                if not spectral and self.pages.currentIndex() in (2, 4)
                else self.pages.currentIndex()
            )
            self.restore_view()
        finally:
            self._moving = False
            self.baseline()

    def go(self, i):
        if not self.s or self.job or not self.steps[i].isEnabled():
            return
        for j, b in enumerate(self.steps):
            b.setChecked(j == self.pages.currentIndex())
        if self._focus:
            self.focus_view()
        if self.pages.currentIndex() == i:
            return
        if self.resolve():
            self.switch(i)

    def switch(self, n):
        if self._focus:
            self.focus_view()
        old = self.pages.currentIndex()
        self.pages.setCurrentIndex(n)
        for j, b in enumerate(self.steps):
            b.setChecked(j == n)
        if not self.s:
            return
        if n != old:
            self.mode.setCurrentIndex(0)
        for i in (2, 3):
            self.mode.model().item(i).setEnabled(n == 1)
        if n == 0:
            self.layer.setCurrentIndex(0)
        if n == 1:
            self.layer.setCurrentIndex(1)
        if (
            n == 3
            and self.data
            and self.layer.currentIndex() not in (3, 4, 5, 6, 7, 8, 9)
        ):
            self.layer.setCurrentIndex(3)
        self.set_plot(n in (2, 3))
        if n == 3 and self.s["kind"] in ("RGB", "分类"):
            self.metrics.setText("仅有底图或分类，不能推断独立矿物响应。")
        self.notes[0].setText("原始数据只读。未核孔深须保留依据。")
        self.notes[1].setText("核对岩心两侧、标签、槽序和浅深方向。")
        self.notes[2].setText("缺波段或参考谱的矿物会标为未执行。")
        self.notes[3].setText("先核对岩面和可评区，再调整阈值。")
        self.primary[3].setEnabled(self.s["kind"] not in ("RGB", "分类"))
        self.primary[2].setEnabled(bool(self.base))
        self.primary[1].setEnabled(bool(self.base))
        if n == 4:
            self.scope_info()
        if n == 5:
            self.out_kind.setCurrentIndex(
                int(self.only.isChecked() or self.s["kind"] in ("RGB", "分类"))
            )
            self.delivery_info()
        if n != old and n != 3:
            self.set_resource(0)

    def workspace(self, active):
        self.work.setCurrentIndex(0 if active else 1)
        if not active:
            self._baseline = None
            self.only.setChecked(False)
            self.last_folder.hide()
            self.scope.setCurrentIndex(0)
            self.welcome_text.setText(
                "当前空工程：" + self.path.stem + "。请选择影像。"
                if self.path
                else "整理岩心、试填矿物，或继续上次的复核。"
            )
            self.start_btn.setText(
                "   导入影像，开始填图" if self.path else "   新建矿物填图"
            )

    def update_scope(self, i):
        for w in (self.scope, self.out_scope):
            w.blockSignals(True)
            w.setCurrentIndex(i)
            w.blockSignals(False)
        if self.pages.currentIndex() == 4:
            self.scope_info()
        elif self.pages.currentIndex() == 5:
            self.delivery_info()

    def scope_info(self, *args):
        if not self.s or self.pages.currentIndex() != 4:
            return
        self.batch_rows.clear()
        ls = self.selection()
        root = store(self.path)
        self._scope_ok = False
        self.batch_state.setText("检查所选范围")
        self.primary[4].setEnabled(False)
        self.notes[4].setText("正在核对几何、判据与结果版本…")
        if len(ls) > 12:
            self.start_job(
                lambda progress, stop: self.scan_batch(ls, root, progress, stop),
                self.show_batch,
            )
        else:
            self.show_batch(self.scan_batch(ls, root))

    def scan_batch(self, ls, root, progress=lambda *args: None, stop=lambda: False):
        from .project import Stopped

        done = ready = 0
        missing = set()
        samples = set()
        states = []
        approved = False
        for i, a in enumerate(ls):
            if stop():
                raise Stopped()
            if i % 5 == 0:
                progress(i / len(ls), f"检查计算范围  {i + 1} / {len(ls)}")
            try:
                ok = a["confirmed"] == geometry_key(a)
                computed = ok and check_result(root, run_key(self.p, a))
                done += int(computed)
                ready += int(ok)
                if computed:
                    samples.add(a["kind"])
                missing.add(a["kind"])
                state = "需核岩面" if not ok else "已完成" if computed else "待计算"
            except (OSError, ValueError, KeyError) as exc:
                state = "缺资料 · " + str(exc)
            states.append(state)
        if self.p["approved"]:
            try:
                approved = self.p["approved"] == scope_key(self.p, ls)
            except (ValueError, OSError, KeyError):
                pass
        return ls, states, done, ready, missing, samples, approved

    def show_batch(self, scan):
        ls, states, done, ready, missing, samples, self._scope_ok = scan
        for a, state in zip(ls, states):
            item = QListWidgetItem(f"{a['hole']}    {a['kind']}    {state}\n{depth(a)}")
            item.setData(Qt.ItemDataRole.UserRole, a["id"])
            item.setToolTip(a.get("error") or state)
            self.batch_rows.addItem(item)
        self.overview.setText(
            f"{len(ls)} 窗    /    {len({a['hole'] for a in ls})} 孔    /    {len(self.p['targets'])} 种目标\n岩面已核 {ready} 窗    ·    本版完成 {done} 窗\n共同移位 {self.p['shift']:+g} 带    ·    {self.tier.currentText()}档"
        )
        todo = missing - samples
        blocked = not (ready == len(ls) and not todo) or bool(missing & {"RGB", "分类"})
        finished = self._scope_ok and done == len(ls)
        self.batch_state.setText(
            "本批已完成"
            if finished
            else "已确认范围与判据"
            if self._scope_ok
            else "待确认范围与判据"
        )
        msg = (
            "请改用同镜头范围，排除非光谱资料。"
            if missing & {"RGB", "分类"}
            else f"还有 {len(ls) - ready} 窗需先检查岩面与排列。"
            if ready != len(ls)
            else "请先试填：" + "、".join(sorted(todo))
            if todo
            else "结果齐备，可进入交付。"
            if finished
            else "安全停止后可从已完成窗口继续。"
            if self._scope_ok
            else "确认后将按当前判据处理所选范围。"
        )
        self.notes[4].setText(msg)
        self.primary[4].setText(
            "检查交付内容"
            if finished
            else "开始批量计算 / 续算"
            if self._scope_ok
            else "确认判据与范围  ·  B"
        )
        self.primary[4].setEnabled(not blocked)
        self._finished = finished
        self.status.setText(
            f"范围检查完成   ·   {len(ls)} 窗   ·   {done} 窗已有本版结果"
        )

    def batch_action(self):
        if self._finished:
            self.switch(5)
        elif self._scope_ok:
            self.run_all()
        else:
            self.approve_b()

    def jump_issue(self, item):
        key = item.data(Qt.ItemDataRole.UserRole)
        i = next(j for j, s in enumerate(self.p["scenes"]) if s["id"] == key)
        self.filter.clear()
        self.pages.setCurrentIndex(1)
        self.items.setCurrentRow(i)
        self.switch(
            1
            if not self.s["confirmed"] or self._view_geometry != self.s["confirmed"]
            else 3
        )

    def delivery_info(self, *args):
        if not self.s or self.pages.currentIndex() != 5:
            return
        only = bool(self.out_kind.currentIndex())
        ls = self.selection()
        self.recolor.setVisible(not only)
        self.out_summary.setText(
            f"{len({s['hole'] for s in ls})} 孔  ·  {len(ls)} 窗\n含估深或待核 {sum(s['depth'] != '已核' for s in ls)} 窗\n"
            + (
                "仅整理岩心，不计算矿物"
                if only
                else f"{len(self.p['targets'])} 种目标  ·  同版结果"
            )
        )
        self.delivery_list.setText(
            "原箱、箱内单柱与整孔单柱\n底图与位置索引"
            + ("" if only else "\n矿物分类、独立响应与可评价区\n图文浏览、统计与报告")
        )
        from .export import validate_scope

        msg = "输出至新目录，不覆盖旧成果。"
        valid = False
        try:
            validate_scope(self.p, ls, only)
            if not only and not all(
                check_result(store(self.path), run_key(self.p, s)) for s in ls
            ):
                raise ValueError("请先在批算中完成所选范围。")
            valid = True
        except (OSError, ValueError, KeyError) as exc:
            msg = str(exc)
        self.primary[5].setEnabled(valid)
        self.notes[5].setText(msg)
        self.primary[5].setText("生成岩心底图与单柱" if only else "生成并核验全套成果")

    def open_delivery(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.delivery_path)))

    def snapshot(self):
        if not self.s or not self.base:
            return
        p = self.view.mapToScene(self.view.viewport().rect().center())
        self._views[self.s["id"]] = dict(
            geometry=self._view_geometry,
            selected=self.selected,
            rect=self.rect,
            layer=self.layer.currentIndex(),
            key=self.mineral.currentData(),
            dual=self.dual.isChecked(),
            wipe=self.wipe.isChecked(),
            position=self.view.wipe,
            version=self.version.currentData(),
            auto=self.view.auto,
            scale=self.view.transform().m11(),
            center=[p.x(), p.y()],
            plot=self.plot_button.isChecked(),
            focus=self.focus.isChecked(),
            opacity=self.opacity.value(),
        )

    def persist(self):
        if not self.path or not self.s:
            return
        try:
            self.snapshot()
            atomic(
                store(self.path) / "view-61.json",
                dict(
                    active=self.s["id"],
                    page=self.pages.currentIndex(),
                    scope=self.scope.currentIndex(),
                    only=self.only.isChecked(),
                    views=self._views,
                ),
            )
        except (ValueError, OSError) as exc:
            self.status.setText("视图未保存 · " + str(exc))

    def session(self, path):
        try:
            cfg = read(store(path) / "view-61.json")
            if isinstance(cfg, dict) and isinstance(cfg.get("views"), dict):
                return cfg
        except (OSError, ValueError):
            pass
        return {}

    def restore_view(self):
        if not self.base:
            return
        try:
            self._view_geometry = geometry_key(self.s)
        except (OSError, ValueError, KeyError):
            self._view_geometry = None
            return
        state = self._views.get(self.s["id"])

        if (
            not isinstance(state, dict)
            or not self._view_geometry
            or state.get("geometry") != self._view_geometry
        ):
            return
        try:
            x = self.mineral.findData(state.get("key"))
            if x >= 0:
                self.mineral.setCurrentIndex(x)
            if self._resuming:
                ver = self.version.findData(state.get("version"))
                if ver > 0:
                    self.version.setCurrentIndex(ver)
                    self.old_version(ver)
                self.opacity.setValue(int(state.get("opacity", 78)))
                self.focus.setChecked(bool(state.get("focus")))
                self.set_plot(bool(state.get("plot")))
                layer = state.get("layer", 0)
                if isinstance(layer, int) and 0 <= layer < 10 and layer != 6:
                    self.layer.setCurrentIndex(layer)
                self.dual.setChecked(bool(state.get("dual")))
                self.view.wipe = min(
                    0.985, max(0.015, float(state.get("position", 0.5)))
                )
                self.wipe.setChecked(bool(state.get("wipe")))
            w = self.s["w"]
            h = self.s["y1"] - self.s["y0"]
            rect = state.get("rect")
            pt = state.get("selected")
            if (
                pt
                and len(pt) == 2
                and all(type(z) is int for z in pt)
                and 0 <= pt[0] < w
                and 0 <= pt[1] < h
            ):
                self.selected = tuple(pt)
            elif (
                rect
                and len(rect) == 4
                and all(type(z) is int for z in rect)
                and 0 <= rect[0] < rect[2] <= w
                and 0 <= rect[1] < rect[3] <= h
            ):
                self.rect = tuple(rect)
            if self.selected or self.rect:
                self.read_spectrum()
                self.explain_selected()
                self.draw()
            if (
                not state.get("auto", True)
                and self.layer.currentIndex() == state.get("layer")
                and self.dual.isChecked() == state.get("dual")
            ):
                scale = float(state["scale"])
                cx, cy = map(float, state["center"])
                if 0.002 <= scale <= 64:
                    self.view.resetTransform()
                    self.view.auto = False
                    self.view.scale(scale, scale)
                    self.view.centerOn(cx, cy)
                    QTimer.singleShot(
                        0,
                        self,
                        lambda: (
                            self.view.centerOn(cx, cy)
                            if not self.view.auto
                            and self.s
                            and self._views.get(self.s["id"]) is state
                            else None
                        ),
                    )
        except (ValueError, KeyError, TypeError, OSError, OverflowError):
            self.status.setText("无法恢复上次视野，已保留工程数据。")
