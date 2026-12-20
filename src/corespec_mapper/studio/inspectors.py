"""Task inspectors. Each task owns a scroll area and a fixed action footer."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLineEdit,
    QCheckBox,
    QGridLayout,
    QScrollArea,
    QStackedWidget,
    QListWidget,
)
from .design import (
    label,
    heading,
    button,
    combo,
    spin,
    box,
    row,
    form,
    section,
    divider,
    tool,
)
from .engine import RULES

TASKS = [
    ("files", "资料", "资料与孔深"),
    ("mask", "岩面", "岩面与排列"),
    ("gem", "选矿", "矿物与判据"),
    ("probe", "复核", "原位复核"),
    ("queue", "批算", "批量计算"),
    ("export", "交付", "成果交付"),
]
SCOPES = ["当前窗口", "同一钻孔", "全部窗口", "同孔同镜头", "全部同镜头"]


class Inspectors:
    def inspectors(self):
        self.pages = QStackedWidget()
        self.pages.setMinimumWidth(315)
        self.pages.setMaximumWidth(490)
        self.primary = []
        self.notes = []
        self.scrolls = []
        for i, create in enumerate(
            (
                self.files_panel,
                self.surface_panel,
                self.rules_panel,
                self.review_panel,
                self.batch_panel,
                self.export_panel,
            )
        ):
            dock, d = box(space=0)
            top, t = box(True, name="top")
            t.setContentsMargins(18, 15, 18, 15)
            t.addWidget(heading(TASKS[i][2], "title"))
            t.addStretch()
            t.addWidget(heading(f"0{i + 1} / 06", "fine"))
            d.addWidget(top)
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            inner, l = box(pad=17, space=11)
            sc.setWidget(inner)
            d.addWidget(sc, 1)
            self.scrolls.append(sc)
            footer, fl = box(pad=15, space=8, name="dock")
            note = label("")
            self.notes.append(note)
            fl.addWidget(note)
            title, fn = create(l)
            l.addStretch()
            b = button(title, fn, "primary")
            fl.addWidget(b)
            self.primary.append(b)
            d.addWidget(footer)
            self.pages.addWidget(dock)
        self.files_fields = [
            self.hole,
            self.start,
            self.end,
            self.depth_type,
            self.note,
            self.hold,
            self.y0,
            self.y1,
            self.factor,
            self.unit,
        ]
        self.geo_fields = [self.cuts, self.reverse, self.bad, self.cutoff, self.rtl]
        self.rules_fields = [
            self.tier,
            self.area,
            self.shift,
            self.vein,
            *self.check.values(),
        ]
        for w in self.files_fields + self.geo_fields + self.rules_fields:
            sig = (
                w.toggled
                if isinstance(w, QCheckBox)
                else w.textChanged
                if isinstance(w, QLineEdit)
                else w.currentIndexChanged
                if hasattr(w, "currentIndexChanged")
                else w.valueChanged
            )
            sig.connect(self.changed)

    def files_panel(self, l):
        self.file_info = label("", "tip")
        l.addWidget(self.file_info)
        self.hole = QLineEdit()
        self.start = QLineEdit()
        self.end = QLineEdit()
        self.depth_type = combo(["待核", "头文件待核", "台账待核", "估深", "已核"])
        self.note = QLineEdit()
        self.note.setPlaceholderText("岩性、复扫或缺口说明")
        self.hold = QCheckBox("留出验证，不作为端元来源")
        self.y0 = spin(0, 99999999, 0)
        self.y1 = spin(1, 99999999, 1)
        for w in (self.y0, self.y1):
            w.setMinimumWidth(76)
            w.setSizePolicy(w.sizePolicy().Policy.Ignored, w.sizePolicy().Policy.Fixed)
        self.factor = spin(0.0001, 1e9, 1, 4)
        self.factor.setMinimumWidth(120)
        self.factor.setSizePolicy(
            self.factor.sizePolicy().Policy.Ignored,
            self.factor.sizePolicy().Policy.Fixed,
        )
        self.unit = combo(["待核", "REF", "DN", "RGB", "分类"])
        l.addWidget(heading("钻孔位置"))
        form(
            l,
            ("钻孔号", self.hole),
            ("孔深 m", row(self.start, "–", self.end)),
            ("依据", self.depth_type),
            ("备注", self.note),
        )
        l.addWidget(self.hold)
        self.codes = button("核对旧分类图背景码", self.guard(self.class_code))
        l.addWidget(self.codes)
        g = section(l, "信号与原始行范围", True)
        form(
            g,
            ("信号类型", self.unit),
            ("反射率除数", self.factor),
            ("行 [起, 止)", row(self.y0, self.y1)),
        )
        g.addWidget(
            row(
                button("黑白参考", self.guard(self.dark_white)),
                button("自动分箱", self.guard(self.split_auto)),
            )
        )
        self.logs_label = label("")
        l.addWidget(self.logs_label)
        l.addWidget(
            row(
                button("导入编录", self.guard(self.logs)),
                button("更换源目录", self.guard(self.relink)),
            )
        )
        return "应用资料，检查岩面", self.apply_files

    def surface_panel(self, l):
        self.surface_info = label("", "tip")
        l.addWidget(self.surface_info)
        l.addWidget(heading("槽位与方向"))
        self.cuts = QLineEdit()
        self.cuts.setPlaceholderText("隔板列号，如 48,96,144")
        self.reverse = QLineEdit()
        self.reverse.setPlaceholderText("从左起，如 2,4")
        self.rtl = QCheckBox("从右侧槽开始排列")
        self.bad = QLineEdit()
        self.bad.setPlaceholderText("零基列号，用逗号分隔")
        self.cutoff = spin(0, 100000, 0, 4)
        form(l, ("隔板列", self.cuts), ("翻转槽号", self.reverse))
        l.addWidget(self.rtl)
        l.addWidget(label("轮廓图上 Shift + 单击增删隔板，应用后生效。"))
        l.addWidget(
            row(
                button("建议隔板", self.auto_lanes),
                button("蛇形翻转", self.snake),
                button("看单柱", self.preview_column),
            )
        )
        divider(l)
        l.addWidget(heading("岩面修正"))
        l.addWidget(
            row(
                button("补入岩面", lambda: self.edit_mode(2)),
                button("剔除背景", lambda: self.edit_mode(3)),
                tool("undo", "撤销上次框改", self.guard(self.undo), "撤销"),
            )
        )
        l.addWidget(
            row(
                button("同位配准", self.guard(self.register)),
                button("载入掩膜", self.guard(self.mask_file)),
            )
        )
        g = section(l, "自动提取与坏列")
        form(g, ("屏蔽坏列", self.bad), ("亮度下限", self.cutoff))
        g.addWidget(label("0 为自适应。外部掩膜优先于亮度。恢复自动会清空框改。"))
        g.addWidget(
            row(
                button("RGB 模型 V2", self.guard(self.model_mask)),
                button("分槽自适应 · 试验", self.guard(self.adaptive)),
            )
        )
        g.addWidget(button("恢复自动前景", self.guard(self.reset_mask)))
        l.addWidget(button("应用并更新轮廓", self.apply_surface))
        l.addWidget(button("批量检查岩面与排列", self.guard(self.bulk_a)))
        self.only = QCheckBox("仅整理单柱，确认后直接去交付")
        l.addWidget(self.only)
        return "确认岩面与排列  ·  A", self.approve_a

    def rules_panel(self, l):
        self.preset = combo(
            [
                "选择任务模板…",
                "碳酸盐与矽卡岩",
                "黏土与云母",
                "天堂十五目标",
                "铁染与对手",
                "牦牛坪六矿 · 需项目谱",
                "清空选择",
            ]
        )
        self.preset.activated.connect(self.set_preset)
        l.addWidget(self.preset)
        self.find_target = QLineEdit()
        self.find_target.setPlaceholderText("查找矿物")
        self.target_count = heading("", "blue")
        l.addWidget(row(self.find_target, self.target_count))
        self.chosen = QCheckBox("只看已选")
        l.addWidget(self.chosen)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        self.check = {}
        l.addLayout(grid)

        def filter_targets(*args):
            count = 0
            for key, c in self.check.items():
                show = (
                    not self.chosen.isChecked() or c.isChecked()
                ) and self.find_target.text().strip().lower() in (
                    c.text() + key
                ).lower()
                c.setVisible(show)
                if show:
                    grid.addWidget(c, count // 3, count % 3)
                    count += 1
            self.target_count.setText(
                f"已选 {sum(c.isChecked() for c in self.check.values())} 种"
            )

        for k, (name, *_) in RULES.items():
            c = QCheckBox(name)
            c.setStyleSheet("font-size:12px;")
            self.check[k] = c
            c.toggled.connect(filter_targets)
            c.setToolTip(name + " / " + k)
        self.find_target.textChanged.connect(filter_targets)
        self.chosen.toggled.connect(filter_targets)
        filter_targets()
        self.shift = spin(-6, 6, 0, 1)
        self.area = spin(1, 99999, 5)
        self.tier = combo(["严格", "建议", "探索"])
        self.vein = QCheckBox("双侧围岩与沿脉辅助（试验）")
        divider(l)
        l.addWidget(heading("试填参数"))
        form(
            l,
            ("档位", self.tier),
            ("共同移位 / 带", self.shift),
            ("最小斑 / 点", self.area),
        )
        l.addWidget(self.vein)
        l.addWidget(
            row(button("分矿阈值", self.tune), button("保存判据", self.apply_rules))
        )
        g = section(l, "参考谱与竞争对手")
        g.addWidget(
            row(
                button("导入谱库", self.guard(self.add_library)),
                button("端元管理", self.guard(self.refs)),
            )
        )
        g.addWidget(button("检查对手与参考", self.guard(self.show_bank)))
        return "应用判据，试填当前窗", self.trial

    def review_panel(self, l):
        self.review_tabs = []
        line = row()
        for n, name in [
            (0, "原图"),
            (1, "岩面"),
            (5, "可评"),
            (4, "独立"),
            (3, "综合"),
        ]:
            b = button(name, lambda n=n: self.short_layer(n), "tab")
            b.setCheckable(True)
            self.review_tabs.append((n, b))
            line.layout().addWidget(b, 1)
        line.setObjectName("strip")
        line.layout().setSpacing(1)
        line.layout().setContentsMargins(3, 3, 3, 3)
        l.addWidget(line)
        self.version = combo([])
        self.version.activated.connect(self.old_version)
        l.addWidget(self.version)
        self.reason = label("", "evidence")
        self.reason.setStyleSheet("font-size:13px;color:#344564;")
        self.roi = label("")
        l.addWidget(self.reason)
        l.addWidget(self.roi)
        l.addWidget(
            row(
                button("记录反馈", self.feedback), button("提取实测端元", self.take_ref)
            )
        )
        divider(l)
        l.addWidget(heading("本窗响应  ·  独立 / 可评"))
        self.metrics = label("", "tip")
        l.addWidget(self.metrics)
        self.retry = row(button("调整阈值", self.tune), button("重新试填", self.trial))
        l.addWidget(self.retry)
        l.addWidget(button("与同窗另一版对照", self.compare_prev))
        g = section(l, "诊断与对照试验")
        g.addWidget(
            row(button("三档对比", self.compare), button("峰移试验", self.sweep))
        )
        g.addWidget(row(button("围岩混合", self.mix), button("检查条带", self.stripes)))
        g = section(l, "历史资料与回退")
        g.addWidget(button("恢复所看版本的判据", self.restore_recipe))
        g.addWidget(button("核对历史前景与位图", self.history_check))
        g.addWidget(button("三项目历史核账", self.archive_audit))
        return "选择批量范围", lambda: self.switch(4)

    def batch_panel(self, l):
        self.scope = combo(SCOPES)
        self.scope.currentIndexChanged.connect(self.update_scope)
        l.addWidget(heading("计算范围"))
        l.addWidget(self.scope)
        self.overview = label("", "tip")
        l.addWidget(self.overview)
        l.addWidget(label("以这里的范围为准，不受左侧列表筛选影响。"))
        self.batch_state = label("", "head")
        l.addWidget(self.batch_state)
        self.batch_rows = QListWidget()
        self.batch_rows.setMinimumHeight(145)
        self.batch_rows.setMaximumHeight(285)
        self.batch_rows.itemDoubleClicked.connect(self.jump_issue)
        l.addWidget(self.batch_rows)
        l.addWidget(
            label("双击条目回到该窗。检查普通段、反例与各镜头样板，再确认本批判据。")
        )
        l.addWidget(button("查看队列、异常与反馈", self.queue))

        return "确认判据与范围  ·  B", self.batch_action

    def export_panel(self, l):
        self.out_scope = combo(SCOPES)
        self.out_scope.currentIndexChanged.connect(self.update_scope)
        self.out_kind = combo(["矿物填图与全套成果", "只导出岩心底图与单柱"])
        self.out_kind.currentIndexChanged.connect(self.delivery_info)
        l.addWidget(heading("交付内容"))
        l.addWidget(self.out_kind)
        l.addWidget(heading("导出范围"))
        l.addWidget(self.out_scope)
        self.out_summary = label("", "tip")
        l.addWidget(self.out_summary)
        self.delivery_list = label("", "head")
        l.addWidget(self.delivery_list)
        self.recolor = button("修改当前矿物颜色", self.color)
        l.addWidget(self.recolor)
        divider(l)
        l.addWidget(heading("交付检查"))
        l.addWidget(
            label(
                "生成独立版本目录并回读验证。光谱响应是候选证据，不代表品位或矿物定种。"
            )
        )
        l.addWidget(button("复验已有交付包", self.verify_package))
        l.addWidget(button("打开工程目录", self.open_folder))
        self.last_folder = button("打开本次成果目录", self.open_delivery, "link")
        self.last_folder.hide()
        l.addWidget(self.last_folder)
        return "生成并核验成果", lambda: self.export(bool(self.out_kind.currentIndex()))
