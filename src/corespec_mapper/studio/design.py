"""Shared visual language and reusable controls for the offline workbench."""

import math
from PySide6.QtCore import Qt, QSize, QPointF
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QPainterPath,
    QLinearGradient,
    QPolygonF,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QStyledItemDelegate,
    QStyle,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QFrame,
    QVBoxLayout,
    QHBoxLayout,
    QMenu,
    QFormLayout,
)

UI_VERSION = "6.1 Preview 1"
STYLE = """
QWidget {font:13px "Microsoft YaHei UI";color:#19243b;}
QMainWindow,QDialog,QFrame#shell,QFrame#back {background:#f3f5f9;}
QFrame#paper,QScrollArea,QStackedWidget,QFrame#white,QFrame#dock {background:white;border:0;}
QFrame#dock {border-top:1px solid #e2e7ef;}
QFrame#top {background:white;border-bottom:1px solid #e2e7ef;}
QFrame#rail {background:#182238;}
QFrame#rail QLabel{color:#99aacb;}
QFrame#rail QToolButton {background:transparent;color:#c6d1e5;border:0;border-radius:9px;font:12px "Microsoft YaHei UI";padding:6px;}
QFrame#rail QToolButton:hover {background:#263653;color:white;}
QFrame#rail QToolButton:checked {background:#345cec;color:white;font-weight:600;}
QFrame#rail QToolButton:disabled {color:#8390a5;}
QFrame#strip {background:#f0f3f8;border-radius:8px;}
QFrame#line {background:#e2e7ef;}
QFrame#tool {background:#202735;} QFrame#tool QLabel{color:#c3cfe1;font-size:12px;}
QLabel {background:transparent;border:none;}
QLabel#brand {font:700 19px "Segoe UI";letter-spacing:-0.5px;}
QLabel#hero {font:700 34px "Microsoft YaHei UI";letter-spacing:1px;}
QLabel#intro {font-size:15px;color:#61708a;}
QLabel#title {font-weight:700;font-size:19px;}
QLabel#caption {font-weight:600;font-size:16px;}
QLabel#head {font-weight:600;font-size:14px;}
QLabel#tip {background:#f3f6fc;color:#405374;border-radius:8px;padding:12px;}
QLabel#muted,QLabel#fine {color:#61708a;font-size:12px;}
QLabel#blue {color:#315dec;font-weight:600;font-size:12px;}
QLabel#amber {color:#935919;background:#fff6e7;padding:10px;border-radius:6px;font-size:12px;}
QLabel#badge {color:#254fbf;background:#edf2ff;border-radius:5px;padding:4px 7px;font:600 12px "Segoe UI";}
QLabel#positive{color:#167355;font-size:12px;}
QPushButton,QToolButton {background:white;border:1px solid #dce2ed;border-radius:6px;min-height:30px;padding:0 9px;font-weight:500;}
QPushButton:hover,QToolButton:hover {background:#f1f5ff;border-color:#c3d1fa;color:#234fc8;}
QPushButton:focus,QToolButton:focus {border-color:#7799ff;}
QPushButton#primary {background:#315dec;color:white;border:none;font-weight:600;min-height:40px;border-radius:8px;}
QPushButton#primary:hover {background:#224bce;} QPushButton#primary:pressed{background:#1739aa;}
QPushButton#flat,QPushButton#link,QPushButton#section,QPushButton#tab,QPushButton#dark {background:transparent;border:1px solid transparent;padding:0 6px;}
QPushButton#link {color:#315dec;} QPushButton#dark {color:#dae3f4;min-height:26px;font-size:12px;}
QPushButton#flat:hover,QPushButton#section:hover,QPushButton#link:hover,QPushButton#flat:checked {background:#ecf1ff;color:#315dec;}
QPushButton#dark:hover,QPushButton#dark:checked{background:#43506a;color:white;}
QPushButton#section {text-align:left;font-weight:600;min-height:34px;}
QPushButton#tab {font-size:12px;color:#61708a;min-height:27px;}
QPushButton#tab:checked{color:#234fc8;background:#fff;font-weight:600;}
QPushButton#choice {text-align:left;min-height:56px;padding:0 18px;font-size:15px;font-weight:600;border-radius:10px;}
QPushButton#choice:hover{background:#f6f8ff;border-color:#6688f2;}
QPushButton:disabled,QPushButton#primary:disabled,QComboBox:disabled {background:#edf0f6;color:#8c9ab0;border-color:transparent;}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit,QTextBrowser {background:#fff;border:1px solid #dce2ed;border-radius:6px;min-height:29px;padding:0 7px;selection-background-color:#315dec;}
QSpinBox::up-button,QSpinBox::down-button,QDoubleSpinBox::up-button,QDoubleSpinBox::down-button {background:transparent;border:none;width:21px;}
QComboBox {padding-right:5px;} QComboBox::drop-down{border:0;width:20px;}
QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus {border-color:#527cff;}
QCheckBox {spacing:6px;min-height:23px;} QCheckBox:disabled {color:#95a0b2;}
QListWidget {background:white;border:0;outline:0;}
QListWidget::item{border:0;border-radius:7px;padding:9px 6px;margin:1px 0;color:#31415d;}
QListWidget::item:hover {background:#f3f5fb;}
QListWidget::item:selected{background:#eaf0ff;color:#244dbe;}
QMenu,QComboBox QAbstractItemView {background:white;border:1px solid #e1e7f0;selection-background-color:#ebf1ff;selection-color:#2147bc;padding:5px;outline:0;}
QMenu::item {padding:8px 24px 8px 12px;border-radius:5px;} QMenu::item:selected {background:#ebf1ff;}
QPushButton::menu-indicator{width:0;}
QSplitter::handle {background:#e2e7ef;}QSplitter::handle:hover {background:#92aaf4;}
QSlider::groove:horizontal {height:4px;background:#dfe5ee;border-radius:2px;}
QSlider::sub-page:horizontal {background:#5479ec;border-radius:2px;}
QSlider::handle:horizontal {background:white;width:11px;border:2px solid #4265db;margin:-5px 0;border-radius:7px;}
QProgressBar {height:5px;max-height:5px;border:0;border-radius:2px;background:#e1e7f2;}
QProgressBar::chunk{background:#315dec;border-radius:2px;}
QScrollBar:vertical {width:9px;background:transparent;} QScrollBar:horizontal {height:9px;background:transparent;}
QScrollBar::handle {background:#bfcbdd;border-radius:4px;min-height:22px;min-width:22px;}
QScrollBar::add-line,QScrollBar::sub-line{height:0;width:0;}QScrollBar::add-page,QScrollBar::sub-page{background:transparent;}
QToolTip {background:#19243b;color:white;border:0;padding:5px;}
"""
PATHS = {
    "logo": "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "files": "M3 5h7l2 3h9v12H3z M6 12h12 M6 16h8",
    "mask": "M3 9V4h5 M16 4h5v5 M21 15v5h-5 M8 20H3v-5 M7 8h3v8H7z M14 8h3v8h-3z",
    "gem": "M3 9l5-6h8l5 6-9 12z M3 9h18 M8 3l-1 6 5 12 5-12-1-6 M7 9l5-6 5 6",
    "probe": "M2 12h4l3-8 5 16 3-8h5",
    "queue": "M3 5l2 2 3-4 M11 6h10 M3 12l2 2 3-4 M11 13h10 M4 20h2 M11 20h10",
    "export": "M12 3v12 M7 10l5 5 5-5 M3 15v5h18v-5",
    "book": "M12 6Q8 3 3 4v15q5-1 9 2 4-3 9-2V4q-5-1-9 2v15",
    "add": "M12 4v16 M4 12h16",
    "save": "M4 3h13l4 4v14H3V3z M7 3v7h9V3 M7 21v-7h10v7",
    "expand": "M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6",
    "side": "M3 4h18v16H3z M9 4v16",
    "down": "M5 9l7 7 7-7",
    "next": "M9 5l7 7-7 7",
    "left": "M15 5l-7 7 7 7",
    "up": "M5 15l7-7 7 7",
    "more": "M5 12h.1 M12 12h.1 M19 12h.1",
    "zoom": "M20 20l-5-5 M17 10a7 7 0 1 1-14 0a7 7 0 1 1 14 0 M7 10h6 M10 7v6",
    "fit": "M3 9V4h5 M16 4h5v5 M21 15v5h-5 M8 20H3v-5 M7 8h10v8H7z",
    "compare": "M3 4h7v16H3z M14 4h7v16h-7z",
    "pin": "M12 2v5 M12 17v5 M2 12h5 M17 12h5 M19 12a7 7 0 1 1-14 0a7 7 0 1 1 14 0",
    "box": "M3 8V3h5 M11 3h2 M16 3h5v5 M21 11v2 M21 16v5h-5 M13 21h-2 M8 21H3v-5 M3 13v-2",
    "close": "M6 6l12 12 M18 6L6 18",
    "column": "M4 4h4v16H4z M10 4h4v16h-4z M16 4h4v16h-4z",
    "open": "M3 19V5h7l2 3h8v3 M3 19l3-8h16l-3 8z",
    "play": "M6 4l13 8-13 8z",
    "check": "M4 13l5 5L20 6",
    "undo": "M8 4L3 9l5 5 M3 9h11a6 6 0 0 1 0 12h-3",
    "home": "M3 11l9-8 9 8 M5 9v12h5v-7h4v7h5V9",
}


def icon(key, color="#526584", size=20):
    path = PATHS[key]
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{path}" fill="none" stroke="{color}" stroke-width="{3.6 if key == "more" else 1.8}" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.GlobalColor.transparent)
    paint = QPainter(pix)
    QSvgRenderer(svg.encode()).render(paint)
    paint.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def tool(key, tip, fn, text="", role="flat", color="#526584"):
    b = button(text, fn, role)
    b.setIcon(icon(key, color))
    b.setIconSize(QSize(17, 17))
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    if not text:
        b.setFixedWidth(32)
    return b


def menu(text, items, key="more"):
    b = tool(key, text or "更多操作", lambda: None, text)
    m = QMenu(b)
    for title, fn in items:
        m.addAction(title).triggered.connect(lambda _, f=fn: f())
    b.setMenu(m)
    return b


def heading(text, role="head"):
    w = label(text, role)
    w.setWordWrap(False)
    return w


def divider(layout):
    line = QFrame()
    line.setObjectName("line")
    line.setFixedHeight(1)
    layout.addWidget(line)


def form(l, *fields):
    f = QFormLayout()
    f.setVerticalSpacing(9)
    f.setHorizontalSpacing(12)
    f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    for title, w in fields:
        f.addRow(title, w)
    l.addLayout(f)


def section(l, title, opened=False):
    divider(l)
    group, gl = box(space=9)
    b = button(title, lambda: None, "section")
    b.setCheckable(True)

    def change(on):
        group.setVisible(on)
        b.setIcon(icon("down" if on else "next"))

    b.toggled.connect(change)
    b.setChecked(opened)
    change(opened)
    l.addWidget(b)
    l.addWidget(group)
    return gl


def tabs(names, fn):
    w, l = box(True, 3, 3, "strip")
    btns = []

    def select(i):
        for j, b in enumerate(btns):
            b.setChecked(j == i)
        fn(i)

    for i, n in enumerate(names):
        b = button(n, lambda i=i: select(i), "tab")
        b.setCheckable(True)
        b.setChecked(not i)
        btns.append(b)
        l.addWidget(b, 1)
    return w, select


class Strata(QWidget):
    """Procedural topographic field and cutaway; illustration, never a sample."""

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0, QColor("#e9efff"))
        g.setColorAt(1, QColor("#cddafa"))
        p.fillRect(self.rect(), g)
        p.translate(w * 0.5, h * 0.49)
        k = min(w / 600, h / 733)
        p.scale(k, k)
        p.setPen(QPen(QColor(99, 133, 210, 63), 0.85))
        for i in range(76):
            line = QPainterPath()
            for a in range(0, 362, 2):
                t = math.radians(a)
                r = (80 + 9 * i) * (
                    1
                    + 0.09 * math.cos(3 * t + 0.012 * i)
                    + 0.055 * math.sin(5 * t + 0.033 * i)
                    + 0.022 * math.sin(9 * t)
                )
                x = r * 1.15 * math.cos(t) + 65
                y = r * 0.94 * math.sin(t) - 62
                if a:
                    line.lineTo(x, y)
                else:
                    line.moveTo(x, y)
            p.drawPath(line)
        p.setPen(Qt.PenStyle.NoPen)

        def poly(points, c):
            p.setBrush(QColor(c))
            p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))

        def point(x, y, z):
            return (x - y, 0.48 * (x + y) + z - 18)

        def elev(x, y):
            return (
                -94
                - 28 * math.sin(0.026 * x + 0.015 * y)
                - 11 * math.sin(0.041 * y - 0.023 * x)
                - 5 * math.cos(0.07 * x + 0.05 * y)
            )

        a = 111
        poly([(0, 256), (238, 142), (0, 29), (-238, 142)], "#bbcbee")
        levels = [
            0,
            6,
            14,
            17,
            26,
            54,
            58,
            66,
            87,
            93,
            95,
            121,
            139,
            145,
            165,
            177,
            209,
        ]
        colors = [
            "#122b68",
            "#486adc",
            "#fff4db",
            "#f1b367",
            "#f9cd91",
            "#fff4db",
            "#f6b374",
            "#f4e3c9",
            "#7898f7",
            "#f9f9fe",
            "#577bec",
            "#3354b3",
            "#a7bbff",
            "#6e91f4",
            "#e7eeff",
            "#243e89",
        ]
        for side in (0, 1):

            def edge(u, z):
                x, y = (a, u) if side else (u, a)
                return point(
                    x,
                    y,
                    elev(x, y) * (1 - z / 209)
                    + z * 0.56
                    + math.sin(u * 0.04 + z * 0.04) * min(z, 209 - z) * 0.08,
                )

            for j, c in enumerate(colors):
                pts = [edge(u, levels[j]) for u in range(-a, a + 1, 2)] + [
                    edge(u, levels[j + 1]) for u in range(a, -a - 1, -2)
                ]
                poly(pts, QColor(c).darker(118 if side else 100))
        for y in range(-a, a, 2):
            pts = [point(x, y, elev(x, y)) for x in range(-a, a + 1, 2)] + [
                point(x, y + 2, elev(x, y + 2) + 1) for x in range(a, -a - 1, -2)
            ]
            poly(pts, QColor("#3c64dd").lighter(int(105 + 14 * math.sin(y * 0.039))))
        for j in range(2):
            p.setPen(
                QPen(QColor(219, 236, 255, 156 if not j else 66), 1 if not j else 0.75)
            )
            for u in range(-a, a + 1, 6):
                pts = [(x, u) if j else (u, x) for x in range(-a, a + 1, 2)]
                p.drawPolyline(
                    QPolygonF([QPointF(*point(x, y, elev(x, y))) for x, y in pts])
                )
        p.end()


def label(text, role="muted"):
    w = QLabel(text)
    w.setObjectName(role)
    w.setWordWrap(True)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return w


def button(text, fn, role=""):
    b = QPushButton(text)
    b.setObjectName(role)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(lambda checked=False: fn())
    return b


def combo(items):
    w = Choice()
    w.addItems(items)
    w.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    w.setMinimumContentsLength(4)
    return w


def spin(lo, hi, val, dec=0):
    w = DecimalInput() if dec else CountInput()
    if dec:
        w.setDecimals(dec)
        w.setSingleStep(0.01 if dec >= 2 else 0.1)
    w.setRange(lo, hi)
    w.setValue(val)
    return w


def box(horizontal=False, pad=0, space=8, name="white"):
    w = QFrame()
    w.setObjectName(name)
    l = QHBoxLayout(w) if horizontal else QVBoxLayout(w)
    l.setSpacing(space)
    l.setContentsMargins(pad, pad, pad, pad)
    return w, l


def row(*widgets):
    w, l = box(True, space=6)
    for c in widgets:
        if c is None:
            l.addStretch()
        elif isinstance(c, str):
            l.addWidget(QLabel(c))
        else:
            l.addWidget(c)
    return w


class Choice(QComboBox):
    """Never let scrolling a long form silently change a parameter."""

    def wheelEvent(self, event):
        event.ignore()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#72809b"), 1.55))
        x = self.width() - 15
        y = self.height() // 2
        p.drawPolyline(
            QPolygonF([QPointF(x - 4, y - 2), QPointF(x, y + 2), QPointF(x + 4, y - 2)])
        )
        p.end()


class Nudge:
    def wheelEvent(self, e):
        e.ignore()

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#72809b"), 1.25))
        x = self.width() - 11
        for y, sign in [(self.height() * 0.32, 1), (self.height() * 0.68, -1)]:
            p.drawPolyline(
                QPolygonF(
                    [
                        QPointF(x - 3, y + sign),
                        QPointF(x, y - 2 * sign),
                        QPointF(x + 3, y + sign),
                    ]
                )
            )
        p.end()


class CountInput(Nudge, QSpinBox):
    pass


class DecimalInput(Nudge, QDoubleSpinBox):
    pass


class ResourceRow(QStyledItemDelegate):
    """Align rates and source status without creating a widget per scan."""

    def sizeHint(self, option, index):
        return QSize(140, 37 if index.data(Qt.ItemDataRole.DecorationRole) else 60)

    def paint(self, p, opt, index):
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = opt.rect.adjusted(0, 1, 0, -1)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        if selected or opt.state & QStyle.StateFlag.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#eaf0ff" if selected else "#f5f7fc"))
            p.drawRoundedRect(r, 7, 7)
        r.adjust(10, 0, -10, 0)
        text = index.data()
        swatch = index.data(Qt.ItemDataRole.DecorationRole)
        f = opt.font
        f.setPixelSize(13)
        p.setFont(f)
        main = QColor("#244dbe" if selected else "#253453")
        minor = QColor("#5370bb" if selected else "#61708a")
        align = Qt.AlignmentFlag.AlignVCenter
        if swatch:
            title, rate = text.rsplit("    ", 1)
            swatch.paint(p, r.left(), r.center().y() - 6, 12, 12)
            p.setPen(main)
            p.drawText(
                r.adjusted(20, 0, 0, 0), align | Qt.AlignmentFlag.AlignLeft, title
            )
            p.setPen(minor)
            p.drawText(r, align | Qt.AlignmentFlag.AlignRight, rate)
        else:
            top, sub = text.split("\n", 1)
            title, sensor, status = top.rsplit("   ", 2)
            f.setBold(True)
            p.setFont(f)
            p.setPen(main)
            p.drawText(
                r.adjusted(0, 0, -85, -19),
                align | Qt.AlignmentFlag.AlignLeft,
                p.fontMetrics().elidedText(
                    title, Qt.TextElideMode.ElideRight, r.width() - 85
                ),
            )
            f.setBold(False)
            f.setPixelSize(12)
            p.setFont(f)
            p.setPen(QColor("#a95a1d") if status in ("异常", "待核面") else minor)
            p.drawText(
                r.adjusted(0, 0, 0, -19),
                align | Qt.AlignmentFlag.AlignRight,
                sensor + " · " + status,
            )
            p.setPen(minor)
            p.drawText(
                r.adjusted(0, 20, 0, 0),
                align | Qt.AlignmentFlag.AlignLeft,
                p.fontMetrics().elidedText(sub, Qt.TextElideMode.ElideRight, r.width()),
            )
        p.restore()
