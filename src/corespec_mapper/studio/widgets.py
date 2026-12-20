"""Qt imaging primitives: native coordinates, drag selections and reflectance traces."""

from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QColor, QImage, QPixmap, QPainter, QPen, QPainterPath, QFont
from PySide6.QtWidgets import QGraphicsView, QGraphicsScene, QWidget
import numpy as np


class Canvas(QGraphicsView):
    dividerPicked = Signal(int, int)
    picked = Signal(int, int)
    boxed = Signal(int, int, int, int)
    moved = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.origin = None
        self.box = None
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#202735"))
        self.setFrameShape(self.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.mode = 0
        self.auto = True
        self.setMinimumSize(275, 195)
        self.pin = None
        self.wipe = 0.5
        self.clip = None
        self.drag_wipe = False

    def display(self, rgb, cuts=(), reset=False, offset=0, original=None):
        a = np.ascontiguousarray(rgb, dtype="u1")
        h, w = a.shape[:2]
        img = QImage(a.data, w, h, a.strides[0], QImage.Format.Format_RGB888).copy()
        self.drag_wipe = False
        self.origin = None
        self.clip = None
        self.scene().clear()
        self.scene().setSceneRect(0, 0, w, h)
        self.scene().addPixmap(QPixmap.fromImage(img))
        if original is not None:
            base = np.ascontiguousarray(original, dtype="u1")
            photo = QImage(
                base.data, w, h, base.strides[0], QImage.Format.Format_RGB888
            ).copy()
            self.clip = self.scene().addRect(
                0, 0, w * self.wipe, h, QPen(Qt.PenStyle.NoPen)
            )
            self.clip.setFlag(self.clip.GraphicsItemFlag.ItemClipsChildrenToShape)
            source = self.scene().addPixmap(QPixmap.fromImage(photo))
            source.setParentItem(self.clip)
        for x in cuts:
            self.scene().addLine(
                x, 0, x, h, QPen(QColor("#b8e3d8"), 0, Qt.PenStyle.DashLine)
            )
        if self.box:
            self.scene().addRect(QRectF(*self.box), QPen(QColor("#ffd16f"), 0))
        if self.pin:
            x, y = self.pin
            pen = QPen(QColor("#ffdc84"), 0)
            self.scene().addLine(x - 6, y + 0.5, x + 7, y + 0.5, pen)
            self.scene().addLine(x + 0.5, y - 6, x + 0.5, y + 7, pen)
        if offset:
            for item in list(self.scene().items()):
                if (
                    item.pos().x() == 0
                    and hasattr(item, "pen")
                    and item.pen().color() == QColor("#ffdc84")
                ):
                    twin = self.scene().addLine(item.line(), item.pen())
                    twin.setPos(offset, 0)
            if self.box:
                twin = self.scene().addRect(
                    QRectF(*self.box), QPen(QColor("#ffd16f"), 0)
                )
                twin.setPos(offset, 0)
        if reset or self.auto:
            self.fit()

    def fit(self):
        self.auto = True
        if self.scene().items():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.auto:
            self.fit()

    def wheelEvent(self, e):
        self.auto = False
        f = 1.22 if e.angleDelta().y() > 0 else 1 / 1.22
        if 0.002 < self.transform().m11() * f < 64:
            self.scale(f, f)
        e.accept()

    def drawForeground(self, p, rect):
        if self.clip is None:
            return
        x = self.sceneRect().width() * self.wipe
        h = self.sceneRect().height()
        p.save()
        p.setPen(QPen(QColor("#ffffff"), 0))
        p.drawLine(QRectF(x, 0, 0, h).topLeft(), QRectF(x, 0, 0, h).bottomRight())
        p.resetTransform()
        mid = self.mapFromScene(x, h / 2)
        mid.setY(max(18, min(self.viewport().height() - 18, mid.y())))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor("#315dec"))
        p.setPen(QPen(QColor("white"), 1.6))
        p.drawEllipse(mid, 13, 13)
        p.drawText(
            QRectF(mid.x() - 12, mid.y() - 12, 24, 24),
            Qt.AlignmentFlag.AlignCenter,
            "‹ ›",
        )
        p.restore()

    def mousePressEvent(self, e):
        if (
            e.button() == Qt.MouseButton.LeftButton
            and e.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            pt = self.mapToScene(e.position().toPoint())
            if self.sceneRect().contains(pt):
                self.dividerPicked.emit(int(pt.x()), int(pt.y()))
            return
        if self.clip is not None and e.button() == Qt.MouseButton.LeftButton:
            pt = e.position().toPoint()
            q = self.mapToScene(pt)
            if self.sceneRect().contains(q) and (
                abs(q.x() - self.wipe * self.sceneRect().width())
                * self.transform().m11()
                < 9
                or e.modifiers() & Qt.KeyboardModifier.AltModifier
            ):
                self.drag_wipe = True
                self.viewport().setCursor(Qt.CursorShape.SplitHCursor)
                return
        if e.button() == Qt.MouseButton.LeftButton:
            self.origin = e.position().toPoint()
            if self.mode:
                self.selection = self.scene().addRect(
                    QRectF(), QPen(QColor("#ffd16f"), 0)
                )
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        pt = e.position().toPoint()
        q = self.mapToScene(pt)
        if self.drag_wipe:
            self.wipe = max(0.015, min(0.985, q.x() / self.sceneRect().width()))
            self.clip.setRect(
                0, 0, self.wipe * self.sceneRect().width(), self.sceneRect().height()
            )
            self.viewport().update()
            return
        if (
            0 <= q.x() < self.sceneRect().width()
            and 0 <= q.y() < self.sceneRect().height()
        ):
            self.moved.emit(int(q.x()), int(q.y()))
        if self.origin is not None and self.mode:
            self.selection.setRect(QRectF(self.mapToScene(self.origin), q).normalized())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.drag_wipe:
            self.drag_wipe = False
            self.viewport().unsetCursor()
            return
        orig = self.origin
        self.origin = None
        pt = e.position().toPoint()
        q = self.mapToScene(pt)
        if orig is not None and self.mode:
            r = (
                QRectF(self.mapToScene(orig), q)
                .normalized()
                .intersected(self.sceneRect())
            )
            self.scene().removeItem(self.selection)
            if r.width() >= 1 and r.height() >= 1:
                self.boxed.emit(
                    int(r.left()), int(r.top()), int(r.right()), int(r.bottom())
                )
            return
        super().mouseReleaseEvent(e)
        if (
            orig is not None
            and (pt - orig).manhattanLength() < 4
            and 0 <= q.x() < self.sceneRect().width()
            and 0 <= q.y() < self.sceneRect().height()
        ):
            self.picked.emit(int(q.x()), int(q.y()))


class Trace(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(85)
        self.series = []
        self.focus = False
        self.cursor_x = None
        self.setMouseTracking(True)

    def mouseMoveEvent(self, event):
        self.cursor_x = event.position().x()
        self.update()

    def leaveEvent(self, event):
        self.cursor_x = None
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        p.setFont(QFont("Microsoft YaHei UI", 8))
        p.setPen(QColor("#61708a"))
        if not self.series:
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "点击岩面查看实测反射率  ·  框选取区域中位谱",
            )
            return
        left = 42
        top = 12
        w = self.width() - 60
        h = self.height() - 37
        series = self.series
        if self.focus and len(series) > 1:
            active = np.isfinite(series[1][1])
            if active.sum() >= 2:
                segment = slice(
                    np.flatnonzero(active)[0], np.flatnonzero(active)[-1] + 1
                )
                series = [(x[segment], v[segment], color) for x, v, color in series]
        x0, x1 = series[0][0][[0, -1]]
        scale = (
            max(
                0.05,
                max(np.nanmax(np.nan_to_num(a[1], nan=0, posinf=0)) for a in series),
            )
            * 1.06
        )
        for i in range(4):
            y = top + i * h / 3
            p.setPen(QColor("#e5eaf1"))
            p.drawLine(left, int(y), w + left, int(y))
            p.setPen(QColor("#61708a"))
            p.drawText(1, int(y) + 4, f"{scale * (1 - i / 3):.2f}")
        for j in range(5):
            p.drawText(
                int(left + w * j / 4) - 13,
                self.height() - 6,
                f"{x0 + j * (x1 - x0) / 4:.0f}",
            )
        for wave, v, color in series:
            path = QPainterPath()
            start = True
            for x, y in zip(wave, v):
                if not np.isfinite(y) or not x0 <= x <= x1:
                    start = True
                    continue
                a = left + w * (x - x0) / max(1, x1 - x0)
                b = top + h * (1 - max(0, y) / scale)
                if start:
                    path.moveTo(a, b)
                    start = False
                else:
                    path.lineTo(a, b)
            p.setPen(QPen(QColor(color), 1.7))
            p.drawPath(path)

        if self.cursor_x is not None and left <= self.cursor_x <= left + w and x1 > x0:
            wave, values, _ = series[0]
            idx = int(
                np.argmin(abs(wave - (x0 + (x1 - x0) * (self.cursor_x - left) / w)))
            )
            x = int(left + w * (wave[idx] - x0) / (x1 - x0))
            p.setPen(QPen(QColor("#8294b5"), 1, Qt.PenStyle.DashLine))
            p.drawLine(x, top, x, top + h)
            txt = f"{wave[idx]:.1f} nm  |  " + (
                f"{values[idx]:.4f}" if np.isfinite(values[idx]) else "无效"
            )
            width = p.fontMetrics().horizontalAdvance(txt) + 18
            tip = QRectF(
                x + 6 if x + width + 6 < self.width() else x - width - 6, 2, width, 24
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#273555"))
            p.drawRoundedRect(tip, 5, 5)
            p.setPen(QColor("white"))
            p.drawText(tip, Qt.AlignmentFlag.AlignCenter, txt)
