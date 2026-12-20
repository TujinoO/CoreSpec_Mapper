"""Desktop contracts: exercise the actual task buttons with disposable projects."""

import sys
import time
import pytest

pytest.importorskip("PySide6.QtSvg")
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from PySide6.QtCore import Qt, QTimer
from corespec_mapper.studio.app import Studio
from corespec_mapper.studio.demo import make_demo
from corespec_mapper.studio.project import load_project, inspect
from corespec_mapper.studio.workflow import store
from corespec_mapper.studio.export import verify_delivery


@pytest.fixture(scope="module")
def qt():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    return app


@pytest.fixture
def desk(qt, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(
        sys,
        "excepthook",
        lambda typ, exc, tb: errors.append(
            "".join(__import__("traceback").format_exception(typ, exc, tb))
        ),
    )
    w = Studio()
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.show()
    qt.processEvents()
    assert w.work.currentIndex() == 1
    w.open_project(make_demo(tmp_path / "demo"))
    w.confirm = lambda *a: True
    w.notify = w.details = lambda *a: errors.append(a)

    def wait():
        start = time.monotonic()
        while w.job:
            assert time.monotonic() - start < 45
            qt.processEvents()
            time.sleep(0.01)
        qt.processEvents()
        assert not errors, " ".join(errors)

    w.wait = wait
    wait()
    yield w
    if w.job:
        w.stop()
        wait()
    w.resolve = lambda: True
    w.close()
    qt.processEvents()
    assert not errors, " ".join(errors)


def answer(text):
    def click():
        dlg = QApplication.activeModalWidget()
        if dlg is None:
            dlg = next(
                v
                for v in QApplication.topLevelWidgets()
                if isinstance(v, QMessageBox) and v.isVisible()
            )
        next(b for b in dlg.buttons() if b.text() == text).click()

    QTimer.singleShot(20, click)


def test_draft_choice_and_find(desk):
    w = desk
    w.note.setText("浅部复扫")
    assert w.dirty() == 0
    answer("返回编辑")
    w.step_scene(1)
    assert w.items.currentRow() == 0 and w.note.text() == "浅部复扫"
    answer("应用并继续")
    w.step_scene(1)
    assert (
        w.items.currentRow() == 1
        and load_project(w.path)["scenes"][0]["note"] == "浅部复扫"
    )
    w.steps[1].click()
    w.reverse.setText("1")
    answer("放弃修改")
    w.steps[2].click()
    assert w.pages.currentIndex() == 2 and w.dirty() is None
    w.area.setValue(12)
    w.commit()
    assert load_project(w.path)["area"] == 12
    w.filter.setText("浅部复扫")
    w.step_scene(-1)
    assert w.items.currentRow() == 0
    w.step_scene(1)
    assert w.items.currentRow() == 0
    w.filter.clear()
    w.step_scene(1)
    assert w.items.currentRow() == 1


def test_controls_and_scope(desk, monkeypatch, tmp_path):
    w = desk
    w.primary[0].click()
    assert w.pages.currentIndex() == 1
    w.primary[1].click()
    w.step_scene(1)
    w.go(1)
    w.primary[1].click()
    assert w.pages.currentIndex() == 2
    w.primary[2].click()
    w.wait()
    assert w.pages.currentIndex() == 3 and w.data
    w.dual.click()
    w.pick(w.s["w"] + 8 + 24, 65)
    assert w.selected == (24, 65)
    w.wipe.click()
    assert w.view.clip and not w.paired
    w.pick(24, 65)
    assert w.selected == (24, 65)
    w.set_resource(1)
    w.pick_mineral(w.legend.item(1))
    assert w.layer.currentIndex() == 4
    w.primary[3].click()
    w.scope.setCurrentIndex(2)
    assert w.primary[4].isEnabled()
    w.primary[4].click()
    assert w._scope_ok and not w._finished
    w.primary[4].click()
    w.wait()
    assert w._finished
    w.primary[4].click()
    assert w.pages.currentIndex() == 5 and w.out_scope.currentIndex() == 2
    w.out_scope.setCurrentIndex(0)
    assert not w.primary[5].isEnabled()
    w.out_scope.setCurrentIndex(2)
    assert w.primary[5].isEnabled()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    w.confirm = lambda title, *args: title != "导出完成"
    w.primary[5].click()
    w.wait()
    assert verify_delivery(w.delivery_path) > 20
    approved = w.p["approved"]
    w.go(0)
    w.primary[0].click()
    w.primary[1].click()
    assert w.p["approved"] == approved
    w.go(1)
    w.cutoff.setValue(0.42)
    w.apply_surface()
    assert not w.s["confirmed"] and not w.p["approved"]


def test_column_branch(desk, tmp_path, monkeypatch):
    w = desk
    w.only.setChecked(True)
    w.go(1)
    w.preview_column()
    assert w.layer.currentIndex() == 2
    w.primary[1].click()
    assert w.pages.currentIndex() == 5 and w.out_kind.currentIndex() == 1
    assert w.primary[5].isEnabled()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path)
    )
    w.confirm = lambda title, *args: title != "导出完成"
    w.primary[5].click()
    w.wait()
    assert verify_delivery(w.delivery_path) > 0 and not w.s["results"]


def test_geometry_scoped_view(desk, qt):
    w = desk
    w.go(1)
    w.wipe.click()
    w.view.wipe = 0.37
    w.mode.setCurrentIndex(1)
    w.box_selection(12, 55, 35, 78)
    w.native()
    w.wait()
    path = w.path
    w.step_scene(1)
    assert w.rect is None
    w.step_scene(-1)
    assert w.rect == (12, 55, 35, 78)
    w.close_project()
    w.open_project(path)
    w.wait()
    assert (
        w.pages.currentIndex() == 1
        and w.rect == (12, 55, 35, 78)
        and w.wipe.isChecked()
        and w.view.wipe == 0.37
    )
    assert not w.view.auto and w.view.transform().m11() == 1
    w.bad.setText("3")
    w.apply_surface()
    assert w.rect is None
    w.close_project()
    (store(path) / "view-61.json").write_text("{", encoding="utf8")
    w.open_project(path)
    assert w.pages.currentIndex() == 0 and w.rect is None


def test_layout_and_mixed_media(desk, tmp_path):
    from PIL import Image

    w = desk
    for width, height in [(1480, 930), (1366, 768), (1040, 660)]:
        w.resize(width, height)
        for i in range(6):
            w.go(i)
            w.wait()
            sc = w.scrolls[i]
            assert w.primary[i].isVisible() and w.primary[i].height() >= 39
            assert sc.widget().width() <= sc.viewport().width()
            assert w.width() == width and w.height() == height
    w.focus_view()
    assert w.left.isHidden() and w.pages.isHidden()
    w.escape()
    assert w.pages.isVisible()
    path = tmp_path / "rgb.png"
    Image.new("RGB", (240, 320), (160, 160, 160)).save(path)
    w.add([inspect(path)])
    w.wait()
    assert (
        not w.steps[2].isEnabled()
        and not w.steps[4].isEnabled()
        and not w.plot.isVisible()
    )
    w.go(5)
    assert w.out_kind.currentIndex() == 1 and not w.out_kind.isEnabled()


def test_stop_remains_accessible(desk):
    w = desk

    def job(progress, stop):
        while not stop():
            time.sleep(0.01)
        return "stopped"

    out = []
    w.start_job(job, out.append)
    assert not w.work.isEnabled() and w.cancel.isEnabled()
    w.cancel.click()
    w.wait()
    assert out == ["stopped"] and w.work.isEnabled()


def test_dividers_and_large_queue(desk):
    import copy, uuid

    w = desk
    w.go(1)
    original = w.cuts.text()
    w.pick_divider(21, 17)
    assert w.dirty() == 1 and w.cuts.text() != original
    w.pick_divider(21, 17)
    assert w.cuts.text() == original
    w.p["scenes"].extend(
        dict(copy.deepcopy(w.s), id=uuid.uuid4().hex) for _ in range(12)
    )
    w.relist(0)
    w.go(4)
    w.scope.setCurrentIndex(2)
    assert w.job is not None
    w.wait()
    assert w.batch_rows.count() == 14 and not w.primary[4].isEnabled()
    w.jump_issue(w.batch_rows.item(4))
    assert w.pages.currentIndex() == 1 and w.items.currentRow() == 4
    assert w.rate(1, 100000) == "<0.005%" and w.rate(0, 0) == "不可评"
