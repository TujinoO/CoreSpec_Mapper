"""Exercise real Qt actions and packaged resources, in a new folder only."""

from pathlib import Path
import sys, time, traceback
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from .app import Studio
from .project import atomic, load_project
from .demo import make_demo
from .surface_model import segment
from .export import publish, verify_delivery
from . import VERSION
from .design import UI_VERSION


def run(dest):
    root = Path(dest).resolve()
    root.mkdir(parents=True, exist_ok=False)
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    errors = []
    sys.excepthook = lambda t, v, tb: errors.append(
        "".join(traceback.format_exception(t, v, tb))
    )

    def wait():
        while win.job is not None:
            app.processEvents()
            time.sleep(0.015)
        app.processEvents()
        if errors:
            raise RuntimeError(str(errors))

    try:
        win = Studio()
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        win.show()
        app.processEvents()
        win.grab().save(str(root / "home.png"))
        win.confirm = lambda *args: True
        win.notify = win.details = lambda *args: errors.append(str(args))
        path = make_demo(root / "demo")
        win.open_project(path)
        for i in range(2):
            win.items.setCurrentRow(i)
            win.steps[1].click()
            win.primary[1].click()
        win.primary[2].click()
        wait()
        win.dual.setChecked(True)
        win.pick(272, 65)
        win.focus.setChecked(True)
        if win.selected != (24, 65) or not win.spec:
            raise RuntimeError("Comparison lookup failed")
        if not Path(__file__).with_name("guide.md").is_file():
            raise RuntimeError("Missing help")
        app.processEvents()
        win.grab().save(str(root / "review.png"))
        win.wipe.click()
        if win.paired or win.view.clip is None:
            raise RuntimeError("Curtain did not activate")
        win.primary[3].click()
        win.scope.setCurrentIndex(2)
        win.primary[4].click()
        win.primary[4].click()
        wait()
        if not all(s["results"] for s in load_project(path)["scenes"]):
            raise RuntimeError("Missing results")
        win.primary[4].click()
        if win.pages.currentIndex() != 5 or not win.primary[5].isEnabled():
            raise RuntimeError("Delivery not available")
        mask = segment(win.base[0])
        folder = publish(path, win.p, win.p["scenes"], root)
        verified = verify_delivery(folder)
        win.close()
        reopened = Studio(path)
        app.processEvents()
        if (
            reopened.data is None
            or reopened.selected != (24, 65)
            or reopened.pages.currentIndex() != 5
        ):
            raise RuntimeError("Project restore failed")
        reopened.close()
        app.processEvents()
        if errors:
            raise RuntimeError(str(errors))
        atomic(
            root / "passed.json",
            dict(
                version=VERSION,
                ui=UI_VERSION,
                project=str(path),
                export=folder,
                windows=2,
                verified=verified,
                model_shape=list(mask.shape),
            ),
        )
        return 0
    except Exception:
        (root / "failure.txt").write_text(
            traceback.format_exc() + str(errors), encoding="utf8"
        )
        return 1
