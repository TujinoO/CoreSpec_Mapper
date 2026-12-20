"""Regression contracts for the independent desktop workbench."""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from corespec_mapper.envi import EnviDataset, write_envi
from corespec_mapper.studio import project as pr, workflow as wf
from corespec_mapper.studio.demo import make_demo
from corespec_mapper.studio.export import publish, validate_scope
from corespec_mapper.studio.registration import affine, project
from corespec_mapper.studio.engine import models, decide, import_library, templates
from corespec_mapper.studio.diagnostics import blend, stripe_report, sweep


def image(tmp_path):
    p = tmp_path / "test.png"
    a = np.random.default_rng(100).integers(0, 255, (28, 19, 3), dtype="u1")
    Image.fromarray(a).save(p)
    return pr.inspect(p), a


@pytest.mark.parametrize("rtl", [False, True])
def test_column_inverse_with_padding_and_turns(tmp_path, rtl):
    s, a = image(tmp_path)
    s.update(cuts=[3, 13], rtl=rtl, reverse=[2, 3], y0=4, y1=23)
    col = pr.column(a[4:23], s, 15)
    hits = []
    for y, x in np.ndindex(col.shape[:2]):
        loc = pr.locate(s, x, y, 15)
        if loc is None:
            assert not col[y, x].any()
        else:
            i, j = loc
            np.testing.assert_array_equal(col[y, x], a[j, i])
            hits.append(loc)
    assert len(set(hits)) == 19 * 19 == len(hits)
    assert pr.locate(s, 0, len(col)) is None


def test_control_and_sparse_envi_rgb(tmp_path):
    s, a = image(tmp_path)
    _, hdr = write_envi(np.moveaxis(a, 2, 0), tmp_path / "rgb.dat")
    s.update(
        companion=str(hdr), registration=[[0, 0, 0, 0], [10, 0, 10, 0], [0, 10, 0, 10]]
    )
    rgb, ok = project(s)
    np.testing.assert_array_equal(rgb[ok], a[ok])
    assert ok[5:20, 3:12].all()
    with pytest.raises(ValueError):
        affine([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]])
    s.update(registration=[[0, 0, 100, 0], [10, 0, 110, 0], [0, 10, 100, 10]])
    with pytest.raises(ValueError):
        project(s)


def test_external_mask_and_edits(tmp_path):
    s, a = image(tmp_path)
    path = tmp_path / "v.npy"
    np.save(path, np.ones((28, 19)))
    s.update(mask=str(path), patches=[[3, 5, 8, 9, False], [4, 6, 5, 8, True]], bad=[0])
    v = pr.preview(s)[1]
    assert not v[:, 0].any() and v[6, 4] and not v[5, 3]
    np.save(path, np.ones((18, 28)))
    with pytest.raises(ValueError):
        pr.preview(s)


def test_dn_and_ref(tmp_path):
    def save(name, value, offset=0):
        return str(
            write_envi(
                np.full((15, 6, 8), value, "f4"),
                tmp_path / (name + ".dat"),
                metadata={
                    "wavelength": (np.linspace(950, 2450, 15) + offset).tolist(),
                    "wavelength units": "Nanometers",
                },
            )[1]
        )

    s = pr.inspect(save("RAW", 40))
    s.update(dark=save("dark", 10), white=save("white", 110))
    with EnviDataset(s["path"]) as d:
        out = pr.read_block(s, d, 1, 4, pr.calibration(s, d))
        np.testing.assert_allclose(out, 0.3)
        s["white"] = save("bad", 120, 10)
        with pytest.raises(ValueError):
            pr.calibration(s, d)
        s.update(unit="REF", factor=100)
        np.testing.assert_allclose(pr.read_block(s, d, 1, 4), 0.4)


def test_geometry_blocks_and_duplicate(tmp_path):
    s, _ = image(tmp_path)
    s["confirmed"] = pr.geometry_key(s)
    p = pr.new_project()
    with pytest.raises(ValueError, match="重复"):
        validate_scope(p, [s, s], True)
    s["bad"] = [2]
    with pytest.raises(ValueError, match="确认"):
        validate_scope(p, [s], True)
    s.update(depth="已核", end=30)
    with pytest.raises(ValueError):
        pr.validate(s)


def test_same_hole_separate_sensors(tmp_path):
    s, a = image(tmp_path)
    s.update(start=2, end=5)
    s["confirmed"] = pr.geometry_key(s)
    p = pr.new_project()
    p2 = tmp_path / "second.png"
    Image.fromarray(a).save(p2)
    t = pr.inspect(p2)
    t.update(hole=s["hole"], start=4, end=6)
    t["confirmed"] = pr.geometry_key(t)
    with pytest.raises(ValueError, match="倒序"):
        validate_scope(p, [s, t], True)
    t.update(kind="相机2")
    t["confirmed"] = pr.geometry_key(t)
    folder = Path(publish(tmp_path / "a.csm6", p, [s, t], tmp_path, True))
    assert len(list((folder / "03_钻孔单柱排列版").glob("*/底图.dat"))) == 2


def test_stability_removes_both_counts():
    assert wf.stability(
        [
            dict(hole="A", name="A1", M=8, E=10),
            dict(hole="A", name="A2", M=1, E=10),
            dict(hole="B", name="B1", M=2, E=10),
        ]
    ) == [11 / 30, "A1", 3 / 20, "A", 0.2]
    assert wf.stability([dict(hole="A", name="A1", M=0, E=0)])[0] is None


def test_source_isolation_and_unknown_species(tmp_path):
    s, _ = image(tmp_path)
    s.update(holdout=True)
    p = pr.new_project()
    p.update(targets=["pyrite", "hematite"], scenes=[s])
    w = np.linspace(1000, 2490, 204)
    r = dict(
        origin=s["path"],
        hole=s["hole"],
        key="pyrite",
        w=w,
        r=np.ones(len(w)),
        name="leak",
    )
    p["references"] = [r]
    assert not any(is_project for _, _, is_project in templates(p, s, "pyrite", w))
    with pytest.raises(ValueError, match="留出孔"):
        wf.model_key(p, s)
    bank, miss = models(p, s, w)
    assert not bank and len(miss) == 2


def test_csv_aliases_and_duplicate_wavelength(tmp_path):
    path = tmp_path / "谱.csv"
    path.write_text(
        "nm,方解石,那铁闪石\n" + "".join(f"{i},0.1,0.2\n" for i in range(400, 900, 5)),
        encoding="utf8",
    )
    assert [r["key"] for r in import_library(path, "calcite")] == [
        "calcite",
        "riebeckite",
    ]
    with path.open("a") as f:
        f.write("895,0.2,0.2\n")
    with pytest.raises(ValueError):
        import_library(path, "calcite")


def test_no_connection_across_lanes(tmp_path):
    s, _ = image(tmp_path)
    s["cuts"] = [8]
    p = pr.new_project()
    p["area"] = 4
    angle = np.full((28, 19), np.nan)
    angle[6, 6:10] = 0
    m, _ = decide(
        p, s, "calcite", [angle, np.ones_like(angle), np.ones_like(angle) * 10], angle
    )
    assert not m.any()
    s["cuts"] = []
    assert (
        decide(
            p,
            s,
            "calcite",
            [angle, np.ones_like(angle), np.ones_like(angle) * 10],
            angle,
        )[0].sum()
        == 4
    )


def test_stripe_and_mix():
    x = np.array([0.5, 0.4, 0.35, 0.5])
    y = x[::-1]
    w, e = blend(x * 0.7 + y * 0.3, x, y)
    assert w == pytest.approx(0.3) and e < 1e-10
    with pytest.raises(ValueError):
        blend(x, x, x)
    a = np.zeros((48, 40), bool)
    a[:, 22] = True
    assert stripe_report(np.ones_like(a), a) == [(22, 48, 48, 1)]


def test_full_workflow_stop_resume_export_and_invalidation(tmp_path):
    path = make_demo(tmp_path / "demo")
    p = pr.load_project(path)
    ss = p["scenes"]
    s = ss[0]
    root = wf.store(path)
    p["targets"] += ["hematite"]
    for item in ss:
        item["confirmed"] = pr.geometry_key(item)
    with pytest.raises(ValueError):
        wf.batch(path, p, ss)
    p["approved"] = wf.scope_key(p, ss)
    res = wf.batch(path, p, ss, stop=lambda: bool(s["results"]))
    assert res["stopped"] and len(res["done"]) == 1
    res = wf.batch(path, p, ss)
    assert len(res["done"]) == 2 and not res["errors"] and len(s["results"]) == 1
    key = res["done"][0]
    d = wf.result(root, key)
    assert "hematite" in d["meta"]["miss"] and "hematite" not in d["masks"]
    for k, m in d["masks"].items():
        assert (
            not (m & ~d["eligible"][k]).any() and not (d["eligible"][k] & ~d["v"]).any()
        )
    assert np.array_equal(
        np.logical_or.reduce(list(d["masks"].values())), d["labels"] > 0
    )
    assert "通过" in sweep(s, p, "calcite", (12, 30, 26, 53), d["v"], None)
    p["colors"]["calcite"] = "52bc33"
    assert wf.run_key(p, s) == key
    folder = Path(publish(path, p, ss, tmp_path))
    manifest = pr.read(folder / "交付清单.json")
    assert all(pr.sha(folder / f) == value for f, value in manifest["hashes"].items())
    assert len(list(folder.glob("04*/*/*/*.hdr"))) == 8
    with EnviDataset(next(folder.glob("01*/*/*/矿物分类.hdr"))) as ds:
        assert ds.info.metadata["class lookup"][3:6] == [82, 188, 51]
        assert ds.info.metadata["class names"][1] == "方解石"
    from docx import Document

    assert Document(folder / "技术说明.docx").tables
    rows = pr.table(folder / "分矿物统计.csv")
    assert all(not r["M/E"] for r in rows if r["矿物"] == "赤铁矿")
    assert (folder / "图文浏览.html").read_text("utf8").count("data:image/png") > 0
    model = wf.model_key(p, s)
    p["area"] += 3
    assert wf.run_key(p, s) != key and wf.model_key(p, s) == model
    with pytest.raises(ValueError):
        publish(path, p, ss, tmp_path)
    assert not wf.batch(path, p, [s], trial=True)["errors"]
    assert len(s["results"]) == 2
    p["area"] -= 3
    assert wf.run_key(p, s) == key
    with (root / key / "layers.npz").open("ab") as f:
        f.write(b"x")
    assert not wf.check_result(root, key, True)
    assert wf.batch(path, p, ss)["errors"]


def test_delivery_verifier(tmp_path):
    from corespec_mapper.studio.export import verify_delivery

    path = tmp_path / "x.txt"
    path.write_text("test")
    pr.atomic(tmp_path / "交付清单.json", {"hashes": {"x.txt": pr.sha(path)}})
    assert verify_delivery(tmp_path) == 1
    path.write_text("other")
    with pytest.raises(ValueError, match="不符"):
        verify_delivery(tmp_path)
    pr.atomic(tmp_path / "交付清单.json", {"hashes": {"../x.txt": "fake"}})
    with pytest.raises(ValueError, match="外部"):
        verify_delivery(tmp_path)


def test_explicit_legacy_background(tmp_path):
    label = np.array([[0, 1], [1, 2]], "u1")
    _, hdr = write_envi(
        label,
        tmp_path / "old.dat",
        class_names=["zero", "one", "two"],
        class_lookup=[0, 0, 0, 2, 3, 4, 5, 6, 7],
    )
    s = pr.inspect(hdr)
    s["background"] = 2
    rgb, v, idx, _ = pr.preview(s)
    assert idx[1, 1] == 2 and not v[1, 1] and not rgb[1, 1].any()
    s["background"] = 0
    rgb, v, idx, _ = pr.preview(s)
    assert v[1, 1] and list(rgb[1, 1]) == [5, 6, 7]


def test_native_archive_identity(tmp_path):
    from corespec_mapper.studio.archive import audit21

    root = tmp_path / "原网格逐窗"
    folder = root / "A"
    folder.mkdir(parents=True)
    v = np.ones((3, 320), "u1")
    m = np.zeros((9, 3, 320), "u1")
    m[5, 2, 0:5] = 1
    old = v.copy()
    old[2] = 0
    np.savez(
        folder / "001.npz",
        slot=v,
        m=np.packbits(m, axis=-1),
        v0=np.packbits(old, axis=-1),
        old=old,
    )
    report = audit21(root)
    assert report["peak"]["新增域地开石"] == 5 and report["unmatched"] == ["A/001"]
    assert report["summary"]["去最大窗"]["保留域每百万地开石"] is None


def test_local_surface(tmp_path):
    from corespec_mapper.studio.surface_model import local_surface

    s, _ = image(tmp_path)
    s.update(cuts=[9], bad=[3])
    bright = np.zeros((28, 19))
    bright[:, 2:7] = 0.2
    bright[:, 11:17] = 0.3
    out = local_surface(s, bright)
    assert out[:, 5].all() and not out[:, 3].any() and not out[:, 9].any()


def test_paired_rate_large_crossproducts_on_windows():
    from corespec_mapper.studio.archive import paired_metrics

    rows = [
        dict(counts=[[[595565], [1924573]], [[1022], [834661]]]),
        dict(counts=[[[1], [10]], [[0], [0]]]),
    ]
    stats = paired_metrics(rows, ["白云石"])["白云石"]
    assert stats["pairs"] == stats["higher"] == 1
    assert stats["rates"] == pytest.approx([595565 / 1924573, 1022 / 834661])


def test_separated_windows_are_not_smoothed_together():
    from corespec_mapper.studio.engine import smooth_bands

    a = np.array([[1.0, 1.0, 1.0, 10.0, 10.0, 10.0]])
    np.testing.assert_allclose(smooth_bands(a, np.array([0, 1, 2, 50, 51, 52])), a)
