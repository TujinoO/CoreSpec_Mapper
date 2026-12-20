"""Non-overwriting CLI services for reusable stripe cleanup and detector models."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import hashlib
import json

import numpy as np

from .envi import EnviDataset, resolve_envi_paths, write_envi
from .stripe_refinement import (
    METHOD_ID, MINERAL_IDS, clean_binary_candidates, clean_classification,
    combine_detector_biases, compete_candidates, estimate_detector_bias,
    marl_candidate, mineral_settings,
)

SPATIAL_KEYS = ("x start", "y start", "pixel size", "map info", "coordinate system string", "projection info", "geo points", "rpc info", "spatial ref info")


def _save(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _load(path: str | Path) -> tuple[dict[str, Any], Path]:
    p = Path(path).resolve()
    config = json.loads(p.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("stripe recipe schema_version must be 1")
    return config, p


def _path(root: Path, value: str) -> Path:
    p = Path(value)
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def _mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), bool)
    with EnviDataset(path) as ds:
        if ds.info.bands != 1:
            raise ValueError("use a single-band foreground mask")
        return ds.read_rows(0, ds.info.lines)[..., 0] > 0


def run_stripe_refinement(config_path: str | Path, output: str | Path) -> dict[str, Any]:
    config, recipe = _load(config_path)
    root, dest = recipe.parent, Path(output).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    inputs = config["inputs"]
    mode = config.get("mode", "classification")
    class_minerals = {int(k): str(v).lower() for k, v in config["class_minerals"].items()}
    background, unclassified = int(config.get("background_code", 0)), int(config.get("unclassified_code", 9))
    if not class_minerals or not 0 <= background <= 255 or not 0 <= unclassified <= 255 or background in class_minerals or unclassified in class_minerals or any(cid < 1 or cid > 255 for cid in class_minerals):
        raise ValueError("mineral codes must be 1..255 and distinct from background/unclassified")
    raw_fit, class_ids = None, None
    eligibility_inputs: list[Path] = []
    if mode == "evidence":
        state_path = _path(root, inputs["state"])
        evidence_path = _path(root, inputs["evidence"])
        with np.load(state_path, allow_pickle=False) as state:
            mask = state["mask"].astype(bool)
            excluded = state["label_risk"].astype(bool) if "label_risk" in state else np.zeros_like(mask)
        with np.load(evidence_path, allow_pickle=False) as evidence:
            candidates = evidence["candidates"].astype(bool)
            scores = evidence["common_fit"]
            raw_fit = evidence["raw_fit"]
        class_ids = [int(cid) for cid in config.get("candidate_class_ids", range(1, len(candidates) + 1))]
        for cid, value in config.get("eligibility_masks", {}).items():
            path = _path(root, value)
            guard = _mask(path)
            if guard.shape != mask.shape:
                raise ValueError("eligibility mask shape differs from foreground")
            candidates[class_ids.index(int(cid))] &= guard
            eligibility_inputs.append(path)
        allowed = mask & ~excluded
        labels = compete_candidates(candidates, scores, class_ids, allowed, background=background, unclassified=unclassified, **config.get("competition", {}))
        labels[mask & ~allowed] = unclassified
        active_ids = set(class_ids)
        # An empty candidate plane may be retained for the later marl code.
        if config.get("marl", {}).get("enabled", False):
            marl_id = int(config["marl"].get("class_id", 6))
            if marl_id in class_ids and candidates[class_ids.index(marl_id)].any():
                raise ValueError("marl is a coexistence candidate, not a spectral candidate")
            active_ids.discard(marl_id)
        mineral_map = {cid: name for cid, name in class_minerals.items() if cid in active_ids}
        input_paths = [state_path, evidence_path] + eligibility_inputs
    elif mode == "classification":
        label_path = _path(root, inputs["classification"])
        with EnviDataset(label_path) as ds:
            if ds.info.bands != 1:
                raise ValueError("classification must have one band")
            values = ds.read_rows(0, ds.info.lines)[..., 0]
            if not np.all(np.isfinite(values)) or np.any(values != values.astype("u1")):
                raise ValueError("classification must contain uint8 category codes")
            labels = values.astype("u1")
        mask_path = _path(root, inputs["foreground_mask"])
        mask = _mask(mask_path)
        excluded_path = _path(root, inputs["excluded_mask"]) if inputs.get("excluded_mask") else None
        excluded = _mask(excluded_path) if excluded_path else np.zeros_like(mask)
        allowed = mask & ~excluded
        mineral_map = class_minerals
        input_paths = [label_path, mask_path] + ([excluded_path] if excluded_path else [])
        if np.any(np.isin(labels, list(mineral_map)) & ~allowed):
            raise ValueError("classification contains mineral pixels outside the allowed foreground")
    else:
        raise ValueError("mode must be classification or evidence")
    if mask.ndim != 2 or labels.shape != mask.shape or excluded.shape != mask.shape:
        raise ValueError("all spatial arrays must share the original SWIR 2D shape")
    source_path = _path(root, inputs["source_swir"])
    with EnviDataset(source_path) as source:
        if labels.shape != (source.info.lines, source.info.samples):
            raise ValueError("classification dimensions differ from original SWIR")
        spatial = {k: source.info.metadata[k] for k in SPATIAL_KEYS if k in source.info.metadata}
    if mode == "classification":
        with EnviDataset(_path(root, inputs["classification"])) as original:
            for key, value in spatial.items():
                if key in original.info.metadata and original.info.metadata[key] != value:
                    raise ValueError(f"classification and source SWIR spatial field differs: {key}")
    unknown = set(np.unique(labels)) - set(class_minerals) - {background, unclassified}
    if unknown:
        raise ValueError(f"unmapped classification codes: {unknown}")
    before = labels.copy()
    labels, reasons, records = clean_classification(labels, allowed, mineral_map, own_fit=raw_fit, fit_class_ids=class_ids,
        overrides=config.get("spatial"), per_mineral=config.get("per_mineral"), unclassified=unclassified)
    marl = dict(config.get("marl", {}))
    if marl.pop("enabled", False):
        if mode != "evidence":
            raise ValueError("marl generation requires evidence mode")
        cid = int(marl.pop("class_id", 6))
        if class_minerals.get(cid) != "marl":
            raise ValueError("marl class_id must map to marl")
        a = marl_candidate(labels, allowed, unclassified=unclassified, **marl)
        settings = mineral_settings("marl", {**config.get("spatial", {}), **config.get("per_mineral", {}).get("marl", {})})
        clean, reason, report = clean_binary_candidates(a, allowed, settings=settings, own_fit=np.ones(mask.shape, "f4"))
        labels[clean] = cid
        before[a] = cid
        reasons[a & ~clean] = reason[a & ~clean]
        records[str(cid)] = {"mineral": "marl", "lithology_candidate_only": True, "coexistence": marl, "postprocessing": report}
    labels[~mask] = background
    labels[mask & excluded] = unclassified
    if mode == "evidence":
        for i, cid in enumerate(class_ids):
            if class_minerals.get(cid) != "marl" and np.any((labels == cid) & ~candidates[i]):
                raise AssertionError("a final mineral lacks its own spectral candidate")
    names = config.get("class_names")
    palette = config.get("class_lookup")
    if names is None and mode == "classification":
        with EnviDataset(_path(root, inputs["classification"])) as original:
            names = original.info.metadata.get("class names")
            palette = palette if palette is not None else original.info.metadata.get("class lookup")
    if names is None:
        names = [class_minerals.get(cid, "Background" if cid == background else "Unclassified" if cid == unclassified else f"Unused {cid}") for cid in range(max(max(class_minerals), unclassified, background) + 1)]
    if len(names) <= int(labels.max()):
        raise ValueError("class_names do not cover all category codes")
    dest.mkdir(parents=True, exist_ok=False)
    write_envi(labels, dest / "mineral_classes.dat", class_names=names, class_lookup=palette, metadata={**spatial, "data ignore value": background, "stripe refinement method": METHOD_ID}, description="Mineral candidates after directional stripe refinement")
    write_envi(reasons, dest / "removal_reason.dat", metadata=spatial, description="0 retained; 2 branch; 3 tall narrow; 4 small component; 5 residual needle")
    np.savez_compressed(dest / "refinement_state.npz", labels=labels, before_morphology=before, mask=mask, label_risk=excluded, removal_reason=reasons)
    with EnviDataset(dest / "mineral_classes.dat") as check:
        if not np.array_equal(check.read_rows(0, check.info.lines)[..., 0], labels):
            raise AssertionError("ENVI reload differs from final labels")
    _save(dest / "recipe.resolved.json", config)
    _, source_header = resolve_envi_paths(source_path)
    report = {"method": METHOD_ID, "mode": mode, "source_swir": str(source_path), "source_header_sha256": _hash(source_header),
        "recipe_sha256": _hash(recipe), "inputs": [{"path": str(p), "sha256": _hash(p)} for p in input_paths],
        "shape": list(labels.shape), "classes": records, "original_grid_unchanged": True, "ENVI_reload_pixel_exact": True,
        "no_refill_after_cleanup": True, "mineral_accuracy_verified": False}
    _save(dest / "stripe_report.json", report)
    return report


def run_detector_calibration(config_path: str | Path, output: str | Path) -> dict[str, Any]:
    config, recipe = _load(config_path)
    root, dest = recipe.parent, Path(output).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    if not config.get("sensor_id") or config.get("input_is_smoothed") is not True:
        raise ValueError("declare sensor_id and input_is_smoothed=true; use once-SG-smoothed input")
    estimates, sources = [], []
    seen: set[Path] = set()
    for scene in config["scenes"]:
        image = _path(root, scene["image"])
        if image in seen:
            raise ValueError("duplicate scene paths cannot supply independent detector votes")
        seen.add(image)
        mask_path = _path(root, scene["foreground_mask"])
        mask = _mask(mask_path)
        if scene.get("excluded_mask"):
            mask &= ~_mask(_path(root, scene["excluded_mask"]))
        with EnviDataset(image) as ds:
            estimates.append(estimate_detector_bias(ds, mask, **config.get("estimation", {})))
        _, header = resolve_envi_paths(image)
        sources.append({"image": str(image), "header_sha256": _hash(header), "foreground_mask": str(mask_path), "foreground_mask_sha256": _hash(mask_path)})
    model = combine_detector_biases(estimates, **config.get("shared", {}))
    dest.mkdir(parents=True, exist_ok=False)
    for i, estimate in enumerate(estimates):
        np.savez_compressed(dest / f"scene_{i + 1:02d}_detector_bias.npz", **estimate)
    np.savez_compressed(dest / "shared_detector_model.npz", **model)
    report = {"method": METHOD_ID, "sensor_id": config["sensor_id"], "sources": sources, "recipe": config,
        "active_detector_band_cells": int(model["active"].sum()), "model_sha256": _hash(dest / "shared_detector_model.npz"),
        "same_columns_and_wavelengths_required": True, "no_spatial_resampling": True}
    _save(dest / "detector_report.json", report)
    return report
