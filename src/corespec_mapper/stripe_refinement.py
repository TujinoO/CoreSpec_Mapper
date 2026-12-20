"""Reusable spectral and spatial stripe controls from the reviewed 20261105 run.

No SG smoothing or spatial resampling is performed here. Classification cleanup
only removes pixels. Spectral denoising must precede both discovery and scoring;
the original SG spectrum must separately pass its own absorption evidence gate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
from scipy import ndimage as ndi


METHOD_ID = "spectral_spatial_stripe_20261105"
MINERAL_IDS = ("calcite", "dolomite", "illite", "montmorillonite", "kaolinite", "marl", "gypsum", "anhydrite")
OWN_FIT_FLOORS = dict(zip(MINERAL_IDS, (.30, .30, .25, .10, .08, 0., .22, .18)))
NEEDLE_FIT_FLOORS = dict(zip(MINERAL_IDS, (.50, .55, .42, .25, .20, .50, .38, .32)))


@dataclass(frozen=True)
class StripeSettings:
    block_rows: int = 256
    minimum_column_foreground: int = 24
    local_radius: int = 6
    excluded_central_radius: int = 1
    minimum_local_columns: int = 3
    local_ratio: float = 1.45
    local_excess: float = .055
    minimum_repetitions: int = 3
    minimum_repeated_fraction: float = .20
    vertical_window: int = 31
    horizontal_window: int = 9
    side_window_rows: int = 5
    side_window_columns: int = 9
    excluded_side_columns: int = 3
    narrow_width: int = 3
    wide_width: int = 4
    vertical_density: float = .32
    orientation_ratio: float = 1.75
    repeated_side_support: int = 9
    continuous_vertical_length: int = 11
    weak_side_support: int = 3
    wide_vertical_density: float = .60
    wide_orientation_ratio: float = 1.45
    wide_side_support: int = 12
    component_height: int = 16
    component_width: int = 4
    component_aspect: float = 4.
    component_repeat_fraction: float = .15
    unconditional_component_height: int = 24
    minimum_component_pixels: int = 8
    needle_fit_floor: float = .50

    def __post_init__(self) -> None:
        for name in ("block_rows", "minimum_column_foreground", "minimum_local_columns", "minimum_repetitions", "minimum_component_pixels"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("vertical_window", "horizontal_window", "side_window_rows", "side_window_columns", "excluded_side_columns"):
            if getattr(self, name) < 1 or getattr(self, name) % 2 != 1:
                raise ValueError(f"{name} must be a positive odd number")
        if not 0 <= self.excluded_central_radius < self.local_radius:
            raise ValueError("local_radius must exceed excluded_central_radius")
        if self.excluded_side_columns >= self.side_window_columns:
            raise ValueError("side support must include columns outside the central exclusion")


def mineral_settings(mineral: str, overrides: Mapping[str, Any] | None = None) -> StripeSettings:
    """Resolve semantic mineral presets, independently of classification codes."""
    minimum = 4 if mineral in {"montmorillonite", "kaolinite", "anhydrite"} else 35 if mineral == "marl" else 8
    return replace(StripeSettings(minimum_component_pixels=minimum, needle_fit_floor=NEEDLE_FIT_FLOORS.get(mineral, .50)), **dict(overrides or {}))


def run_lengths(candidate: np.ndarray, axis: int = 1) -> np.ndarray:
    """Full connected run length at each pixel; int32 supports long core scans."""
    a = np.asarray(candidate, dtype=bool)
    if a.ndim != 2 or axis not in (0, 1):
        raise ValueError("run_lengths expects a 2D mask and axis 0 or 1")
    a = np.swapaxes(a, axis, 1)
    left = np.zeros(a.shape, dtype=np.int32)
    right = np.zeros_like(left)
    for x in range(a.shape[1]):
        left[:, x] = a[:, x] * (1 + (left[:, x - 1] if x else 0))
    for x in range(a.shape[1] - 1, -1, -1):
        right[:, x] = a[:, x] * (1 + (right[:, x + 1] if x < a.shape[1] - 1 else 0))
    return np.swapaxes(left + right - 1, axis, 1)


def repeated_columns(candidate: np.ndarray, valid_mask: np.ndarray, settings: StripeSettings) -> tuple[np.ndarray, dict[str, Any]]:
    a = np.asarray(candidate, dtype=bool)
    mask = np.asarray(valid_mask, dtype=bool)
    if a.ndim != 2 or mask.shape != a.shape or np.any(a & ~mask):
        raise ValueError("candidate must be a 2D subset of valid_mask")
    h, w = a.shape
    flags = np.zeros_like(a)
    votes = np.zeros(w, dtype=np.int32)
    available = np.zeros_like(votes)
    for y in range(0, h, settings.block_rows):
        end = min(y + settings.block_rows, h)
        den = mask[y:end].sum(0)
        rate = np.divide(a[y:end].sum(0), den, out=np.zeros(w), where=den >= settings.minimum_column_foreground)
        local = np.full(w, np.nan)
        for x in range(w):
            xx = np.arange(max(0, x - settings.local_radius), min(w, x + settings.local_radius + 1))
            xx = xx[(abs(xx - x) > settings.excluded_central_radius) & (den[xx] >= settings.minimum_column_foreground)]
            if len(xx) >= settings.minimum_local_columns:
                local[x] = np.median(rate[xx])
        valid = (den >= settings.minimum_column_foreground) & np.isfinite(local)
        bad = valid & (rate >= local * settings.local_ratio) & ((rate - local) >= settings.local_excess)
        votes += bad
        available += valid
        flags[y:end] = bad[None]
    repeat = (votes >= settings.minimum_repetitions) & (votes >= np.maximum(settings.minimum_repetitions, available * settings.minimum_repeated_fraction))
    return flags | repeat[None], {"repeated_columns": np.flatnonzero(repeat).tolist(), "votes": votes.tolist(), "available_blocks": available.tolist(), "block_rows": settings.block_rows}


def clean_binary_candidates(candidate: np.ndarray, valid_mask: np.ndarray, *, settings: StripeSettings | None = None,
                            own_fit: np.ndarray | None = None, winner_agreement: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Single pass on a final class, then component filtering; never refill.

    Reasons: 2 short transverse branch, 3 tall narrow component, 4 small
    component, 5 residual needle. A strong own-reference fit does not exempt
    an isolated tall component. Missing fit evidence is treated as weak.
    """
    s = settings or StripeSettings()
    a = np.asarray(candidate, dtype=bool)
    rep, report = repeated_columns(a, valid_mask, s)
    for value in (own_fit, winner_agreement):
        if value is not None and np.shape(value) != a.shape:
            raise ValueError("fit and agreement must share the candidate spatial shape")
    hr, vr = run_lengths(a, 1), run_lengths(a, 0)
    vertical = ndi.uniform_filter1d(a.astype("f4"), s.vertical_window, axis=0, mode="constant")
    horizontal = ndi.uniform_filter1d(a.astype("f4"), s.horizontal_window, axis=1, mode="constant")
    orientation = vertical / np.maximum(horizontal, 1 / s.horizontal_window)
    kernel = np.ones((s.side_window_rows, s.side_window_columns), dtype="i4")
    first = (s.side_window_columns - s.excluded_side_columns) // 2
    kernel[:, first:first + s.excluded_side_columns] = 0
    lateral = ndi.convolve(a.astype("i4"), kernel, mode="constant")
    weak = np.ones(a.shape, bool) if own_fit is None else (~np.isfinite(own_fit) | (own_fit < s.needle_fit_floor))
    if winner_agreement is not None:
        weak |= ~np.asarray(winner_agreement, bool)
    narrow = a & (hr <= s.narrow_width) & (vertical >= s.vertical_density) & (orientation >= s.orientation_ratio) & ((rep & (lateral <= s.repeated_side_support)) | (vr >= s.continuous_vertical_length) | ((lateral <= s.weak_side_support) & weak))
    narrow |= a & (hr <= s.wide_width) & (vertical >= s.wide_vertical_density) & (orientation >= s.wide_orientation_ratio) & rep & (lateral <= s.wide_side_support)
    rl, n = ndi.label(a, np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], "u1"))
    hits = np.bincount(rl[narrow], minlength=n + 1) > 0
    hits[0] = False
    reason = np.zeros(a.shape, "u1")
    reason[a & hits[rl] & (hr <= s.wide_width)] = 2
    lab, _ = ndi.label(a, np.ones((3, 3)))
    for c, box in enumerate(ndi.find_objects(lab), 1):
        if box is None:
            continue
        bh, bw = (sl.stop - sl.start for sl in box)
        if bh >= s.component_height and bw <= s.component_width and bh / max(bw, 1) >= s.component_aspect:
            seg = lab[box] == c
            if np.mean(rep[box][seg]) >= s.component_repeat_fraction or bh >= s.unconditional_component_height:
                reason[box][seg] = 3
    clean = a & (reason == 0)
    lab, _ = ndi.label(clean, np.ones((3, 3)))
    drop = np.bincount(lab.ravel()) < s.minimum_component_pixels
    drop[0] = False
    reason[clean & drop[lab]] = 4
    clean = a & (reason == 0)
    lab, _ = ndi.label(clean, np.ones((3, 3)))
    for c, box in enumerate(ndi.find_objects(lab), 1):
        if box is None:
            continue
        bh, bw = (sl.stop - sl.start for sl in box)
        if (bw == 1 and bh >= 5) or (bw <= 2 and bh >= 9):
            reason[box][lab[box] == c] = 5
    clean = a & (reason == 0)
    return clean, reason, {"input": int(a.sum()), "retained": int(clean.sum()), "removed": int((a & ~clean).sum()), "reason_counts": np.bincount(reason.ravel(), minlength=6).tolist(), "repeated": report, "settings": asdict(s), "single_pass": True, "no_pixel_insertion": True}


def shape_statistics(candidate: np.ndarray) -> dict[str, Any]:
    a = np.asarray(candidate, bool)
    needle = a & (run_lengths(a) <= 3) & (ndi.uniform_filter1d(a.astype("f4"), 31, axis=0, mode="constant") >= .35)
    lab, _ = ndi.label(a, np.ones((3, 3)))
    components = pixels = 0
    for c, box in enumerate(ndi.find_objects(lab), 1):
        if box is None:
            continue
        bh, bw = (sl.stop - sl.start for sl in box)
        if bh >= 16 and bw <= 4 and bh / max(bw, 1) >= 4:
            components += 1
            pixels += int((lab[box] == c).sum())
    columns = a.sum(0)
    baseline = ndi.median_filter(columns.astype("f4"), size=11, mode="nearest")
    return {"classified_pixels": int(a.sum()), "narrow_vertical_pixels_proxy": int(needle.sum()), "thin_tall_components": components, "thin_tall_component_pixels": pixels, "column_high_frequency_rate_proxy": float(abs(columns - baseline).sum() / max(a.sum(), 1)), "not_noise_truth_or_accuracy": True}


def transverse_spectral_filter(cube: np.ndarray, valid_mask: np.ndarray, wavelengths_nm: np.ndarray,
                               log_correction: np.ndarray | None = None, *, width: int = 5,
                               median_weight: float = .75, normalization_nm: Sequence[float] = (1500, 1750)) -> np.ndarray:
    values = np.asarray(cube, dtype="f8").copy()
    mask = np.asarray(valid_mask, bool)
    wave = np.asarray(wavelengths_nm)
    if values.ndim != 3 or values.shape[:2] != mask.shape or values.shape[2] != len(wave):
        raise ValueError("cube, mask and wavelengths must have matching dimensions")
    if width < 1 or width % 2 != 1 or not 0 <= median_weight <= 1:
        raise ValueError("width must be positive and odd; median_weight must be in [0,1]")
    norm = (wave >= normalization_nm[0]) & (wave <= normalization_nm[1])
    if not norm.any():
        raise ValueError("normalization wavelength interval is unavailable")
    if log_correction is not None:
        correction = np.asarray(log_correction)
        if correction.shape != values.shape[1:] or not np.all(np.isfinite(correction)):
            raise ValueError("log correction must match detector columns and spectral bands")
        values *= np.exp(-correction[None])
    brightness = np.maximum(np.median(values[..., norm], axis=2), 1e-8)
    shape = values / brightness[..., None]
    local = ndi.median_filter(shape, size=(1, width, 1), mode="nearest")
    use = ndi.binary_erosion(mask & np.all(np.isfinite(values), axis=2), structure=np.ones((1, width)), border_value=0)
    filtered = ((1 - median_weight) * shape + median_weight * local) * brightness[..., None]
    values[use] = filtered[use]
    return values


def own_spectrum_guard(raw_fit: np.ndarray, filtered_fit: np.ndarray, raw_depth: np.ndarray,
                       minimum_fit: float, minimum_depth: float) -> np.ndarray:
    raw_fit, filtered_fit, raw_depth = np.broadcast_arrays(raw_fit, filtered_fit, raw_depth)
    return np.isfinite(raw_fit) & np.isfinite(filtered_fit) & np.isfinite(raw_depth) & (raw_fit >= minimum_fit) & (filtered_fit >= minimum_fit) & (raw_depth >= minimum_depth)


def compete_candidates(candidates: np.ndarray, common_fit: np.ndarray, class_ids: Sequence[int], valid_mask: np.ndarray,
                       *, unclassified: int = 9, background: int = 0, near_tie: float = .025,
                       support_weight: float = .04, support_window: Sequence[int] = (3, 5)) -> np.ndarray:
    cand = np.asarray(candidates, bool) & np.asarray(valid_mask, bool)[None]
    q = np.asarray(common_fit, "f4")
    ids = np.asarray(class_ids)
    if cand.ndim != 3 or cand.shape != q.shape or cand.shape[0] != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("candidates and scores must be (classes, rows, columns), with unique class_ids")
    if unclassified in ids or background in ids or np.any(ids <= 0) or np.any(ids > 255):
        raise ValueError("class_ids must be 1..255 and distinct from background/unclassified")
    cand &= np.isfinite(q)
    scores = np.where(cand, q, -np.inf)
    hit = cand.any(0)
    labels = np.where(valid_mask, unclassified, background).astype("u1")
    labels[hit] = ids[np.argmax(scores, axis=0)[hit]]
    best = np.max(scores, axis=0)
    near = cand & (scores >= best[None] - near_tie)
    support = np.empty_like(q)
    for i in range(len(ids)):
        support[i] = ndi.uniform_filter(cand[i].astype("f4"), size=tuple(support_window), mode="constant")
    adjust = np.where(near, q + support_weight * support, -np.inf)
    tied = near.sum(0) > 1
    labels[tied] = ids[np.argmax(adjust, axis=0)[tied]]
    return labels


def clean_classification(labels: np.ndarray, valid_mask: np.ndarray, class_minerals: Mapping[int, str], *,
                         own_fit: np.ndarray | None = None, fit_class_ids: Sequence[int] | None = None,
                         overrides: Mapping[str, Any] | None = None, per_mineral: Mapping[str, Mapping[str, Any]] | None = None,
                         unclassified: int = 9) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    result = np.asarray(labels).copy()
    valid = np.asarray(valid_mask, bool)
    if result.ndim != 2 or valid.shape != result.shape:
        raise ValueError("labels and valid mask must share a 2D shape")
    reasons = np.zeros(result.shape, "u1")
    records = {}
    fit_ids = tuple(class_minerals) if fit_class_ids is None else tuple(fit_class_ids)
    fit_lookup = {cid: i for i, cid in enumerate(fit_ids)}
    if own_fit is not None and np.shape(own_fit) != (len(fit_ids), *result.shape):
        raise ValueError("own_fit must have one spatial plane per fit_class_id")
    for cid, mineral in class_minerals.items():
        a = (result == cid) & valid
        cfg = {**dict(overrides or {}), **dict((per_mineral or {}).get(mineral, {}))}
        fit = None if own_fit is None else own_fit[fit_lookup[cid]]
        clean, reason, report = clean_binary_candidates(a, valid, settings=mineral_settings(mineral, cfg), own_fit=fit)
        removed = a & ~clean
        result[removed] = unclassified
        reasons[removed] = reason[removed]
        records[str(cid)] = {"mineral": mineral, "before": shape_statistics(a), "after": shape_statistics(clean), "postprocessing": report}
    return result, reasons, records


def clean_nested_profiles(profiles: Mapping[str, np.ndarray], valid_mask: np.ndarray,
                          class_minerals: Mapping[int, str], *, overrides: Mapping[str, Any] | None = None,
                          per_mineral: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Detect once per nested profile; cascade deletions toward stricter tiers.

    Mutates only deleted pixels in the supplied profiles, using V4/V5 class 0
    for unclassified. Masked-pixel display codes are excluded by class_minerals.
    """
    order = ("conservative", "balanced", "sensitive")
    detected, records = {}, {}
    for policy in order:
        labels = profiles[policy]
        clean, _, stats = clean_classification(labels, valid_mask, class_minerals, overrides=overrides, per_mineral=per_mineral, unclassified=0)
        detected[policy] = labels != clean
        records[policy] = {"classes": stats, "detected_pixels": int(detected[policy].sum()), "single_pass": True}
    inherited = np.zeros_like(valid_mask, dtype=bool)
    applied = {}
    for policy in reversed(order):
        inherited |= detected[policy]
        applied[policy] = inherited & np.isin(profiles[policy], tuple(class_minerals))
        profiles[policy][applied[policy]] = 0
        records[policy]["applied_pixels"] = int(applied[policy].sum())
        records[policy]["inherited_pixels"] = int((applied[policy] & ~detected[policy]).sum())
    return applied, records


def marl_candidate(labels: np.ndarray, valid_mask: np.ndarray, *, window: Sequence[int] = (21, 9),
                   fraction: float = .08, combined_fraction: float = .30, minimum_component: int = 60,
                   minimum_foreground: int = 50, carbonate_ids: Sequence[int] = (1, 2),
                   clay_ids: Sequence[int] = (3, 4, 5), unclassified: int = 9) -> np.ndarray:
    """Carbonate/clay coexistence lithology candidate, not a mineral or TOC map."""
    area = int(np.prod(window))
    den = ndi.uniform_filter(np.asarray(valid_mask, "f4"), size=tuple(window), mode="constant") * area
    ca = ndi.uniform_filter(np.isin(labels, carbonate_ids).astype("f4"), size=tuple(window), mode="constant") * area
    cl = ndi.uniform_filter(np.isin(labels, clay_ids).astype("f4"), size=tuple(window), mode="constant") * area
    a = valid_mask & (labels == unclassified) & (den >= minimum_foreground) & (ca >= den * fraction) & (cl >= den * fraction) & (ca + cl >= den * combined_fraction)
    lab, _ = ndi.label(a, np.ones((3, 3)))
    keep = np.bincount(lab.ravel()) >= minimum_component
    keep[0] = False
    return a & keep[lab]


def estimate_detector_bias(dataset: Any, valid_mask: np.ndarray, *, sample_blocks: int = 24, block_rows: int = 32,
                           interior_distance: int = 5, minimum_blocks: int = 5, sign_agreement: float = .75) -> dict[str, np.ndarray]:
    """Read bounded blocks from an already SG-smoothed EnviDataset-like source."""
    mask = np.asarray(valid_mask, bool)
    wave = np.asarray(dataset.info.wavelengths_nm)
    if wave.ndim != 1 or mask.shape != (dataset.info.lines, dataset.info.samples):
        raise ValueError("mask grid or wavelength vector does not match dataset")
    norm = (wave >= 1500) & (wave <= 1750)
    good = (wave >= 1100) & (wave <= 2400)
    if not norm.any() or not good.any():
        raise ValueError("detector estimation requires 1500..1750 nm and 1100..2400 nm")
    interior = ndi.distance_transform_edt(mask) > interior_distance
    rows = np.flatnonzero(interior.any(1))
    if not rows.size:
        raise ValueError("no interior foreground pixels available for detector estimation")
    stop = max(int(rows[0]), min(int(rows[-1]) - block_rows, mask.shape[0] - block_rows))
    starts = np.unique(np.linspace(rows[0], stop, sample_blocks).round().astype(int))
    profiles, counts = [], []
    for y in starts:
        block = dataset.read_rows(int(y), min(int(y) + block_rows, mask.shape[0])).astype("f4")
        v = interior[y:y + len(block)] & np.all(np.isfinite(block), axis=2) & np.all(block[..., good] > 0, axis=2)
        log = np.log(np.maximum(block, 1e-8))
        log -= np.median(log[..., norm], axis=2)[..., None]
        residual = log - ndi.median_filter(log, size=(1, 9, 1), mode="nearest")
        residual[~v] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            profile = np.nanmedian(residual, axis=0)
        count = v.sum(0)
        profile[count < 4] = np.nan
        profiles.append(profile)
        counts.append(count)
    stack = np.asarray(profiles)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bias = np.nanmedian(stack, axis=0)
    n = np.isfinite(stack).sum(0)
    agreement = np.sum(np.sign(stack) == np.sign(bias)[None], axis=0) / np.maximum(n, 1)
    valid = (n >= minimum_blocks) & (agreement >= sign_agreement) & good[None]
    bias = np.where(valid, bias, 0).astype("f4")
    bias -= np.median(bias[:, norm], axis=1)[:, None]
    return dict(bias=bias, valid=valid, block_residuals=stack, counts=np.asarray(counts), agreement=agreement, wavelength=wave, starts=starts)


def combine_detector_biases(estimates: Sequence[Mapping[str, np.ndarray]], *, minimum_scenes: int = 4,
                            sign_agreement: float = .75, strength: float = .75, maximum_log_gain: float = .045) -> dict[str, np.ndarray]:
    if not estimates or minimum_scenes < 1 or not 0 <= strength <= 1 or maximum_log_gain <= 0:
        raise ValueError("invalid shared detector estimation settings")
    wave = np.asarray(estimates[0]["wavelength"])
    shape = np.shape(estimates[0]["bias"])
    for scene in estimates:
        if np.shape(scene["bias"]) != shape or not np.array_equal(scene["wavelength"], wave):
            raise ValueError("shared detector models require identical columns and wavelengths")
    stack = np.stack([np.where(s["valid"], s["bias"], np.nan) for s in estimates])
    n = np.isfinite(stack).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        shared = np.nanmedian(stack, axis=0)
    agreement = np.sum(np.sign(stack) == np.sign(shared)[None], axis=0) / np.maximum(n, 1)
    active = (n >= minimum_scenes) & (agreement >= sign_agreement)
    shared = np.where(active, shared, 0)
    correction = np.clip(strength * shared, -maximum_log_gain, maximum_log_gain).astype("f4")
    return dict(log_correction=correction, shared=shared, valid_scene_count=n, agreement=agreement, active=active, wavelength=wave)
