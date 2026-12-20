from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from corespec_mapper.envi import EnviDataset, write_envi
from corespec_mapper.stripe_refinement import (
    clean_binary_candidates, clean_nested_profiles, combine_detector_biases,
    compete_candidates, mineral_settings, own_spectrum_guard, run_lengths,
    transverse_spectral_filter,
)
from corespec_mapper.stripe_workflow import run_detector_calibration, run_stripe_refinement


def test_strong_fit_needle_removed_broad_patch_and_diagonal_patch_preserved():
    a = np.zeros((120, 80), bool)
    a[5:110, 5] = True
    a[30:55, 25:40] = True
    for y in range(65, 95):
        a[y, y - 20:y - 13] = True
    before = a.copy()
    clean, reasons, report = clean_binary_candidates(a, np.ones_like(a), own_fit=np.ones(a.shape))
    assert not clean[:, 5].any()
    assert np.array_equal(clean[:, 20:], a[:, 20:])
    assert np.all(reasons[5:110, 5] > 0)
    assert report['single_pass'] and report['no_pixel_insertion']
    np.testing.assert_array_equal(a, before)


def test_small_component_presets_follow_mineral_name_not_category_number():
    a = np.zeros((30, 20), bool)
    a[8:10, 6:9] = True
    valid = np.ones_like(a)
    assert not clean_binary_candidates(a, valid, settings=mineral_settings('illite'))[0].any()
    np.testing.assert_array_equal(clean_binary_candidates(a, valid, settings=mineral_settings('kaolinite'))[0], a)
    with pytest.raises(TypeError):
        mineral_settings('illite', {'typo_minimum_size': 20})


def test_run_lengths_support_more_than_int16_rows():
    a = np.ones((40000, 1), bool)
    assert np.all(run_lengths(a, 0) == 40000)


def test_transverse_filter_preserves_brightness_and_respects_mask_gap():
    wave = np.array([1500, 1600, 1700, 2200])
    cube = np.ones((3, 11, 4))
    cube[:, 5] *= 10
    cube[:, 5, 3] *= 1.2
    mask = np.ones((3, 11), bool)
    result = transverse_spectral_filter(cube, mask, wave)
    np.testing.assert_allclose(result[:, 5, :3], 10)
    np.testing.assert_allclose(result[:, 5, 3], 10.5)
    mask[:, 4] = False
    blocked = transverse_spectral_filter(cube, mask, wave)
    np.testing.assert_array_equal(blocked[:, 5], cube[:, 5])
    np.testing.assert_allclose(cube[:, 5, 3], 12)


def test_raw_spectrum_is_required_even_when_filtered_fit_is_strong():
    raw = np.array([.1, .6, .6, np.nan])
    filtered = np.array([.9, .9, .9, .9])
    depth = np.array([.1, .1, .001, .1])
    np.testing.assert_array_equal(own_spectrum_guard(raw, filtered, depth, .3, .01), [False, True, False, False])


def test_competition_cannot_introduce_class_without_own_candidate_or_override_strong_winner():
    cand = np.ones((2, 15, 15), bool)
    q = np.zeros(cand.shape, 'f4')
    q[0] = .8
    q[1] = .9
    cand[1, 7, 7] = False
    q[0, 5, 5] = .99
    labels = compete_candidates(cand, q, [1, 2], np.ones((15, 15), bool))
    assert labels[7, 7] == 1 and labels[5, 5] == 1
    assert np.all((labels != 2) | cand[1])


def test_shared_model_requires_cross_scene_support_and_matching_sensor_grid():
    def scene(bias):
        return {'bias': np.full((12, 5), bias, 'f4'), 'valid': np.ones((12, 5), bool), 'wavelength': np.arange(5)}
    model = combine_detector_biases([scene(.1) for _ in range(4)])
    np.testing.assert_allclose(model['log_correction'], .045)
    assert not combine_detector_biases([scene(.1) for _ in range(3)])['active'].any()
    bad = scene(.1)
    bad['wavelength'] = np.arange(5) + 1
    with pytest.raises(ValueError, match='identical'):
        combine_detector_biases([scene(.1), bad])


def test_nested_cleanup_cascades_deletions_without_reinserting_pixels():
    profiles = {p: np.zeros((100, 40), 'u1') for p in ['conservative', 'balanced', 'sensitive']}
    profiles['sensitive'][5:95, 5] = 1
    profiles['balanced'][30:35, 5] = 1
    profiles['conservative'][31:33, 5] = 1
    for a in profiles.values():
        a[20:35, 20:28] = 1
        a[0] = 2  # display-only Masked Pixels class
    removed, records = clean_nested_profiles(profiles, np.ones((100, 40), bool), {1: 'illite'})
    assert not any((a[:, 5] == 1).any() for a in profiles.values())
    assert records['sensitive']['applied_pixels'] == 90
    assert all(np.all(a[0] == 2) for a in profiles.values())
    for p in profiles:
        assert np.all(profiles[p][20:35, 20:28] == 1)
        assert removed[p].any()


def test_v4_terminal_hook_records_new_cleanup_only_when_enabled():
    from corespec_mapper.v4_pipeline import _apply_post_nesting_repeated_column_filter
    profiles = {p: np.zeros((100, 40), 'u1') for p in ['conservative', 'balanced', 'sensitive']}
    for a in profiles.values():
        a[5:95, 6] = 1
    _, records = _apply_post_nesting_repeated_column_filter(profiles, np.ones((100, 40), bool), {
        'directional_refinement': {'enabled': True}, 'directional_class_minerals': {1: 'illite'}})
    assert all('directional_refinement' in v for v in records.values())
    assert not any(a.any() for a in profiles.values())


def test_cli_service_preserves_grid_palette_and_source_and_refuses_overwrite():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        labels = np.zeros((100, 40), 'u1')
        labels[5:95, 5] = 1
        labels[30:50, 20:30] = 1
        spatial = {'x start': 13, 'y start': 29, 'pixel size': [1, 1, 'units=Meters']}
        write_envi(labels, root / 'labels.dat', class_names=['Background', 'Illite'], class_lookup=[0, 0, 0, 150, 240, 210], metadata=spatial)
        write_envi(np.ones_like(labels), root / 'mask.dat')
        original = (root / 'labels.dat').read_bytes()
        config = {'schema_version': 1, 'mode': 'classification', 'unclassified_code': 0, 'inputs': {
            'classification': 'labels.dat', 'foreground_mask': 'mask.dat', 'source_swir': 'labels.dat'}, 'class_minerals': {'1': 'illite'}}
        (root / 'recipe.json').write_text(json.dumps(config), encoding='utf-8')
        report = run_stripe_refinement(root / 'recipe.json', root / 'new_result')
        with EnviDataset(root / 'new_result/mineral_classes.dat') as ds:
            result = ds.read_rows(0, 100)[..., 0]
            assert not result[:, 5].any()
            assert np.all(result[30:50, 20:30] == 1)
            assert ds.info.metadata['x start'] == 13 and ds.info.metadata['y start'] == 29
            assert ds.info.metadata['class lookup'] == [0, 0, 0, 150, 240, 210]
        assert report['ENVI_reload_pixel_exact']
        assert (root / 'labels.dat').read_bytes() == original
        with pytest.raises(FileExistsError):
            run_stripe_refinement(root / 'recipe.json', root / 'new_result')


def test_cli_parser_exposes_reuse_commands():
    from corespec_mapper.cli import build_parser
    for command in ['stripe-refine', 'stripe-calibrate']:
        args = build_parser().parse_args([command, '--config', 'recipe.json', '--output', 'new_result'])
        assert args.command == command


def test_detector_calibration_streams_scenes_and_recovers_shared_spectral_offset(tmp_path):
    wave = [1100, 1500, 1600, 1700, 2200, 2400]
    scenes = []
    for i in range(4):
        cube = np.ones((6, 200, 24), 'f4')
        cube[4, :, 12] = 1.05
        write_envi(cube, tmp_path / f'sg_{i}.dat', metadata={'wavelength': wave, 'wavelength units': 'Nanometers'})
        write_envi(np.ones((200, 24), 'u1'), tmp_path / f'mask_{i}.dat')
        scenes.append({'image': f'sg_{i}.dat', 'foreground_mask': f'mask_{i}.dat'})
    config = {'schema_version': 1, 'sensor_id': 'synthetic', 'input_is_smoothed': True, 'scenes': scenes}
    recipe = tmp_path / 'detector.json'
    recipe.write_text(json.dumps(config), encoding='utf-8')
    run_detector_calibration(recipe, tmp_path / 'model')
    with np.load(tmp_path / 'model/shared_detector_model.npz') as z:
        assert z['active'][12, 4]
        np.testing.assert_allclose(z['log_correction'][12, 4], .75 * np.log(1.05), rtol=1e-5)
        np.testing.assert_array_equal(z['wavelength'], wave)
    config['scenes'][1] = config['scenes'][0]
    recipe.write_text(json.dumps(config), encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate'):
        run_detector_calibration(recipe, tmp_path / 'duplicate_model')
