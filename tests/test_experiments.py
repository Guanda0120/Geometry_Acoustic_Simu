"""Smoke tests of the experiment scripts; they need the private models and the data outside the repository."""
import sys
from pathlib import Path

import numpy as np
import pytest

NEEDS_DATA = pytest.mark.skipif(not Path('models/private/Real_ClassRoom.3dm').exists()
                                or not Path('../data/measured/classroom.csv').exists(),
                                reason='needs the private models and ../data/measured')


@NEEDS_DATA
def test_validation_rooms_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from validation_rooms import main
    assert main(['--seeds', '2', '--rays-per-m3', '2', '--no-scattering-band', '--cases', 'classroom',
                 '--output', str(tmp_path)]) == 0
    for name in ('summary.csv', 'receivers.csv', 'validation.png', 'run_info.json'):
        assert (tmp_path / name).exists()
    sys.modules.pop('validation_rooms')


def test_wall_sweep_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from wall_sweep import main
    assert main(['--seeds', '1', '--rays', '300', '--values', '0.1', '0.5', '--output', str(tmp_path)]) == 0  # both
    for kind in ('absorption', 'scattering'):
        assert (tmp_path / f'{kind}_sweep.csv').exists() and (tmp_path / f'{kind}_sweep.png').exists()
    assert (tmp_path / 'run_info.json').exists()
    sys.modules.pop('wall_sweep')


def test_ray_count_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from ray_count import main
    assert main(['--configs', 'configs/test_room.toml', '--seeds', '2', '--densities', '1', '3',
                 '--output', str(tmp_path)]) == 0
    assert (tmp_path / 'ray_count_test_room.csv').exists() and (tmp_path / 'run_info.json').exists()
    sys.modules.pop('ray_count')


def test_verification_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from verification import main
    main(['--quick', '--output', str(tmp_path)])  # quick runs may miss a stochastic criterion
    assert (tmp_path / 'verification.csv').exists() and (tmp_path / 'verification.png').exists()
    sys.modules.pop('verification')


@pytest.mark.parametrize('room', ['classroom', 'lecture_hall', 'mf_hall'])
def test_paper_configs_assign_every_layer_of_the_run_configs(room):
    from gasim.config import load_config
    code, paper = load_config(f'configs/{room}.toml'), load_config(f'configs/{room}_paper.toml')
    assert paper.model == code.model
    assert sorted(paper.materials.names) == sorted(code.materials.names)


def test_renovation_changes_only_the_treated_layers():
    from gasim.config import load_config
    before, after = load_config('configs/mf_hall_paper.toml'), load_config('configs/mf_hall_renovated.toml')
    assert after.model == before.model and after.materials.names == before.materials.names
    changed = {name for m, name in enumerate(before.materials.names)
               if (before.materials.absorption[m] != after.materials.absorption[m]).any()}
    assert changed == {'Wood', 'Woolen', 'White'}


@NEEDS_DATA
def test_material_sources_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from material_sources import main
    assert main(['--cases', 'classroom', '--seeds', '1', '--rays-per-m3', '2', '--output', str(tmp_path)]) == 0
    assert (tmp_path / 'material_sources.csv').exists() and (tmp_path / 'material_sources.png').exists()
    sys.modules.pop('material_sources')


@pytest.mark.skipif(not Path('models/private/Real_Work.3dm').exists(), reason='needs the private hall model')
def test_surface_statistics_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from surface_statistics import main
    assert main(['--rays-per-m3', '2', '--output', str(tmp_path)]) == 0
    assert (tmp_path / 'surface_statistics.csv').exists() and (tmp_path / 'surface_statistics.png').exists()
    sys.modules.pop('surface_statistics')


def test_budget_adds_the_downward_and_the_upward_changes_separately(monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from input_sensitivity import budget
    ones = np.ones(6)
    changes = {'alpha A': (-3 * ones, 2 * ones), 'alpha B': (4 * ones, -1 * ones),
               'scattering': (-12 * ones, 0 * ones), 'air': (-1 * ones, 2 * ones)}
    groups = budget(changes)
    down, up = groups['materials']
    np.testing.assert_allclose(down, np.sqrt(3 ** 2 + 1 ** 2))
    np.testing.assert_allclose(up, np.sqrt(2 ** 2 + 4 ** 2))
    down, up = groups['total']
    np.testing.assert_allclose(down, np.sqrt(3 ** 2 + 1 ** 2 + 12 ** 2 + 1 ** 2))
    np.testing.assert_allclose(up, np.sqrt(2 ** 2 + 4 ** 2 + 0 ** 2 + 2 ** 2))  # scattering only shortens T30
    sys.modules.pop('input_sensitivity')


@NEEDS_DATA
def test_input_sensitivity_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from input_sensitivity import main
    assert main(['--cases', 'classroom', '--seeds', '1', '--rays-per-m3', '1', '--output', str(tmp_path)]) == 0
    for name in ('factors.csv', 'budget.csv', 'input_sensitivity.png', 'run_info.json'):
        assert (tmp_path / name).exists()
    sys.modules.pop('input_sensitivity')


@NEEDS_DATA
def test_seats_are_merged_into_the_floor_by_area(monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from scenarios import LITERATURE, SEATING, apply

    from gasim.config import load_config
    from gasim.geometry import load_room
    config = load_config('configs/classroom_paper.toml')
    floor = config.materials.names.index('Floor')
    area = load_room(config)[0].area_by_material()['Floor']
    merged = apply(config, 'classroom', [('seats', 'wooden_chairs')])
    seat = np.asarray(LITERATURE['wooden_chairs'][0])
    expected = config.materials.absorption[floor] + SEATING['classroom'] / area * (seat - config.materials.absorption[floor])
    np.testing.assert_allclose(merged.materials.absorption[floor], expected)
    # The absorption area grows by exactly the seating area times the difference of the coefficients
    np.testing.assert_allclose(area * (merged.materials.absorption[floor] - config.materials.absorption[floor]),
                               SEATING['classroom'] * (seat - config.materials.absorption[floor]))
    sys.modules.pop('scenarios')


@NEEDS_DATA
def test_part_of_a_layer_is_merged_by_area(monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from scenarios import LITERATURE, apply, part_area

    from gasim.config import load_config
    from gasim.geometry import load_room
    config = load_config('configs/classroom_paper.toml')
    room = load_room(config)[0]
    wood = config.materials.names.index('Wood')
    front = part_area(room, 'Wood', 'x', 0.0)
    assert front == pytest.approx(16.6, abs=0.05)  # the panelling around the blackboard; the doors are elsewhere
    merged = apply(config, 'classroom', [('part', ('Wood', 'wooden_lining', 'x', 0.0))])
    lining = np.asarray(LITERATURE['wooden_lining'][0])
    before = config.materials.absorption[wood]
    np.testing.assert_allclose(room.area_by_material()['Wood'] * (merged.materials.absorption[wood] - before),
                               front * (lining - before))
    with pytest.raises(ValueError, match='no polygons'):
        apply(config, 'classroom', [('part', ('Wood', 'wooden_lining', 'z', 99.0))])
    sys.modules.pop('scenarios')


@NEEDS_DATA
def test_scenarios_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from scenarios import main
    assert main(['--cases', 'classroom', '--seeds', '1', '--rays-per-m3', '1', '--output', str(tmp_path)]) == 0
    assert (tmp_path / 'scenarios.csv').exists() and (tmp_path / 'scenarios.png').exists()
    sys.modules.pop('scenarios')


@pytest.mark.skipif(not Path('../data/bras_cr4/gasim/BRAS_CR4_S1.3dm').exists(),
                    reason='needs the BRAS CR4 models and data in ../data/bras_cr4')
def test_bras_cr4_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from bras_cr4 import main
    assert main(['--sources', 'S1', '--rays-per-m3', '0.2', '--ism-order', '1', '--output', str(tmp_path)]) == 0
    for name in ('S1/result.npz', 'S1/histograms.csv', 'S1/parameters.csv', 'S1/run_info.json',
                 'parameters.csv', 'comparison.csv'):
        assert (tmp_path / name).exists()
    with (tmp_path / 'parameters.csv').open() as file:
        rows = file.read().splitlines()
    assert rows[0] == 'source,receiver,band,T20,T30,EDT,C50,C80,D50' and len(rows) == 1 + 5 * 6
    sys.modules.pop('bras_cr4')


@pytest.mark.skipif(not Path('../data/bras_cr2/gasim/BRAS_CR2_S1.3dm').exists(),
                    reason='needs the BRAS CR2 models and data in ../data/bras_cr2')
def test_bras_cr2_runs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from bras_cr2 import main
    assert main(['--sources', 'S1', '--rays-per-m3', '2', '--ism-order', '1', '--output', str(tmp_path)]) == 0
    for name in ('S1/result.npz', 'S1/histograms.csv', 'S1/parameters.csv', 'S1/run_info.json',
                 'parameters.csv', 'comparison.csv'):
        assert (tmp_path / name).exists()
    with (tmp_path / 'comparison.csv').open() as file:
        header, *rows = file.read().splitlines()
    assert 'T30_corrected_alpha_d' in header.split(',') and len(rows) == 6
    sys.modules.pop('bras_cr2')
    sys.modules.pop('bras_cr4', None)


def test_anchored_prediction_cancels_absorption_missing_in_both_states(monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from renovation import anchored, calibration_step, missing_area
    volume, constant = 1000.0, 0.161
    # Diffuse field: T = constant V / A. The model lacks 50 m2 that the room has before and after
    model_before, treatment, missing = 100.0, 80.0, 50.0
    t = lambda area: constant * volume / area
    prediction = anchored(t(model_before + missing), t(model_before), t(model_before + treatment))
    np.testing.assert_allclose(prediction, t(model_before + missing + treatment))
    np.testing.assert_allclose(missing_area(t(model_before + missing), t(model_before), volume, constant), missing)
    # One calibration step puts the missing area on a 200 m2 layer; the coefficient stays below 1
    np.testing.assert_allclose(calibration_step([0.02], t(model_before + missing), t(model_before), volume, 200.0,
                                                constant), [0.27])
    assert calibration_step([0.9], [0.1], [5.0], volume, 10.0, constant)[0] == 0.99
    # A simulated change that removes more absorption than the measured room has gives no prediction
    assert np.isnan(anchored([2.0], [0.5], [5.0])[0])
    sys.modules.pop('renovation')


@pytest.mark.skipif(not Path('models/private/Real_Work.3dm').exists(), reason='needs the private hall model')
def test_renovation_treats_the_panels_by_layer_or_without_the_glazed_wall(monkeypatch):
    monkeypatch.syspath_prepend('experiments')
    from renovation import AFTER, BEFORE, renovated

    from gasim.config import load_config
    from gasim.geometry import load_room
    before, after = load_config(BEFORE), load_config(AFTER)
    room = load_room(before)[0]
    by_layer, by_wall = renovated(before, after, room, False), renovated(before, after, room, True)
    np.testing.assert_allclose(by_layer.materials.absorption, after.materials.absorption)
    names = before.materials.names
    area = room.area_by_material()
    for layer, kept in (('Wood', 14.5), ('Woolen', 9.2)):  # m2 of panels on the glazed wall
        m = names.index(layer)
        expected = after.materials.absorption[m] + kept / area[layer] * (before.materials.absorption[m]
                                                                         - after.materials.absorption[m])
        np.testing.assert_allclose(by_wall.materials.absorption[m], expected, rtol=5e-3)
    ceiling = names.index('White')
    np.testing.assert_allclose(by_wall.materials.absorption[ceiling], after.materials.absorption[ceiling])
    # A calibrated floor survives the renovation
    from _common import material_spec, with_materials
    spec = material_spec(before)
    calibrated = with_materials(before, {**spec, 'Floor': {**spec['Floor'], 'absorption': 0.3}})
    floor = names.index('Floor')
    np.testing.assert_allclose(renovated(calibrated, after, room, False).materials.absorption[floor], 0.3)
    sys.modules.pop('renovation')
