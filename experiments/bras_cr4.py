"""
External benchmark BRAS CR4: gasim on the simplified auditorium of Dijkman et al. (2025), compared with the
parameters of the measured BRAS impulse responses.

    uv run python experiments/bras_cr4.py [--sources S1 S2] [--rays-per-m3 100] [--ism-order 2]
                                          [--max-time 4.0] [--seed 1] [--data ../data]
                                          [--output output/experiments/bras_cr4]

Inputs (outside the repository, see configs/bras_cr4_s1.toml):
    <data>/bras_cr4/gasim/BRAS_CR4_S1.3dm, _S2.3dm    models from scripts/bras_obj_to_3dm.py
    <data>/bras_cr4/CR4_package/S_and_R_CR4.txt       source and receiver positions (names R1-R5)
    <data>/bras_cr4/CR4_package/measured/measured_cr4.csv
                                                      measured T20, T30, EDT, C50, C80, D50 per source,
                                                      receiver and band (computed by E. Wongso from the
                                                      BRAS dodecahedron RIRs, LS1/LS2 x MP1-MP5)

Settings as asked for the comparison with the other tools: alpha_d at every angle (gasim's only boundary),
ISO 9613-1 air at 20 degC / 50 % RH, receiver sphere 0.2 m, one seed, 1 ms energy histogram. Image sources up
to order 2 (order 3 takes far longer with 2,633 triangles). The response is traced for 4.0 s, which covers
more than 60 dB of decay for every band here (gasim T30 <= 3.1 s); a band whose decay curve does not reach
15 dB below the T30 range gives nan rather than a truncated value.

Each source is run separately into <output>/<source>/ (result.npz, histograms.csv, parameters.csv,
run_info.json), so a finished source is kept if a later one is stopped. After every source the combined
tables are rewritten from all sources found in <output>:

    parameters.csv   source, receiver, band, T20, T30, EDT (s), C50, C80 (dB), D50 (%), as measured_cr4.csv
    comparison.csv   per band: mean over the source-receiver pairs simulated, of gasim and of the measurement,
                     the relative error (T20, T30, EDT) or difference (C50, C80 in dB, D50 in points), and the
                     Sabine and Eyring times of the same model and materials with the same air absorption
    histograms.csv   in each source folder: time (s) and the energy per 1 ms bin for every receiver and band,
                     per unit area and per unit energy emitted by the source (1/m2)
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from gasim.analysis.decay import early_to_late
from gasim.bands import OCTAVE_BANDS
from gasim.config import load_config
from gasim.geometry import load_room
from gasim.io.results import save_result
from gasim.simulate import simulate

from _common import BAND_LABELS, eyring_of, sabine_of, with_settings, write_csv, write_run_info

SOURCES = ('S1', 'S2')
BANDS = [str(int(b)) for b in OCTAVE_BANDS]  # band labels of measured_cr4.csv
METRICS = ('T20', 'T30', 'EDT', 'C50', 'C80', 'D50')
RELATIVE = {'T20', 'T30', 'EDT'}  # compared as relative error; C50, C80 (dB) and D50 (%) as differences
POSITION_TOLERANCE = 1e-3  # m, receivers of the model against the position list


def config_path(source: str):
    return Path(f'configs/bras_cr4_{source.lower()}.toml')


def receiver_names(receivers: np.ndarray, positions_file: Path):
    """
    Name the receivers of a model by matching their positions with the dataset's position list
    :return: list of names, e.g. ['R1', ..., 'R5']
    """
    positions = {}
    for line in positions_file.read_text().splitlines()[1:]:
        if line.strip():
            name, *xyz = line.strip().split(';')
            positions[name] = np.array([float(v) for v in xyz])
    names = []
    for receiver in receivers:
        matches = [name for name, p in positions.items()
                   if name.startswith('R') and np.linalg.norm(p - receiver) < POSITION_TOLERANCE]
        if len(matches) != 1:
            raise ValueError(f"Receiver at {receiver} matches {matches or 'no'} position in {positions_file}")
        names.append(matches[0])
    return names


def parameters_of(result, names, source: str):
    """
    :return: rows of measured_cr4.csv layout for one result
    """
    decay = result.decay()
    c80, _ = early_to_late(result.energy, result.time_step, limit=0.08)
    rows = []
    for r, name in enumerate(names):
        for b, band in enumerate(BANDS):
            rows.append({'source': source, 'receiver': name, 'band': band,
                         'T20': float(decay.t20[r, b]), 'T30': float(decay.t30[r, b]),
                         'EDT': float(decay.edt[r, b]), 'C50': float(decay.c50[r, b]),
                         'C80': float(c80[r, b]), 'D50': 100 * float(decay.d50[r, b])})
    return rows


def write_histograms(path: Path, result, names):
    """
    One column per receiver and band, one row per 1 ms bin
    """
    energy = result.energy
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['time_s'] + [f'{name}_{band}' for name in names for band in BANDS])
        for k in range(energy.shape[-1]):
            writer.writerow([f'{k * result.time_step:.3f}']
                            + [f'{energy[r, b, k]:.6e}' for r in range(len(names)) for b in range(len(BANDS))])


def read_rows(path: Path):
    with path.open() as file:
        return list(csv.DictReader(file))


def comparison(simulated, measured, sabine, eyring):
    """
    :param simulated: rows of all sources run so far
    :param measured: rows of measured_cr4.csv
    :return: rows per band with the means over the source-receiver pairs simulated
    """
    pairs = {(row['source'], row['receiver']) for row in simulated}
    rows = []
    for b, band in enumerate(BANDS):
        row = {'band': band, 'pairs': len(pairs)}
        for metric in METRICS:
            sim = np.array([float(r[metric]) for r in simulated if r['band'] == band])
            meas = np.array([float(r[metric]) for r in measured
                             if r['band'] == band and (r['source'], r['receiver']) in pairs])
            sim_mean, meas_mean = np.nanmean(sim), np.nanmean(meas)
            row[f'{metric}_gasim'] = float(sim_mean)
            row[f'{metric}_measured'] = float(meas_mean)
            row[f'{metric}_error'] = float(100 * (sim_mean / meas_mean - 1) if metric in RELATIVE
                                           else sim_mean - meas_mean)
            row[f'{metric}_nan'] = int(np.sum(~np.isfinite(sim)))
        t30 = row['T30_measured']
        row['sabine'], row['sabine_error'] = float(sabine[b]), float(100 * (sabine[b] / t30 - 1))
        row['eyring'], row['eyring_error'] = float(eyring[b]), float(100 * (eyring[b] / t30 - 1))
        rows.append(row)
    return rows


def print_comparison(rows):
    print(f"\nMeans over {rows[0]['pairs']} source-receiver pairs; error in % (T, EDT) or dB / points (C, D)")
    print('Band (Hz)'.ljust(14) + ''.join(label.rjust(8) for label in BAND_LABELS))
    for metric in METRICS:
        print(f'{metric} gasim'.ljust(14) + ''.join(f"{row[metric + '_gasim']:8.2f}" for row in rows))
        print(f'{metric} measured'.ljust(14) + ''.join(f"{row[metric + '_measured']:8.2f}" for row in rows))
        print(f'{metric} error'.ljust(14) + ''.join(f"{row[metric + '_error']:+8.1f}" for row in rows))
    for name in ('sabine', 'eyring'):
        print(f'{name.title()} error'.ljust(14) + ''.join(f"{row[name + '_error']:+8.1f}" for row in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES))
    parser.add_argument('--rays-per-m3', type=float, default=100.0)
    parser.add_argument('--ism-order', type=int, default=2)
    parser.add_argument('--max-time', type=float, default=4.0, help='traced length of the response, s')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--data', type=Path, default=Path('../data'))
    parser.add_argument('--output', type=Path, default=Path('output/experiments/bras_cr4'))
    args = parser.parse_args(argv)

    package = args.data / 'bras_cr4' / 'CR4_package'
    positions_file = package / 'S_and_R_CR4.txt'
    measured = read_rows(package / 'measured' / 'measured_cr4.csv')
    for source in args.sources:
        model = load_config(config_path(source)).model
        if not model.is_file():
            raise SystemExit(f"Missing model {model}: run scripts/bras_obj_to_3dm.py first")
    args.output.mkdir(parents=True, exist_ok=True)

    for source in args.sources:
        started = time.time()
        config = load_config(config_path(source))
        room, _ = load_room(config)
        rays = math.ceil(args.rays_per_m3 * room.volume)
        config = with_settings(config, rays=rays, ism_order=args.ism_order, max_time=args.max_time,
                               seed=args.seed)
        print(f"{source}: {room.volume:.1f} m3, {len(room.poly_layer)} polygons, {rays} rays "
              f"({args.rays_per_m3:g} per m3), image sources to order {args.ism_order}, "
              f"{args.max_time:g} s traced", flush=True)
        result = simulate(config)
        names = receiver_names(result.receivers, positions_file)
        destination = args.output / source
        destination.mkdir(exist_ok=True)
        save_result(result, destination / 'result.npz')
        write_histograms(destination / 'histograms.csv', result, names)
        write_csv(destination / 'parameters.csv', parameters_of(result, names, source))
        meta = result.metadata
        write_run_info(destination, started, source=source, config=str(config_path(source)),
                       model=str(config.model), rays=rays, rays_per_m3=args.rays_per_m3,
                       ism_order=args.ism_order, max_time=args.max_time, seed=args.seed,
                       receivers=names, escaped_rays=meta.get('escaped_rays'),
                       simulation_seconds=meta['timings'].get('simulation'))
        print(f"{source}: done in {time.time() - started:.0f} s "
              f"(simulation {meta['timings'].get('simulation', float('nan')):.0f} s)", flush=True)

        # Combined tables from every source in the output folder, so far
        simulated = [row for s in SOURCES if (args.output / s / 'parameters.csv').exists()
                     for row in read_rows(args.output / s / 'parameters.csv')]
        write_csv(args.output / 'parameters.csv', [{key: (float(v) if key in METRICS else v)
                                                    for key, v in row.items()} for row in simulated])
        rows = comparison(simulated, measured, sabine_of(config), eyring_of(config))
        write_csv(args.output / 'comparison.csv', rows)
        print_comparison(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
