"""
External benchmark BRAS CR2: gasim on the simplified seminar room of Dijkman et al. (2025), compared with the
measured means and the corrected code of the manuscript (Supplementary Material v4, Tables S30 and S31).

    uv run python experiments/bras_cr2.py [--sources S1 S2] [--rays-per-m3 100] [--ism-order 3]
                                          [--max-time 4.0] [--seed 1] [--data ../data]
                                          [--output output/experiments/bras_cr2]

Inputs (outside the repository, see configs/bras_cr2_s1.toml and <data>/bras_cr2/README.md):
    <data>/bras_cr2/gasim/BRAS_CR2_S1.3dm, _S2.3dm    models from scripts/bras_obj_to_3dm.py
    <data>/bras_cr2/S_and_R_CR2.txt                   source and receiver positions (names R1-R5)
    <data>/bras_cr2/reference_cr2.csv                 means over the ten source-receiver pairs: measured
                                                      (E. Wongso, from the BRAS dodecahedron RIRs) and the
                                                      corrected code with alpha_d, Supplement Tables S30/S31

Settings as in the manuscript's CR2 run: image sources to order 3, 100 rays per m3, alpha_d at every angle,
ISO 9613-1 air at 20 degC / 50 % RH, receiver sphere 0.2 m, one seed, 1 ms energy histogram, 4.0 s traced.

The per-source outputs and parameters.csv are those of experiments/bras_cr4.py. comparison.csv has per band,
for T30, EDT, C50 and C80: the gasim mean over the source-receiver pairs simulated, the measured mean and the
corrected code (alpha_d) of the Supplement, and the differences of gasim to both (relative in % for T30 and
EDT, in dB for C50 and C80); T20 and D50 as gasim means only (no reference); Sabine and Eyring of the same
model and materials. The references are means over all ten pairs, so they match exactly only when both sources
were run.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
from bras_cr4 import BANDS, METRICS, RELATIVE, parameters_of, read_rows, receiver_names, write_histograms

from gasim.config import load_config
from gasim.geometry import load_room
from gasim.io.results import save_result
from gasim.simulate import simulate

from _common import BAND_LABELS, eyring_of, sabine_of, with_settings, write_csv, write_run_info

SOURCES = ('S1', 'S2')
COMPARED = ('T30', 'EDT', 'C50', 'C80')  # metrics with a reference in the Supplement


def config_path(source: str):
    return Path(f'configs/bras_cr2_{source.lower()}.toml')


def read_reference(path: Path):
    """
    :return: {(series, metric): array over BANDS}
    """
    with path.open() as file:
        return {(row['series'], row['metric']): np.array([float(row[band]) for band in BANDS])
                for row in csv.DictReader(file)}


def difference(metric: str, value: float, reference: float):
    return 100 * (value / reference - 1) if metric in RELATIVE else value - reference


def comparison(simulated, reference, sabine, eyring):
    """
    :param simulated: rows of all sources run so far
    :param reference: from read_reference
    :return: rows per band
    """
    pairs = {(row['source'], row['receiver']) for row in simulated}
    rows = []
    for b, band in enumerate(BANDS):
        row = {'band': band, 'pairs': len(pairs)}
        for metric in METRICS:
            values = np.array([float(r[metric]) for r in simulated if r['band'] == band])
            gasim = float(np.nanmean(values))
            row[f'{metric}_gasim'] = gasim
            row[f'{metric}_nan'] = int(np.sum(~np.isfinite(values)))
            if metric in COMPARED:
                measured = float(reference['measured', metric][b])
                corrected = float(reference['corrected_alpha_d', metric][b])
                row[f'{metric}_measured'] = measured
                row[f'{metric}_error'] = float(difference(metric, gasim, measured))
                row[f'{metric}_corrected_alpha_d'] = corrected
                row[f'{metric}_vs_corrected'] = float(difference(metric, gasim, corrected))
        t30 = row['T30_measured']
        row['sabine'], row['sabine_error'] = float(sabine[b]), float(100 * (sabine[b] / t30 - 1))
        row['eyring'], row['eyring_error'] = float(eyring[b]), float(100 * (eyring[b] / t30 - 1))
        rows.append(row)
    return rows


def print_comparison(rows):
    print(f"\nMeans over {rows[0]['pairs']} source-receiver pairs (references: all ten); "
          f"differences in % (T30, EDT) or dB (C50, C80)")
    print('Band (Hz)'.ljust(22) + ''.join(label.rjust(8) for label in BAND_LABELS))
    for metric in COMPARED:
        for key, label, form in (('gasim', 'gasim', '8.2f'), ('measured', 'measured', '8.2f'),
                                 ('corrected_alpha_d', 'corrected αd', '8.2f'),
                                 ('error', 'gasim - measured', '+8.1f'),
                                 ('vs_corrected', 'gasim - corrected', '+8.1f')):
            print(f'{metric} {label}'.ljust(22) + ''.join(format(row[f'{metric}_{key}'], form) for row in rows))
    for name in ('sabine', 'eyring'):
        print(f'{name.title()} - measured'.ljust(22) + ''.join(f"{row[name + '_error']:+8.1f}" for row in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES))
    parser.add_argument('--rays-per-m3', type=float, default=100.0)
    parser.add_argument('--ism-order', type=int, default=3)
    parser.add_argument('--max-time', type=float, default=4.0, help='traced length of the response, s')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--data', type=Path, default=Path('../data'))
    parser.add_argument('--output', type=Path, default=Path('output/experiments/bras_cr2'))
    args = parser.parse_args(argv)

    folder = args.data / 'bras_cr2'
    positions_file = folder / 'S_and_R_CR2.txt'
    reference = read_reference(folder / 'reference_cr2.csv')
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
        rows = comparison(simulated, reference, sabine_of(config), eyring_of(config))
        write_csv(args.output / 'comparison.csv', rows)
        print_comparison(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
