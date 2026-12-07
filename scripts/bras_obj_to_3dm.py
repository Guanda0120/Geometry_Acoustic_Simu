"""
Convert a simplified BRAS room (OBJ of Dijkman et al. 2025, doi:10.5281/zenodo.15396530) to gasim .3dm models.

    uv run python scripts/bras_obj_to_3dm.py MODEL.obj POSITIONS.txt OUTPUT_DIR [--name BRAS_CR4]

The OBJ holds triangles grouped by 'usemtl <material>'; every triangle becomes one planar face on the layer of
its material, so no polygon merging (and no planarity tolerance) is involved. Degenerate triangles and exact
duplicates (same three vertices) are dropped. POSITIONS is the dataset's 'name;x;y;z' list with a header line:
one .3dm is written per source (names starting with 'S'), each with all receivers (names starting with 'R')
on the layer 'Receiver' in the order of the file. Coordinates are taken as metres, as stated in the OBJ.
"""
import argparse
from pathlib import Path

import numpy as np
import rhino3dm

MIN_AREA = 1e-8  # m2


def read_obj(path: Path):
    """
    :return: (V, 3) vertices, list of (material, vertex indices) faces in file order
    """
    vertices, faces, material = [], [], None
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'v':
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[0] == 'usemtl':
            material = parts[1]
        elif parts[0] == 'f':
            if material is None:
                raise ValueError(f"{path}: face before the first 'usemtl'")
            faces.append((material, [int(p.split('/')[0]) - 1 for p in parts[1:]]))
    return np.array(vertices), faces


def triangles(vertices: np.ndarray, faces):
    """
    Fan-triangulate the faces and drop degenerate triangles and duplicates
    :return: list of (material, (3, 3) vertices), number of dropped triangles
    """
    kept, seen, dropped = [], set(), 0
    for material, index in faces:
        for k in range(1, len(index) - 1):
            corners = [index[0], index[k], index[k + 1]]
            points = vertices[corners]
            area = 0.5 * np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0]))
            key = tuple(sorted(corners))
            if area < MIN_AREA or key in seen:
                dropped += 1
                continue
            seen.add(key)
            kept.append((material, points))
    return kept, dropped


def read_positions(path: Path):
    """
    :return: dict name -> (3,) position, in file order
    """
    positions = {}
    for line in path.read_text().splitlines()[1:]:
        if line.strip():
            name, *xyz = line.strip().split(';')
            positions[name] = np.array([float(v) for v in xyz])
    return positions


def write_model(path: Path, faces, source: np.ndarray, receivers):
    """
    Write one .3dm: a layer per material, the source and the named receivers
    """
    model = rhino3dm.File3dm()
    model.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Meters
    layer_index = {}
    for name in sorted({material for material, _ in faces}) + ['Source', 'Receiver']:
        layer = rhino3dm.Layer()
        layer.Name = name
        layer_index[name] = model.Layers.Add(layer)
    for material, points in faces:
        mesh = rhino3dm.Mesh()
        for point in points:
            mesh.Vertices.Add(*point)
        mesh.Faces.AddFace(0, 1, 2)
        brep = rhino3dm.Brep.CreateFromMesh(mesh, True)
        attributes = rhino3dm.ObjectAttributes()
        attributes.LayerIndex = layer_index[material]
        model.Objects.AddBrep(brep, attributes)
    for layer, named in (('Source', [source]), ('Receiver', receivers)):
        for name, position in named:
            attributes = rhino3dm.ObjectAttributes()
            attributes.LayerIndex = layer_index[layer]
            attributes.Name = name
            model.Objects.AddPoint(rhino3dm.Point3d(*position), attributes)
    if not model.Write(str(path), 7):
        raise OSError(f"Cannot write {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('obj', type=Path)
    parser.add_argument('positions', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--name', default='BRAS_CR4', help='file name prefix, default BRAS_CR4')
    args = parser.parse_args(argv)

    vertices, faces = read_obj(args.obj)
    kept, dropped = triangles(vertices, faces)
    positions = read_positions(args.positions)
    receivers = [(name, p) for name, p in positions.items() if name.startswith('R')]
    sources = [(name, p) for name, p in positions.items() if name.startswith('S')]
    args.output.mkdir(parents=True, exist_ok=True)
    areas = {}
    for material, points in kept:
        areas[material] = areas.get(material, 0.0) + 0.5 * np.linalg.norm(np.cross(points[1] - points[0],
                                                                                    points[2] - points[0]))
    print(f"{args.obj.name}: {len(kept)} triangles ({dropped} degenerate or duplicate dropped), "
          f"{sum(areas.values()):.1f} m2")
    print('  ' + ' | '.join(f"{m} {a:.1f} m2" for m, a in sorted(areas.items())))
    for name, position in sources:
        path = args.output / f"{args.name}_{name}.3dm"
        write_model(path, kept, (name, position), receivers)
        print(f"  wrote {path} ({name}, receivers {' '.join(r for r, _ in receivers)})")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
