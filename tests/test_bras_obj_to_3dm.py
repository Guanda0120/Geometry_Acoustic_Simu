"""The BRAS OBJ conversion keeps every non-degenerate triangle on its material layer, once."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bras_obj_to_3dm import main, triangles

from gasim.io.rhino import read_3dm


def test_degenerate_and_duplicate_triangles_are_dropped():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]], dtype=float)
    faces = [('A', [0, 1, 2]), ('A', [2, 1, 0]), ('B', [0, 1, 3])]  # duplicate, then collinear
    kept, dropped = triangles(vertices, faces)
    assert [material for material, _ in kept] == ['A'] and dropped == 2


def test_quads_are_fanned_into_triangles():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    kept, dropped = triangles(vertices, [('A', [0, 1, 2, 3])])
    assert len(kept) == 2 and dropped == 0


def test_box_converts_to_one_model_per_source(tmp_path):
    corners = [[x, y, z] for x in (0, 2) for y in (0, 3) for z in (0, 4)]
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    lines = [f'v {x} {y} {z}' for x, y, z in corners] + ['usemtl Wall']
    lines += ['f ' + ' '.join(str(i + 1) for i in quad) for quad in quads]
    (tmp_path / 'box.obj').write_text('\n'.join(lines))
    (tmp_path / 'pos.txt').write_text('X;x;y;z\nS1;1;1;1\nS2;1;2;1\nR1;1;1.5;2\nR2;1.5;2.5;3\n')
    assert main([str(tmp_path / 'box.obj'), str(tmp_path / 'pos.txt'), str(tmp_path), '--name', 'BOX']) == 0
    for source, position in (('S1', [1, 1, 1]), ('S2', [1, 2, 1])):
        model = read_3dm(tmp_path / f'BOX_{source}.3dm')
        assert len(model.polygons) == 12 and {layer for layer, _ in model.polygons} == {'Wall'}
        assert np.allclose(model.source, position)
        assert np.allclose(model.receivers, [[1, 1.5, 2], [1.5, 2.5, 3]])
