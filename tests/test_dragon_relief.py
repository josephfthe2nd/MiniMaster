"""The optional bust study keeps the same mesh through the relief controls."""
from pathlib import Path

import numpy as np
import pytest

from minimaster.character import mhbase


@pytest.fixture
def relief(monkeypatch):
    pytest.importorskip("manifold3d")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import scale_relief
    return scale_relief


def test_shared_bevel_edges_split_without_holes_or_reversed_faces(relief):
    from minimaster.core.mesh import Mesh
    # All combinations of split edges on a tetrahedron exercise every rotation
    # of the one- and two-edge cases, including adjacent faces with different cuts.
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    edges = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    for code in range(64):
        active = edges[(code & (1 << np.arange(6))) != 0]
        table = np.full((4, 4), -1)
        i, j = active.T
        table[i, j] = table[j, i] = 4 + np.arange(len(i))
        mids = table[f, f[:, [1, 2, 0]]].T
        mesh = Mesh(np.vstack([v, (v[i] + v[j])/2]), relief.split_faces(f, mids))
        assert len(mesh.faces) == 4 + 2*len(i)
        assert mesh.is_watertight and mesh.volume() == pytest.approx(1/6)


def test_face_controls_have_distinct_targets_and_keep_the_socket_fixed(relief):
    from minimaster.core.mesh import Mesh
    from dragon_head import eye_frame

    origin, along, up, normal = eye_frame()
    points = np.array([[.3, 8., 3.], [.52, 7.5, 1.45], origin+.31*up+.12*normal,
                       origin+.12*normal, origin+.129*up, [1., 5., .21]])
    points = np.vstack([points, points*[-1, 1, 1]])
    mesh = Mesh(points, np.array([[0, 1, 2]]))
    layers = relief.Relief(mesh, np.zeros((len(points), 3, 3)))
    delta = layers.apply(muzzle=1, jaw=1, brow=1).vertices - points
    assert delta[0, 2] > .4 and delta[1, 0] > .1 and delta[2] @ normal > .1
    assert np.allclose(delta[3:6], 0)
    assert np.allclose(delta[:6]*[-1, 1, 1], delta[6:])
    assert np.allclose(layers.apply(muzzle=-1, jaw=-1, brow=-1).vertices, points-delta)
    for key in ("muzzle", "jaw", "brow"):
        with pytest.raises(ValueError):
            layers.apply(**{key: -1.1})


def test_dragon_options_reject_unknown_types_and_unsupported_spacing(relief):
    for key in ("horn", "crest", "scale"):
        with pytest.raises(ValueError):
            relief.DragonStyle(**{key: "unknown"})
    for size in (.74, 1.41, np.nan):
        with pytest.raises(ValueError):
            relief.DragonStyle(size=size)


@pytest.mark.skipif(not mhbase.available(), reason="CC0 MakeHuman assets not fetched")
def test_dragon_relief_is_independent_and_clears_the_eyes(relief):
    import species_study as study
    from dragon_head import dragon, eye_frame

    raw = dragon(study.bust())
    layers = relief.dragon_layers(raw, study.CUT)
    base = layers.apply(0, 0, 0)
    assert np.array_equal(base.vertices[:len(raw.vertices)], raw.vertices)
    assert len(raw.faces) < len(base.faces) < 2*len(raw.faces)
    origin, along, up, normal = eye_frame()
    v = base.vertices.copy()
    v[:, 0] = np.abs(v[:, 0])
    x, y, z = ((v-origin) @ np.array([along, up, normal]).T).T
    eye = (abs(x) < .18) & (abs(y) < .14) & (abs(z) < .29)
    assert eye.any()
    for index, weights in enumerate(np.eye(3)):
        result = layers.apply(*weights)
        delta = result.vertices - base.vertices
        assert np.array_equal(result.faces, base.faces)
        assert np.allclose(delta, layers.offsets[:, index])
        assert np.allclose(delta[eye], 0)
        assert np.max(np.linalg.norm(delta, axis=1)) > .04
    mid = layers.apply(.5, .5, .5)
    assert np.allclose(mid.vertices, (layers.apply().vertices+base.vertices)/2)
    with pytest.raises(ValueError):
        layers.apply(plates=1.1)
