"""Check the actual eye surface after the dragon study has passed through STL."""
from pathlib import Path

import numpy as np
import pytest

from minimaster.character import mhbase


@pytest.mark.skipif(not mhbase.available(), reason="CC0 MakeHuman assets not fetched")
@pytest.mark.parametrize("style,face", [
    ((), (0, 0, 0)),
    (("ram", "low", "pebble", .75), (-1, 1, 1)),
    (("crown", "sail", "keel", 1.4), (1, -1, -1)),
])
def test_dragon_eyes_sit_behind_both_lids(tmp_path, monkeypatch, style, face):
    pytest.importorskip("scipy")
    pytest.importorskip("manifold3d")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import species_study as study
    from dragon_head import eye_frame

    muzzle, jaw, brow = face
    study.study(tmp_path, ["dragon"], style=study.DragonStyle(*style), muzzle=muzzle, jaw=jaw, brow=brow)
    mesh = study.read_stl(tmp_path / "dragon.stl")
    if not style:
        assert len(mesh.faces) == 621822
    if style and style[0] == "crown":
        assert mesh.vertices[:, 2].max() > 54
    if style and style[0] == "ram":
        horns = mesh.vertices[mesh.vertices[:, 2] > 26]
        assert np.max(abs(horns[:, 0])) > 20
    head = study.solid(mesh.scaled(1/study.MM).transform(study.po.MH_TO_Z_UP.T)
                       .translated((0, study.CUT, 0)))
    origin, along, up, normal = eye_frame()

    for side in (1, -1):
        mirror = np.array([side, 1, 1])

        def depth(u, v):
            p = origin + u*along + v*up
            hits = head.ray_cast((p+.5*normal)*mirror, (p-.2*normal)*mirror)
            assert hits
            return (hits[0].position*mirror-p) @ normal

        # Sample the inner corner as well as the globe on either side of the slit.
        # Before the revision the inner corner stood proud of the lower lid.
        for u in (-.21, -.124, .074, .17):
            cornea = depth(u, 0)
            assert min(depth(u, .122), depth(u, -.143)) > cornea + .025
        assert depth(-.048, 0) + .01 < min(depth(-.124, 0), depth(0, 0))
