"""A cut refits the body without replacing its control vertices."""

from pathlib import Path

import numpy as np
import pytest

from minimaster.character import mhbase


@pytest.fixture
def clothes(monkeypatch):
    pytest.importorskip("manifold3d")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import clothes_study
    return clothes_study


def test_tunic_controls_are_bounded(clothes):
    for name in ("length", "ease", "folds", "sleeve", "neck"):
        for bad in (-.01, 1.01, np.nan):
            with pytest.raises(ValueError):
                clothes.Tunic(**{name: bad})


@pytest.mark.skipif(not mhbase.available(), reason="MakeHuman assets not fetched")
@pytest.mark.parametrize("build,cut", [("Broad", "Travel"), ("Slender", "Long"), ("Stocky", "Short")])
def test_refit_keeps_the_body_and_exports_one_solid(clothes, build, cut, tmp_path):
    fit = clothes.Fitting(*clothes.BUILDS[build])
    donor = fit.body.vertices.copy()
    pattern = clothes.CUTS[cut]
    parts = fit.pieces(pattern)
    for m in parts.values():
        assert m.is_watertight and m.volume() > 0
    assert np.allclose(parts["Right sleeve"].vertices, parts["Left sleeve"].vertices*[-1, 1, 1])
    plain = fit.tunic(clothes.Tunic(belt=False, braid=False, length=0))
    assert plain.bounds[0][1] > parts["Tunic"].bounds[0][1]
    assert np.array_equal(fit.body.vertices, donor)
    mesh = fit.millimetres(fit.dressed(pattern), 75)
    proof = clothes.export_figure(mesh, tmp_path/"outfit.stl")
    assert proof.is_watertight and np.allclose([p[2] for p in proof.bounds], [0, 75])
    assert len(clothes.solid(proof).decompose()) == 1


@pytest.mark.skipif(not mhbase.available(), reason="MakeHuman assets not fetched")
def test_same_pattern_reacts_to_body_and_belt(clothes):
    a, b = (clothes.Fitting(*clothes.BUILDS[name]) for name in ("Broad", "Slender"))
    pattern = clothes.Tunic()
    shirt = a.tunic(pattern)
    assert not np.allclose(shirt.vertices, b.tunic(pattern).vertices)
    loose = clothes.Tunic(belt=False, braid=False)
    mesh = a.dressed(loose)
    assert mesh.is_watertight
    # Removing the belt releases the folds immediately above the buckle.
    def waist_width(m):
        v = m.vertices
        return np.ptp(v[abs(v[:, 1]-a.waist-.27) < .022, 0])

    assert waist_width(a.tunic(loose)) > waist_width(shirt)


@pytest.mark.skipif(not mhbase.available(), reason="MakeHuman assets not fetched")
@pytest.mark.parametrize("build", ["Broad", "Slender", "Stocky"])
def test_no_skin_breaks_through_the_tightest_cut(clothes, build):
    fit = clothes.Fitting(*clothes.BUILDS[build])
    parts = fit.pieces(clothes.Tunic(ease=0., folds=1., sleeve=0.))
    cloth = clothes.md.Manifold.batch_boolean([clothes.solid(p) for p in parts.values()],
                                              clothes.md.OpType.Add)
    # Subtract the clothing. Only the head and four limbs should remain.
    # The first yoke left extra islands over each shoulder.
    exposed = clothes.solid(fit.body) - cloth
    assert len([p for p in exposed.decompose() if p.volume() > 0]) == 5
