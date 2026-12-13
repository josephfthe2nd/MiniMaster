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
    for name in ("length", "ease", "folds", "sleeve", "neck", "weave"):
        for bad in (-.01, 1.01, np.nan):
            with pytest.raises(ValueError):
                clothes.Tunic(**{name: bad})


def test_folds_follow_distance_around_the_cloth_including_the_last_edge(clothes):
    # A short back radius used to compress the same number of pleats into
    # half the fabric. The increment over every edge now follows its length.
    axis = clothes.angles(64)
    radius = 1.5+.52*np.cos(axis)
    arc = clothes.cloth_angle(axis, radius)
    xy = radius[:, None]*np.column_stack((np.sin(axis), np.cos(axis)))
    edges = np.linalg.norm(np.roll(xy, -1, axis=0)-xy, axis=1)
    assert np.allclose(np.diff(np.r_[arc, 2*np.pi]), 2*np.pi*edges/edges.sum())
    angles = np.array([[0., 2*np.pi]])
    folds = clothes.hanging_folds(angles, np.full_like(angles, 3.), 1.)
    assert folds[0, 0] == pytest.approx(folds[0, 1])


def test_weave_turns_continuously_around_a_panel(clothes):
    y = np.linspace(0., 4., 200)
    threads = clothes.weave(0., y, 78)
    assert np.allclose(threads, clothes.weave(2*np.pi, y, 78))
    assert np.ptp(threads) > .006


@pytest.mark.skipif(not mhbase.available(), reason="MakeHuman assets not fetched")
def test_hardware_wraps_the_waist_and_cords_alternate(clothes):
    fit = clothes.Fitting()
    parts = fit.pieces(clothes.Tunic(), split_belt=True)
    # An independent ring surrounds the waist and another frames the buckle.
    for name in ("Belt", "Buckle"):
        assert clothes.solid(parts[name]).genus() == 1
    assert parts["Buckle"].bounds[0][2] > 1.25
    assert parts["Strap end"].bounds[0][1] < fit.waist-1.3
    assert parts["Pin"].bounds[1][2] > parts["Buckle"].bounds[1][2]

    def crossing(number):
        v = parts[f"Lace {number}"].vertices
        return v[abs(v[:, 0]) < .029, 2].max()

    assert crossing(1) > crossing(2) and crossing(4) > crossing(3)
    unbelted = fit.pieces(clothes.Tunic(belt=False), split_belt=True)
    assert not {"Belt", "Buckle", "Pin", "Strap end"}.intersection(unbelted)


@pytest.mark.skipif(not mhbase.available(), reason="MakeHuman assets not fetched")
def test_weave_displaces_cloth_but_leaves_belt_and_binding_smooth(clothes):
    fit = clothes.Fitting()
    bare = fit.tunic(clothes.Tunic(weave=0.))
    textured = fit.tunic(clothes.Tunic(weave=1.))
    assert np.array_equal(bare.faces, textured.faces)
    x, y, z = bare.vertices.T
    centre = fit.belt_line(np.arctan2(x,z))
    distance = np.linalg.norm(textured.vertices-bare.vertices, axis=1)
    assert np.max(distance[abs(y-centre)<.27]) < 1.e-9
    assert np.max(distance[:len(fit.axis)*clothes.HEM_ROWS]) < 1.e-9
    assert np.max(distance[(y<1.) & (y>0.)]) > .005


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
def test_preview_binding_and_buckle_track_the_cut(clothes):
    pytest.importorskip("tkinter")
    from clothes_studio import materials

    fit = clothes.Fitting(*clothes.BUILDS["Broad"])
    for belt in (True, False):
        cut = clothes.Tunic(belt=belt, neck=1., length=.14)
        m = fit.tunic(cut)
        ids = materials(fit, cut, "Tunic", m.vertices)
        assert set(ids) == ({0, 1, 2, 3} if belt else {0, 1})
        rows = ids[:-2].reshape(-1, len(fit.axis))
        assert np.all(rows[2] == 1) and np.all(rows[-3] == 1)
        if belt:
            x, y, z = m.vertices[ids == 3].T
            assert np.all(z > 0)
            assert np.all(abs(y-fit.belt_line(np.arctan2(x,z))) <= clothes.BELT_HALF)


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
