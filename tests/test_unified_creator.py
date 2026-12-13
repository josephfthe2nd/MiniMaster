"""The same .mmchar controls previews, printed forms and the command line."""

import json

import numpy as np
import pytest

from minimaster.character import design, lab, mhbase
from minimaster.character.sliders import Character
from minimaster.core.stl import read_stl


def test_creator_records_are_opt_in_and_edits_are_atomic(tmp_path):
    doc = lab.LabDocument()
    assert doc.character.to_dict()["version"] == 1
    doc.set_cut("Short")
    doc.set_design(cut={"weave": .33, "belt": False}, fabric="Wine")
    doc.set_design(size="75 mm", base=False)
    outfit = doc.snapshot()
    doc.set_dragon("Ram")
    doc.set_design(dragon={"jaw": -.33})
    assert doc.undo()
    assert doc.undo()
    assert doc.snapshot() == outfit
    assert doc.redo()
    doc.set_design(form="human")
    path = doc.save(tmp_path/"paper")
    data = json.loads(path.read_text())
    assert data["version"] == 3
    assert data["creator"]["cut"]["weave"] == .33
    assert data["creator"]["dragon"]["horn"] == "ram"
    assert design.print_options(doc.character)["height"] == 75
    doc.new()
    doc.load(path)
    assert not doc.dirty and doc.character.to_dict() == data
    before = doc.snapshot()
    for args in (dict(form="other"), dict(cut={"neck":2}), dict(dragon={"jaw":np.nan}),
                 dict(bust=1), dict(fabric="unknown")):
        with pytest.raises(lab.LabError):
            doc.set_design(**args)
        assert doc.snapshot() == before
    future = {"future": [1, 2], "cut": {"future_trim": "embroidered"}}
    data["creator"].update(future)
    assert Character.from_dict(data).to_dict() == data


@pytest.fixture
def editor():
    pytest.importorskip("manifold3d")
    pytest.importorskip("scipy")
    if not mhbase.available():
        pytest.skip("CC0 assets not installed")
    app = lab.Lab(size=(350, 420), threaded=False)
    app.doc.set_build("Broad")
    app.doc.set_design(size="75 mm", base=False, fabric="Pine")
    app.doc.set_cut("Travel")
    yield app
    app.close()


def test_one_face_and_tunic_survive_three_views_and_reload(editor, tmp_path):
    from minimaster.character.studies.centaur_study import solid
    e, d = editor, editor.doc
    d.set_slider("nose.nose_curve", -.45)
    d.set_design(cut={"neck":.64})
    original = d.snapshot()
    first = tmp_path/"first.stl"
    e.export_stl(first)
    assert read_stl(first).is_watertight
    d.set_design(bust=True)
    second = tmp_path/"bust.stl"
    e.export_stl(second)
    full, bust = read_stl(first), read_stl(second)
    assert np.isclose(bust.bounds[1][2], 75.) and len(solid(bust).decompose()) == 1
    assert np.ptp(bust.vertices[:, 0]) > np.ptp(full.vertices[:, 0])
    before = d.snapshot()
    e.portrait()
    assert before == d.snapshot()
    png = tmp_path/"portrait.png"
    task = e.png_async(png)
    assert task.wait() and task.error is None
    assert png.read_bytes().startswith(b"\x89PNG")
    assert e.engine.stats["creator"] == 2
    d.set_design(bust=False)
    last = tmp_path/"last.stl"
    e.export_stl(last)
    assert e.engine.stats["creator"] == 2
    assert first.read_bytes() == last.read_bytes()
    d.set_design(bust=True)
    d.set_slider("chin.chin_width", .65)
    d.set_design(form="human", bust=False)
    saved = d.save(tmp_path/"after.mmchar")
    d.new()
    d.load(saved)
    assert d.character.sliders["chin.chin_width"] == .65
    assert d.character.creator["cut"]["neck"] == .64
    assert d.character.creator["cut"]["belt"]
    assert json.loads(original)["macro"] == d.character.macro
    assert e.engine.final_scene(d.character).shells[0].mesh.is_watertight


def test_attached_parts_are_suspended_and_restored(editor):
    e, d = editor, editor.doc
    horn = d.add_appendage("horn")
    tail = d.add_appendage("tail")
    d.set_design(bust=True)
    bust = e.engine.final_scene(d.character)
    assert {item[0] for item in bust.owners} == {None, horn.id}
    d.set_design(bust=False)
    full = e.engine.final_scene(d.character)
    assert {item[0] for item in full.owners} == {None, horn.id, tail.id}
    d.set_dragon("Crown")
    d.set_design(dragon={"jaw": .44})
    dragon = e.engine.final_scene(d.character)
    assert dragon.owners == [(None, "")]
    assert len(d.specs) == 2
    d.set_design(form="human")
    assert len(e.engine.final_scene(d.character).shells) == len(full.shells)


def test_saved_bust_matches_cli(editor, tmp_path):
    from minimaster.__main__ import main
    e = editor
    e.doc.set_design(bust=True, clothes=False)
    saved = e.doc.save(tmp_path/"bust.mmchar")
    a, b = tmp_path/"a.stl", tmp_path/"b.stl"
    e.export_stl(a)
    assert main(["character", "--character", str(saved), "-o", str(b)]) == 0
    assert a.read_bytes() == b.read_bytes()
    assert main(["character", "--character", str(saved), "--face", "-o",
                 str(tmp_path/"face.png")]) == 0


def test_face_edits_keep_the_reptilian_bust_closed(editor):
    from minimaster.character.studies.centaur_study import solid
    e, d = editor, editor.doc
    d.set_design(form="reptile")
    original = e.engine.final_scene(d.character).shells[0].mesh
    # This combination opened a passage when the head was edited before
    # the skin, eyes and scales were united.
    d.set_slider("nose.nose_curve", -.54)
    d.set_slider("cheek.cheek_bones", .69)
    d.set_slider("chin.chin_width", .28)
    edited = e.engine.final_scene(d.character).shells[0].mesh
    assert solid(edited).genus() == 0
    assert edited.is_watertight
    assert np.linalg.norm(edited.vertices-original.vertices, axis=1).max() > .01


def test_creator_file_rejects_invalid_options_without_replacing_document(tmp_path):
    doc = lab.LabDocument()
    doc.set_dragon("Crown")
    bad = tmp_path/"bad.mmchar"
    bad.write_text(json.dumps({"version": 3, "creator": {"dragon": {"horn": "unknown"}}}))
    previous = doc.snapshot()
    with pytest.raises(lab.LabError, match="horn"):
        doc.load(bad)
    assert doc.snapshot() == previous
