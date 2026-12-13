"""MiniMaster command line: launch the studio or run headless operations.

    minimaster                     launch the GUI
    minimaster templates           list starter templates
    minimaster new NAME -o f.mmp   start a project from a template
    minimaster export f.mmp -o out.stl [--pose P] [--size medium | --height MM]
    minimaster preview f.mmp -o out.png [--pose P]
    minimaster validate f.mmp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .character.printprep import SIZE_PRESETS as SIZE_PRESETS_CHAR
from .export import SIZE_PRESETS, ExportError, assemble_body, export_stl
from .scene import Scene
from .templates import list_templates, load_template


def _add_pose_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--pose",
        default="__active__",
        help="pose name to apply (default: the scene's active pose); use 'rest' for the rest pose",
    )


def _resolve_pose(arg: str) -> str | None:
    return None if arg == "rest" else arg


def _load_scene(path: str) -> Scene | None:
    """Load a scene, or print the CLI-convention error and return None."""
    try:
        return Scene.load(path)
    except Exception as exc:
        print(f"error: could not load {path}: {exc}", file=sys.stderr)
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minimaster",
        description="Design, rig, pose, and export 3D-printable miniatures.",
    )
    parser.add_argument("--version", action="version", version=f"minimaster {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="launch the studio (default)")
    create = sub.add_parser("creator", help="open the unified character editor")
    create.add_argument("file", nargs="?", help="a .mmchar character to open")

    sub.add_parser("templates", help="list starter templates")

    p_new = sub.add_parser("new", help="create a project from a starter template")
    p_new.add_argument("template", help="template name (see 'minimaster templates')")
    p_new.add_argument("-o", "--output", required=True, help="output .mmp path")

    p_exp = sub.add_parser("export", help="export a project to binary STL")
    p_exp.add_argument("scene", help="input .mmp project")
    p_exp.add_argument("-o", "--output", required=True, help="output .stl path")
    _add_pose_arg(p_exp)
    group = p_exp.add_mutually_exclusive_group()
    group.add_argument(
        "--size", choices=sorted(SIZE_PRESETS), help="scale figure to a size category"
    )
    group.add_argument("--height", type=float, help="scale figure to this height in mm")
    p_exp.add_argument("--no-base", action="store_true", help="export without the base")
    p_exp.add_argument("--png", help="also write a PNG preview to this path")

    p_pre = sub.add_parser("preview", help="render a PNG preview of a project")
    p_pre.add_argument("scene", help="input .mmp project")
    p_pre.add_argument("-o", "--output", required=True, help="output .png path")
    _add_pose_arg(p_pre)
    p_pre.add_argument("--width", type=int, default=800)
    p_pre.add_argument("--height", type=int, default=800)
    p_pre.add_argument("--azimuth", type=float, default=35.0)
    p_pre.add_argument("--elevation", type=float, default=22.0)
    p_pre.add_argument("--no-base", action="store_true")

    p_val = sub.add_parser("validate", help="check a project file and its geometry")
    p_val.add_argument("scene", help="input .mmp project")

    def _add_size(p):
        g = p.add_mutually_exclusive_group()
        g.add_argument("--size", choices=sorted(SIZE_PRESETS))
        g.add_argument("--height", type=float)

    # -- dynamic body mesh (pure-Python isosurface, no Blender) ----------
    p_bake = sub.add_parser(
        "bake",
        help="fuse the shapes into ONE continuous skinned body (STL or PNG)")
    p_bake.add_argument("scene", help="input .mmp project")
    p_bake.add_argument("-o", "--output", required=True,
                        help="output path; .stl bakes a solid, .png renders the body")
    _add_pose_arg(p_bake)
    _add_size(p_bake)
    p_bake.add_argument("--method", choices=["tube", "fuse"], default="tube",
                        help="tube = skinned quad tubes along the bones (default); "
                             "fuse = SDF blend of the shapes")
    p_bake.add_argument("--resolution", type=float, default=0.5,
                        help="[fuse] voxel size in scene units (smaller = smoother, slower)")
    p_bake.add_argument("--blend", type=float, default=0.8,
                        help="[fuse] smooth-union width within each part")
    p_bake.add_argument("--all-shapes", action="store_true",
                        help="[fuse] fuse gear/detail too (default keeps them out)")
    p_bake.add_argument("--no-base", action="store_true")
    p_bake.add_argument("--smooth", action="store_true",
                        help="PNG only: smooth shading (default flat, for the chunky look)")
    p_bake.add_argument("--azimuth", type=float, default=35.0, help="PNG only")
    p_bake.add_argument("--elevation", type=float, default=14.0, help="PNG only")
    p_bake.add_argument("--res", type=int, nargs=2, default=[700, 900], help="PNG size")

    # -- realistic Character Lab ------------------------------------------
    p_char = sub.add_parser(
        "character",
        help="build a realistic morphable human (needs the CC0 assets)")
    p_char.add_argument("-o", "--output",
                        help="output path: .stl to print, .png to render "
                             "(required unless only listing sliders or kinds)")
    p_char.add_argument("--gender", type=float, default=0.5,
                        help="0 = female, 1 = male")
    p_char.add_argument("--age", type=float, default=0.5,
                        help="0 baby, 0.1875 child, 0.5 young, 1 old")
    p_char.add_argument("--muscle", type=float, default=0.5)
    p_char.add_argument("--weight", type=float, default=0.5)
    p_char.add_argument("--body-height", type=float, default=0.5,
                        dest="body_height", help="body build height 0..1")
    p_char.add_argument("--african", type=float, default=0.0)
    p_char.add_argument("--asian", type=float, default=0.0)
    p_char.add_argument("--caucasian", type=float, default=1.0)
    p_char.add_argument("--morph", action="append", default=[],
                        metavar="NAME=VALUE",
                        help="extra morph target, repeatable "
                             "(e.g. --morph nose/nose-curve-convex=0.8)")
    p_char.add_argument("--size", choices=sorted(SIZE_PRESETS_CHAR),
                        help="print size category")
    p_char.add_argument("--height", type=float, help="print height in mm")
    p_char.add_argument("--subdivide", type=int, default=None,
                        help="Catmull-Clark levels of the body (default: 1 when an appendage's root is "
                             "welded into the skin, which moves the subdivided skin, else 0)")
    p_char.add_argument("--no-base", action="store_true")
    p_char.add_argument("--azimuth", type=float, default=18.0)
    p_char.add_argument("--elevation", type=float, default=5.0)
    p_char.add_argument("--res", type=int, nargs=2, default=[500, 780])
    p_char.add_argument("--face", action="store_true",
                        help="PNG only: frame the head")
    p_char.add_argument("--eye-color", default="#5b7c8d")
    p_char.add_argument("--slider", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="named slider, repeatable "
                             "(e.g. --slider nose.nose_curve=0.8)")
    p_char.add_argument("--list-sliders", nargs="?", const="", metavar="FILTER",
                        help="list the slider catalog and exit")
    p_char.add_argument("--character", help="load a .mmchar file")
    from .character import design
    p_char.add_argument("--form", choices=design.FORMS, help="character or species study")
    p_char.add_argument("--outfit", choices=["off", *design.CUTS], help="apply a tunic preset")
    p_char.add_argument("--fabric", choices=design.FABRICS, help="tunic preview finish")
    p_char.add_argument("--bust", action=argparse.BooleanOptionalAction,
                        help="derive a printable bust or restore the whole figure")
    p_char.add_argument("--dragon-preset", choices=design.DRAGONS)
    p_char.add_argument("--save-character", help="write the .mmchar file")
    p_char.add_argument("--randomize-face", type=int, metavar="SEED",
                        help="plausible random facial variation")
    p_char.add_argument("--add", action="append", default=[], metavar="KIND[:k=v,...]",
                        help="add an appendage, repeatable: wing, tail, horn or harvest "
                             "(an extra limb), e.g. --add wing:style=feathered,span=15 "
                             "--add tail:length=8 --add horn:side=left; also side=, "
                             "preset=, scale=, roll=, offset=, at=X/Y/Z, id=")
    p_char.add_argument("--remove", action="append", default=[], metavar="ID",
                        help="remove an appendage of a loaded --character by id "
                             "(e.g. wing-1), repeatable")
    p_char.add_argument("--list-kinds", action="store_true",
                        help="list the appendage kinds with their parameters and exit")
    p_char.add_argument("--pose", action="append", default=[],
                        metavar="ID[.l|.r]:control=value,...",
                        help="pose an appendage, repeatable (e.g. --pose wing-1:fold=0.6 "
                             "--pose wing-1.r:raise_=20 --pose wing-1:preset=folded); "
                             "saved with --save-character")
    p_char.add_argument("--fit-base", action="store_true",
                        help="STL with appendages: widen the base to carry wings that "
                             "overhang it")
    p_char.add_argument("--force", action="store_true",
                        help="STL with appendages: write the file even when the "
                             "printability report blocks it")
    p_char.add_argument("--no-anatomy", action="store_true",
                        help="do not adapt the body to its appendages (broader chest "
                             "for wings, ...); saved with --save-character")
    p_char.add_argument("--anatomy-cap", type=float, metavar="X",
                        help="largest body adaptation any slider may take from the "
                             "appendages (default 1.0); saved with --save-character")
    p_char.add_argument("--no-junction", action="store_true",
                        help="leave the skin as it is around the appendages (by default it "
                             "flows into their roots: fillet, mounds); saved with "
                             "--save-character")
    p_char.add_argument("--junction", action="store_true",
                        help="switch the skin junction back on in a loaded character that "
                             "has it off; saved with --save-character")
    p_char.add_argument("--no-collar", action="store_true",
                        help="no root seam: the skin is not welded onto the appendages' roots (the "
                             "bare junction); --no-junction switches it off too; saved with "
                             "--save-character")
    p_char.add_argument("--collar", action="store_true",
                        help="the default root seam again (the skin welded onto the roots, weld.py) "
                             "in a loaded character that has it off or asks for the old collar; "
                             "saved with --save-character")
    p_char.add_argument("--collar-shell", action="store_true",
                        help="the round-4 root collar (a thin shell over the skin, collar.py) "
                             "instead of the weld; saved with --save-character")
    p_char.add_argument("--layers", metavar="bone,muscle,skin",
                        help="PNG only: draw the anatomical layers of the appendages that have "
                             "them (a tail: its caudal vertebrae, muscle sleeve and skin) instead "
                             "of the skin shell; e.g. --layers bone,muscle --cut")
    p_char.add_argument("--cut", action="store_true",
                        help="with --layers: cut the figure and the outer layers along the "
                             "appendage's sagittal plane (look from azimuth 90) to see inside")

    # -- Blender backend (optional) --------------------------------------

    p_fuse = sub.add_parser(
        "fuse", help="[Blender] union the shells into one watertight solid STL")
    p_fuse.add_argument("scene")
    p_fuse.add_argument("-o", "--output", required=True, help="output .stl path")
    _add_pose_arg(p_fuse)
    _add_size(p_fuse)
    p_fuse.add_argument("--method", choices=["voxel", "boolean"], default="voxel",
                        help="voxel = watertight organic solid; boolean = hard edges")
    p_fuse.add_argument("--voxel", type=float, default=0.6,
                        help="voxel size in mm for --method voxel")
    p_fuse.add_argument("--subdiv", type=int, default=0)
    p_fuse.add_argument("--no-base", action="store_true")

    p_hq = sub.add_parser(
        "hq-render", help="[Blender] Cycles render (lit, shadowed, materials)")
    p_hq.add_argument("scene")
    p_hq.add_argument("-o", "--output", required=True, help="output .png path")
    _add_pose_arg(p_hq)
    _add_size(p_hq)
    p_hq.add_argument("--union", choices=["none", "voxel", "boolean"], default="none")
    p_hq.add_argument("--voxel", type=float, default=0.6)
    p_hq.add_argument("--subdiv", type=int, default=0)
    p_hq.add_argument("--smooth", action="store_true", help="smooth shading")
    p_hq.add_argument("--samples", type=int, default=48)
    p_hq.add_argument("--res", type=int, nargs=2, default=[600, 600])
    p_hq.add_argument("--azimuth", type=float, default=335.0)
    p_hq.add_argument("--elevation", type=float, default=16.0)
    p_hq.add_argument("--transparent", action="store_true")
    p_hq.add_argument("--no-base", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "gui"

    if command == "creator":
        from .creator_app import run
        run(args.file)
        return 0

    if command == "gui":
        from .app import run_app  # tkinter imported only when actually needed

        run_app()
        return 0

    if command == "templates":
        names = list_templates()
        if not names:
            print("no templates installed")
        for name in names:
            print(name)
        return 0

    if command == "new":
        try:
            scene = load_template(args.template)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            return 2
        out = Path(args.output)
        scene.save(out)
        print(f"created {out} from template {args.template!r}")
        return 0

    if command == "export":
        scene = _load_scene(args.scene)
        if scene is None:
            return 2
        try:
            report = export_stl(
                scene,
                args.output,
                pose_name=_resolve_pose(args.pose),
                size=args.size,
                height=args.height,
                with_base=not args.no_base,
            )
        except (ExportError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        sx, sy, sz = report["size_mm"]
        print(
            f"wrote {report['path']}: {report['triangles']} triangles, "
            f"{sx:.1f} x {sy:.1f} x {sz:.1f} mm, "
            f"{report['volume_mm3'] / 1000.0:.1f} cm3, "
            f"watertight={report['watertight']}"
        )
        if args.png:
            from .render import render_scene

            render_scene(
                scene,
                path=args.png,
                pose_name=_resolve_pose(args.pose),
                with_base=not args.no_base,
            )
            print(f"wrote {args.png}")
        return 0

    if command == "preview":
        from .render import render_scene

        scene = _load_scene(args.scene)
        if scene is None:
            return 2
        try:
            render_scene(
                scene,
                path=args.output,
                pose_name=_resolve_pose(args.pose),
                with_base=not args.no_base,
                size=(args.width, args.height),
                azimuth=args.azimuth,
                elevation=args.elevation,
            )
        except (KeyError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.output}")
        return 0

    if command == "validate":
        try:
            scene = Scene.load(args.scene)
        except Exception as exc:
            print(f"invalid scene file: {exc}", file=sys.stderr)
            return 2
        problems = []
        for shape, mesh in scene.build_shape_meshes(None):
            rep = mesh.integrity_report()
            if not rep["watertight"]:
                problems.append(f"shape {shape.name!r}: {rep}")
        for pose_name in scene.poses:
            merged = scene.build_merged_mesh(pose_name)
            rep = merged.integrity_report()
            if not rep["watertight"]:
                problems.append(f"pose {pose_name!r}: merged mesh not watertight")
        if problems:
            print(f"{args.scene}: PROBLEMS FOUND", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            return 1
        print(
            f"{args.scene}: ok ({len(scene.shapes)} shapes, "
            f"{len(scene.armature)} joints, {len(scene.poses)} poses)"
        )
        return 0

    if command == "bake":
        scene = _load_scene(args.scene)
        if scene is None:
            return 2
        pose = _resolve_pose(args.pose)
        exclude = () if args.all_shapes else None
        out = Path(args.output)
        if out.suffix.lower() == ".png":
            from .core import bodymesh, tubemesh
            from .core.mesh import Mesh
            from .bases import build_base
            from .render import render_meshes, write_png

            # per-region parts keep each limb its own color
            if args.method == "tube":
                parts = tubemesh.tube_body_regions(scene, pose_name=pose)
            else:
                kw = {} if exclude is None else {"exclude": exclude}
                parts = bodymesh.body_regions(
                    scene, args.resolution, args.blend, pose, **kw)
            if not parts:
                print("error: scene baked to an empty body", file=sys.stderr)
                return 2
            colored = [(mesh, color) for _, mesh, color in parts]
            skins = scene.armature.skin_matrices(scene.resolve_pose(pose))
            if args.method == "fuse":  # tube already retains eyes/brows on the head
                for s in scene.shapes:  # overlay eyes so the face still reads
                    if not any(k in s.name for k in ("eye", "brow")):
                        continue
                    m = s.build_mesh()
                    if s.bone in skins:
                        m = m.transform(skins[s.bone])
                    colored.append((m, s.color))
            fig = Mesh.merge([m for m, _ in colored])
            lo, hi = fig.bounds
            c = (lo + hi) / 2.0
            colored = [(m.translated([-c[0], -c[1], -lo[2]]), col)
                       for m, col in colored]
            if not args.no_base:
                base = build_base(scene.base)
                if base is not None:
                    colored.append((base, "#6e6a63"))
            write_png(out, render_meshes(
                colored, size=tuple(args.res),
                azimuth=args.azimuth, elevation=args.elevation,
                shading="smooth" if args.smooth else "flat"))
            print(f"wrote {out}")
            return 0

        from .core.stl import write_stl

        try:
            mesh, rep = assemble_body(
                scene, pose_name=pose, method=args.method,
                resolution=args.resolution, blend=args.blend,
                size=args.size, height=args.height,
                with_base=not args.no_base, exclude=exclude)
        except (ExportError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        write_stl(mesh, out, name=scene.name)
        lo, hi = mesh.bounds
        sx, sy, sz = (hi - lo)
        extra = f", blend={rep['blend']:.2f}" if "blend" in rep else ""
        note = "" if rep["watertight"] else "  (NOT watertight)"
        print(f"wrote {out}: {rep['method']} method, {rep['triangles']} triangles, "
              f"{sx:.1f} x {sy:.1f} x {sz:.1f} mm{extra}, "
              f"watertight={rep['watertight']}{note}")
        return 0

    if command == "character":
        from .character import collar as collar_mod
        from .character import mhbase, portrait, printprep
        from .character import weld as weld_mod

        if args.list_kinds:
            from .character import kinds
            print(kinds.format_kinds())
            return 0
        if args.output is None and args.list_sliders is None:
            print("error: character needs -o/--output (or --list-sliders / --list-kinds)",
                  file=sys.stderr)
            return 2
        if not mhbase.available():
            print("error: the CC0 MakeHuman assets are not installed.\n"
                  "       run: python tools/fetch_makehuman_assets.py",
                  file=sys.stderr)
            return 2
        from .character.sliders import Character, SliderCatalog, randomize

        base, lib = mhbase.load()
        catalog = SliderCatalog(lib.names)

        if args.list_sliders is not None:
            flt = args.list_sliders
            shown = catalog.find(flt) if flt else catalog.sliders
            group = None
            for sl in shown:
                head = f"{sl.group} / {sl.region}"
                if head != group:
                    group = head
                    print(f"\n[{head}]")
                rng = f"{sl.lo:+.0f}..{sl.hi:+.0f}" if sl.kind != "choice" \
                    else f"0..{len(sl.options) - 1}"
                mark = " (sided)" if sl.sided else ""
                print(f"  {sl.key:38s} {rng:>8s}  {sl.label}{mark}")
            print(f"\n{len(shown)} of {len(catalog)} sliders")
            return 0

        try:
            doc = Character.load(args.character) if args.character else Character()
        except (OSError, ValueError, TypeError) as exc:
            print(f"error: cannot open character: {exc}", file=sys.stderr)
            return 2
        if not args.character:
            doc.macro.update(
                gender=args.gender, age=args.age, muscle=args.muscle,
                weight=args.weight, height=args.body_height,
                african=args.african, asian=args.asian,
                caucasian=args.caucasian)
        if args.randomize_face is not None:
            doc.sliders.update(randomize(catalog, seed=args.randomize_face))
        for spec in args.slider:
            if "=" not in spec:
                print(f"error: --slider wants KEY=VALUE, got {spec!r}",
                      file=sys.stderr)
                return 2
            key, _, val = spec.partition("=")
            key = key.strip()
            if key not in catalog:
                near = [x.key for x in catalog.find(key.split(".")[-1][:10])][:4]
                print(f"error: unknown slider {key!r}"
                      + (f"; did you mean {near}?" if near else
                         "; try --list-sliders"), file=sys.stderr)
                return 2
            try:
                doc.sliders[key] = float(val)
            except ValueError:
                print(f"error: {val!r} is not a number", file=sys.stderr)
                return 2
        if args.remove or args.add or args.pose or args.no_anatomy \
                or args.anatomy_cap is not None or args.no_junction or args.junction \
                or args.no_collar or args.collar or args.collar_shell:
            from .character import kinds
            try:
                for spec_id in args.remove:
                    if not doc.remove_appendage(spec_id):
                        have = ", ".join(a.id for a in doc.appendages) or "none"
                        raise ValueError(f"no appendage {spec_id!r} to remove "
                                         f"(the character has: {have})")
                for text in args.add:
                    doc.appendages.append(
                        kinds.add_from_text(text, doc.appendages, base=base, lib=lib))
                for text in args.pose:
                    kinds.apply_pose(*kinds.pose_from_text(text, doc.appendages))
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            if args.no_anatomy:
                doc.anatomy["enabled"] = False
            if args.anatomy_cap is not None:
                doc.anatomy["cap"] = args.anatomy_cap
            if args.no_junction:
                doc.anatomy["junction"] = False
            elif args.junction:
                doc.anatomy.pop("junction", None)
            if args.no_collar:
                doc.anatomy["collar"] = False
            elif args.collar_shell:
                doc.anatomy["collar"] = "shell"
            elif args.collar:
                doc.anatomy.pop("collar", None)
        if doc.creator or any(v is not None for v in
                              (args.form, args.outfit, args.fabric, args.bust, args.dragon_preset)):
            from .character import design, lab
            editor = lab.Lab(lab.Resources(base, lib), doc, threaded=False, levels=args.subdivide)
            try:
                if args.layers or args.morph:
                    raise ValueError("Raw morph targets and anatomy layers require the original body view.")
                changes = {k: getattr(args, k) for k in ("form", "bust", "fabric") if getattr(args, k) is not None}
                if args.outfit is not None:
                    changes["clothes"] = args.outfit != "off"
                    if changes["clothes"]:
                        changes["cut"] = design.CUTS[args.outfit]
                if args.dragon_preset:
                    changes["form"] = "dragon"
                    changes["dragon"] = dict(design.DRAGON,
                        **dict(zip(design.DRAGON_KEYS, design.DRAGONS[args.dragon_preset])))
                doc.creator = design.update(doc.creator, **changes)
                if args.save_character:
                    doc.save(args.save_character)
                out = Path(args.output)
                if out.suffix.lower() == ".png":
                    editor.view.azimuth, editor.view.elevation = args.azimuth, args.elevation
                    if args.face:
                        editor.portrait(refresh=False)
                    else:
                        editor.frame_content(refresh=False)
                    frame = editor.engine.render_final(doc, editor.view, tuple(args.res),
                                                       levels=editor.final_levels())
                    portrait.write_png(out, frame.image)
                else:
                    report = editor.export_stl(out, size=args.size, height=args.height,
                                               with_base=False if args.no_base else None,
                                               fit_base=True if args.fit_base else None, force=args.force)
                    print(report.as_text())
                print(f"wrote {out}")
                return 0
            except lab.ExportBlocked as exc:
                print(exc.result.as_text(), file=sys.stderr)
                return 2
            except (ValueError, RuntimeError, OSError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            finally:
                editor.close()
        if args.save_character:
            doc.save(args.save_character)
            print(f"wrote {args.save_character}")

        # the body the character is built with = the user's sliders + what the enabled
        # appendages ask of it (a derived layer, recomputed here and never saved)
        weights = doc.effective_target_weights(catalog)
        if doc.appendages:
            for note in doc.effective(catalog)[2]:
                print(f"body adapted: {note}")
        for spec in args.morph:
            if "=" not in spec:
                print(f"error: --morph wants NAME=VALUE, got {spec!r}",
                      file=sys.stderr)
                return 2
            name, _, val = spec.partition("=")
            name = name.strip()
            if name not in lib:
                near = lib.find(name.split("/")[-1][:12])[:4]
                print(f"error: unknown morph {name!r}"
                      + (f"; did you mean {near}?" if near else ""),
                      file=sys.stderr)
                return 2
            try:
                weights[name] = weights.get(name, 0.0) + float(val)
            except ValueError:
                print(f"error: {val!r} is not a number", file=sys.stderr)
                return 2
        verts = lib.apply(base.verts, weights)

        out = Path(args.output)
        placed = []
        if doc.appendages:
            import warnings
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                placed = doc.instantiate_appendages(base, verts, lib)
            for w in caught:
                print(f"warning: {w.message}", file=sys.stderr)
            print("appendages: " + (", ".join(p.name for p in placed) or "none built"))
        # the skin moulds around the appendages' roots (junction.py): the appendages were
        # placed on the undeformed ``verts``; everything that MESHES the body (the picture, the
        # STL, the printability report) uses ``body_verts``
        body_verts = doc.shaped_body(base, verts, placed)
        seam = weld_mod.seam(doc)
        if args.subdivide is None:
            # a character whose roots are welded is meshed at level 1 unless asked otherwise (one decision, from
            # the records, shared with the lab: weld.default_levels); level 0 is the 0.28-unit cage
            args.subdivide = weld_mod.default_levels(doc)
            if args.subdivide:
                why = ("weld" if seam == "weld" and weld_mod.wants_weld(doc.appendages) else
                       "collars" if seam == "collar" and collar_mod.wants_collar(doc.appendages, True) else "fit")
                print(f"note: the body is subdivided once (--subdivide {args.subdivide}) for the roots' "
                      f"{why}; --subdivide 0 draws the cage")
        elif (placed and seam == "collar" and args.subdivide < collar_mod.MIN_LEVEL
              and collar_mod.wants_collar(placed, True)):
            print("note: the root collar needs a subdivided body (--subdivide 1 or 2); it is not drawn at level 0")
        elif placed and seam == "weld" and args.subdivide < weld_mod.MIN_LEVEL and weld_mod.wants_weld(placed):
            print("note: at --subdivide 0 the skin is welded onto the roots on the coarse cage itself "
                  "(--subdivide 1 or 2 for a smooth weld)")
        if out.suffix.lower() == ".png":
            if args.layers:
                from .character import ecorche
                try:
                    shells = ecorche.layer_shells(
                        base, body_verts, placed, args.layers, cut=args.cut,
                        levels=args.subdivide, eye_color=args.eye_color, weld=seam == "weld")
                except ValueError as exc:
                    print(f"error: --layers: {exc}", file=sys.stderr)
                    return 2
            else:
                shells = portrait.character_shells(
                    base, body_verts, eye_color=args.eye_color, levels=args.subdivide)
                # the skin welded onto the roots (weld.py): the body's own mesh, moved
                if placed and seam == "weld":
                    b0 = shells[0]
                    shells[0] = portrait.Shell(weld_mod.welded_shell_mesh(b0.mesh, placed), b0.material, b0.ao,
                                               b0.ao_strength, b0.base_colors)
                # appendages come out in the MakeHuman frame (Y up); the renderer is Z up
                shells += [portrait.Shell(p.mesh().transform(portrait.MH_TO_Z_UP), p.material)
                           for p in placed]
                # the round-4 root collars (collar.py), only when the document asks for them instead
                shells += [portrait.Shell(m.transform(portrait.MH_TO_Z_UP), mat)
                           for _, _, m, mat in collar_mod.collar_shells(
                               base, body_verts, placed, levels=args.subdivide,
                               skin=collar_mod.skin_from_shell(shells[0].mesh),
                               enabled=seam == "collar")]
            fit = None
            if args.face:
                import numpy as _np
                lo_b, hi_b = shells[0].mesh.bounds
                # a head is ~1/7.5 of standing height; frame it from the mesh
                # rather than a constant so it tracks every proportion slider
                head_h = (hi_b[2] - lo_b[2]) / 7.5
                fit = (_np.array([0.0, 0.0, hi_b[2] - 0.52 * head_h]),
                       head_h * 0.80)
            img = portrait.render_portrait(
                shells, size=tuple(args.res), azimuth=args.azimuth,
                elevation=args.elevation, fit=fit)
            portrait.write_png(out, img)
            print(f"wrote {out}")
            return 0

        from .core.stl import write_stl

        try:
            shells = printprep.character_print_shells(
                base, body_verts, levels=args.subdivide)
            if placed and seam == "weld":
                shells[0] = (shells[0][0], weld_mod.welded_shell_mesh(shells[0][1], placed))
            figure = list(shells)
            app_shells = []
            if placed:
                # one named shell per rig piece for a wing or per part of hair / a scatter (the unit
                # the printability report names), one per tail/horn; MakeHuman frame in, Z-up out
                # (a tail's root collar is one more piece of its group: unioned with the tail
                # by the slicer, counted in the connection and the gate, not in the weld or the
                # thickness of the appendage)
                collars: dict = {}
                for owner, cname, cmesh, _ in collar_mod.collar_shells(
                        base, body_verts, placed, levels=args.subdivide,
                        skin=collar_mod.skin_from_shell(shells[0][1]),
                        enabled=seam == "collar"):
                    collars.setdefault(owner.name, []).append((cname, cmesh))
                for p in placed:
                    app_shells.append(p.shells() + collars.get(p.name, []))
                shells = shells + printprep.appendage_print_shells(app_shells)
            mesh, rep = printprep.assemble_character(
                shells, size=args.size, height=args.height,
                with_base=not args.no_base,
                reference=printprep.FIGURE_SHELLS if placed else None,
                fit_base=bool(placed) and args.fit_base)
        except printprep.PrintError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        blocked = False
        report_text = ""
        if placed:
            from .character import print_report
            mm_per_unit = printprep.figure_scale(
                shells, size=args.size, height=args.height,
                reference=printprep.FIGURE_SHELLS)
            prep = print_report.appendage_report(
                app_shells, base, body_verts, mm_per_unit, levels=args.subdivide,
                figure_shells=figure, assembly=rep, body=figure[0][1],
                fused=[p.name for p in placed if p.kind.fused])
            report_text = prep.as_text()
            blocked = bool(prep.blocking)
        if blocked and not args.force:
            print(report_text, file=sys.stderr)
            print("error: the printability report blocks this export; fix the "
                  "appendages or pass --force to write the STL anyway", file=sys.stderr)
            return 3
        write_stl(mesh, out, name="character")
        print(f"wrote {out}")
        print(rep.as_text())
        if report_text:
            print(report_text)
        return 0

    if command in ("fuse", "hq-render"):
        from .blender import BlenderError, BuildOptions, run_build

        common = dict(
            pose=_resolve_pose(args.pose) or "rest",
            size=args.size,
            height=args.height,
            with_base=not args.no_base,
        )
        if command == "fuse":
            opts = BuildOptions(
                union=args.method, voxel=args.voxel, subdiv=args.subdiv,
                stl=args.output, check_watertight=True, **common,
            )
        else:
            opts = BuildOptions(
                union=args.union, voxel=args.voxel, subdiv=args.subdiv,
                smooth=args.smooth, render=args.output, samples=args.samples,
                resolution=tuple(args.res), azimuth=args.azimuth,
                elevation=args.elevation, transparent=args.transparent, **common,
            )
        try:
            run_build(args.scene, opts)
        except BlenderError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.output}")
        return 0

    raise AssertionError(f"unhandled command {command!r}")


if __name__ == "__main__":
    sys.exit(main())
