"""Try the tunic on different figures. Run with python tools/clothes_studio.py."""

from dataclasses import asdict
from functools import lru_cache
import tkinter as tk

import numpy as np

from clothes_study import (BELT_HALF, BUCKLE_SCALE, BUILDS, CUFF_WIDTH, CUTS,
                           HEM_ROWS, NECK_ROWS, Fitting, Tunic, mounting_plate, export_figure)
from study_window import DARK, StudyWindow
from minimaster.character import portrait as po, shading as sh


VIEWS = {"Front": (0, 4), "Angle": (32, 6), "Side": (87, 5), "Back": (154, 7),
         "Detail": (12, 6), "Full": (18, 5)}
FABRICS = {"Clay": "#aa9c8a", "Pine": "#367975", "Wine": "#95384b"}


@lru_cache(maxsize=1)
def fitting(build):
    return Fitting(*BUILDS[build])


@lru_cache(maxsize=1)
def model(build, cut):
    fit = fitting(build)
    return fit.millimetres(fit.dressed(cut))


def materials(fit, cut, name, vertices):
    """Return the cloth, binding, leather, brass and cord regions of each piece."""
    ids = np.zeros(len(vertices), dtype=int)
    if name == "Tunic":
        x, y, z = vertices.T
        a = np.arctan2(x, z)
        if cut.braid:
            # The loft closes with two return rings at each opening, then
            # appends two cap centres. Follow its rows even over the shoulder.
            rows = ids[:-2].reshape(-1, len(fit.axis))
            rows[:HEM_ROWS+2] = 1
            rows[-NECK_ROWS-1:] = 1
        if cut.belt:
            v = y-fit.belt_line(a)
            ids[abs(v) <= BELT_HALF+1.e-6] = 2
            ids[mounting_plate(a*BUCKLE_SCALE, v) > .042] = 3
    elif name == "Belt":
        x, y, z = vertices.T
        a = np.arctan2(x, z)
        ids.fill(2)
        ids[mounting_plate(a*BUCKLE_SCALE, y-fit.belt_line(a)) > .042] = 3
    elif name in ("Pin", "Buckle"):
        ids.fill(3)
    elif name == "Strap end":
        ids.fill(2)
    elif name.startswith("Lace "):
        ids.fill(4)
    elif cut.braid:
        # Measure along the same shoulder-to-elbow line as the sleeve loft.
        shoulder = fit.joints["l-shoulder"]
        arm = fit.joints["l-elbow"]-shoulder
        mirrored = vertices.copy()
        mirrored[:, 0] = abs(mirrored[:, 0])
        length = np.linalg.norm(arm)
        cuff = length*(.37+.41*cut.sleeve)-(mirrored-shoulder) @ (arm/length)
        ids[cuff < CUFF_WIDTH] = 1
    return ids


def dyed_parts(fit, cut, colour):
    """Separate preview materials for the cloth and leather. STL has no colours."""
    skin = sh.Material(base_color="#baa993", roughness=.72)
    fabric = sh.Material(base_color=FABRICS[colour], roughness=.91)
    shells = [po.Shell(fit.millimetres(m), skin) for m in [fit.body, *fit.eyes]]
    leather = sh.Material(base_color="#684028", roughness=.54)
    brass = sh.Material(base_color="#c99c52", roughness=.32, specular=.67)
    palette = np.array([sh.hex_to_linear(c) for c in
                        (FABRICS[colour], "#aa8657", "#684028", "#c99c52", "#b79168")])
    finishes = {"Belt": leather, "Strap end": leather, "Buckle": brass, "Pin": brass}
    for name, piece in fit.pieces(cut, split_belt=True).items():
        colours = palette[materials(fit, cut, name, piece.vertices)]
        shells.append(po.Shell(fit.millimetres(piece), finishes.get(name, fabric), base_colors=colours))
    return shells


class ClothesStudio(StudyWindow):
    title = "Clothing study"
    filename = "tunic.stl"
    views, presets = VIEWS, CUTS
    write = staticmethod(export_figure)

    def controls(self, panel):
        self.label("Body")
        self.choices(panel, "build", BUILDS, "Broad")
        self.label("Cut")
        for key, title in [("length","Hem length"), ("sleeve","Sleeve length"), ("neck","Neck depth"),
                           ("ease","Looseness"), ("folds","Folds"), ("weave","Weave")]:
            self.slider(key, title, 0, 1)
        self.label("Waist")
        self.choices(panel, "belt", ("Belted", "Loose"), "Belted")
        self.label("Edges")
        self.choices(panel, "braid", ("Braided", "Plain"), "Braided")
        self.label("Preview material")
        self.choices(panel, "colour", FABRICS, "Clay")

    def preset(self, name):
        for key, value in asdict(CUTS[name]).items():
            if key == "belt":
                value = "Belted" if value else "Loose"
            if key == "braid":
                value = "Braided" if value else "Plain"
            self.values[key].set(value)
        self.changed()

    @staticmethod
    def dimensions(mesh):
        return np.ptp(mesh.vertices, axis=0)

    @staticmethod
    def render(args, size):
        build, colour, view = (args.pop(k) for k in ("build", "colour", "view"))
        args["belt"] = args["belt"] == "Belted"
        args["braid"] = args["braid"] == "Braided"
        cut = Tunic(**args)
        mesh = model(build, cut)
        if colour == "Clay":
            shells = [po.Shell(mesh, sh.Material(base_color=FABRICS[colour], roughness=.78))]
        else:
            shells = dyed_parts(fitting(build), cut, colour)
        rig = sh.LightRig(key=sh.Light((-.68, .74, .52), "#fff2dc", 1.45),
                          fill=sh.Light((.51, .14, .52), "#dce6ff", .54))
        fit = ([0,-2,37.5], 42) if view == "Full" else ([0,-1,48], 28.6)
        if view == "Detail":
            fit = ([0,-4,54], 12.5)
        azimuth, elevation = VIEWS[view]
        image = po.render_portrait(shells, size=(size, size), azimuth=azimuth, elevation=elevation,
                                   fit=fit, rig=rig, exposure=.94, background=DARK, cache=False)
        return mesh, f"P6\n{size} {size}\n255\n".encode() + image[:, :, :3].tobytes()


if __name__ == "__main__":
    window = tk.Tk()
    ClothesStudio(window)
    window.mainloop()
