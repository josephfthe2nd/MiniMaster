"""Preview the dragon study and export a single bust. Run with python tools/dragon_studio.py."""

from functools import lru_cache
import tkinter as tk

import numpy as np

from study_window import DARK, StudyWindow
from species_study import CUT, MM, bust, export_bust
from dragon_head import CRESTS, HORNS, dragon
from scale_relief import DragonStyle, SCALE_TYPES, dragon_layers
from minimaster.character import portrait as po, shading as sh


# Horn, crest, scales, spacing, muzzle length, jaw width and brow projection.
PRESETS = {
    "Original": ("swept", "spines", "shield", 1., 0., 0., 0.),
    "Ram": ("ram", "low", "pebble", .84, -.74, .92, .73),
    "Crown": ("crown", "sail", "keel", 1.17, .84, -.66, -.42),
}
VIEWS = {"Front": (0, 4), "Angle": (42, 7), "Side": (90, 5), "Back": (146, 10), "Face": (47, 8)}


@lru_cache(maxsize=1)
def skin(horn, crest):
    return dragon(bust(), horn=horn, crest=crest)


@lru_cache(maxsize=1)
def layers(style):
    return dragon_layers(skin(style.horn, style.crest), CUT, style)


def render(style, weights, view, size):
    mesh = layers(style).apply(**weights)
    shell = po.Shell(mesh.transform(po.MH_TO_Z_UP), sh.Material(base_color="#a39b91", roughness=.78))
    rig = sh.LightRig(key=sh.Light((-.68, .74, .52), "#fff2dc", 1.48),
                      fill=sh.Light((.51, .14, .52), "#dce6ff", .48))
    azimuth, elevation = VIEWS[view]
    centre, radius = ([0, 7.95, .34], 3.75) if view != "Face" else ([0, 8.12, 1.42], 2.04)
    fit = (po.MH_TO_Z_UP[:3, :3] @ centre, radius)
    image = po.render_portrait([shell], size=(size, size), azimuth=azimuth, elevation=elevation,
                               fit=fit, rig=rig, exposure=.93, background=DARK, cache=False)
    # Tk reads a binary PPM directly, without a temporary image or a Pillow dependency.
    ppm = f"P6\n{size} {size}\n255\n".encode() + image[:, :, :3].tobytes()
    return mesh, ppm


class Studio(StudyWindow):
    title = "Dragon study"
    filename = "dragon.stl"
    presets, views = PRESETS, VIEWS
    write = staticmethod(export_bust)

    def controls(self, panel):
        for key, title, options in [("horn", "Horns", HORNS), ("crest", "Crest", CRESTS),
                                    ("scale", "Scales", SCALE_TYPES)]:
            self.label(title)
            self.choices(panel, key, options, next(iter(options)))
        self.slider("size", "Scale size", .75, 1.4)
        self.label("Face")
        for key, name in [("muzzle", "Muzzle length"), ("jaw", "Jaw width"), ("brow", "Brow depth")]:
            self.slider(key, name, -1, 1)
        self.label("Relief")
        for key, name in [("scales", "Face scales"), ("plates", "Body plates"), ("horns", "Horn grooves")]:
            self.slider(key, name, 0, 1)

    def preset(self, name):
        for key, value in zip(("horn", "crest", "scale", "size", "muzzle", "jaw", "brow"), PRESETS[name]):
            self.values[key].set(value)
        for key in ("scales", "plates", "horns"):
            self.values[key].set(1.)
        self.changed()

    @staticmethod
    def dimensions(mesh):
        width, height, depth = np.ptp(mesh.vertices, axis=0)*MM
        return width, depth, height

    @staticmethod
    def render(args, size):
        style = DragonStyle(**{k: args.pop(k) for k in ("horn", "crest", "scale", "size")})
        view = args.pop("view")
        return render(style, args, view, size)


if __name__ == "__main__":
    window = tk.Tk()
    Studio(window)
    window.mainloop()
