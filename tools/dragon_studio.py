"""Preview the dragon study and export a single bust. Run with python tools/dragon_studio.py."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np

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
PANEL, DARK, TEXT, DIM, ACCENT = "#212a34", "#131c25", "#f2ede3", "#b3c3ce", "#e7b77b"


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


class Studio:
    def __init__(self, root):
        self.root = root
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = self.running = None
        self.mesh = None
        self.values = {}
        self.size = max(320, min(670, root.winfo_screenheight()-180, root.winfo_screenwidth()-420))
        root.title("MiniMaster   /   Dragon study")
        root.configure(bg=DARK)
        panel = tk.Frame(root, bg=PANEL, padx=21, pady=16)
        panel.pack(side="left", fill="y")
        stage = tk.Frame(root, bg=DARK, padx=10, pady=10)
        stage.pack(side="right", expand=True, fill="both")
        self.panel = panel
        self.image = tk.PhotoImage(width=self.size, height=self.size)
        self.preview = tk.Label(stage, image=self.image, text="Building the dragon…", compound="center",
                                font=("TkDefaultFont", 14), fg=DIM, bg=DARK, bd=0)
        self.preview.pack(expand=True)
        self.status = tk.Label(stage, bg=DARK, fg=DIM, pady=10)
        self.status.pack(side="bottom")
        self.choices(stage, "view", VIEWS, "Angle")
        tk.Label(panel, text="Dragon study", font=("TkDefaultFont", 17, "bold"),
                 bg=PANEL, fg=TEXT).pack(anchor="w", pady=(0, 10))
        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x")
        for name in PRESETS:
            tk.Button(row, text=name, bg="#374656", fg=TEXT, bd=0, pady=6, padx=8,
                      command=lambda n=name: self.preset(n)).pack(side="left", expand=True, fill="x", padx=1)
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
        self.save = tk.Button(panel, text="Export STL", bg=ACCENT, fg=DARK, bd=0, pady=9,
                              font=("TkDefaultFont", 10, "bold"), command=self.export)
        self.save.pack(side="bottom", fill="x", pady=(16, 0))
        self.preset("Original")
        root.protocol("WM_DELETE_WINDOW", self.close)

    def label(self, title):
        tk.Label(self.panel, text=title, fg=ACCENT, bg=PANEL, font=("TkDefaultFont", 10, "bold")
                 ).pack(anchor="w", pady=(12, 4))

    def choices(self, parent, key, options, initial):
        row = tk.Frame(parent, bg=DARK)
        row.pack(fill="x" if parent == self.panel else "none")
        var = self.values[key] = tk.StringVar(value=initial)
        for option in options:
            tk.Radiobutton(row, text=option.capitalize(), variable=var, value=option, indicatoron=False,
                           bg=DARK, fg=DIM, bd=0, selectcolor="#40566a", activebackground="#364656",
                           activeforeground=TEXT, width=9, pady=6, command=self.changed
                           ).pack(side="left", fill="x", expand=True)

    def slider(self, key, title, lo, hi):
        row = tk.Frame(self.panel, bg=PANEL)
        row.pack(fill="x", pady=2)
        var = self.values[key] = tk.DoubleVar()
        tk.Label(row, text=title, fg=TEXT, bg=PANEL, width=14, anchor="w").pack(side="left")
        tk.Label(row, textvariable=var, fg=DIM, bg=PANEL, width=5, anchor="e").pack(side="right")
        tk.Scale(row, from_=lo, to=hi, orient="horizontal", resolution=.01, variable=var,
                 showvalue=False, length=156, sliderlength=16, width=12, bd=0, highlightthickness=0,
                 bg=ACCENT, activebackground=TEXT, troughcolor=DARK, command=self.changed
                 ).pack(side="left", fill="x", expand=True)

    def preset(self, name):
        for key, value in zip(("horn", "crest", "scale", "size", "muzzle", "jaw", "brow"), PRESETS[name]):
            self.values[key].set(value)
        for key in ("scales", "plates", "horns"):
            self.values[key].set(1.)
        self.changed()

    def changed(self, *_):
        # Keep just the most recent request while a build is in flight.
        self.save.configure(state="disabled")
        self.status.configure(text="Updating the sculpt…")
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(300, self.start)

    def start(self):
        if self.running is not None:
            self.pending = self.root.after(100, self.start)
            return
        self.pending = None
        args = {k: v.get() for k, v in self.values.items()}
        style = DragonStyle(**{k: args.pop(k) for k in ("horn", "crest", "scale", "size")})
        view = args.pop("view")
        self.running = self.pool.submit(render, style, args, view, self.size)
        self.root.after(70, self.finish)

    def finish(self):
        if not self.running.done():
            self.root.after(70, self.finish)
            return
        job, self.running = self.running, None
        if self.pending is not None:
            return
        try:
            self.mesh, data = job.result()
            self.image = tk.PhotoImage(data=data, format="PPM")
            self.preview.configure(image=self.image, text="")
        except Exception as exc:
            self.status.configure(text="Preview failed")
            messagebox.showerror("Dragon study", str(exc))
            return
        width, height, depth = np.ptp(self.mesh.vertices, axis=0)*MM
        self.status.configure(text=f"{width:.1f} × {depth:.1f} × {height:.1f} mm     /     "
                                   f"{len(self.mesh.faces):,} triangles")
        self.save.configure(state="normal")

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".stl", filetypes=[("STL", "*.stl")],
                                            initialfile="dragon.stl")
        if path:
            self.status.configure(text="Checking the exported solid…")
            self.root.update_idletasks()
            try:
                export_bust(self.mesh, Path(path))
                self.status.configure(text=f"Saved {Path(path).name} in millimetres")
            except Exception as exc:
                self.status.configure(text="Export failed")
                messagebox.showerror("Dragon study", str(exc))

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Studio(window)
    window.mainloop()
