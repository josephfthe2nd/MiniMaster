"""Shared Tk controls and background previews for standalone mesh studies."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox


PANEL, DARK, TEXT, DIM, ACCENT = "#212a34", "#131c25", "#f2ede3", "#b3c3ce", "#e7b77b"


class StudyWindow:
    """Subclasses supply the controls, presets, preview and export for one study."""

    def __init__(self, root):
        self.root = root
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = self.running = None
        self.mesh = None
        self.values = {}
        self.size = max(320, min(670, root.winfo_screenheight()-180, root.winfo_screenwidth()-420))
        root.title(f"MiniMaster   /   {self.title}")
        root.configure(bg=DARK)
        panel = tk.Frame(root, bg=PANEL, padx=21, pady=16)
        panel.pack(side="left", fill="y")
        stage = tk.Frame(root, bg=DARK, padx=10, pady=10)
        stage.pack(side="right", expand=True, fill="both")
        self.panel = panel
        self.image = tk.PhotoImage(width=self.size, height=self.size)
        self.preview = tk.Label(stage, image=self.image, text="Building the preview…", compound="center",
                                font=("TkDefaultFont", 14), fg=DIM, bg=DARK, bd=0)
        self.preview.pack(expand=True)
        self.status = tk.Label(stage, bg=DARK, fg=DIM, pady=10)
        self.status.pack(side="bottom")
        self.choices(stage, "view", self.views, "Angle")
        tk.Label(panel, text=self.title, font=("TkDefaultFont", 17, "bold"),
                 bg=PANEL, fg=TEXT).pack(anchor="w", pady=(0, 10))
        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x")
        for name in self.presets:
            tk.Button(row, text=name, bg="#374656", fg=TEXT, bd=0, pady=6, padx=8,
                      command=lambda n=name: self.preset(n)).pack(side="left", expand=True, fill="x", padx=1)
        self.controls(panel)
        self.save = tk.Button(panel, text="Export STL", bg=ACCENT, fg=DARK, bd=0, pady=9,
                              font=("TkDefaultFont", 10, "bold"), command=self.export)
        self.save.pack(side="bottom", fill="x", pady=(16, 0))
        self.preset(next(iter(self.presets)))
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
        self.running = self.pool.submit(self.render, args, self.size)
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
            messagebox.showerror(self.title, str(exc))
            return
        width, depth, height = self.dimensions(self.mesh)
        self.status.configure(text=f"{width:.1f} × {depth:.1f} × {height:.1f} mm     /     "
                                   f"{len(self.mesh.faces):,} triangles")
        self.save.configure(state="normal")

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".stl", filetypes=[("STL", "*.stl")],
                                            initialfile=self.filename)
        if path:
            self.status.configure(text="Checking the exported solid…")
            self.root.update_idletasks()
            try:
                self.write(self.mesh, Path(path))
                self.status.configure(text=f"Saved {Path(path).name} in millimetres")
            except Exception as exc:
                self.status.configure(text="Export failed")
                messagebox.showerror(self.title, str(exc))

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()
