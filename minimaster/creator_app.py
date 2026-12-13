"""Direct entry point for the same Character panel used by the main studio."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk
from importlib.util import find_spec

from .character.sliders import Character
from .character_panel import CharacterPanel


def traveler():
    """Open on a dressed character when the optional geometry packages are present."""
    ch = Character(name="Traveler")
    ch.macro.update(gender=1., muscle=.74, weight=.5)
    ch.sliders.update({"cheek.cheek_bones": .69, "nose.nose_curve": -.54, "chin.chin_width": .28})
    if find_spec("scipy") and find_spec("manifold3d"):
        ch.creator.update(clothes=True, fabric="Pine", size="75 mm", base=False)
    return ch


def window(path=None):
    root = tk.Tk()
    root.title("MiniMaster  /  Character creator")
    root.geometry(f"{min(1260, root.winfo_screenwidth()-48)}x{min(850, root.winfo_screenheight()-100)}")
    root.minsize(760, 600)
    ui = ttk.Style(root)
    ui.theme_use("clam")
    ui.configure(".", font=("Segoe UI", 10), background="#eef2f2", foreground="#19373c")
    ui.configure("TButton", padding=(4, 6), background="#dde6e7", borderwidth=0)
    ui.configure("TLabelframe.Label", foreground="#146658", font=("Segoe UI", 11, "bold"))
    ui.configure("TLabelframe", bordercolor="#c4d5d6", relief="solid")
    ui.configure("Horizontal.TScale", background="#127061", troughcolor="#cedbdb")
    ui.configure("TCombobox", padding=4)
    ui.configure("TEntry", padding=3)
    heading = tk.Frame(root, bg="#152c36", padx=16, pady=10)
    heading.pack(fill="x")
    tk.Label(heading, text="MiniMaster", font=("Georgia", 17, "bold"),
             fg="#f4cf90", bg="#152c36").pack(side="left")
    tk.Label(heading, text="Character creator", font=("Segoe UI", 11),
             fg="#f4f8f7", bg="#152c36", padx=18).pack(side="left")
    tk.Label(heading, text="Drag to orbit     ·     Right drag to pan     ·     Scroll to zoom",
             fg="#bbd4d8", bg="#152c36").pack(side="right")
    right = ttk.Frame(root, width=398)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)
    panel = CharacterPanel(right, view_parent=root, initial=None if path else traveler())
    panel.pack(fill="both", expand=True)
    panel.view.pack(side="left", fill="both", expand=True)
    panel.view.show_grid = False
    root.update_idletasks()
    panel.activate()
    if panel.lab is not None:
        if path:
            panel.load(Path(path))
        elif panel.lab.doc.character.creator.get("clothes"):
            panel.creator.show("Outfit")
        for hotkey, action in (("<Control-s>",panel.save), ("<Control-Shift-S>",panel.save_dialog),
                               ("<Control-o>",panel.load_dialog), ("<Control-z>",panel.undo),
                               ("<Control-y>",panel.redo), ("<Escape>",panel.escape)):
            root.bind(hotkey, lambda event, f=action: f())
    root.protocol("WM_DELETE_WINDOW", lambda: root.destroy()
                  if panel.lab is None or panel._confirm_discard() else None)
    return root, panel


def run(path=None):
    root, panel = window(path)
    root.mainloop()
