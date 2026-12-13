"""The shared character controls used by the studio and the direct creator launcher."""

import tkinter as tk
from tkinter import ttk

from .character import design
from .character_panel import BooleanVar, StringVar, SliderRow, DIM


def row(parent, **kw):
    frame = ttk.Frame(parent)
    frame.pack(fill="x", padx=5, pady=3, **kw)
    return frame


def group(parent, title):
    frame = ttk.LabelFrame(parent, text=title, padding=6)
    frame.pack(fill="x", padx=4, pady=4)
    return frame


def label(parent, text):
    widget = ttk.Label(parent, text=text, wraplength=304, foreground=DIM, justify="left")
    widget.pack(fill="x", pady=4)
    return widget


def options(parent, names, command):
    frame = row(parent)
    for name in names:
        ttk.Button(frame, text=name, width=6, command=lambda n=name: command(n)).pack(
            side="left", fill="x", expand=True, padx=1)


def choice(parent, key, values, command):
    frame = row(parent)
    ttk.Label(frame, text=key, width=13).pack(side="left")
    field = ttk.Combobox(frame, state="readonly", values=tuple(values), width=15)
    field.pack(side="left", expand=True, fill="x")
    field.bind("<<ComboboxSelected>>", lambda _: command(field.get()))
    return field


class CreatorControls:
    """Own the section widgets. All edits, including presets, go through LabDocument."""

    def __init__(self, panel):
        self.panel = p = panel
        self.lab = p.lab
        self.doc = self.lab.doc
        self.sliders, self.checks, self.choices = {}, {}, {}
        self.face_rows = {}
        self.active = None
        self.file = row(p)
        for name, cmd in (("New", p.new_dialog), ("Open", p.load_dialog),
                          ("Save", p.save), ("Save as", p.save_dialog), ("PNG", p.png_dialog)):
            ttk.Button(self.file, text=name, width=6, command=cmd).pack(side="left", fill="x", expand=True)
        name_row = row(p)
        ttk.Label(name_row, text="Character").pack(side="left", padx=(0, 6))
        self.name = StringVar()
        field = ttk.Entry(name_row, textvariable=self.name)
        field.pack(side="left", fill="x", expand=True)
        for event in ("<Return>", "<FocusOut>"):
            field.bind(event, lambda _: p._edit(self.doc.rename_character, self.name.get()))
        self.form = choice(p, "Form", design.FORMS.values(), self.choose_form)
        actions = row(p)
        self.figure = ttk.Button(actions, text="Full figure", command=lambda: self.format(False))
        self.bust = ttk.Button(actions, text="Bust", command=lambda: self.format(True))
        for button in (self.figure, self.bust, ttk.Button(actions, text="Portrait", command=self.lab.portrait)):
            button.pack(side="left", fill="x", expand=True, padx=1)
        p._build_top(p)
        self.hint = label(p, "")
        self.nav = row(p)
        self.buttons = {}
        for key in ("Body", "Face", "Outfit", "Parts", "Dragon", "Print"):
            self.buttons[key] = tk.Button(self.nav, text=key, bd=0, padx=2, pady=7,
                                          command=lambda k=key: self.show(k))
        self.pages = {key: ttk.Frame(p.scroll.inner) for key in self.buttons if key != "Print"}

    def edit(self, **values):
        return self.panel._edit(self.doc.set_design, **values)

    def choose_form(self, label):
        form = next(k for k,v in design.FORMS.items() if v == label)
        self.edit(form=form)

    def format(self, bust):
        if design.is_bust(self.doc.character) != bust:
            self.edit(bust=bust)
        self.lab.frame_content()

    def show(self, key):
        if key == "Print":
            self.panel.scroll.reveal(self.panel.report)
            return
        if self.active is not None:
            self.pages[self.active].pack_forget()
        self.active = key
        self.pages[key].pack(fill="x", before=self.panel.print_frame)
        for name, button in self.buttons.items():
            button.configure(bg="#126356" if name == key else "#e1e8e9",
                             fg="white" if name == key else "#25434b")
        self.panel.scroll.canvas.yview_moveto(0)

    def build(self):
        body = self.pages["Body"]
        options(body, design.BUILDS, lambda n: self.panel._edit(self.doc.set_build, n))
        self.panel._build_body(body)
        self.panel._build_adaptation(body)

        face = self.pages["Face"]
        self.regions = {}
        for slider in self.lab.resources.catalog.sliders:
            if slider.group == "Face":
                self.regions.setdefault(slider.region, []).append(slider)
        self.region = choice(face, "Region", self.regions, self.face_group)
        self.face_frame = ttk.Frame(face)
        self.face_frame.pack(fill="x")
        self.face_group("Nose" if "Nose" in self.regions else next(iter(self.regions)))
        ttk.Button(face, text="Frame the face", command=self.lab.portrait).pack(pady=5)

        shirt = group(self.pages["Outfit"], "Tunic")
        self.toggle(shirt, "clothes", "Wear tunic")
        options(shirt, design.CUTS, lambda n: self.panel._edit(self.doc.set_cut, n))
        self.choices["fabric"] = choice(shirt, "Finish", design.FABRICS, lambda v: self.edit(fabric=v))
        for key, title in (("length","Hem length"), ("sleeve","Sleeve length"), ("neck","Neck depth"),
                           ("ease","Looseness"), ("folds","Folds"), ("weave","Weave")):
            self.number(shirt, "cut", key, title)
        self.toggle(shirt, "cut.belt", "Belt and hardware")
        self.toggle(shirt, "cut.braid", "Braided trim")
        label(shirt, "Changing the cut keeps your face and body settings. The tunic fits a standing adult. "
                     "Check the seams around wings and tails.")

        dragon = group(self.pages["Dragon"], "Dragon bust")
        options(dragon, design.DRAGONS, lambda n: self.panel._edit(self.doc.set_dragon, n))
        for key, title in (("horn","Horns"), ("scale","Scales"), ("crest","Crest")):
            field = "dragon."+key
            self.choices[field] = choice(dragon, title, design.CHOICES[field],
                                         lambda v, k=key: self.edit(dragon={k:v}))
        for key, title in (("size","Scale size"), ("muzzle","Muzzle length"), ("jaw","Jaw width"),
                           ("brow","Brow depth"), ("scales","Face scales"), ("plates","Body plates"),
                           ("horns","Horn grooves")):
            self.number(dragon, "dragon", key, title)

    def face_group(self, region):
        self.region.set(region)
        for widget in self.face_frame.winfo_children():
            widget.destroy()
        self.face_rows.clear()
        host = group(self.face_frame, region)
        for s in self.regions[region]:
            def apply(v, key=s.key):
                return self.panel._edit(self.doc.set_slider, key, v, clamp=True)
            if s.kind == "choice":
                names = [label for label, _ in s.options]
                item = choice(host, s.label, names, lambda v, n=names, fn=apply: fn(n.index(v)))
                self.face_rows[s.key] = (item, names)
            else:
                control = SliderRow(host, s.label[:20], s.lo, s.hi, self.doc.character.sliders.get(s.key, 0.),
                                    step=.01, on_change=apply, on_press=self.doc.begin_gesture,
                                    on_release=self.doc.end_gesture)
                control.frame.pack(fill="x", pady=1)
                self.face_rows[s.key] = (control, None)
        self.sync_face()

    def sync_face(self):
        for key, (widget, names) in self.face_rows.items():
            v = self.doc.character.sliders.get(key, 0.)
            widget.set(names[min(max(0, int(v)), len(names)-1)] if names else v)

    def number(self, parent, section, key, title):
        field = section+"."+key
        def apply(value):
            self.edit(**{section:{key:value}})
            return design.settings(self.doc.character)[section][key]
        lo, hi = design.RANGES.get(field, (0., 1.))
        control = SliderRow(parent, title, lo, hi, design.DEFAULTS[section][key], step=.01,
                            on_change=apply, on_press=self.doc.begin_gesture,
                            on_release=self.doc.end_gesture)
        control.frame.pack(fill="x", pady=1)
        self.sliders[field] = control

    def toggle(self, parent, field, title):
        var = self.checks[field] = BooleanVar()
        def apply():
            section, dot, key = field.partition(".")
            self.edit(**{section: {key:var.get()} if dot else var.get()})
        ttk.Checkbutton(parent, text=title, variable=var, command=apply).pack(anchor="w", pady=2)

    def sync(self):
        p, ch = self.panel, self.doc.character
        cfg = design.settings(ch)
        form = cfg["form"]
        self.name.set(ch.name)
        self.form.set(design.FORMS[form])
        self.sync_face()
        for controls in (self.checks, self.sliders, self.choices):
            for field, widget in controls.items():
                section, dot, key = field.partition(".")
                widget.set(cfg[section][key] if dot else cfg[section])
        p.size_var.set(cfg["size"])
        p.base_var.set(cfg["base"])
        p.fit_var.set(cfg["fit_base"])
        bust = design.is_bust(ch)
        self.figure.config(state="disabled" if form not in ("human","centaur") else "normal")
        self.bust.config(text="Frame bust" if bust else "Bust")
        for button in p.base_buttons:
            button.config(state="disabled" if bust else "normal")
        if form == "human":
            keys = ["Body", "Face", "Outfit", "Parts"]
            hint = ("Bust with plinth. Attachments below the neck stay saved." if bust else
                    "Full figure. Select a section or click an appendage.")
        elif form == "dragon":
            keys = ["Dragon"]
            hint = "Dragon bust. Your human body, clothes and attachments stay saved."
        else:
            keys = ["Face"]
            hint = ("Standing centaur" if form == "centaur" else design.FORMS[form]+" bust")
            hint += ". Shares face edits. Human clothes and attachments stay saved."
        self.hint.config(text=hint)
        names = [*keys, "Print"]
        if getattr(self, "_visible", None) != names:
            self._visible = names
            for button in self.buttons.values():
                button.pack_forget()
            for k in names:
                self.buttons[k].pack(side="left", fill="x", expand=True, padx=1)
        if self.active not in keys:
            self.show(keys[0])
