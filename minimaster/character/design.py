"""Saved creator options. Reading a character never needs the optional mesh libraries."""

from __future__ import annotations

from copy import deepcopy
import math


FORMS = {"human": "Human", "dragon": "Dragon", "reptile": "Reptile",
         "aquatic": "Aquatic", "mammal": "Lynx", "centaur": "Centaur"}
FABRICS = {"Clay": "#aa9c8a", "Pine": "#367975", "Wine": "#95384b"}
BUILDS = {"Broad": (1., .74, .50), "Slender": (.12, .38, .51), "Stocky": (.78, .48, .82)}
CUTS = {
    "Travel": dict(length=.55, ease=.55, folds=.78, sleeve=.50, neck=.50,
                   belt=True, braid=True, weave=.82),
}
CUTS.update(Long=dict(CUTS["Travel"], length=.88, sleeve=.18, neck=.26),
            Short=dict(CUTS["Travel"], length=.12, ease=.28, folds=.51, sleeve=.92, neck=.12))
DRAGONS = {
    "Original": ("swept", "spines", "shield", 1., 0., 0., 0.),
    "Ram": ("ram", "low", "pebble", .84, -.74, .92, .73),
    "Crown": ("crown", "sail", "keel", 1.17, .84, -.66, -.42),
}
DRAGON_KEYS = ("horn", "crest", "scale", "size", "muzzle", "jaw", "brow")
DRAGON = dict(zip(DRAGON_KEYS, DRAGONS["Original"]), scales=1., plates=1., horns=1.)
DEFAULTS = dict(form="human", bust=False, clothes=False, fabric="Clay",
                cut=CUTS["Travel"], dragon=DRAGON, base=True, fit_base=False, size="medium")
CHOICES = {"form": tuple(FORMS), "fabric": tuple(FABRICS),
           "dragon.horn": ("swept", "crown", "ram"), "dragon.crest": ("spines", "sail", "low"),
           "dragon.scale": ("shield", "pebble", "keel"),
           "size": ("tiny", "small", "medium", "large", "huge", "75 mm", "bust", "display")}
RANGES = {"dragon."+key: (-1., 1.) for key in ("muzzle", "jaw", "brow")}
RANGES["dragon.size"] = (.75, 1.4)


def validate(raw, defaults=DEFAULTS, prefix=""):
    """Check known fields, carrying unknown settings through older readers."""
    if not isinstance(raw, dict):
        raise ValueError(f"Expected an object for {prefix or 'creator'}")
    for key, value in raw.items():
        if key not in defaults:
            continue
        field = prefix+key
        default = defaults[key]
        if isinstance(default, dict):
            validate(value, default, field+".")
        elif isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{field} must be true or false")
        elif field in CHOICES:
            if value not in CHOICES[field]:
                raise ValueError(f"Unknown {field} {value!r}")
        else:
            lo, hi = RANGES.get(field, (0., 1.))
            if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
                raise ValueError(f"{field} must be between {lo} and {hi}")


def update(raw, **values):
    """Merge a partial edit, such as one garment control or a whole preset."""
    result = deepcopy(raw)
    validate(values)
    for key, value in values.items():
        if key not in DEFAULTS:
            raise ValueError(f"Unknown creator setting {key!r}")
        if isinstance(value, dict):
            result.setdefault(key, {}).update(value)
        else:
            result[key] = value
    return result


def settings(character):
    """Resolve the defaults without ever adding them to the saved file."""
    result = deepcopy(DEFAULTS)
    for key, value in character.creator.items():
        if key in ("cut", "dragon"):
            result[key].update({k: v for k, v in value.items() if k in result[key]})
        elif key in result:
            result[key] = value
    return result


def reference(character):
    return character.creator.get("form", "human") != "human"


def is_bust(character):
    return (character.creator.get("form", "human") not in ("human", "centaur")
            or character.creator.get("bust", False))


def bounds(engine, character):
    """An initial framing estimate while the detailed result is still building."""
    form = character.creator.get("form", "human")
    if form == "centaur":
        if is_bust(character):
            return (-3.6, -4., 17.9), (3.6, .2, 24.2)
        return (-4.2, -6.5, 0.), (4.2, 16.5, 24.2)
    if form == "human":
        from .appendages import joint_position
        verts = engine.body_state(character).verts
        neck = joint_position(engine.resources.base, "neck", verts)[1]
        pelvis = joint_position(engine.resources.base, "pelvis", verts)[1]
        span = (neck-pelvis)/5.6
        return (-3.45*span,-1.9*span,neck-2.84*span), (3.45*span,1.1*span,neck+2.6*span)
    if form == "dragon":
        return (-3.2, -3.4, 4.), (3.2, 2.1, 11.1)
    return (-3.2, -2.2, 4.), (3.2, 1.4, 10.)


def needs_model(character):
    c = character.creator
    return c.get("form", "human") != "human" or c.get("clothes") or c.get("bust")


def print_options(character):
    options = settings(character)
    bust = options["bust"] or options["form"] not in ("human", "centaur")
    size = options["size"]
    return dict(size=None if size == "75 mm" else size,
                height=75. if size == "75 mm" else None,
                with_base=options["base"] and not bust, fit_base=options["fit_base"])
