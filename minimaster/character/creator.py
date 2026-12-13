"""Optional detailed meshes in the same Z-up space as the character lab.

All shape work happens on the preview or export worker. The document only
holds settings. The fitted model stays independent of its output and camera.
"""

from dataclasses import dataclass
from functools import lru_cache

import manifold3d as md
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from . import portrait as po, shading as sh, mhbase
from ..core.mesh import Mesh
from .design import FABRICS, settings
from .studies import centaur_study as horse, species_study as species
from .studies.clothes_study import Fitting, Tunic, materials
from .studies.scale_relief import DragonStyle, dragon_layers
from .studies.dragon_head import dragon


CLAY = sh.Material(base_color=FABRICS["Clay"], roughness=.78)


@dataclass
class Model:
    mesh: Mesh
    # Skin, cloth, binding, leather, brass, cord, plinth and the three eye regions.
    zones: np.ndarray | None = None

    def shell(self, fabric, iris):
        if self.zones is None or fabric == "Clay":
            return po.Shell(self.mesh, CLAY)
        palette = [sh.hex_to_linear(c) for c in
                   ("#bba390", FABRICS[fabric], "#aa8657", "#684028", "#c99c52", "#b79168",
                    "#58545a", "#e9e5dd", iris, "#0a0a0c")]
        return po.Shell(self.mesh, CLAY, base_colors=np.asarray(palette)[self.zones])


def _bust(mesh, floor, scale, depth, check, shoulders=False):
    """Trim all the fitted layers together and seat the shoulders on a turned plinth."""
    if check:
        check()
    section = horse.solid(mesh).trim_by_plane((0, 0, 1), float(floor))
    if shoulders:
        # Keep the lacing at the sternum, then turn the cut upwards under
        # the sleeves. Otherwise a triangle of upper arm sticks out below each cuff.
        for side in (-1, 1):
            section = section.trim_by_plane((side*.52,0,1), float((floor-.52*scale)/np.hypot(1.,.52)))
    # A raised hand or a projecting sleeve can be cut loose by the plane.
    # Keep the shoulder mass and its head.
    torso = max(section.decompose(), key=lambda item: item.volume())
    profile = np.array([(0, -.93), (1.26, -.93), (1.30, -.87), (1.30, -.77),
                        (1.24, -.71), (.96, -.71), (.85, -.61), (.57, -.15),
                        (.57, .12), (0, .12)])
    stand = md.Manifold.revolve(md.CrossSection([profile*scale]), circular_segments=80)
    result = torso + stand.translate((0, -float(depth), float(floor)))
    if (result.status() != md.Error.NoError or len(result.decompose()) != 1
            or result.genus() != 0):
        raise ValueError("The bust and pedestal could not be joined into one closed solid.")
    return species.retriangulate(horse.compact(horse.mesh_of(result), min_length=.00008),
                                 min_cross=4.e-8)


def _regions(mesh, parts, fit, cut, floor):
    """Transfer the original garment regions onto the fused skin, including cut edges."""
    points, labels = [], []
    for name, item in parts.items():
        points.append(item.vertices)
        labels.append(1+materials(fit, cut, name, item.vertices))
    v = (mesh.vertices @ po.MH_TO_Z_UP[:3,:3]-fit.pivot)/fit.span
    zones = np.zeros(len(v), dtype=np.uint8)
    if points:
        d, ids = cKDTree(np.vstack(points)).query(v)
        zones = np.where(d < .055, np.concatenate(labels)[ids], 0).astype(np.uint8)
    if floor is not None:
        zones[mesh.vertices[:,2] < floor-.001] = 6
    for eye in fit.eyes:
        lo, hi = eye.bounds
        unit = (v-(lo+hi)/2)/((hi-lo)/2)
        visible = (abs(np.linalg.norm(unit,axis=1)-1.) < .018) & (unit[:,2] > .25)
        zones[visible] = 7
        zones[visible & (unit[:,2] > .83)] = 8
        zones[visible & (unit[:,2] > .975)] = 9
    return zones


def human(engine, ch, shaped, skin, check):
    """Fit to this exact morphed cage, then use the welded skin as the printable body."""
    options = settings(ch)
    clothed = options["clothes"]
    world = skin.transform(po.MH_TO_Z_UP.T)
    fit = Fitting(donor=(engine.resources.base, shaped.verts), measure=clothed, skin_mesh=world)
    if check:
        check()
    cut = Tunic(**options["cut"])
    parts = fit.pieces(cut) if clothed else {}
    if check:
        check()
    core = fit.combine(parts).scaled(fit.span).translated(fit.pivot).transform(po.MH_TO_Z_UP)
    if check:
        check()
    floor = None
    if options["bust"]:
        floor = fit.pivot[1]+(min(3.48, 3.65-cut.neck) if clothed else 3.69)*fit.span
        core = _bust(core, floor, fit.span, fit.pivot[2]+.15*fit.span, check, shoulders=True)
    return Model(core, _regions(core, parts, fit, cut, floor))


@lru_cache(maxsize=1)
def _horse():
    return horse.horse(.07)


@lru_cache(maxsize=1)
def _dragon(style):
    skin = dragon(species.bust(), horn=style.horn, crest=style.crest)
    return dragon_layers(skin, species.CUT, style)


@lru_cache(maxsize=1)
def _species(form):
    return species.variant(species.bust(), form)


def _transfer_face(mesh, source, edited):
    """Move the finished face as one surface, including all scales and locks.

    Rebuilding a sculpt from the edited cage can leave a gap between an eye
    and its lid. Sample the edit on a smooth field instead. A bounded gradient
    keeps neighbouring points in their original order.
    """
    delta = edited-source
    if not np.any(delta):
        return mesh
    head = source[:,1] > 6.3
    origin = np.array([-1.8, 6.4, -1.35])
    step = .09
    grid = np.indices((41, 41, 45), dtype=float)
    points = origin+step*grid.reshape(3, -1).T
    d, idx = cKDTree(source[head]).query(points, k=12)
    w = np.exp(-(d**2-d[:, :1]**2)/.018)
    w /= w.sum(axis=1, keepdims=True)
    offsets = (w[:, :, None]*delta[head][idx]).sum(axis=1)
    offsets *= np.exp(-(d[:, :1]/.42)**2)
    field = gaussian_filter(offsets.reshape(*grid.shape[1:], 3), (.84, .84, .84, 0))
    steepest = max(np.linalg.norm(np.diff(field, axis=i), axis=-1).max() for i in range(3))
    field *= .42*step/max(.42*step, steepest)
    v = mesh.vertices.copy()
    affected = v[:,1] > origin[1]
    coords = (v[affected]-origin).T/step
    v[affected] += np.column_stack([map_coordinates(field[...,i], coords, order=1) for i in range(3)])
    return Mesh(v, mesh.faces)


def reference(engine, ch, check):
    """Use the anatomical frames the original standalone studies were fitted on."""
    options = settings(ch)
    form = options["form"]
    if form == "dragon":
        values = options["dragon"].copy()
        style = DragonStyle(**{k: values.pop(k) for k in ("horn", "crest", "scale", "size")})
        mesh = _dragon(style).apply(**values)
    else:
        res = engine.resources
        weights = mhbase.macro_weights(gender=1, muscle=.82, weight=.53)
        rest = res.lib.apply(res.base.verts, weights)
        face = {k: v for k,v in ch.sliders.items() if k in res.catalog and res.catalog[k].group == "Face"}
        weights.update(res.catalog.weights(face, ch.asymmetry))
        donor = res.base, res.lib.apply(res.base.verts, weights)
        if form == "centaur":
            mesh, _ = horse.standing_centaur(donor, _horse())
        else:
            mesh = _transfer_face(_species(form), res.base.body_cage(rest)[0],
                                  res.base.body_cage(donor[1])[0])
    if check:
        check()
    mesh = mesh.transform(po.MH_TO_Z_UP)
    if form == "centaur":
        if options["bust"]:
            mesh = _bust(mesh, 18.97, horse.HUMAN_SCALE, horse.UPPER_ORIGIN[2], check)
    else:
        mesh = _bust(mesh, species.CUT, 1., .28, check)
    return Model(mesh)
