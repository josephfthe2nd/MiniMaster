"""Surface detail for the species study.

The dragon uses three independent displacement layers on a shared triangulation.
Each follows the smoothed normals of the original skin. Coordinates are in the
donor's Y-up frame. The major horn, spur and nostril landmarks are shared with
the volume builder so the relief follows those shapes.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .centaur_study import section, smooth
from .dragon_head import CRESTS, HORNS, NOSTRIL, NARIS_RADII, SPURS, eye_frame, nostril_frame
from minimaster.character import shading as sh
from minimaster.core.mesh import Mesh


SCALE_TYPES = ("shield", "pebble", "keel")


@dataclass(frozen=True)
class DragonStyle:
    """These choices change the mesh. Dimensions and relief can vary on that mesh."""
    horn: str = "swept"
    crest: str = "spines"
    scale: str = "shield"
    size: float = 1.

    def __post_init__(self):
        if self.horn not in HORNS or self.crest not in CRESTS or self.scale not in SCALE_TYPES:
            raise ValueError(f"Unknown dragon style {self!r}")
        if not .75 <= self.size <= 1.4:
            raise ValueError("Dragon scale size must be between 0.75 and 1.4.")


def bell(t):
    return np.exp(-t*t)


def ring_smooth(a, faces, times):
    """Diffuse over edges of the skin, never between nearby folds."""
    i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    n = np.bincount(i)
    for _ in range(times):
        a = .44*a + .56*np.bincount(i, a[j])/n
    return a


def normals(m):
    n = sh.vertex_normals(m.vertices, m.faces)
    n = np.column_stack([ring_smooth(a, m.faces, 3) for a in n.T])
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def ell(x, y, z, centre, radii):
    return np.exp(-sum(((a-b)/r)**2 for a, b, r in zip((x, y, z), centre, radii)))


def _overlap(u, down, power):
    """Return local coordinates and signed distances to the two exposed arcs."""
    row = np.floor(down)
    along = down-row
    across = 2*abs((u-.5*row+.5) % 1 - .5)
    under = along > 1-across**power
    along = np.where(under, along-1, along)
    across = np.where(under, 1-across, across)
    return across, along, 1-across**power-along, along+(1-across)**power


def shingles(u, down):
    """The exposed arc of each scale lies over the gap between the two below."""
    _, along, edge, root = _overlap(u, down, 2)
    lap = smooth(root/.50)*smooth(edge/.22)
    return lap*(.56+.36*along+.12*bell((edge-.25)/.21))


def scale_centres(v, size_at, pins, cut):
    """Space the scales on one half of the surface and reflect across its midline."""
    rng = np.random.default_rng(93)
    candidates = v[(v[:, 0] >= 0) & (v[:, 1] > cut+.02)]
    # Poisson spacing in three dimensions covers the shoulders and skull without
    # a pole or a texture seam. Protect larger cells as the spacing changes.
    metric = np.array([1., .88, 1.])
    tree = cKDTree(candidates*metric)
    ids = tree.query(pins*metric)[1].tolist()
    sizes = size_at(candidates)
    locked = np.zeros(len(candidates), bool)
    for i in ids:
        locked[tree.query_ball_point(candidates[i]*metric, sizes[i]*.93)] = True
    for i in rng.permutation(len(candidates)):
        if locked[i]:
            continue
        ids.append(i)
        nearby = tree.query_ball_point(candidates[i]*metric, sizes[i]*1.32)
        dist = np.linalg.norm((candidates[nearby]-candidates[i])*metric, axis=1)
        locked[np.asarray(nearby)[dist < .423*(sizes[nearby]+sizes[i])]] = True
    pts = candidates[ids].copy()
    centre = pts[:, 0] < .32*size_at(pts)
    pts[centre, 0] = 0
    return np.vstack([pts, pts[~centre]*[-1, 1, 1]])


def dragon_scale_size(p):
    x, y, z = p.T
    return (.161 + .110*smooth((7.5-y)/1.54) + .127*bell((abs(x)-2.22)/.67)
            + .12*bell((y-8.86)/.46) - .044*smooth((z-1.58)/1.12))


def horn_detail(v, horn):
    """Crosswise growth steps and lengthwise flutes follow the horn's centreline."""
    x, y, z = v.T
    use = ((y>8.55) | ((abs(x)>1.55) & (y>7.5))) & (z<1.21) & (abs(x)>.33)
    q = v[use].copy()
    q[:, 0] = abs(q[:, 0])
    points, rings_per_horn = HORNS[horn]
    rows = np.array(points)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(rows[:, :3], axis=0), axis=1))]
    dist = np.linspace(0., arc[-1], 420)
    path = section(np.column_stack((arc, rows)), dist)
    _, j = cKDTree(path[:, :3]).query(q)
    direction = np.gradient(path[:, :3], axis=0)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    axial = direction[j]
    delta = q-path[j, :3]
    # Project onto the tangent to avoid stepping from sample to sample.
    t = (dist[j] + np.sum(delta*axial, axis=1))/arc[-1]
    b = np.cross(axial, [1, 0, 0])
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    theta = np.arctan2(np.sum(delta*b, axis=1), np.sum(delta*np.cross(b, axial), axis=1))
    width = path[j, 3]
    phase = (rings_per_horn*t+.79+.119*np.cos(theta+.44)+.044*np.sin(3*theta-4*t)) % 1
    lip = smooth(phase/.78)*smooth((1-phase)/.202)
    lip -= .17*bell((phase-.954)/.045)
    rings = (lip-.45)*.25*smooth((.965-t)/.21)
    flute = .066*np.cos(4*theta+4*t) - .085*(.5+.5*np.cos(7*theta+10*t+.79*np.sin(t*10+3*theta)))**6
    amount = smooth((t-.294)/.144)*smooth((.985-t)/.14)*smooth((1.5-np.linalg.norm(delta, axis=1)/width)/.38)
    if horn == "ram":
        # The thicker curl already has prominent growth rings in the underlying volume.
        rings *= .48
        amount *= smooth((1.33-np.linalg.norm(delta, axis=1)/width)/.22)
    height = np.zeros(len(v))
    height[use] = width*(rings+flute*(1-.44*lip))*amount
    return height


def dragon_centres(v, cut, size):
    """Retain the original layout at unit size. Respace once per mesh at other sizes."""
    seeds = np.loadtxt(Path(__file__).with_name("dragon_scales.csv"), delimiter=",")
    if size == 1:
        return np.vstack([seeds, seeds[seeds[:, 0]>0]*[-1, 1, 1]])
    # The first twelve landmarks locate the midline, brow, cheek and shoulder.
    return scale_centres(v, lambda p: size*dragon_scale_size(p), seeds[:12], cut)


def scutes(v, seeds, style):
    """The nearest faces of the scale cells determine the thickness of each bevel."""
    metric = np.array([1., .88, 1.])
    d, j = cKDTree(seeds*metric).query(v*metric, k=5)
    delta = v-seeds[j[:, 0]]
    size = dragon_scale_size(v)*style.size
    # Measure distance to the bisectors in the same metric as the seed search.
    span = np.linalg.norm((seeds[j[:, 1:]] - seeds[j[:, :1]])*metric, axis=2)
    edge = ((d[:, 1:]**2 - d[:, :1]**2)/np.maximum(2*span, 1e-5)).min(axis=1)
    # Keep a narrow recessed seam even where a plate reaches full height.
    bevel = smooth((edge-.002)/np.clip(size*.14, .020, .028))
    x = v[:, 0]
    crown = np.maximum(0, 1-d[:, 0]/size)
    tilt = np.clip((-delta[:, 1]+.63*delta[:, 2])/size, -.46, .46)
    keel = bell((delta[:, 0]+.3*delta[:, 1]*np.sign(x))/(.132*size))
    slope = smooth(.69+tilt)
    if style.scale == "pebble":
        # Roll the corners into the seams and keep a small convex crown.
        dome = bell(d[:, 0]/(.54*size))
        return size*(-.038 + smooth(edge/(.23*size))*(.042+.205*dome))
    if style.scale == "keel":
        return size*(-.053 + bevel*(.045+.114*slope+.123*keel*(.52+slope)))
    return size*(-.053 + bevel*(.074+.09*slope+.059*crown+.058*keel))


def armoured_rows(x, y, z, style):
    """Raised leading bevel, shallow root and a small keel on the shoulder."""
    a = abs(x)
    down = (-y-.31*a-.13*z+.058*np.sin(3.46*a-.92*z))/(.243*style.size)
    u = (x+.056*np.sin(2.1*x+2*y)+.029*x*z)/(.409*style.size)
    if style.scale == "keel":
        # Long, narrow scales fold into a sharp centre line before the tip.
        s, t, edge, root = _overlap(u*1.29, down*.81, 1.07)
        ramp = smooth(edge/.23)*smooth(root/.32)
        return -.010 + ramp*(.019+.022*t+.053*(1-s)**2+.016*bell(s/.22))
    # The shoulder shields come to a sharper point than the round fish scales.
    s, t, edge, root = _overlap(u, down, 1.30)
    ramp = smooth(edge/.216)*smooth(root/.275)
    lip = .012*bell((edge-.216)/.095) - .005*bell((edge-.376)/.077)
    return -.011 + ramp*(.046+.042*t+.024*bell(s/.196)+lip)


def snout_detail(v):
    x, y, z = v.T
    a = abs(x)
    nose = smooth((z-1.95)/.62)*smooth((8.38-y)/.24)*smooth((y-7.70)/.20)
    nose *= smooth((.33-a)/.148)*smooth((3.13-z)/.12)
    h = .029*shingles(x/.195, (y-z)/.136)*nose
    # A turned lip around each nostril, with a small undercut where it enters the snout.
    tangent, across, normal = nostril_frame()
    q = np.column_stack((a, y, z)) - NOSTRIL
    r = np.hypot((q @ tangent)/NARIS_RADII[0], (q @ across)/NARIS_RADII[1])
    depth = q @ normal
    h += (.029*bell((r-1.29)/.222)-.016*bell((r-1.68)/.207))*bell(depth/.124)
    # Larger labial shields turn the corner from the chin onto the side of the jaw.
    line = (z-1.23-.50*a-.06*np.sin(6*y)+.105*(y-7.4))/.281
    groove = np.abs((line+.5) % 1-.5)
    end = smooth((a-.24)/.19)*smooth((z-1.06)/.50)*smooth((2.96-z)/.35)
    lower = smooth((7.485-y)/.118)*smooth((y-7.071)/.142)
    # The foremost tooth lies just over the jaw. Its point needs a smooth seat.
    lower *= 1-smooth((z-2.39)/.137)*smooth((y-7.22)/.098)
    h += end*lower*((.033+.009*bell((groove-.29)/.21))*smooth(groove/.183)-.010)
    h -= end*.015*bell((y-7.202-.042*np.sin(4.6*z))/.036)
    h += smooth((z-2.54)/.32)*bell((y-7.352)/.124)*(.042*bell(x/.232)-.017*bell((a-.311)/.046))
    # Carry the lip ledge over the teeth, then fade it into the cheek.
    lip = 7.72+.046*bell((z-2.74)/.28)-.045*bell((z-1.33)/.46)
    h += end*(.018*bell((y-lip)/.048)-.013*bell((y-lip-.055)/.031))
    return h


def spur_detail(v):
    """Carve lengthwise facets into each cheek spur about its own axis."""
    x, y, z = v.T
    active = (y > 7.34) & (y < 9.52) & (abs(x) > .58) & (z < 1.44)
    a, b, c = v[active].T
    h = np.zeros(len(v))
    for rows in SPURS:
        guide = np.array(rows)[::-1, [2, 0, 1, 3]]
        cx, cy, radius = section(guide, c).T
        t = (guide[-1, 0]-c)/(guide[-1, 0]-guide[0, 0])
        theta = np.arctan2(b-cy, abs(a)-cx)
        dist = np.hypot(b-cy, abs(a)-cx)/radius
        taper = smooth((t-.075)/.33)*smooth((.996-t)/.24)*smooth((1.57-dist)/.43)
        # A pronounced side ridge carries the light over the whole spine.
        angle = theta-.26*t
        facet = .081*np.cos(4*angle) - .083*(.5-.5*np.cos(5*angle))**4
        keel = .152*bell((angle-.08)/.31) - .10*bell((abs(angle-.08)-.36)/.145)
        h[active] += radius*taper*(keel+facet)
    return h


def heights(v, cut, style, seeds):
    """Compute the three relief heights on the bare skin, before any displacement."""
    x, y, z = v.T
    a = abs(x)
    # Protect the eye opening and the crease above each tooth.
    orbit = ell(a, y, z, (.73, 8.313, 1.425), (.396, .278, .419))
    muzzle = smooth((z-.72)/.38)
    mask = smooth((9.54-y)/.33)*smooth((1.227-a)/.32+np.maximum(7.02-y, 0)/.64)
    mask *= smooth((z+.94)/.52)*smooth((.495-orbit)/.30)
    mask *= 1-smooth((y-8.42)/.38)*smooth((.66-z)/.48)
    mask *= 1-muzzle*bell((y-7.52)/.298)
    mask *= 1-smooth((z-2.38)/.31)
    mask *= 1-muzzle*smooth((7.37-y)/.27)
    mask *= 1-smooth((y-7.0)/.26)*smooth((.69-z)/.42)*smooth((a-.81)/.26)
    mask *= 1-bell((y-7.49)/.21)*smooth((z-.43)/.43)
    mask *= 1-bell((y-8.29)/.27)*smooth((a-.76)/.19)
    # Carry the smaller neck scales into the rows along the collarbones.
    mantle = smooth((6.93-y)/.93)
    cells = scutes(v, seeds, style)
    scales = 1.12*cells*mask*(1-mantle)
    plates = (cells if style.scale == "pebble" else armoured_rows(x, y, z, style))*mantle
    throat = smooth((.675+.346*mantle-a)/.162)*smooth((z-.32)/.48)*smooth((7.49-y)/.52)
    throat *= smooth((1.7-z)/.32)
    phase = ((y-.305*np.hypot(x, .081))/(.324*style.size)) % 1
    rim = smooth(phase/.15)*smooth((1-phase)/.27)
    profile = (.12-.053*phase+.016*bell((phase-.162)/.074)
               + .037*bell(x/.181)-.013*bell((phase-.32)/.064))
    shield = -.016 + profile*rim
    scales = scales*(1-throat)+snout_detail(v)
    plates = plates*(1-throat)+shield*throat
    # A line of shield tips runs from the root of the nasal horn up the bridge.
    ridge = smooth((y-8.22)/.43)*smooth((z-.47)/.74)*smooth((2.32-z)/.37)
    scales += ridge*(.053*bell(x/.113)-.029*bell((a-.158)/.025))
    # Keep the chin spike and the hollow under the jaw free of relief.
    fade = 1-smooth((z-1.54)/.38)*smooth((7.188-y)/.21)
    fade *= 1-smooth((y-6.45)/.33)*smooth((1.84-z)/.44)*smooth((z-.04)/.4)*smooth((7.15-y)/.23)
    # Leave a collar around the shoulder spurs, and smooth tips.
    fade *= 1-smooth((y+.54*a-6.45)/.44)*smooth((a-1.10)/.40)*smooth((.47-z)/.65)
    fade *= smooth((y-cut-.05)/.23)
    horns = spur_detail(v)*fade + horn_detail(v, style.horn)
    return np.column_stack((scales*fade, plates*fade, horns))


def face_offsets(v):
    """Move the tooth row with the jaw and build the brow above the upper lid."""
    x, y, z = v.T
    offsets = np.zeros((len(v), 3, 3))
    # Leave the eye and hinge in place. Keep the nostril round at the far end.
    offsets[:, 0, 2] = .436*smooth((z-1.91)/.924)
    jaw = smooth((8.08-y)/.44)*smooth((y-6.75)/.57)*smooth((z-.32)/.82)
    offsets[:, 1, 0] = .235*x*jaw
    origin, along, up, normal = eye_frame()
    q = np.column_stack((abs(x), y, z))-origin
    u, h, w = (q @ axis for axis in (along, up, normal))
    brow = smooth((h-.155)/.152)*smooth((.723-h)/.34)
    brow *= smooth((.58-abs(u))/.27)*smooth((w+.34)/.38)*smooth(abs(x)/.23)
    offsets[:, 2] = .135*brow[:, None]*normal
    offsets[:, 2, 0] *= np.sign(x)
    return offsets


@dataclass
class Relief:
    """All settings share one topology, including at zero relief."""
    base: Mesh
    offsets: np.ndarray  # (vertex, layer, XYZ)

    def apply(self, scales=1., plates=1., horns=1., *, muzzle=0., jaw=0., brow=0.):
        weights = np.array([scales, plates, horns], dtype=float)
        if not np.all((0 <= weights) & (weights <= 1)):
            raise ValueError("Dragon relief values must be between 0 and 1.")
        shape = np.array([muzzle, jaw, brow], dtype=float)
        if not np.all(np.abs(shape) <= 1):
            raise ValueError("Dragon face settings must be between -1 and 1.")
        v = self.base.vertices + np.einsum("ijk, j->ik", self.offsets, weights)
        if np.any(shape):
            v += np.einsum("ijk, j->ik", face_offsets(self.base.vertices), shape)
        return Mesh(v, self.base.faces)


def split_faces(faces, midpoints):
    """Split both faces of a marked edge at its shared midpoint, keeping winding."""
    a, b, c = faces.T
    p, q, r = midpoints  # ab, bc, ca. A negative index leaves the edge whole.
    code = (p >= 0)*1 + (q >= 0)*2 + (r >= 0)*4
    result = [faces[code == 0]]

    def add(mask, *triangles):
        result.extend(np.column_stack([k[mask] for k in triangle]) for triangle in triangles)

    # Rotate the one- and two-split cases through all three corners.
    for x, y, z, h, k, one, two in [(a, b, c, p, q, 1, 3), (b, c, a, q, r, 2, 6), (c, a, b, r, p, 4, 5)]:
        add(code == one, (x, h, z), (h, y, z))
        add(code == two, (x, h, z), (h, y, k), (h, k, z))
    add(code == 7, (a, p, r), (p, b, q), (r, q, c), (p, q, r))
    return np.vstack(result)


def dragon_layers(mesh, cut, style=DragonStyle()):
    """Add detail at the bevels without doubling the resolution of the whole bust."""
    v, f = mesh.vertices, mesh.faces
    seeds = dragon_centres(v, cut, style.size)
    n = normals(mesh)
    a, b, c = f.T
    edges = np.sort(np.column_stack((np.r_[a, b, c], np.r_[b, c, a])), axis=1)
    keys, ids = np.unique(edges[:, 0]*len(v) + edges[:, 1], return_inverse=True)
    i, j = np.divmod(keys, len(v))
    mid = (v[i] + v[j])*.5
    direction = (n[i] + n[j])*.5

    # Estimate where neighbouring normals converge. In a tight concavity,
    # limit all three displacements together so even their sum fits the bend.
    span = v[i]-v[j]
    curv = -np.sum(span*(n[i]-n[j]), axis=1)/np.maximum(np.sum(span*span, axis=1), 1e-12)
    bound = np.zeros(len(v))
    np.maximum.at(bound, i, curv)
    np.maximum.at(bound, j, curv)
    bound = ring_smooth(bound, f, 2)

    def offsets(pts, directions, k):
        h = heights(pts, cut, style, seeds)
        raised = np.maximum(h, 0).sum(axis=1)
        h /= np.cbrt(1+(raised*k/.43)**3)[:, None]
        return h[:, :, None]*directions[:, None, :]

    d = offsets(v, n, bound)
    extra = offsets(mid, direction, (bound[i]+bound[j])*.5)
    # Split when linear interpolation misses a layer by more than 0.0015
    # units (0.0135 mm at display size). Test before applying any user weights.
    error = np.linalg.norm(extra-.5*(d[i]+d[j]), axis=2)
    keep = error.max(axis=1) > .0015
    vertices = np.vstack((v, mid[keep]))
    new = np.where(keep, len(v)-1+np.cumsum(keep), -1)
    refined = split_faces(f, new[ids.ravel()].reshape(3, -1))
    return Relief(Mesh(vertices, refined), np.vstack((d, extra[keep])))
