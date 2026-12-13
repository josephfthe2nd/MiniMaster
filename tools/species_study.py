"""Compare skin on a single reference bust, independently of the character builder.

Fetch the standard MakeHuman assets first. Requires NumPy, SciPy and manifold3d 3.5.1.

    python tools/species_study.py out/species

All forms, including the smallest ridges, are geometry. Work in Y-up decimetres,
looking along +Z. Export the base of each upright bust at Z = 0 in millimetres.
"""

import argparse
from pathlib import Path
import sys

import manifold3d as md
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from centaur_study import compact, mesh_of, preview, smooth, solid, unit
from minimaster.character import mhbase, portrait as po, shading as sh
from minimaster.character.limbgirdle import ellipsoid
from minimaster.core import hair
from minimaster.core.mesh import Mesh
from minimaster.core.stl import read_stl, write_stl


CUT = 4.94
MM = 9.0  # Display scale, millimetres per model unit.
KINDS = ("human", "reptile", "aquatic", "mammal")


def bust():
    """Use a fixed donor, including the same filled eye sockets as the centaur."""
    base, targets = mhbase.load()
    v = targets.apply(base.verts, mhbase.macro_weights(gender=1, muscle=.82, weight=.53))
    skin, *eyes = po.character_shells(base, v, levels=2, to_z_up=False)
    head = solid(skin.mesh).trim_by_plane((0, 1, 0), CUT)
    for eye in eyes:
        lo, hi = eye.mesh.bounds
        head += solid(ellipsoid((lo+hi)/2 - [0, 0, .032], np.eye(3), (.179, .17, .192), 22, 32))
    outer = max(head.decompose(), key=lambda p: p.volume())
    return compact(mesh_of(outer))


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


def skin_mask(v):
    """Protect the eyes, lips, nose, inner ear and the flat bottom of the cut."""
    x, y, z = v.T
    a = abs(x)
    face = smooth((z-.87)/.25)*smooth((y-6.91)/.25)
    cheek = smooth((a-.20)/.21)
    eye = smooth((((a-.30)/.291)**2 + ((y-8.191)/.183)**2-.95)/1.45)
    mouth = smooth((y-7.62)/.37)*smooth((a-.105)/.166)
    brow = smooth((y-8.24)/.17)
    coverage = np.maximum.reduce([cheek, mouth, brow])
    ear = smooth((((z-.51)/.40)**2 + ((y-8.025)/.45)**2-1.0)/.68)
    coverage *= 1-smooth((.44-a)/.16)*smooth((.246-abs(y-7.50))/.145)
    jaw = smooth((abs(y-7.05)-.10)/.22)
    surface = (1-face) + face * eye * coverage
    surface *= 1-(1-ear)*smooth((a-.43)/.16)
    surface *= 1-(1-jaw)*smooth((z-.66)/.36)
    # The head also contains the surfaces of the sinuses and oral cavity.
    interior = smooth((y-7.03)/.23)*smooth((8.44-y)/.24)
    surface *= 1-interior*smooth((.54-a)/.16)*smooth((z-.17)/.2)*smooth((1.24-z)/.25)
    return surface * smooth((y-CUT-.035)/.34)


def ell(x, y, z, centre, radii):
    return np.exp(-sum(((a-b)/r)**2 for a, b, r in zip((x, y, z), centre, radii)))


def anatomy(v, kind):
    """Reshape the underlying volumes before applying the skin."""
    x, y, z = v.T
    a = abs(x)
    p = v.copy()
    side = np.sign(x)
    ear = bell((z-.52)/.36)*bell((y-8)/.43)*smooth((a-.50)/.34)
    p[:, 0] -= .145*side*ear
    if kind == "reptile":
        orbit = ell(a, y, z, (.36, 8.425, 1.41), (.36, .157, .31))
        jaw = ell(a, y, z, (.56, 7.47, .91), (.32, .43, .55))
        p[:, 0] += side*(.092*jaw + .061*orbit)
        p[:, 1] += .090*orbit*(a-.28)*3.1
        p[:, 2] += .130*orbit
        p[:, 2] -= .078*ell(x, y, z, (0, 7.85, 1.71), (.171, .18, .267))
        p[:, 2] += .052*ell(x, y, z, (0, 7.47, 1.46), (.43, .32, .48))
    elif kind == "aquatic":
        p[:, 0] *= 1-.086*ell(a, y, z, (.56, 7.45, .81), (.47, .49, .98))
        p[:, 2] -= .105*ell(x, y, z, (0, 7.84, 1.7), (.19, .255, .31))
        p[:, 2] += .107*ell(x, y, z, (0, 8.67, 1.47), (.26, .37, .42))
        p[:, 0] += .084*side*ell(a, y, z, (.75, 7.94, .82), (.31, .55, .48))*smooth((a-.4)/.14)
        orbit = ell(a, y, z, (.53, 8.24, 1.25), (.28, .34, .46))
        p[:, 1] += .113*orbit
        p[:, 0] += .064*side*orbit
        p[:, 2] += .044*ell(x, y, z, (0, 7.53, 1.54), (.27, .17, .23))
    elif kind == "mammal":
        p += feline_face(v)
    return p


def sweep(points, radii, across, rib=0., sides=16):
    """A tapered, closed sweep with a stable transverse direction at each station."""
    p = np.asarray(points, float)
    along = np.gradient(p, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    b = np.cross(along, across)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    a = np.cross(b, along)
    theta = np.arange(sides)*2*np.pi/sides
    w, h = np.asarray(radii).T
    arch = np.sin(theta)*(1 + rib*np.cos(4*theta))
    rings = (p[:, None, :] + (w[:, None]*a)[:, None, :]*np.cos(theta)[None, :, None]
             + (h[:, None]*b)[:, None, :]*arch[None, :, None])
    idx = np.arange(len(p)*sides).reshape(-1, sides)
    nxt = np.roll(idx, -1, axis=1)
    f = [np.stack(t, axis=-1).reshape(-1, 3) for t in
         [(idx[:-1], nxt[:-1], idx[1:]), (nxt[:-1], nxt[1:], idx[1:])]]
    for k, row, other in [(idx.size, nxt[0], idx[0]), (idx.size+1, idx[-1], nxt[-1])]:
        f.append(np.column_stack((np.full(sides, k), row, other)))
    return Mesh(np.vstack([rings.reshape(-1, 3), p[0], p[-1]]), np.vstack(f))


def crest():
    """Paired brow keels and the short vanes that run down the nape."""
    t = np.linspace(0, 1, 15)
    for side in (1, -1):
        for x, y, z, dx, dy, dz, r in [
                (.30, 8.395, 1.47, .612, .52, -1.25, .172),
                (.52, 8.28, .99, .42, .235, -.868, .168),
                (.51, 7.87, .94, .533, .045, -.886, .17),
                (.50, 7.59, .84, .407, -.095, -.581, .122)]:
            p = np.column_stack((side*(x+dx*t**.79), y+dy*t+.037*np.sin(np.pi*t), z+dz*t**1.12))
            h = r*(.88+.18*np.sin(np.pi*t*1.55))*(1-.96*t**1.9)
            yield sweep(p, np.column_stack((h*.88, h)), (0, 1, 0), .115)
    for i, (y, z) in enumerate([(9.10, .34), (8.94, -.05), (8.66, -.28), (8.29, -.34),
                               (7.91, -.24), (7.53, -.12), (7.13, -.14), (6.77, -.21), (6.42, -.42)]):
        height = .30 + .30*np.sin(np.pi*i/9)
        p = np.column_stack((t*0, y+.36*t + height*.45*t*(1-t), z-height*t))
        h = .20*(1-.95*t)
        yield sweep(p, np.column_stack((h*.52, h*1.38)), (1, 0, 0), .08)


def cell_size(points):
    """Broad scutes on the brow, jaw and shoulder. Fine tiling under the jaw."""
    x, y, z = points.T
    size = .115 + .101*smooth((7.05-y)/1.12)
    size += .128*bell((abs(x)-2.05)/.64)
    size += .091*smooth((y-8.25)/.6)
    size += .144*ell(abs(x), y, z, (.68, 7.65, .91), (.34, .32, .39))
    size += .124*ell(abs(x), y, z, (.32, 8.45, 1.48), (.52, .22, .32))
    size += .088*bell(x/.37)*smooth((.35-z)/.74)
    return size


def scale_centres(v):
    """Fit a mirrored mosaic in the donor's rest frame, independent of the silhouette changes."""
    rng = np.random.default_rng(93)
    candidates = v[(v[:, 0] >= 0) & (v[:, 1] > CUT+.02)]
    # Hold the line of shields over the eye and along the cheek.
    pins = np.array([[0, 8.48, 1.56], [.27, 8.43, 1.53], [.51, 8.44, 1.43],
                     [.63, 8.48, 1.15], [.61, 8.07, 1.18], [.52, 7.99, 1.32],
                     [.397, 7.957, 1.418], [.652, 7.77, 1.02], [.52, 7.70, 1.24],
                     [.555, 7.53, 1.159], [0, 8.79, 1.51], [0, 9.05, 1.29]])
    # Poisson spacing in three dimensions covers the shoulders and skull without
    # a pole or a texture seam. Protect larger cells as the spacing changes.
    metric = np.array([1., .88, 1.])
    tree = cKDTree(candidates*metric)
    ids = tree.query(pins*metric)[1].tolist()
    sizes = cell_size(candidates)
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
    centre = pts[:, 0] < .32*cell_size(pts)
    pts[centre, 0] = 0
    return np.vstack([pts, pts[~centre]*[-1, 1, 1]])


def reptile(v, n):
    seeds = scale_centres(v)
    metric = np.array([1., .88, 1.])
    d, j = cKDTree(seeds*metric).query(v*metric, k=3)
    delta = v-seeds[j[:, 0]]
    size = cell_size(v)
    # Keep the top of a scale broad. The step rises fastest at its lower edge.
    border = (d[:, 1:]-d[:, :1])/size[:, None]
    rim = np.sqrt(smooth(border/.25).prod(axis=1))
    down = np.clip(-delta[:, 1]/size, -.5, .5)
    ridge = bell(np.linalg.norm(delta[:, [0, 2]], axis=1)/(.17*size))
    crown = np.maximum(0, 1-(d[:, 0]/(.70*size))**2)
    height = size * (.026 + .067*down + .034*ridge + .109*crown) * rim
    x, y, z = v.T
    throat = bell(x/.465)*smooth((z-.36)/.36)*smooth((7.18-y)/.38)*smooth((y-5.12)/.61)
    row = (y + .24*bell(x/.49))/.235
    phase = row % 1
    transverse = .038*size/.18*smooth(phase/.17)*smooth((1-phase)/.41)
    height = (1-throat)*height + throat*transverse
    return n*(height*skin_mask(v))[:, None]


def shingles(u, down):
    """The exposed arc of each scale lies over the gap between the two below."""
    row = np.floor(down)
    along = down-row
    across = 2*abs((u-.5*row+.5) % 1 - .5)
    under = along > 1-across**2
    along = np.where(under, along-1, along)
    across = np.where(under, 1-across, across)
    edge = 1-across**2-along
    root = along+(1-across)**2
    lap = smooth(root/.50)*smooth(edge/.22)
    return lap*(.56+.36*along+.12*bell((edge-.25)/.21))


def aquatic(v, n):
    """Stagger the scale rows along the collarbones. The throat stays soft between gills."""
    x, y, z = v.T
    a = abs(x)
    # The rows wrap from chest to shoulder, turning up at the clavicles.
    u = (x*(1+.018*x*x) + .024*np.sin(2.6*y)*x)/.36
    down = (-y - .26*a - .12*z + .088*np.sin(1.6*a-.79*z))/.174
    mantle = shingles(u, down)
    neck = smooth((6.95-y)/.73)
    chest = 1-.76*bell(x/.66)*smooth((z-.28)/.52)
    h = .054*mantle*neck*chest
    # A finer fan runs back from each cheekbone.
    angle = np.arctan2(a, z-.51)
    temple = smooth((angle-.21)/.69)*smooth((9.26-y)/.64)*smooth((y-7.24)/.60)
    h += .039*shingles(angle/.305, (-y+.24*a-.05*z)/.126)*temple
    socket = ell(a, y, z, (.68, 7.94, .70), (.38, .60, .62))
    gills = smooth((y-5.89)/.48)*smooth((7.37-y)/.44)*smooth((z+.20)/.32)
    height = h*skin_mask(v)*(1-.91*gills)*(1-.96*socket)

    height += smooth((y-8.34)/.16)*.038*bell((y-8.49-.43*a)/.135)*smooth((z-.94)/.43)*bell(a/.69)
    # The leading lip of each gill stands proud of the fold just under it.
    for i in range(3):
        line = y-(6.83-.178*i+.32*(a-.3)+.143*(.48-z))
        height += (.042*bell((line-.048)/.065) - .055*bell((line+.018)/.050)) * (
            smooth((a-.18)/.25)*smooth((z+.10)/.46)*smooth((.93-z)/.41))
    return n*height[:, None]


def fan(grid, axis, h):
    """The membrane and its rays share one slab, with relief on both faces."""
    return hair.sheet_meshes(grid[None], h[None], h[None],
                             normals=np.broadcast_to(axis, grid.shape)[None], both=True)[0]


def fins():
    # A shallow cup around the ear grows into a fan with five rays.
    u, t = np.meshgrid(np.linspace(0, 1, 81), np.linspace(0, 1, 19), indexing="ij")
    ray = (.5+.5*np.cos(8*np.pi*u))
    s = t * (.96-.44*u-.108*(1-ray)**.60)
    for side in [-1, 1]:
        x = .406 + s*1.20
        y = 8.23 - u*.62 + (1.02-1.35*u)*s + .088*np.sin(s*np.pi)
        z = .94 - u*.047 - s*(1.37+.40*u) + .135*np.sin(s*np.pi) + .07*np.sin(u*np.pi)
        grid = np.stack([x*side, y, z], axis=2)
        h = .058-.032*t + (.083-.053*t)*ray**4 * smooth(t/.43)
        h += .23*smooth((.75-t)/.51)*(.52+.48*np.sin(u*np.pi))
        yield fan(grid, unit(np.array([side*.91, 0, 1.])), h)

    # Follow the sagittal arch. The leading edge rolls into the forehead.
    u, t = np.meshgrid(np.linspace(0, 1, 129), np.linspace(0, 1, 24), indexing="ij")
    ray = .5+.5*np.cos(16*np.pi*u)
    theta = -1.04 + 3.06*u
    reach = .063+.76*np.sin(np.pi*u)**1.27 + .10*ray
    r = t*reach
    y = 8.32+(.845+.865*r)*np.cos(theta)
    z = .54-(.91+r)*np.sin(theta)-.38*r
    grid = np.stack([u*0, y, z], axis=2)
    h = .044-.017*t+(.055-.032*t)*ray**4+.18*(1-t)**2
    yield fan(grid, [1, 0, 0], h)


def feline_face(v):
    """An oblique orbit and short, broad whisker pads on the donor's jaw."""
    x, y, z = v.T
    a, side = abs(x), np.sign(x)
    p = v.copy()
    muzzle = ell(x, y, z, (0, 7.54, 1.53), (.49, .50, .79))
    pad = ell(a, y, z, (.20, 7.648, 1.54), (.16, .17, .53))
    orbit = ell(a, y, z, (.51, 8.21, 1.32), (.235, .33, .55))
    bridge = ell(x, y, z, (0, 7.96, 1.64), (.15, .29, .48))
    cheek = ell(a, y, z, (.54, 7.85, 1.12), (.24, .36, .48))
    nose = ell(x, y, z, (0, 7.79, 1.71), (.21, .14, .40))
    p[:, 0] += x*(.48*bridge+.44*pad+.15*cheek+.41*nose)
    p[:, 1] += .068*orbit + .056*nose - .025*pad
    p[:, 2] += .28*muzzle + .128*pad + .046*nose - .046*orbit + .067*cheek
    p[:, 2] += .062*ell(a, y, z, (.31, 8.407, 1.43), (.345, .16, .31))
    p[:, 1] += .040*bell(x/.115)*ell(x, y, z, (0, 7.47, 1.56), (.41, .24, .39))
    return p-v


def auricles(side):
    """The rim of the ear rolls forward from a hollow concha on the side of the skull."""
    u, t = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(0, 1, 55), indexing="ij")
    w = (.396+.061*np.sin(np.pi*t))*(1-.85*t**1.49)
    rim = bell((abs(u)-.83)/.177)
    x = .498 + .616*t + w*u
    y = 8.46 + 1.218*t - .263*u*(1-t)
    z = .622 + .018*t - w*u*.62 + (.33*u*u-.07+.131*rim)*np.sin(np.pi*t)**.86
    grid = np.stack((side*x, y, z), axis=2)
    h = .085-.052*t+.023*rim + .069*bell((u+.4)/.22)*bell((t-.43)/.26)
    # Taper the ear and its tuft together so no loose tip needs a second join.
    tuft = smooth((t-.72)/.28)
    grid[:, :, 0] += side*tuft*(.154-.036*u)
    grid[:, :, 1] += tuft*(.233-.034*u)
    grid[:, :, 2] -= .171*tuft
    h *= 1-.45*tuft
    h += .020*tuft*bell((u+.32)/.28)
    yield fan(grid, [0, 0, 1.], h)


def lock(start, end, bow, width, height, across):
    """Grow a tapering clump. Its wide base is buried inside the neighbouring mass."""
    t = np.linspace(0, 1, 14)
    p = (1-t[:, None])*start + t[:, None]*end + np.sin(np.pi*t[:, None])*bow
    r = (.60+.46*np.sin(np.pi*t))*(1-.94*t**2.7)
    # Narrow furrows follow the curve of the clump and taper with it.
    m = sweep(p, np.column_stack([width*r, height*r]), across, .077, 48)
    ring = m.vertices[:-2].reshape(len(p), 48, 3)
    theta = np.arange(48)*2*np.pi/48
    track = 8*theta + 1.35*np.sin(4*t[:, None]+2*theta) + 2*t[:, None]
    ring -= (ring-p[:, None, :])*(.19*(.5+.5*np.sin(track))**3)[..., None]
    return m


def ruff():
    # The cheek fans out. The locks below its corner turn down over the neck.
    for side in (1, -1):
        yield from auricles(side)
        reflect = np.array([side, 1, 1])
        for start, end, bend, w, h in [
                ((.48, 8.327, .65), (1.08, 7.99, .12), (.065, .05, 0), .198, .19),
                ((.50, 8.32, .74), (1.16, 7.76, .11), (.06, .062, .04), .27, .21),
                ((.48, 8.19, .77), (1.193, 7.39, .13), (.13, .021, .06), .26, .27),
                ((.46, 7.94, .71), (1.15, 6.91, .24), (.18, .01, .06), .315, .233),
                ((.46, 7.85, .66), (.885, 6.72, .37), (.19, -.06, -.02), .282, .236),
                ((.46, 8.07, 1.02), (1.15, 7.76, .48), (.064, .065, .053), .225, .183),
                ((.44, 8.02, 1.11), (1.16, 7.42, .58), (.065, .056, .04), .24, .219),
                ((.352, 7.94, 1.18), (.958, 7.56, .783), (.117, -.015, .074), .166, .139),
                ((.354, 7.80, 1.195), (.932, 7.32, .806), (.115, -.009, .104), .158, .143),
                ((.435, 7.91, 1.12), (1.079, 7.01, .56), (.113, .003, .012), .237, .218),
                ((.411, 7.85, 1.105), (.858, 6.83, .663), (.122, .017, .029), .193, .184),
                ((.397, 7.61, 1.07), (.686, 6.96, .783), (.143, .028, .022), .151, .145)]:
            yield lock(start*reflect, end*reflect, bend*reflect, w, h, (.35*side, 0., 1.))
        for i in range(6):
            a = i/5.
            start = (.32+.12*a, 7.14-.54*a, .21-.53*a)
            end = (1.16+1.20*a, 6.44-.77*a, .285-.70*a)
            yield lock(start*reflect, end*reflect, np.array([-.06, .146, .02])*reflect,
                       .274, .241, (0, 0, 1))


def coat(v, n):
    """Short fur flows down the cheek and out over the shoulder in little tapered groups."""
    x, y, z = v.T
    a = np.sqrt(x*x+.018)
    flow = smooth((7.14-y)/1.44)
    u = (a + .26*flow*(y-6.56)*smooth(a/.84) + .45*z + .069*np.sin(3.8*y+3.6*z+1.6*a))/.214
    down = (-y + .17*z + .071*np.sin(3*a-2*z))/.42
    # The hair on the crown brushes back from the forehead.
    top = smooth((y-8.35)/.5)

    def wisps(u, down):
        row = np.floor(down)
        t = down-row
        h = 0
        for k in (0, 1):
            s = (t+k)/2
            a = 2*((u+.47*(row-k)+.18*np.sin(3*s+u)) % 1-.5)
            volume = np.sin(s*np.pi)**1.36
            h += volume*bell(a/(.83-.51*s))*(1+.23*np.cos(10*a+2*s))
        return h

    pattern = (1-top)*wisps(u, down) + top*wisps((x+.10*np.sin(z*3+x*2))/.167, z/.41)
    pattern += .45*wisps(1.73*u - .24*down + z, 1.5*down+.35*u)
    strength = (.025+.038*flow)*(.67+.33*smooth(a/.52))
    # Short strokes diverge around the bridge of the nose. The coat
    # changes direction across the cheek and grows longer toward the jaw.
    cheek = wisps(6.6*y+3.4*a+.35*np.cos(4*z), 2.82*a-1.55*z)
    scalp = wisps(7.5*a-.8*y+.42*np.sin(3*z), -3.21*y-1.55*a)
    temple = cheek + (scalp-cheek)*smooth((y-8.03)/.33)
    bare = smooth((7.05-y)/.46)
    coat = pattern*strength*(.72+.28*bell(z/.81))
    face = smooth((z-.68)/.43)*smooth((y-7.12)/.53)
    h = (1-face)*coat + face*temple*.027
    h *= skin_mask(v)
    h += .033*wisps(4.95*x+.17*np.sin(4*y),-2.3*y-.48*a)*bare*bell(x/.79)*smooth((z-.27)/.44)
    return n*(h*smooth((y-CUT-.035)/.34))[:, None]


def retriangulate(m):
    """A boolean can put a new point almost exactly on an existing edge.
    Turn the diagonal of such a pair before rounding to STL precision.
    """
    v, f = m.vertices, m.faces
    a, b, c = v[f].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    tiny = np.flatnonzero(areas < 1.e-9)
    if not len(tiny):
        return m
    # Index just the one-ring neighbourhood of the small triangles.
    near = np.flatnonzero(np.isin(f, f[tiny]).any(axis=1))
    edges = {(f[i, j-1], f[i, j]): i for i in near for j in range(3)}
    changed = set()
    for i in tiny:
        if i in changed:
            continue
        pts = v[f[i]]
        j = np.argmax(np.linalg.norm(pts-np.roll(pts, -1, axis=0), axis=1))
        x, y, z = np.roll(f[i], -j)
        k = edges[y, x]
        if k in changed:
            continue
        w = next(id_ for id_ in f[k] if id_ != x and id_ != y)
        if (w, z) in edges:
            continue
        turns = [[x, w, z], [y, z, w]]
        p, q, r = v[turns].transpose(1, 0, 2)
        normals = np.cross(q-p, r-p)
        if np.min(np.linalg.norm(normals, axis=1)) > 1.e-9 and normals[0] @ normals[1] > 0:
            f[[i, k]] = turns
            changed.update((i, k))
    return m


def variant(base, kind):
    if kind == "human":
        return base
    detail = mesh_of(solid(base).refine_to_length(.018))
    v = detail.vertices
    n = normals(detail)
    p = anatomy(v, kind)
    if kind == "reptile":
        p += reptile(v, n)
        extras = list(crest())
    elif kind == "aquatic":
        p += aquatic(v, n)
        extras = list(fins())
    elif kind == "mammal":
        p += coat(v, n)
        extras = list(ruff())
    else:
        raise ValueError(f"Unknown study {kind!r}")
    obj = solid(Mesh(p, detail.faces))
    shapes = [obj] + [solid(m) for m in extras]
    union = md.Manifold.batch_boolean(shapes, md.OpType.Add)
    # Fill enclosed voids in the ruff. Every exterior part must be attached.
    outside = [part for part in union.decompose() if part.volume() > 0]
    if union.status() != md.Error.NoError or len(outside) != 1:
        raise ValueError(f"The {kind} study needs one continuous exterior")
    return retriangulate(compact(mesh_of(outside[0])))


def study(folder, kinds):
    folder.mkdir(parents=True, exist_ok=True)
    base = bust()
    for kind in kinds:
        m = variant(base, kind)
        path = folder / (kind+".stl")
        write_stl(m.translated((0, -CUT, 0)).transform(po.MH_TO_Z_UP).scaled(MM), path)
        proof = read_stl(path)
        report = proof.integrity_report()
        if not (report["watertight"] and report["outward"] and len(solid(proof).decompose()) == 1):
            raise ValueError(f"{kind} failed the STL check. {report}")
        print(f"{kind} has {len(proof.faces):,} triangles. Size in mm {np.ptp(proof.vertices, axis=0)}", flush=True)
        reopened = proof.scaled(1/MM).transform(po.MH_TO_Z_UP.T).translated((0, CUT, 0))
        preview(folder/(kind+".png"), reopened, [(0, 5), (53, 8), (122, 8)],
                [0, 7.43, .32], 3.23, (680, 520))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("kinds", nargs="*", help=", ".join(KINDS))
    args = cli.parse_args()
    if not set(args.kinds).issubset(KINDS):
        cli.error("Choose from " + ", ".join(KINDS))
    study(args.out, args.kinds or KINDS)
