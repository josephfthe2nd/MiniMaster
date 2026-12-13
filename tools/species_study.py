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
KINDS = ("human", "reptile", "aquatic", "mammal", "dragon")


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
    # A shallow recess in the exposed cornea catches the light in plain clay.
    dx, dy = a-.292, y-8.225
    iris = np.hypot(dx, dy)
    pupil = bell(dx/(.017 if kind == "reptile" else .029))*bell(dy/.036)
    p[:, 2] -= smooth((z-1.41)/.046)*(.027*pupil+.009*bell((iris-.057)/.011))
    if kind == "reptile":
        orbit = ell(a, y, z, (.36, 8.425, 1.41), (.36, .157, .31))
        jaw = ell(a, y, z, (.56, 7.47, .91), (.32, .43, .55))
        p[:, 0] += side*(.117*jaw + .061*orbit)
        p[:, 1] += .090*orbit*(a-.28)*3.1
        p[:, 2] += .130*orbit
        snout = ell(x, y, z, (0, 7.58, 1.57), (.53, .44, .75))
        p[:, 2] += .235*snout - .092*ell(x, y, z, (0, 7.85, 1.71), (.171, .18, .267))
        p[:, 0] += x*.24*snout
        p[:, 1] += .064*ell(a, y, z, (.51, 8.23, 1.26), (.29, .17, .36))
        # Carry the outer edge of the eye socket into the temple, with a
        # second lower shelf where the cheek meets the back of the jaw.
        p[:, 0] += side*(.124*ell(a, y, z, (.73, 8.42, .84), (.29, .31, .54))
                         + .086*ell(a, y, z, (.66, 7.86, .78), (.22, .23, .50)))
    elif kind == "aquatic":
        p[:, 0] *= 1-.086*ell(a, y, z, (.56, 7.45, .81), (.47, .49, .98))
        p[:, 2] -= .105*ell(x, y, z, (0, 7.84, 1.7), (.19, .255, .31))
        p[:, 2] += .107*ell(x, y, z, (0, 8.67, 1.47), (.26, .37, .42))
        p[:, 0] += .148*side*ell(a, y, z, (.75, 7.94, .82), (.34, .56, .54))*smooth((a-.4)/.14)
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
    """Flattened ridges sweep back from the orbit and cheek."""
    t = np.linspace(0, 1, 26)
    for side in (1, -1):
        for x, y, z, dx, dy, dz, r in [
                (.32, 8.38, 1.47, .65, .57, -1.52, .197),
                (.57, 8.28, 1.02, .46, .26, -1.15, .166),
                (.48, 7.80, 1.21, .53, -.155, -1.06, .148)]:
            p = np.column_stack((side*(x+dx*t+.103*np.sin(t*np.pi)),
                                 y+dy*t+.053*np.sin(2*np.pi*t), z+dz*t))
            h = r*(.54+.48*np.sin(np.pi*t))*(1-.87*t**2.8)
            growth = 1 + .075*np.sin(39*t)*smooth((.8-t)/.27)
            yield sweep(p, np.column_stack((h*growth, h*.82*growth)), (0, 1, 0), .17, 32)
        # The low cheek shield occupies the outer ear of the reference head.
        shield = ellipsoid((.627*side, 7.984, .514), np.eye(3), (.238, .357, .387), 30, 56)
        sx, sy, sz = shield.vertices.T
        r = np.hypot((sy-7.984)/.357, (sz-.514)/.387)
        angle = np.arctan2(sy-7.984, sz-.514)
        relief = .033*bell((r-.69)/.108) - .021*bell(r/.47)
        relief += .012*bell((r-.81)/.22)*np.sin(13*angle)
        sx += side*smooth((side*sx-.685)/.074)*relief
        sy += .34*(sz-.514)
        yield shield
    for i, (y, z) in enumerate([(9.12, .275), (8.917, -.031), (8.66, -.28), (8.29, -.34),
                               (7.91, -.24), (7.53, -.12), (7.13, -.14), (6.77, -.21), (6.42, -.28)]):
        height = .304 + .35*np.sin(np.pi*i/9)
        p = np.column_stack((t*0, y+.375*t + height*.39*t*(1-t), z-height*t))
        h = .202*(1-.91*t)
        yield sweep(p, np.column_stack((h*.52, h*1.38)), (1, 0, 0), .08)


def cell_size(points):
    """Broad scutes on the brow, jaw and shoulder. Fine tiling under the jaw."""
    x, y, z = points.T
    size = .107 + .069*smooth((7.05-y)/1.12)
    size += .158*bell((abs(x)-2.05)/.57)
    size += .091*smooth((y-8.25)/.6)
    size += .144*ell(abs(x), y, z, (.68, 7.65, .91), (.34, .32, .39))
    size += .124*ell(abs(x), y, z, (.32, 8.45, 1.48), (.52, .22, .32))
    size += .088*bell(x/.37)*smooth((.35-z)/.74)
    return size


def scale_centres(v, size_at, pins):
    """Space the scales on one half of the surface and reflect across its midline."""
    rng = np.random.default_rng(93)
    candidates = v[(v[:, 0] >= 0) & (v[:, 1] > CUT+.02)]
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


def mosaic(v, size_at, seeds):
    metric = np.array([1., .88, 1.])
    d, j = cKDTree(seeds*metric).query(v*metric, k=3)
    delta = v-seeds[j[:, 0]]
    size = size_at(v)
    # Keep the top of a scale broad. The step rises fastest at its lower edge.
    border = (d[:, 1:]-d[:, :1])/size[:, None]
    rim = np.sqrt(smooth(border/.25).prod(axis=1))
    down = np.clip(-delta[:, 1]/size, -.5, .5)
    ridge = bell(np.linalg.norm(delta[:, [0, 2]], axis=1)/(.17*size))
    crown = np.maximum(0, 1-(d[:, 0]/(.70*size))**2)
    return size * (.025 + .062*down + .060*ridge + .104*crown) * rim


def reptile(v, n):
    # Hold the line of shields over the eye and along the cheek.
    pins = np.array([[0, 8.48, 1.56], [.27, 8.43, 1.53], [.51, 8.44, 1.43],
                     [.63, 8.48, 1.15], [.61, 8.07, 1.18], [.52, 7.99, 1.32],
                     [.397, 7.957, 1.418], [.652, 7.77, 1.02], [.52, 7.70, 1.24],
                     [.555, 7.53, 1.159], [0, 8.79, 1.51], [0, 9.05, 1.29]])
    height = mosaic(v, cell_size, scale_centres(v, cell_size, pins))
    size = cell_size(v)
    x, y, z = v.T
    throat = bell(x/.465)*smooth((z-.36)/.36)*smooth((7.18-y)/.38)*smooth((y-5.12)/.61)
    row = (y + .24*bell(x/.49))/.235
    phase = row % 1
    transverse = .038*size/.18*smooth(phase/.17)*smooth((1-phase)/.41)
    height = (1-throat)*height + throat*transverse
    return n*(height*skin_mask(v))[:, None]


def dragon_scale_size(p):
    x, y, z = p.T
    return (.161 + .110*smooth((7.5-y)/1.54) + .127*bell((abs(x)-2.22)/.67)
            + .12*bell((y-8.86)/.46) - .044*smooth((z-1.58)/1.12))


def dragon_skin(m):
    """Run broad ventral shields down the throat, then grade into smaller facial scales."""
    v = m.vertices
    n = normals(m)
    x, y, z = v.T
    a = abs(x)
    # The first dragon's scale centres are fixed in its rest frame. Resampling
    # the socket changes the vertex count, which would reseed every other scale.
    half = np.loadtxt(Path(__file__).with_name("dragon_scales.csv"), delimiter=",")
    seeds = np.vstack([half, half[half[:, 0] > 0]*[-1, 1, 1]])
    scale = mosaic(v, dragon_scale_size, seeds)
    # Leave the mouth, the eyes and the ends of the spines clear.
    orbit = ell(a,y,z,(.73,8.313,1.425),(.396,.278,.419))
    mask = smooth((9.47-y)/.55)*smooth((1.077-a)/.33 + np.maximum(7.02-y,0)/.64)
    mask *= smooth((z+.94)/.52)*smooth((.53-orbit)/.47)
    muzzle = smooth((z-1.1)/.48)
    mask *= 1 - smooth((y-8.48)/.31)*smooth((.58-z)/.41)
    mask *= 1 - muzzle*bell((y-7.57)/.34)
    mask *= 1 - smooth((z-2.31)/.35)
    mask *= 1 - muzzle*smooth((7.37-y)/.27)
    mask *= 1 - smooth((y-6.99)/.26)*smooth((.69-z)/.42)*smooth((a-.81)/.26)
    # A change of direction at the clavicles separates the throat and mantle.
    mantle = smooth((6.8-y)/.83)
    row = (-y - .31*a - .13*z+.058*np.sin(3.46*a - .92*z))/.243
    plates = shingles((x+.049*np.sin(2.1*x+2*y))/.43, row)
    h = 1.08*scale*mask*(1-.80*mantle) + .064*plates*mantle
    throat = smooth((.65+.31*mantle-a)/.234)*smooth((z-.32)/.48)*smooth((7.49-y)/.52)
    throat *= smooth((1.7-z)/.32)
    phase = ((y-.265*np.hypot(x,.12))/.324) % 1
    shield = (.089-.038*phase)*smooth(phase/.19)*smooth((1-phase)/.29)
    h = h*(1-throat) + shield*throat
    # A central seam of ridged scales continues forward to the nasal horn.
    nose = smooth((z-1.83)/.60)*smooth((8.38-y)/.28)*smooth((y-7.64)/.27)
    nose *= smooth((.306-a)/.147)*smooth((3.12-z)/.12)
    h += .024*shingles(x/.14, (y-z)/.105)*nose
    h *= 1 - smooth((z-1.54)/.38)*smooth((7.25-y)/.22)
    m.vertices += n*(h*smooth((y-CUT-.025)/.18))[:, None]
    return m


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
    u = (x*(1+.018*x*x) + .039*np.sin(2.6*y)*x)/.324
    down = (-y - .32*a - .14*z + .082*np.sin(1.84*a-.63*z))/.162
    mantle = shingles(u, down)
    neck = smooth((6.95-y)/.73)
    chest = 1-.76*bell(x/.66)*smooth((z-.28)/.52)
    h = .043*mantle*neck*chest*(.84+.16*bell((a-1.6)/.7))
    # A finer fan runs back from each cheekbone.
    angle = np.arctan2(a, z-.51)
    temple = smooth((angle-.21)/.69)*smooth((9.26-y)/.64)*smooth((y-7.24)/.60)
    h += .039*shingles(angle/.305, (-y+.24*a-.05*z)/.126)*temple
    socket = ell(a, y, z, (.68, 7.94, .70), (.38, .60, .62))
    gills = smooth((y-5.89)/.48)*smooth((7.37-y)/.44)*smooth((z+.20)/.32)
    height = h*skin_mask(v)*(1-.91*gills)*(1-.96*socket)

    # The paired crests curve over the eyes into the roots of the side fins.
    crown = smooth((y-8.34)/.19)*smooth((z-.79)/.47)
    height += crown*(.081*bell((y-8.454-.48*a)/.103)*bell(a/.73)
                     + .056*bell((a-.27*bell((y-8.76)/.36))/.092)*bell((y-8.81)/.50))
    # The leading lip of each gill stands proud of the fold just under it.
    for i in range(3):
        line = y-(6.83-.187*i+.29*(a-.3)-.47*(z-.39)+.45*(z-.51)**2)
        height += (.061*bell((line-.047)/.068) - .050*bell((line+.014)/.051)) * (
            smooth((a-.20)/.21)*smooth((z+.12)/.42)*smooth((.99-z)/.43))
    return n*height[:, None]


def fan(grid, axis, h):
    """The membrane and its rays share one slab, with relief on both faces."""
    return hair.sheet_meshes(grid[None], h[None], h[None],
                             normals=np.broadcast_to(axis, grid.shape)[None], both=True)[0]


def fins():
    # A shallow cup around the ear grows into a fan with five rays.
    u, t = np.meshgrid(np.linspace(0, 1, 81), np.linspace(0, 1, 19), indexing="ij")
    ray = .5+.5*np.cos(8*np.pi*u)
    s = t * (1.055-.55*u-.139*(1-ray)**.70)
    for side in [-1, 1]:
        x = .405 + s*(1.15-.22*u) + .182*np.sin(np.pi*s)
        y = 8.23 - u*.68 + (1.12-1.51*u)*s - .126*np.sin(s*np.pi)
        z = .924 - u*.05 - s*(1.51+.56*u) + .09*np.sin(s*np.pi) - .053*np.sin(u*np.pi)
        grid = np.stack([x*side, y, z], axis=2)
        h = .059-.034*t + (.081-.048*t)*ray**3*smooth(t/.43)
        h += .013*(.5+.5*np.cos(24*np.pi*u))*smooth(t/.61)
        h += .191*smooth((.80-t)/.62)*(.36+.64*np.sin(u*np.pi))
        yield fan(grid, unit(np.array([side*.91, 0, 1.])), h)

    # Follow the sagittal arch. The leading edge rolls into the forehead.
    u, t = np.meshgrid(np.linspace(0, 1, 129), np.linspace(0, 1, 24), indexing="ij")
    ray = .5+.5*np.cos(16*np.pi*u)
    theta = -1.04 + 3.06*u
    reach = .063+(.95-.46*u)*np.sin(np.pi*u)**1.07 + .15*ray
    r = t*reach
    y = 8.32+(.845+.865*r)*np.cos(theta)
    # Tuck the heel of the crest into the nape without moving the free edge.
    heel = .15*(1-t)**2*smooth((u-.64)/.25)
    z = .54+heel-(.91+r)*np.sin(theta)-.60*r
    grid = np.stack([u*0, y, z], axis=2)
    h = .056-.028*t+(.063-.031*t)*ray**4+.20*(1-t)**2
    yield fan(grid, [1, 0, 0], h)


def feline_face(v):
    """An oblique orbit and short, broad whisker pads on the donor's jaw."""
    x, y, z = v.T
    a, side = abs(x), np.sign(x)
    p = v.copy()
    muzzle = ell(x, y, z, (0, 7.54, 1.53), (.49, .50, .79))
    pad = ell(a, y, z, (.183, 7.647, 1.52), (.155, .19, .54))
    orbit = ell(a, y, z, (.51, 8.21, 1.32), (.235, .33, .55))
    bridge = ell(x, y, z, (0, 7.96, 1.64), (.178, .29, .48))
    cheek = ell(a, y, z, (.54, 7.85, 1.12), (.24, .36, .48))
    nose = ell(x, y, z, (0, 7.79, 1.71), (.19, .132, .42))
    p[:, 0] += x*(.52*bridge+.50*pad+.19*cheek+.54*nose)
    p[:, 1] += .068*orbit + .056*nose - .025*pad
    p[:, 2] += .251*muzzle + .188*pad + .078*nose - .048*orbit + .104*cheek
    p[:, 2] += .097*ell(a, y, z, (.31, 8.407, 1.43), (.345, .16, .31))
    # Support the muzzle from below and tuck the lip into the whisker pads.
    p[:, 2] += .187*ell(x, y, z, (0, 7.22, 1.36), (.394, .218, .63))
    p[:, 2] -= .045*ell(x, y, z, (0, 7.60, 1.606), (.057, .101, .28))
    p[:, 1] += .044*ell(a, y, z, (.286, 7.49, 1.46), (.099, .132, .33))
    p[:, 1] += .040*bell(x/.115)*ell(x, y, z, (0, 7.47, 1.56), (.41, .24, .39))
    # A short line of whisker follicles breaks up each of the broad pads.
    for i in range(3):
        for j in range(3):
            d = a-(.106+.065*i+.019*j)
            rise = y-(7.60+.052*j+.021*i)
            p[:, 2] -= .016*bell(d/.018)*bell(rise/.017)*smooth((z-1.32)/.18)
    return p-v


def auricles(side):
    """The rim of the ear rolls forward from a hollow concha on the side of the skull."""
    u, t = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(0, 1, 55), indexing="ij")
    w = (.396+.061*np.sin(np.pi*t))*(1-.85*t**1.49)
    rim = bell((abs(u)-.83)/.177)
    x = .465 + .566*t + w*u
    y = 8.404 + 1.13*t - .244*u*(1-t)
    z = .622 + .018*t - w*u*.62 + (.372*u*u-.063+.157*rim+.09*bell((u-.24)/.19)*bell((t-.31)/.24))*np.sin(np.pi*t)**.86
    grid = np.stack((side*x, y, z), axis=2)
    h = .085-.052*t+.023*rim + .069*bell((u+.4)/.22)*bell((t-.43)/.26)
    # Taper the ear and its tuft together so no loose tip needs a second join.
    tuft = smooth((t-.72)/.28)
    grid[:, :, 0] += side*tuft*(.075-.03*u)
    grid[:, :, 1] += tuft*(.298-.027*u)
    grid[:, :, 2] -= .171*tuft
    h *= 1-.26*tuft
    h += .020*tuft*bell((u+.32)/.28)
    yield fan(grid, [0, 0, 1.], h)


def lock(start, end, bow, width, height, across):
    """Grow a tapering clump. Its wide base is buried inside the neighbouring mass."""
    t = np.linspace(0, 1, 14)
    p = (1-t[:, None])*start + t[:, None]*end + np.sin(np.pi*t[:, None])*bow
    r = (.47+.53*np.sin(np.pi*t))*(1-.83*t**2.55)
    # Narrow furrows follow the curve of the clump and taper with it.
    m = sweep(p, np.column_stack([width*r, height*r]), across, .077, 48)
    ring = m.vertices[:-2].reshape(len(p), 48, 3)
    theta = np.arange(48)*2*np.pi/48
    track = 7*theta + 1.35*np.sin(4*t[:, None]+2*theta) + 2*t[:, None]
    ring -= (ring-p[:, None, :])*(.207*(.5+.5*np.sin(track))**3)[..., None]
    return m


def ruff():
    # The cheek fans out. The locks below its corner turn down over the neck.
    for side in (1, -1):
        yield from auricles(side)
        reflect = np.array([side, 1, 1])
        for start, end, bend, w, h in [
                ((.48, 8.327, .65), (1.08, 7.99, .12), (.065, .05, 0), .198, .19),
                ((.50, 8.32, .74), (1.057, 7.68, .11), (.06, .062, .04), .27, .21),
                ((.48, 8.19, .77), (1.203, 7.32, .13), (.13, .021, .06), .26, .27),
                ((.46, 7.94, .71), (1.060, 6.83, .24), (.18, .01, .06), .315, .233),
                ((.46, 7.85, .66), (.80, 6.49, .37), (.136, -.06, -.02), .282, .236),
                ((.46, 8.07, 1.02), (1.075, 7.63, .48), (.064, .065, .053), .225, .183),
                ((.44, 8.02, 1.11), (1.136, 7.126, .58), (.065, .056, .04), .24, .219),
                ((.364, 7.95, 1.216), (.965, 7.39, .763), (.117, -.015, .074), .166, .139),
                ((.354, 7.80, 1.195), (.903, 6.975, .785), (.115, -.009, .104), .158, .143),
                ((.435, 7.91, 1.12), (1.037, 6.85, .56), (.113, .003, .012), .237, .218),
                ((.411, 7.85, 1.105), (.819, 6.625, .663), (.10, .017, .025), .193, .184),
                ((.375, 7.65, 1.159), (.679, 6.81, .768), (.143, .028, .022), .151, .145)]:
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
    u = (a + .14*np.sin(3*a+2*y+1.3*z) + .26*flow*(y-6.56)*smooth(a/.84) + .45*z + .069*np.sin(3.8*y+3.6*z+1.6*a))/.214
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
    pattern += .57*wisps(1.73*u - .26*down + z, 1.5*down+.35*u)
    strength = (.023+.026*flow)*(.67+.33*smooth(a/.52))
    # Short strokes diverge around the bridge of the nose. The coat
    # changes direction across the cheek and grows longer toward the jaw.
    cheek = wisps(7.4*y+4.95*a+.62*np.cos(4*z), 2.32*a-2.13*z)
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
    if kind == "dragon":
        from dragon_head import dragon
        return dragon_skin(dragon(base))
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
        # Each bust has a solid base and no intended through holes. A handle
        # here can mean a gap under a fur lock, behind a tooth or in the crest.
        printed = solid(proof)
        if not (report["watertight"] and report["outward"] and len(printed.decompose()) == 1
                and printed.genus() == 0):
            raise ValueError(f"{kind} failed the STL check. {report}")
        print(f"{kind} has {len(proof.faces):,} triangles. Size in mm {np.ptp(proof.vertices, axis=0)}", flush=True)
        reopened = proof.scaled(1/MM).transform(po.MH_TO_Z_UP.T).translated((0, CUT, 0))
        preview(folder/(kind+".png"), reopened, [(0, 5), (53, 8), (122, 8)],
                [0, 7.57, .32], 3.49, (640, 550))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("kinds", nargs="*", help=", ".join(KINDS))
    args = cli.parse_args()
    if not set(args.kinds).issubset(KINDS):
        cli.error("Choose from " + ", ".join(KINDS))
    study(args.out, args.kinds or KINDS)
