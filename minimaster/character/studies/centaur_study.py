"""One standing centaur. The study is independent of the character builder.

Fetch the standard MakeHuman assets, then run with NumPy and manifold3d 3.5.1.

    python tools/centaur_study.py out/centaur

Work in the human's frame (Y up, +Z forward). One unit represents a decimetre.
The horse's front feet straddle Z = 0. See docs/centaur_study.md.
"""

import argparse
from pathlib import Path

import manifold3d as md
import numpy as np


from minimaster.character import appendages, mhbase, portrait as po, shading as sh
from minimaster.core import hair as strands
from minimaster.character.limbgirdle import ellipsoid
from minimaster.core.mesh import Mesh
from minimaster.core.stl import read_stl, write_stl
from minimaster.render import write_png


def solid(mesh):
    obj = md.Manifold(md.Mesh64(np.ascontiguousarray(mesh.vertices, dtype=np.float64),
                                np.ascontiguousarray(mesh.faces, dtype=np.uint64)))
    if obj.status() != md.Error.NoError:
        raise ValueError(obj.status())
    return obj


def mesh_of(obj):
    data = obj.to_mesh64()
    return Mesh(data.vert_properties[:, :3], data.tri_verts)


def unit(v):
    return v / np.linalg.norm(v)


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def section(table, station):
    """Use cubic tangents with a horizontal tangent at each local extremum."""
    a = np.asarray(table, float)
    t, v = a[:, 0], a[:, 1:]
    delta = np.diff(v, axis=0) / np.diff(t)[:, None]
    slopes = np.vstack([delta[0], (delta[:-1] + delta[1:]) / 2, delta[-1]])
    slopes[1:-1] = np.where(delta[:-1] * delta[1:] <= 0, 0, slopes[1:-1])
    i = np.clip(t.searchsorted(station) - 1, 0, len(t) - 2)
    length = (t[i + 1] - t[i])[..., None]
    u = np.clip((station - t[i])[..., None] / length, 0, 1)
    return (v[i] + smooth(u) * (v[i + 1] - v[i])
            + length * u * (1 - u) * ((1 - u) * slopes[i] - u * slopes[i + 1]))


def surface(values, origin, step):
    """One surface-net vertex per cut cell. Reject ambiguous connectivity at the solid check."""
    cells = np.full(np.subtract(values.shape, 1), -1, np.int32)
    vertices = []
    quads = []
    count = 0
    for k in range(3):
        field = np.moveaxis(values, k, 0)
        left, right = field[:-1], field[1:]
        edge = np.array(np.nonzero((left < 0) != (right < 0))).T
        # Undo moveaxis for the coordinates of the low corner.
        start = np.roll(edge[:, :k+1], -1, axis=1)
        start = np.column_stack([start, edge[:, k+1:]])
        a = left[tuple(edge.T)]
        b = right[tuple(edge.T)]
        p = start.astype(float)
        p[:, k] += a / (a - b)
        corners = []
        for offset in ((), ((k + 1) % 3,), ((k + 1) % 3, (k + 2) % 3), ((k + 2) % 3,)):
            q = start.copy()
            q[:, offset] -= 1
            ids = cells[tuple(q.T)]
            new = ids < 0
            ids[new] = np.arange(count, count + new.sum())
            count += new.sum()
            cells[tuple(q.T)] = ids
            corners.append(ids)
        face = np.column_stack(corners)
        face[a >= 0] = face[a >= 0, ::-1]
        vertices.append(p)
        quads.append(face)
    q = np.vstack(quads)
    p = np.vstack(vertices)
    n = np.bincount(q.ravel())
    v = np.column_stack([np.bincount(q.ravel(), np.repeat(x, 4)) / n for x in p.T])
    f = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return Mesh(v * step + origin, f)


class Hide:
    """Blend the barrel, muscle masses and legs in a narrow band around each form."""

    def __init__(self, step):
        self.step = step
        self.grid = [np.arange(a, b, step, dtype=np.float64).astype(np.float32)
                     for a, b in [(-4.03, 4.05), (-.37, 17.68), (-18.1, 5.2)]]
        self.d = np.full([len(x) for x in self.grid], 10, dtype=np.float32)

    def patch(self, lo, hi, margin):
        slices = tuple(slice(x.searchsorted(a - margin), x.searchsorted(b + margin))
                       for x, a, b in zip(self.grid, lo, hi))
        return self.d[slices], np.ix_(*(x[s] for x, s in zip(self.grid, slices)))

    @staticmethod
    def blend(d, f, width):
        r = np.maximum(width - np.abs(d - f), 0)
        d[:] = np.minimum(d, f) - r * r / (4 * width)

    def loft(self, rows, width, along_back=False, waist=False):
        """Each section gives station, lateral centre, other centre and two radii."""
        rows = np.asarray(rows, float)
        a, x, y, w, h = rows.T
        q = [0, 1, 2] if along_back else [0, 2, 1]
        lo = np.array([(x-w).min(), (y-h).min(), a[0]])[q]
        hi = np.array([(x+w).max(), (y+h).max(), a[-1]])[q]
        d, coords = self.patch(lo, hi, width + .25)
        X, Y, A = (coords[i] for i in q)
        cx, cy, rx, ry = np.moveaxis(section(rows, A).astype(np.float32), -1, 0)
        if waist:
            taper = .32 * smooth((A-16.1)/.86)
            rx, ry = rx-taper, ry-taper
        u, v = (X-cx)/rx, (Y-cy)/ry
        distance = np.sqrt(u*u + v*v) - 1
        f = distance * np.minimum(rx, ry)
        self.blend(d, np.maximum(f, np.maximum(a[0]-A, A-a[-1])), width)

    def muscle(self, mass, width):
        c, axes, r = mass
        size = np.sqrt((axes**2).T @ (r**2))
        d, coords = self.patch(c-size, c+size, width + .3)
        xyz = [x-y for x, y in zip(coords, c.astype(np.float32))]
        t = sum((sum(a*b for a, b in zip(axis, xyz)) / radius)**2
                for axis, radius in zip(axes.astype(np.float32), r.astype(np.float32)))
        self.blend(d, (np.sqrt(t) - 1) * np.min(r), width)

    def finish(self):
        # Round the dock before combing the tail and soften the transition
        # between the breast and the two shoulders over a wider band.
        tail = self.d[:, :, :self.grid[2].searchsorted(-12.2)]
        chest = self.d[:, self.grid[1].searchsorted(7.6):self.grid[1].searchsorted(14.35),
                       self.grid[2].searchsorted(.3):]
        for band, iterations in [(tail, 2), (chest, 10)]:
            for _ in range(iterations):
                for k in range(3):
                    a = np.moveaxis(band, k, 0)
                    a[1:-1] = .25*(a[2:] + a[:-2]) + .5*a[1:-1]
        self.d[:] = np.maximum(self.d, -self.grid[1][None, :, None])
        m = surface(self.d, np.array([a[0] for a in self.grid]), self.step)
        # Relax the local creases from the lofts but hold the soles on the floor.
        v, f = m.vertices, m.faces
        i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
        degree = np.bincount(i)
        weight = (.6*smooth((v[:, 1]-.04)/.32))[:, None]
        for _ in range(6):
            mean = np.column_stack([np.bincount(i, t[j])/degree for t in v.T])
            v += weight*(mean-v)
        v[v[:, 1] < .012, 1] = 0
        # Keep the two pectoral masses distinct as they run into the breast.
        x, y, z = v.T
        fold = np.exp(-(x/.24)**2 - ((y-10.35)/1.69)**2)
        v[:, 2] -= .103 * fold * smooth((z-1.20)/1.19)
        comb_tail(m)
        return solid(m)


def spindle(start, end, width, depth):
    """Ellipsoid along a muscle or a bone with the first transverse axis close to lateral."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    axis = unit(b-a)
    across = np.cross(axis, (1, 0, 0) if abs(axis[0]) < .95 else (0, 1, 0))
    across = unit(across)
    return (a+b)/2, np.array([np.cross(across, axis), across, axis]), np.array([width, depth, np.linalg.norm(b-a)/2])


# The centres of the horse's rib cage, loin and rump go from tail to breast.
BARREL = [
    (-12.52, 0, 12.35, .12, .18), (-12.28, 0, 12.28, 1.05, 1.06),
    (-11.8, 0, 12.32, 1.89, 1.78), (-10.7, 0, 12.15, 2.42, 2.46),
    (-9.6, 0, 12.04, 2.52, 2.71), (-8.45, 0, 11.89, 2.38, 2.75),
    (-7.3, 0, 11.55, 2.32, 2.96), (-5.65, 0, 11.23, 2.65, 3.12),
    (-3.95, 0, 11.21, 2.76, 3.18), (-2.0, 0, 11.49, 2.58, 3.38),
    (-.9, 0, 11.58, 2.35, 3.43), (.4, 0, 11.53, 2.12, 3.26),
    (1.58, 0, 11.36, 1.79, 2.39), (2.18, 0, 11.48, 1.28, 1.66),
    (2.52, 0, 11.65, .84, .92), (2.68, 0, 11.8, .52, .68),
]

# The neck turns upward in front of the withers and narrows into the waist.
WAIST = [
    (10.55, 0, .54, 1.29, 1.13), (11.94, 0, 1.09, 1.72, 1.81),
    (13.1, 0, 1.14, 1.76, 1.94), (14.18, 0, 1.06, 1.65, 2.04),
    (14.9, 0, 1.38, 1.52, 1.77), (15.6, 0, 1.88, 1.55, 1.43),
    (16.1, 0, 2.13, 1.53, 1.19), (16.6, 0, 2.22, 1.53, 1.06),
    (17.2, 0, 2.19, 1.525, 1.05),
]


def landmarks(s):
    """The far foreleg reaches forward and the far hind foot steps under the body."""
    f, h = (.0, .0) if s > 0 else (1.28, 1.82)
    return np.array([
        (1.46*s, 14.55, -1.47), (1.53*s, 11.38, 1.52), (1.55*s, 9.12, .32),
        (1.55*s, 4.81, .11+.55*f), (1.56*s, 1.58, -.05+f), (1.56*s, .44, .58+f),
        (1.46*s, 12.14, -9.88), (1.57*s, 9.15, -8.65+.22*h), (1.60*s, 5.84, -11.76+.69*h),
        (1.57*s, 1.77, -12.15+h), (1.57*s, .44, -11.51+h)])


def leg(hide, joints, rear):
    """Trace the outlines from the wall of the hoof past the fetlock and cannon to the trunk."""
    knee, ankle, _ = joints[-3:]
    x, _, z = ankle
    # The upper edges of the hoof and the heel are separate from the slanting pastern.
    hide.loft([(-.15, x, z+.78, .665, .88), (.09, x, z+.75, .65, .85),
               (.23, x, z+.68, .60, .75), (.56, x, z+.53, .51, .59),
               (.67, x, z+.51, .49, .55), (.72, x, z+.50, .41, .44)], .055)
    rise = ankle[1]
    at = knee[2]
    rows = [(.38, x, z+.51, .37, .40), (.79, x, z+.37, .344, .38),
            (rise-.27, x, z+.09, .305, .36), (rise, x, z-.025, .368, .45),
            (rise+.24, x, z-.035, .35, .41), (rise+.65, x, z+.19*(at-z), .278, .35),
            (knee[1]-.78, x, at-.23*(at-z), .29, .37)]
    if rear:
        hip, stifle = joints[:2]
        rows.extend([(5.54, x, at+.03, .35, .49), (5.97, x, at+.02, .40, .67),
                     (6.27, x, at+.18, .42, .80), (6.68, x, at+.68, .48, .91),
                     (7.62, x, (at+stifle[2])/2+.01, .66, 1.17),
                     (8.65, x, stifle[2]-.59, .80, 1.46),
                     (9.36, x, stifle[2]-.82, .99, 1.83),
                     (10.32, x, hip[2]-.03, 1.16, 2.16),
                     (11.5, x*.96, hip[2]-.25, 1.25, 2.31),
                     (12.56, x*.9, hip[2]-.23, 1.26, 2.15),
                     (13.5, x*.85, hip[2], 1.08, 1.72), (14.42, x*.72, hip[2]+.13, .49, .81)])
    else:
        _, shoulder, elbow = joints[:3]
        rows.extend([(4.57, x, at+.07, .34, .465), (4.87, x, at+.025, .39, .51),
                     (5.2, x, at-.02, .36, .46), (5.84, x, at-.015, .34, .435),
                     (6.8, x, (at+elbow[2])/2-.04, .46, .63),
                     (7.83, x, elbow[2]-.15, .60, .80),
                     (8.61, x, elbow[2]-.26, .71, 1.01),
                     (9.32, x, elbow[2]-.015, .86, 1.49),
                     (10.38, x, shoulder[2]-.88, .91, 1.93),
                     (11.58, x, shoulder[2]-.56, .93, 1.84),
                     (12.62, x*.95, .54, .88, 1.67), (13.82, x*.93, -.34, .71, 1.02)])
    hide.loft(rows, .69 if rear else .56)


def muscles(s, joints):
    """The long axes follow the scapula, upper arm, pelvis and thigh."""
    blade, shoulder, elbow, carpus, _, _, hip, knee, hock, _, _ = joints

    def offset(p, lateral, high, forward):
        return p + np.array([s*lateral, high, forward])

    return [
        # The two pectorals leave a shallow cleft down the middle of the chest.
        (spindle((.46*s, 12.75, 2.64), (.97*s, 8.67, 1.21), .86, 1.135), .48),
        (spindle((.92*s, 15.58, 2.35), (1.8*s, 10.67, 2.08), .48, .835), .40),
        (spindle((.67*s, 15.21, 2.76), (.28*s, 11.31, 2.81), .43, .37), .31),
        (spindle((.55*s, 14.0, -4.48), (.66*s, 14.72, .66), .55, .47), .61),
        (spindle((.6*s, 15.06, .23), offset(blade, -.14, -.11, -.97), .52, .46), .52),
        (spindle(offset(blade, .07, .07, -.23), offset(shoulder, .41, -.61, .75), .72, .89), .41),
        (spindle(offset(blade, .19, -.96, -.23), offset(elbow, .23, -.61, -.3), .85, 1.08), .48),
        (spindle(offset(shoulder, .25, .48, .72), offset(elbow, .29, -.22, -.4), .79, .89), .45),
        (spindle(offset(elbow, .07, .29, .19), offset(carpus, .14, .49, .17), .52, .59), .25),
        # The gluteal and hamstring masses run in different directions.
        (spindle(offset(hip, -.14, 1.89, 1.06), offset(hip, .68, -.85, -1.54), .94, 1.39), .57),
        (spindle(offset(hip, .27, 1.18, -.32), offset(knee, .39, -.72, -.24), .98, 1.01), .48),
        (spindle(offset(hip, .45, 1.13, -1.41), offset(hock, .15, 1.37, .84), .79, .99), .46),
        (spindle(offset(knee, .26, .84, -.3), offset(hock, .13, .36, .21), .61, .71), .36),
    ]


TAIL = [(1.78, .88, -16.23, .05, .08), (2.19, .74, -16.18, .29, .35),
               (3.36, .48, -15.52, .54, .74), (4.63, .09, -15.37, .71, .85),
               (6.2, -.35, -15.49, .79, .87), (8.1, -.62, -15.15, .72, .83),
               (9.95, -.5, -14.64, .66, .81), (11.73, -.25, -14.15, .59, .79),
               (12.92, -.08, -13.48, .56, .96), (13.57, 0, -12.52, .48, 1.18),
               (13.91, 0, -12.1, .32, .85), (14.08, 0, -11.96, .08, .34)]


def comb_tail(m):
    """Follow the dock with broad, irregular locks that turn with the hanging mass."""
    _, y, z = m.vertices.T
    mask = (z < -12.96) & (y < 13.75)
    q = m.vertices[mask]
    h = q[:, 1]
    cx, cz, rx, rz = section(TAIL, h).T
    theta = np.arctan2((q[:, 2]-cz)/rz, (q[:, 0]-cx)/rx)
    t = theta + .18*np.sin(.88*h + theta) + .032*h
    track = 11*t + .5*np.sin(5*theta-.55*h)
    fade = smooth((13.72-h)/1.4) * smooth((-q[:, 2]-12.96)/.92) * smooth((h-1.88)/1.28)
    amp = .055*np.sin(5*t) - .145*(.5+.5*np.cos(track))**3 + .029*np.cos(21*t+.48*h)
    q[:, 0] += fade*amp*(q[:, 0]-cx)
    q[:, 2] += fade*amp*(q[:, 2]-cz)
    m.vertices[mask] = q


def horse(step):
    hide = Hide(step)
    hide.loft(BARREL, .2, along_back=True)
    # Both surfaces follow WAIST through the join. The buried ends peel away
    # from one another on opposite sides of the last shared cross-section.
    hide.loft(WAIST, .89, waist=True)
    hide.muscle(spindle((0, 8.36, 1.12), (0, 11.68, 2.06), 1.5, 1.03), .58)
    for s in (1, -1):
        j = landmarks(s)
        leg(hide, j[:6], False)
        leg(hide, j[6:], True)
        for mass, width in muscles(s, j):
            hide.muscle(mass, width)
    hide.loft(TAIL, .23)
    return hide.finish()


HUMAN_SCALE = 1.10
UPPER_ORIGIN = np.array([0., 13.54, 1.75])


def turn(points, centre, axis, angle):
    direction = unit(np.asarray(axis, float))
    p = points - centre
    c, s = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return centre + c*p + s*np.cross(direction, p) + (1-c)*(p@direction)[:, None]*direction


def locks(rows, count, depth, phase=0, across_back=False):
    """Carve shallow furrows along a sweep, with closed ends buried in the adjoining mass."""
    u = np.linspace(0, 1, 82)[:, None]
    theta = np.linspace(0, 2*np.pi, 144, endpoint=False)[None, :]
    station = rows[0][0] + u*(rows[-1][0] - rows[0][0])
    x, z, a, b = np.moveaxis(section(rows, station), -1, 0)
    track = theta + phase + .12*np.sin(5*u + 2*theta) + .24*u
    relief = (.5 + .5*np.sin(count*track + .23*np.cos(6*theta)))**3
    if across_back:
        depth = depth * (1 - .78*smooth((u-.78)/.22))
    r = 1 - depth*relief - depth*.26*np.cos(count*2*track + u*4)
    v = np.stack(np.broadcast_arrays(x+r*a*np.sin(theta), station, z+r*b*np.cos(theta)), axis=2)
    if across_back:
        v = v[:, :, [0, 2, 1]]
    j = np.arange(v.shape[0]*v.shape[1]).reshape(v.shape[:2])
    k = np.roll(j, -1, axis=1)
    faces = [np.stack(t, axis=-1).reshape(-1, 3) for t in
             [(j[:-1], k[:-1], j[1:]), (k[:-1], k[1:], j[1:])]]
    n = j.size
    for idx, first, last in [(n, k[0], j[0]), (n+1, j[-1], k[-1])]:
        faces.append(np.column_stack([np.full_like(first, idx), first, last]))
    m = Mesh(np.vstack([v.reshape(-1, 3), v[0].mean(0), v[-1].mean(0)]), np.vstack(faces))
    return m if m.volume() > 0 else Mesh(m.vertices, m.faces[:, ::-1])


def mane():
    # The horse's long tail and the tied hair echo one another. The hairline
    # follows the brow, runs above the ears and gathers behind the crown.
    yield locks([(-.86, 0, 8.68, .22, .23), (-.64, 0, 8.52, .53, .57),
                 (-.23, 0, 8.48, .77, .90), (.23, 0, 8.63, .885, .89),
                 (.78, 0, 8.81, .88, .83), (1.2, 0, 8.88, .79, .69),
                 (1.46, 0, 8.99, .62, .44), (1.61, 0, 8.98, .40, .22),
                 (1.66, 0, 8.94, .13, .10)], 18, .066, across_back=True)
    yield locks([(5.44, .44, -1.94, .023, .032), (5.9, .36, -1.61, .25, .27),
                 (6.44, .18, -1.41, .35, .37), (7.36, -.06, -1.37, .43, .43),
                 (8.23, -.13, -1.34, .44, .49), (8.72, -.12, -1.09, .42, .55),
                 (9.04, -.1, -1.11, .24, .29), (9.14, -.1, -1.1, .065, .064)], 11, .16)
    yield ellipsoid((-.04, 8.65, -.78), np.eye(3), (.42, .416, .22), 18, 28)


def upper_body(donor=None):
    """Cut before lowering the arms, so the plane clears every fingertip."""
    if donor is None:
        base, targets = mhbase.load()
        v = targets.apply(base.verts, mhbase.macro_weights(gender=1, muscle=.82, weight=.53))
    else:
        base, v = donor
    shells = po.character_shells(base, v, levels=2, to_z_up=False)

    def joint(name):
        return appendages.joint_position(base, name, v)

    shoulder, elbow = joint("l-shoulder"), joint("l-elbow")
    neck = joint("neck")
    result = []

    def pose(pts):
        x, y, _ = pts.T
        # Keep the donor's face and hands. Lower the arms about the glenoid,
        # with a soft transition over the deltoid and the axillary fold.
        p = turn(pts, neck, (0, 1, 0), .25*smooth((y-6.38)/1.08))
        for side in [1, -1]:
            mirror = np.array([side, 1, 1])
            reach = smooth((side*x - 1.66 + .22*(5.1-y)) / 1.10)
            moved = turn(p, elbow*mirror, (1, 0, 0), (.44 if side > 0 else -.29)*smooth((side*x-3.18)/.76))
            moved = turn(moved, shoulder*mirror, (0, 0, 1), -side*(.49 if side > 0 else .47))
            p += (moved-p)*reach[:, None]
        return p * HUMAN_SCALE + UPPER_ORIGIN

    for i, shell in enumerate(shells):
        m = shell.mesh
        if i == 0:
            m = mesh_of(solid(m).trim_by_plane((0, 1, 0), 1.12))
        else:
            # The anatomical helper almost coincides with the inside of the eyelid.
            # Fill the socket behind the exposed cornea to keep the cut clean.
            lo, hi = m.bounds
            m = ellipsoid((lo+hi)/2 - [0, 0, .032], np.eye(3), (.179, .17, .192), 22, 32)
        x, y, _ = m.vertices.T
        p = pose(m.vertices)
        mask = (y < 3.55) & (np.abs(x) < 2)
        q = p[mask]
        h = q[:, 1]
        cx, cz, rx, rz = section(WAIST, h).T
        theta = np.arctan2((q[:, 2]-2.22)/1.07, (q[:, 0]-cx)/rx)
        bury = .28*smooth((16.12-h)/1.20)
        belt = np.column_stack([cx+(rx-bury)*np.cos(theta), h, cz+(rz-bury)*np.sin(theta)])
        p[mask] = q + smooth((17.54-h)/1.21)[:, None]*(belt-q)
        result.append(solid(Mesh(p, m.faces)))
    for lock in mane():
        result.append(solid(Mesh(pose(lock.vertices), lock.faces)))
    arms = {s: pose(np.array([shoulder, elbow, joint("l-hand")]) * [s, 1, 1]) for s in (1, -1)}
    return md.Manifold.batch_boolean(result, md.OpType.Add), arms


def blend_waist(m):
    """Project both sides of the cut back to their common section through the union."""
    x, y, _ = m.vertices.T
    mask = (abs(y-16.10) < .84) & (abs(x) < 1.94)
    q = m.vertices[mask]
    h = q[:, 1]
    cx, cz, rx, rz = section(WAIST, h).T
    u = np.arctan2((q[:, 2]-cz)/rz, (q[:, 0]-cx)/rx)
    target = np.column_stack([cx + rx*np.cos(u), h, cz + rz*np.sin(u)])
    m.vertices[mask] = q + smooth((.84-abs(h-16.10))/.42)[:, None]*(target-q)


def abdominal_lines(y):
    """Half-width of the rectus pair and centre of each oblique in front view."""
    width = .81 - .32*smooth((16.38-y)/2.4) - .058*smooth((y-17.58)/.71)
    flank = 1.24 - .60*smooth((16.56-y)/2.34)
    return width, flank


def sculpt_front(m):
    """Carry the human abdomen through the waist and into the equine breast."""
    _, y, z = m.vertices.T
    # Apply after the waist projection so the same strokes cross the join.
    # The forward limit clears the hands. The lateral limit follows the flare
    # of the chest, keeping the upper arms and the back out of the sculpt.
    front = (y > 8.6) & (y < 18.55) & (z > 1.96) & (z < 3.82)
    p = m.vertices[front]
    x, y, z = p.T
    a = np.hypot(x, .05)  # soften the mirror line through the sternum
    extent = 1.62 + .66*smooth((14.7-y)/2.25)
    weight = smooth((extent-a)/.32) * smooth((z-1.96)/.63) * smooth((3.82-z)/.33)

    def bell(t):
        return np.exp(-t*t)

    def band(bottom, top, end):
        return smooth((y-bottom)/end) * smooth((top-y)/end)

    # The rib margins run down and out. The two rectus bellies narrow below
    # the navel and flatten into the strap muscles above the horse's breast.
    width, flank = abdominal_lines(y)
    u = a/width
    core = band(14.17, 18.48-.39*a, .91)
    lift = core*(.134*bell((u-.47)/.593) - .034*bell(x/.126) - .027*bell((u-1.07)/.215))
    # The tendinous intersections tilt slightly and fade at the edges.
    for height, arc, tilt, depth in [(17.52, .132, -.057, .055), (16.82, -.04, .073, .058),
                                     (16.08, -.15, -.036, .044)]:
        rise = y-height-arc*(u-.5)-tilt*x
        lift -= depth*bell(rise/.147)*bell((u-.50)/.51)
    lift -= .077*bell(x/.098)*bell((y-16.06)/.152)
    lift += .04*bell(x/.38)*bell((y-15.64)/.51)

    # The obliques descend from the lower ribs and turn in under the abdomen.
    lift += .119*bell((a-flank)/.35)*band(14.07, 18.19, 1.33)
    lift -= .063*bell((y-14.31-.85*a)/.234)*band(14.32, 16.09, .6)
    lift += .079*bell((y-18.35+.65*a)/.32)*bell((a-1.10)/.41)

    # The neck straps converge above the sternum. The breast then fans out
    # towards each foreleg with a crease between the breast and shoulder.
    inner = .16 + .70*smooth((y-12.06)/3.53)
    outer = .90 + .83*smooth((14.94-y)/3.92)
    lift += .125*bell((a-inner)/.323)*band(11.78, 15.46, 1.19)
    lift += .181*bell((a-outer)/.413)*band(9.79, 15.56, 1.55)
    lift -= .048*bell(x/.26)*band(11.3, 14.73, 1.49)
    breast = .57 + .32*smooth((12.14-y)/2.35)
    lift += .195*bell((a-breast)/.70)*band(8.65, 12.52, 1.41)
    lift -= .082*bell((a-(.43+.52*(12.52-y)))/.274)*band(9.92, 12.94, 1.01)
    lift -= .067*bell(x/.19)*band(9.18, 12.72, 1.06)
    # Turn the outer edge of each mass around the flank.
    p[:, 0] += weight*lift*x*.26
    p[:, 2] += weight*lift
    m.vertices[front] = p


def preview(out, model, views, centre, radius, size):
    material = sh.Material(base_color="#aca69e", roughness=.76, specular=.20)
    rig = sh.LightRig(key=sh.Light((-.67, .73, .56), "#fff2dc", 1.63),
                      fill=sh.Light((.49, .18, .52), "#dce6ff", .54))
    shell = po.Shell(model.transform(po.MH_TO_Z_UP), material)
    fit = (po.MH_TO_Z_UP[:3, :3] @ centre, radius)
    tiles = [po.render_portrait([shell], size=size, azimuth=a, elevation=e, rig=rig,
                                exposure=1.05, fit=fit, background="#293039") for a, e in views]
    write_png(out, np.hstack(tiles))



def internal_layers(arms):
    """Planning volumes for the standing pose. These stay out of the printable union."""
    bones, flesh = [], []

    def oval(p, radii):
        bones.append(ellipsoid(p, np.eye(3), radii))

    def shaft(path, radius):
        guide = strands.Strands(np.array([path]))
        bones.append(strands.tube_mesh(guide, radius, sides=10, taper=1))

    # The spine runs from the dock to the withers and turns into the human trunk.
    spine = [(0, 13.4, -12.6), (0, 13.77, -11.4), (0, 13.88, -9.6),
             (0, 13.57, -7), (0, 13.34, -5), (0, 13.42, -3.4), (0, 13.57, -1.6),
             (0, 13.76, -.35), (0, 14.1, .6), (0, 14.82, 1.24), (0, 15.9, 1.66),
             (0, 17.45, 1.57), (0, 19.22, 1.46), (0, 20.66, 1.73), (0, 21.76, 2.15)]
    shaft(spine, .19)
    for p in strands.sample(np.array([spine]), np.linspace(.4, 19.6, 37)[None, :])[0]:
        oval(p, (.24, .23, .26))
    oval((.04, 22.86, 2.26), (.64, .60, .69))
    oval((.0, 22.21, 2.05), (.36, .42, .255))
    shaft([(0, 13.4, -12.6), (-.1, 12.77, -13.43), (-.34, 11.48, -14.18),
           (-.49, 10.04, -14.65)], .13)
    for side, arm in arms.items():
        joints = landmarks(side)
        blade, shoulder, elbow, carpus, fetlock, hoof, hip, knee, hock, pastern, hind = joints
        # Shoulder blade and iliac wing, then the long bones and joint heads.
        bones.append(ellipsoid(*spindle(blade, shoulder, .17, .76)))
        bones.append(ellipsoid(*spindle((.43*side, 13.74, -9.28), hip, .46, 1.00)))
        shaft([(.14*side, 13.8, -9.27), hip, (.61*side, 11.94, -11.43)], .22)
        for limb, radii in [(joints[:6], (.14, .25, .21, .15, .13)),
                            (joints[6:], (.32, .235, .17, .145)), (arm, (.145, .104))]:
            for a, b, r in zip(limb, limb[1:], radii):
                shaft([a, b], r)
                oval(a, (r*1.52, r*1.55, r*1.66))
        for foot in (hoof, hind):
            oval(foot, (.32, .22, .4))
        oval(arm[-1], (.13, .13, .16))
        shaft([(0, 20.18, 2.18), arm[0]], .115)
        # A selection of ribs shows the depth and tilt of the two chests.
        for z in np.linspace(-6.96, -.74, 13):
            angle = np.linspace(.07, 2.81, 19)
            x = side*(1.87 + .35*np.sin(-(z+1)*.48))*np.sin(angle)
            y = 11.41 + 2.06*np.cos(angle)
            shaft(np.column_stack((x, y, z-.72*np.sin(angle*.71))), .066)
        for y in np.linspace(17.92, 19.98, 7):
            angle = np.linspace(.05, 3.03, 17)
            x = side*(1.25+.24*np.sin((y-17.9)*1.35))*np.sin(angle)
            shaft(np.column_stack((x, y-.4*np.sin(angle), 2.11-.69*np.cos(angle))), .046)
        # Bend each guide along the same centre line as the surface above it.
        rectus = ellipsoid((0, 16.24, 2.93), np.eye(3), (.30, 1.94, .185), 22, 28)
        # The outer edge of the oblique wraps away from the front of the ribs.
        across = unit(np.array([1., 0., -.84*side]))
        up = np.array([0., 1., 0.])
        oblique = ellipsoid((0, 16.18, 2.58), [across, up, np.cross(across, up)], (.285, 1.84, .12), 22, 28)
        width, _ = abdominal_lines(rectus.vertices[:, 1])
        rectus.vertices[:, 0] += side * .47 * width
        _, flank = abdominal_lines(oblique.vertices[:, 1])
        oblique.vertices[:, 0] += side * flank
        oblique.vertices[:, 2] += .24 * smooth((16.56-oblique.vertices[:, 1])/2.34)
        flesh.extend((rectus, oblique))
        for (p, axes, radii), _ in muscles(side, joints):
            flesh.append(ellipsoid(p, axes, radii*.91, 16, 24))
        for a, b, r in zip(arm, arm[1:], (.26, .218)):
            centre, axes, size = spindle(a, b, r, r)
            flesh.append(ellipsoid(centre + [.084*side, 0, 0], axes, size))
    return Mesh.merge(bones), Mesh.merge(flesh)


def layer_preview(out, model, bones, muscle):
    """Each panel uses the same camera, including the faint outline of the skin."""
    fit = (po.MH_TO_Z_UP[:3, :3] @ [0, 11.77, -4.98], 13.9)

    def plate(parts):
        shells = [po.Shell(m.transform(po.MH_TO_Z_UP), sh.Material(base_color=c, roughness=.76))
                  for m, c in parts]
        return po.render_portrait(shells, size=(605, 650), azimuth=68, elevation=6,
                                  fit=fit, background=None)

    bone = (bones, "#e6c997")
    body = plate([(model, "#aaa398")])
    bg = np.array([27, 33, 41, 255], np.uint8)
    base = np.where(body[..., 3:] > 0, .23*body + .77*bg, bg).astype(np.uint8)
    tiles = []
    for tile in [plate([bone]), plate([bone, (muscle, "#ac503c")]), body]:
        tiles.append(np.where(tile[..., 3:] > 0, tile, base))
    write_png(out/"layers.png", np.hstack(tiles))



def compact(m, *, min_length=.00026):
    """Coalesce short boolean edges before rounding the STL to float32."""
    v, f = m.vertices, m.faces
    for _ in range(4):
        a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
        tiny = np.linalg.norm(v[a]-v[b], axis=1) < min_length
        if not tiny.any():
            break
        index = np.arange(len(v))
        np.minimum.at(index, np.maximum(a[tiny], b[tiny]), np.minimum(a[tiny], b[tiny]))
        while not np.array_equal(index, index[index]):
            index = index[index]
        faces = index[f]
        f = faces[np.all(faces != faces[:, [1, 2, 0]], axis=1)]
    # An eyelid sliver can collapse to two opposite copies of the same triangle.
    # Both copies are internal. Removing only one would leave an open edge.
    _, ids, counts = np.unique(np.sort(f, axis=1), axis=0, return_inverse=True, return_counts=True)
    f = f[counts[ids.ravel()] == 1]
    keep, faces = np.unique(f.ravel(), return_inverse=True)
    return Mesh(v[keep], faces.reshape(-1, 3))


def standing_centaur(donor=None, bottom=None):
    if bottom is None:
        bottom = horse(.07)
    top, arms = upper_body(donor)
    figure = bottom + top
    # The eye helpers can enclose tiny cavities. Keep the one exterior skin.
    exterior = [p for p in figure.decompose() if p.volume() > 0]
    if figure.status() != md.Error.NoError or len(exterior) != 1:
        raise ValueError("The torso and horse must form one continuous exterior.")
    m = compact(mesh_of(exterior[0]))
    blend_waist(m)
    sculpt_front(m)
    return m, arms


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    m, arms = standing_centaur()
    # Use the same scale as a 32 mm human. The centaur is taller.
    scale = 32 / 17.5
    path = out/"centaur.stl"
    write_stl(m.transform(po.MH_TO_Z_UP).scaled(scale), path, name="Standing centaur in millimetres")
    printed = read_stl(path)
    report = printed.integrity_report()
    if not (report["watertight"] and report["outward"] and not report["degenerate_faces"]
            and len(solid(printed).decompose()) == 1):
        raise ValueError(f"Failed round trip through STL. {report}")
    x, y, z = printed.vertices.T
    for side in (-1, 1):
        for pair in (-1, 1):
            sole = (x*side > 0) & ((y - 5*scale)*pair > 0) & (z == 0)
            if sole.sum() < 3:
                raise ValueError("All four hooves must meet the ground plane.")
    print(f"{len(printed.faces):,} triangles in one closed shell. Size in mm {np.ptp(printed.vertices, axis=0)}")
    m = printed.scaled(1/scale).transform(po.MH_TO_Z_UP.T)
    bones, muscle = internal_layers(arms)
    np.savez(out/"model.npz", v=m.vertices, f=m.faces, bones=bones.vertices, muscle=muscle.vertices,
             bone_faces=bones.faces, muscle_faces=muscle.faces)
    layer_preview(out, m, bones, muscle)
    preview(out/"pose.png", m, [(90, 4), (34, 7), (153, 8)], [0, 11.70, -5.1], 13.6, (613, 635))
    preview(out/"front.png", m, [(0, 3), (38, 3)], [0, 14.2, 2.4], 5.57, (580, 680))
    preview(out/"waist.png", m, [(0, 4), (74, 6), (125, 14)], [0, 14.6, 1.3], 6.36, (490, 522))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    build(cli.parse_args().out)
