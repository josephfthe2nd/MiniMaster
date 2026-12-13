"""A dragon skull, horns and neck for the standing species study.

Build the larger forms together as a distance field so that the jaw, orbit and
horn roots share a skin. The field describes one side and reflects at the midline.
Coordinates follow the study's donor, with Y up and the muzzle along +Z.
"""

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter

from .centaur_study import section, smooth, solid, surface, unit


HORN = [(.301, 8.38, 1.635, .154), (.56, 8.65, 1.32, .237),
        (.759, 8.81, .894, .293), (.786, 9.08, .344, .289),
        (.983, 9.511, -.24, .25), (1.414, 9.769, -.94, .19),
        (1.53, 10.044, -1.46, .112), (1.385, 10.459, -1.95, .032)]

SPURS = [
    [(.795, 8.01, 1.39, .136), (.986, 8.176, .95, .234),
     (1.219, 8.369, .367, .181), (1.448, 8.673, -.334, .036)],
    [(.857, 7.715, 1.21, .151), (1.035, 7.789, .586, .174), (1.368, 7.93, -.137, .028)],
    [(.664, 8.653, .737, .217), (.99, 8.961, .025, .185), (1.37, 9.104, -.859, .022)],
]


HORN_RINGS = 16
# Each pair grows from the same ridge above the orbit. The ram horns swing
# outboard of the cheek spurs before turning forward beside the jaw.
HORNS = {
    "swept": (HORN, HORN_RINGS),
    "crown": (HORN[:4] + [
        (.896, 9.48, -.037, .246), (.928, 10.056, -.32, .192),
        (.788, 10.58, -.327, .111), (.687, 11.092, -.083, .034)], 14),
    "ram": (HORN[:3] + [
        (.864, 9.112, .43, .338), (1.128, 9.538, -.071, .348),
        (1.517, 9.708, -.648, .314), (1.804, 9.311, -1.176, .274),
        (1.927, 8.642, -1.363, .236), (1.99, 8.104, -1.136, .194),
        (2.019, 7.912, -.659, .144), (2.17, 8.06, -.196, .096),
        (2.318, 8.445, .063, .039)], 23),
}
CRESTS = ("spines", "sail", "low")
NOSTRIL = (.458, 8.17, 2.77)
NARIS_RADII = (.151, .093, .186)


def nostril_frame():
    normal = unit(np.array([.708, .61, .35]))
    tangent = unit(np.cross(normal, [0., 1., 0.]))
    return tangent, np.cross(normal, tangent), normal


def merge(a, b, width):
    """A rounded union, local to the contact between two surfaces."""
    return np.minimum(a, b) - np.maximum(width-abs(a-b), 0)**2 / (4*width)


def resolve_saddles(field, step):
    """Keep one crossing per mesh edge, even in the valleys of the horn rings.

    A checkerboard on a grid face joins four quads at one edge. Move only the
    sample nearest zero to the other side, then check the neighbouring faces.
    """
    for _ in range(4):
        edits = 0
        for axis in range(3):
            v = np.moveaxis(field, axis, 0)
            a = v[:, :-1, :-1] < 0
            b = v[:, 1:, :-1] < 0
            c = v[:, :-1, 1:] < 0
            d = v[:, 1:, 1:] < 0
            rows = np.argwhere((a == d) & (b == c) & (a != b))
            for k, i, j in rows:
                face = v[k, i:i+2, j:j+2]
                nearest = np.unravel_index(np.abs(face).argmin(), (2, 2))
                face[nearest] = step * (.15 if face[nearest] < 0 else -.15)
            edits += len(rows)
        if edits == 0:
            break


class Volume:
    def __init__(self, step):
        self.step = step
        self.axis = [np.arange(lo, hi, step, dtype=np.float64).astype(np.float32)
                     for lo, hi in [(0, 3.48), (4.701, 11.41), (-2.42, 3.53)]]
        self.field = np.full([len(a) for a in self.axis], 2., np.float32)

    def patch(self, lo, hi):
        box = tuple(slice(a.searchsorted(l), a.searchsorted(h))
                    for a, l, h in zip(self.axis, lo, hi))
        return self.field[box], np.ix_(*(a[s] for a, s in zip(self.axis, box)))

    def shoulders(self, donor):
        """Fill each horizontal slice of the same shoulder mesh as the other busts."""
        torso = solid(donor).rotate((90, 0, 0))
        d, (x, y, z) = self.patch((0, 4.7, -1.55), (3.48, 7.24, 1.98))
        inside = np.zeros(d.shape, bool)
        for i, elevation in enumerate(y.ravel()):
            if elevation < 4.94 or elevation > 6.67:
                continue
            for loop in torso.slice(float(elevation)).to_polygons():
                # Intersect the polygon edges with columns along the model's Z axis.
                a, b = np.asarray(loop).T
                prev = np.roll(a, 1)
                j, k = np.nonzero((x.ravel()[:, None] < a) != (x.ravel()[:, None] < prev))
                at = (x.ravel()[j] - a[k])/(prev[k] - a[k])
                hit = z.ravel().searchsorted(-b[k] + at*(b[k]-b[k-1]))
                np.logical_xor.at(inside[:, i], (j, hit), True)
        inside[:] = np.cumsum(inside, axis=2) % 2
        sdf = distance_transform_edt(~inside)-distance_transform_edt(inside)
        d[:] = gaussian_filter(sdf*self.step, 1.16)

    def loft(self, rows, width, neck=False):
        """An oval section for the throat, a flatter section across the jaws."""
        table = np.array(rows)
        s, c, w, r = table.T
        order = [0, 2, 1] if neck else [0, 1, 2]
        lo = np.array([0, (c-r).min(), s.min()])[order] - width - .14
        hi = np.array([w.max(), (c+r).max(), s.max()])[order] + width + .14
        d, axes = self.patch(lo, hi)
        x, y, z = (axes[k] for k in order)
        centre, rx, ry = np.moveaxis(section(rows, z).astype(np.float32), -1, 0)
        q = 2.15 if neck else 2.74
        dist = ((abs(x/rx)**q + abs((y-centre)/ry)**q)**(1/q) - 1)*np.minimum(rx, ry)
        d[:] = merge(d, np.maximum(dist, np.maximum(s.min()-z, z-s.max())), width)

    def oval(self, centre, radii, width, axis=None, cut=False):
        c, r = np.array(centre, np.float32), np.array(radii, np.float32)
        frame = np.eye(3) if axis is None else np.array(axis)
        extent = np.sqrt((frame**2).T @ (r*r)) + width + .18
        d, coords = self.patch(c-extent, c+extent)
        xyz = [a-b for a,b in zip(coords,c)]
        a, b, h = (sum(t*u for t, u in zip(row, xyz))/radius
                   for row, radius in zip(frame.astype(np.float32), r))
        f = (np.sqrt(a*a+b*b+h*h)-1)*r.min()
        d[:] = -merge(-d, f, width) if cut else merge(d, f, width)

    def ridge(self, points, width=.064, scales=(1., 1., 1.), rings=0, cut=False):
        """Sweep a tapered ridge through a series of centres and radii.

        A separate minimum along the path keeps the entire ridge a single form.
        Rings follow distance along the horn and flatten before the tip.
        """
        rows = np.asarray(points)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(rows[:, :3], axis=0), axis=1))]
        path = np.column_stack([arc, rows])
        pos = np.linspace(0., arc[-1], max(8, int(arc[-1]/(.027 if rings else .115))))
        pts = section(path, pos)
        if rings:
            t = pos/arc[-1]
            pts[:, 3] *= 1+.18*(.5+.5*np.cos(2*np.pi*rings*t))**2*smooth((.86-t)/.23)
        ext = np.array(scales)
        delta = ext*pts[:, 3:]+width+.16
        lower = (pts[:, :3]-delta).min(axis=0)
        upper = (pts[:, :3]+delta).max(axis=0)
        d, axes = self.patch(lower, upper)
        axes = [a.ravel() for a in axes]
        target = np.full_like(d, 5.)
        for p, q in zip(pts, pts[1:]):
            size = ext*max(p[3], q[3])+width+.115
            box = tuple(slice(a.searchsorted(min(b,c)-r), a.searchsorted(max(b,c)+r))
                        for a,b,c,r in zip(axes, p, q, size))
            xyz = np.ix_(*((a[s]-np.float32(k))/np.float32(b)
                           for a,s,k,b in zip(axes, box, p, ext)))
            vec = ((q[:3]-p[:3])/ext).astype(np.float32)
            t = np.clip(sum(a*b for a,b in zip(xyz,vec))/(vec@vec), 0, 1)
            f = np.sqrt(sum((a-b*t)**2 for a,b in zip(xyz, vec))) - (p[3]+t*(q[3]-p[3]))
            np.minimum(target[box], f, out=target[box])
        d[:] = -merge(-d, target, width) if cut else merge(d, target, width)

    def skin(self):
        d = gaussian_filter(self.field, .62)
        # Fill only trapped pockets between the eyelids and the eye.
        empty = d > 0
        d[empty & binary_fill_holes(~empty)] = -self.step

        d = np.maximum(d, 4.94-self.axis[1][None, :, None])
        resolve_saddles(d, self.step)
        x, y, z = self.axis
        field = np.concatenate([d[:0:-1], d])
        mesh = surface(field, (-x[-1], y[0], z[0]), self.step)
        v, f = mesh.vertices, mesh.faces
        a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
        deg = np.bincount(a)
        for _ in range(3):
            v[:] = .47*v + .53*np.column_stack([np.bincount(a, c[b])/deg for c in v.T])
        v[:, 1] -= v[:, 1].min()-4.94
        v[v[:, 1]<4.945, 1] = 4.94
        return mesh


def eye_frame():
    """The positive X socket. Its outer corner sits higher than the inner one."""
    normal = unit(np.array([.81, 0., .59]))
    along = unit(np.array([.59, .27, -.81]))
    return np.array([.69, 8.304, 1.416]), along, np.cross(normal, along), normal


def orbit(field):
    """Cut an almond-shaped opening in the skin and seat the eye behind it."""
    origin, along, up, normal = eye_frame()
    d, axes = field.patch((0, 7.56, .59), (1.58, 9.13, 2.25))
    xyz = [x-c for x, c in zip(axes, origin.astype(np.float32))]
    u, v, w = (sum(x*c for x, c in zip(xyz, axis.astype(np.float32)))
               for axis in (along, up, normal))

    # Lay the socket into the bony shelf beneath the horn. Both lids are
    # edges of this skin and meet at the inner and outer corners.
    s = u/.292
    gap = 1-s*s
    top = .119*gap*(1+.21*s)-.011
    bottom = -.117*gap*(1-.11*s)-.011
    rim = smooth((1.08-abs(s))/.52)
    pad = .109 + .09*u - .396*u*u
    brow = .117*np.exp(-((v-.222+.041*u)/.12)**2)
    upper_lid = .025*np.exp(-((v-top-.027)/.041)**2)
    lower_lid = .066*np.exp(-((v-bottom+.018)/.052)**2)
    wall = pad + brow + rim*(upper_lid+lower_lid)
    skin = merge(d, w-wall, .048)
    skin += rim*(.024*np.exp(-((v-top-.074)/.029)**2)
                 + .014*np.exp(-((v-bottom+.071)/.042)**2))

    # The crease flares towards the surface and stops inside the globe.
    aperture = merge(top-v, v-bottom, .023)+.097*(w-.09)
    recess = np.maximum(-w-.114, -aperture)
    skin = -merge(-skin, recess, .022)

    # Only the visible part of a sphere remains between the two lids. Turn
    # the iris back against the tilt of the lids so the pupil stays upright.
    globe = np.sqrt(u*u + (v+.014)**2 + (w+.239)**2) - .36
    pu, pv = u-.24*v+.048, v+.24*u+.023
    iris = np.hypot(pu, pv)
    globe += .021*np.exp(-((iris-.097)/.018)**2)
    slit = (np.sqrt((pu/.035)**2 + (pv/.096)**2 + ((w-.117)/.062)**2) - 1)*.032
    globe = -merge(-globe, slit, .009)
    fade = smooth((.496-abs(u))/.205)*smooth((v+.276)/.14)*smooth((.39-v)/.19)
    fade *= smooth((w+.218)/.133)*smooth((.49-w)/.18)
    d += fade*(merge(skin, globe, .016)-d)


def dorsal_crest(field, style):
    """Join the crown to the nape, changing the exposed spines and the web between them."""
    if style not in CRESTS:
        raise ValueError(f"Unknown crest style {style!r}")
    roots = [(9.1,.38),(8.98,-.04),(8.72,-.37),(8.24,-.53),
             (7.78,-.56),(7.27,-.65),(6.8,-.73),(6.34,-.78)]
    tips = []
    for i, (y, z) in enumerate(roots):
        r = .40+.30*np.sin(np.pi*i/8)
        if style == "low":
            field.ridge([(0,y,z,.202), (0,y+.238,z-r*.58,.098)], .116, (.84,1,1))
        elif style == "sail":
            angle = .49+.132*i
            length = .53+.91*np.sin(np.pi*(i+.4)/8)
            tip = (y+length*np.cos(angle), z-length*np.sin(angle))
            tips.append(tip)
            field.ridge([(0,y,z,.205), (0,.5*(y+tip[0]),.5*(z+tip[1]),.132),
                         (0,*tip,.036)], .065, (.98,1,1))
        else:
            field.ridge([(0,y,z,.222), (0,y+.22,z-r*.52,.132),
                         (0,y+.407,z-r,.027)], .084, (.63,1,1))
    if tips:
        # The web dips between the ribs and tapers towards the free edge.
        for i in range(len(tips)-1):
            for t in np.linspace(0, 1, 13):
                root = (1-t)*np.array(roots[i]) + t*np.array(roots[i+1])
                end = (1-t)*np.array(tips[i]) + t*np.array(tips[i+1])
                outer = root + (.92-.14*np.sin(np.pi*t))*(end-root)
                field.ridge([(0,*root,.125), (0,*outer,.062)], .018, (.62,1,1))


def dragon(donor, step=.021, *, horn="swept", crest="spines"):
    field = Volume(step)
    field.shoulders(donor)
    # Neck, underside of the jaw and the base of the skull.
    field.loft([(5.27, .14, .91, .75), (5.87, .11, 1.13, .94),
                (6.36, .085, .93, .91), (6.95, .07, .77, .84),
                (7.61, .23, .82, .95), (8.43, .30, .69, .62)], .36, neck=True)
    field.ridge([(.88, 7.78, .34, .18), (.705, 6.67, .55, .228),
                 (1.54, 5.90, .58, .25), (2.32, 5.74, .32, .19)], .245)
    field.loft([(-.67, 8.2, .09, .18), (-.43, 8.25, .64, .61),
                (.20, 8.25, .936, 1.06), (.76, 8.16, .948, 1.09),
                (1.09, 8.06, .856, 1.02), (1.56, 7.94, .673, .787),
                (1.96, 7.81, .554, .61), (2.37, 7.79, .49, .494),
                (2.72, 7.79, .46, .492), (2.94, 7.765, .372, .407),
                (3.059, 7.809, .195, .24), (3.115, 7.816, .04, .087)], .28)
    field.oval((.684, 7.773, .88), (.423, .66, .718), .166)
    # The shoulder ridges are low continuations of the neck muscles.
    for i in range(3):
        k = .33*i
        field.ridge([(1.10+k, 6.19-.29*k, .16, .235),
                     (1.33+k, 6.29-.33*k, .01, .194),
                     (1.55+k, 6.44-.52*k, -.23, .111),
                     (1.69+k, 6.68-.70*k, -.45, .033)], .152, (.99,.76,1.26))
    # The mouth narrows behind the chin and turns up into the hinge of the jaw.
    field.ridge([(0, 7.415, 1.26, .41), (0, 7.33, 1.84, .34),
                 (0, 7.34, 2.44, .31), (0, 7.373, 2.746, .24)], .16, (1.53, .91, 1))
    field.ridge(SPURS[0], .155)
    field.ridge(SPURS[1], .109)
    field.ridge([(0, 8.99, .82, .204), (0, 8.82, 1.38, .14), (0, 8.46, 1.91, .115),
                 (0, 8.26, 2.39, .116), (0, 8.20, 2.84, .116)], .12, (.87, 1, 1))
    field.ridge([(0, 8.15, 2.66, .145), (0, 8.37, 2.695, .102),
                 (0, 8.635, 2.54, .029)], .092, (.81,1,1))
    field.ridge([(0, 7.258, 2.456, .167), (0, 7.022, 2.35, .129),
                 (0, 6.78, 2.081, .031)], .076)
    # The brow supports the horns even when their tips turn downwards.
    path, rings = HORNS[horn]
    field.ridge(path, .116, rings=rings)
    field.ridge(SPURS[2], .113)
    dorsal_crest(field, crest)
    # Continue the cheek and brow into the temple.
    field.ridge([(.506,8.15,1.589,.051), (.686,8.123,1.421,.07),
                 (.878,8.201,1.17,.089), (.946,8.31,.854,.094)], .068)
    field.ridge([(.433, 8.292, 1.610, .044), (.628, 8.481, 1.581, .09),
                 (.881, 8.646, 1.307, .128), (1.129, 8.774, .843, .034)], .064)
    field.ridge([(.598, 8.131, 1.572, .041), (.797, 8.153, 1.394, .056),
                 (.929, 8.295, 1.215, .042)], .043)
    field.oval((.886,8.378,1.095), (.169,.197,.211), .082)
    field.ridge([(.514, 8.41, 1.70, .061), (.736, 8.567, 1.518, .072),
                 (1.067, 8.696, 1.118, .046)], .043)
    # Flared nares cut back obliquely into the bridge.
    field.oval((.328, 8.045, 2.69), (.225,.203,.311), .122)
    field.oval(NOSTRIL, NARIS_RADII, .021, nostril_frame(), cut=True)
    field.ridge([(0,7.697,3.074,.079), (.353,7.633,2.917,.085), (.465,7.562,2.65,.075),
                 (.493,7.615,2.38,.071), (.535,7.574,2.143,.083), (.659,7.509,1.66,.072),
                 (.903,7.467,1.31,.071), (1.04,7.436,1.078,.025)], .022, (1.5,.57,1.3), cut=True)
    # Back the small teeth with the jaw. Keep a lip crease in front of this
    # bridge, leaving no through holes for the slicer below each crown.
    field.ridge([(.31,7.566,2.70,.081), (.377,7.554,2.465,.074),
                 (.423,7.516,2.172,.068), (.495,7.49,1.937,.076)], .028)
    for x, y, z, length in [(.439,7.59,2.68,.239), (.471,7.632,2.36,.151), (.548,7.613,1.96,.176)]:
        field.ridge([(x-.018,y+.095,z,.085), (x+.052,y-.006,z-.008,.077),
                     (x+.078,y-length*.62,z-.035,.050), (x+.073,y-length,z-.089,.022)], .011)
    for offset in (0., .28):
        field.ridge([(.196,8.88-offset,1.14+offset,.129), (.324,9.16-offset,.626+offset,.151),
                     (.384,9.46-offset,.068+offset,.025)], .095)
    # Paired keels run from the nostril to the inner corner of the orbit.
    field.ridge([(.265, 8.154, 2.765, .074), (.238, 8.247, 2.337, .079),
                 (.259, 8.374, 1.88, .083), (.414, 8.576, 1.535, .071)], .051)
    # A low ledge along the upper jaw covers the roots of the teeth.
    field.ridge([(.365,7.779,2.802,.063),(.443,7.736,2.582,.073), (.546,7.718,1.984,.077),
                 (.821,7.694,1.43,.071)], .042)
    orbit(field)
    return field.skin()
