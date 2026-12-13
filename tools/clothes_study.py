"""Try a fitted tunic on an adult MakeHuman body in the standing pose.

The cut follows the morphed body in Y-up coordinates. Each piece is a closed
printing volume. The fabric has a turned edge, with solid backing inside the
figure. The finished mesh is intended for a miniature.
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import manifold3d as md
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull

from centaur_study import compact, mesh_of, mhbase, po, smooth, solid, unit
from species_study import retriangulate
from minimaster.character.bodyframe import BodyFrame
from minimaster.character.limbgirdle import ellipsoid
from minimaster.core.mesh import Mesh
from minimaster.core.stl import read_stl, write_stl


def bell(t):
    return np.exp(-t*t)


def angles(n):
    return np.arange(n)*2*np.pi/n


def cloth_angle(axis, radii):
    """Walk around the cloth by distance. The back is much closer to the
    spine than the front, so equal polar angles bunch the folds at the back.
    """
    points = radii[:, None]*np.column_stack((np.sin(axis), np.cos(axis)))
    lengths = np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1)
    return 2*np.pi*np.r_[0., lengths.cumsum()[:-1]]/lengths.sum()


def hanging_folds(angle, drop, fullness):
    """A fold has a broad roll on one side of a narrower crease. Each row
    gives its position at the waist, drift, width, strength and handedness.
    A few shorter tucks open out into the longer folds.
    """
    fall = smooth(drop/4.1)
    depth = np.zeros_like(drop)
    for start, drift, width, weight, side in [
        (.16, .105, .134, .87, 1), (.54, .09, .087, .67, -1),
        (.78, .19, .16, 1., -1), (1.28, .077, .10, .68, 1),
        (1.62, .07, .15, .78, -1), (2.09, -.09, .11, .66, 1),
        (2.32, .036, .13, .94, 1), (2.80, -.06, .15, .83, -1),
        (3.32, -.05, .17, .77, 1), (3.72, -.12, .095, .56, -1),
        (3.94, -.03, .15, .98, -1), (4.46, -.09, .115, .85, 1),
        (4.97, -.12, .16, .82, 1), (5.30, -.10, .078, .72, 1),
        (5.76, -.17, .134, 1., -1), (6.06, -.16, .092, .64, -1),
    ]:
        centre = start+drift*fall+.031*np.sin(drop*1.34+start*4.)
        delta = (angle-centre+np.pi) % (2*np.pi)-np.pi
        u = side*delta/(width*(.64+.37*fall))
        wave = .156*bell((u+.64)/.87)-.138*bell((u-.21)/.42)
        wave += .051*bell((u-.97)/.73)
        depth += weight*wave*(.79+.21*np.cos(drop*1.54+start*6))
    return depth*(.78+.65*fall)*fullness


def upper_folds(a, height, belted):
    """Separate fans on chest and back. Their ends die away by the side seams."""
    x = ((a+np.pi) % (2*np.pi)-np.pi)/1.32
    back = (np.pi-a)/1.32
    tension = np.zeros_like(height)

    def crease(line, width):
        u = (height-line)/width
        return bell(u)-.43*bell((u-.98)/.49)

    # Folds pulled up by the sleeves. Only the lower one crosses the sternum.
    tension += .129*crease(.78+.59*x+.45*x*x, .167)*bell((x-.03)/.53)
    tension += .095*crease(.57+.36*x+.55*x*x, .123)*bell((x-.57)/.35)
    tension += .093*crease(.83+.23*x+.85*x*x, .158)*bell((x+.68)/.31)
    tension += .12*crease(.61-.23*back+.42*back**2, .19)*bell((back+.16)/.73)
    tension += .082*crease(.43+.44*back+.55*back**2, .16)*bell((back-.62)/.53)
    tension += .068*crease(.94-.47*back+.63*back**2, .17)*bell((back+.43)/.29)
    tension += .085*crease(.92-.18*back+.31*back**2, .121)*bell((back-.15)/.38)
    tension *= 1. if belted else .26
    # One crease runs up from each armpit. A second, shorter fold turns in
    # from the collarbone. Leave the centre clear for the laces.
    span = np.minimum(abs(x),abs(back))
    tension += .058*crease(1.01+1.22*(span-.48)-.15*np.sin(a),.093)*bell((span-.86)/.24)
    tension += .079*bell((span-.515-.152*(height-2.16))/.08)*bell((height-2.35)/.64)
    tension -= .035*bell((span-.444-.146*(height-2.16))/.055)*bell((height-2.35)/.51)
    tension += .042*bell((span-.345-.116*(height-2.16))/.071)*bell((height-2.61)/.52)
    return tension


def trim(distance, angle, repeats, width, relief=1.):
    """A bound edge with two piping cords and a continuous woven zigzag."""
    t = distance/width
    stripe = np.abs((angle*repeats/(2*np.pi)+.5) % 1-.5)*2
    tape = .039*smooth(t/.145)*smooth((1-t)/.15)
    piping = .045*bell((t-.135)/.102)+.041*bell((t-.864)/.10)
    cord = .049*bell((t-.303-.394*stripe)/.119)
    return (tape+piping+cord-.012*bell((t-1.026)/.088))*relief


def lacing(x, fall):
    """Two folded edges, three pairs of eyelets and alternating overpasses."""
    u = abs(x)
    panel = smooth((fall-.19)/.142)*smooth((1.29-fall)/.134)
    lip = smooth((.292-u)/.055)*smooth((u-.025)/.057)
    h = (.038*lip-.04*bell(x/.045)+.037*bell((u-.252)/.035))*panel
    for y in (.399, .734, 1.069):
        d = np.hypot(u-.167,fall-y)
        h += .024*bell((d-.064)/.028)-.038*bell(d/.044)
    for y, side in ((.567,1), (.902,-1)):
        # The cord passes over the slit between the panels, bridging the
        # recess. Keep it round and let the lower strand dip at the crossing.
        over = (.158+.023*bell(x/.09))*bell((fall-y-side*x)/.080)
        under = .134*bell((fall-y+side*x)/.078)
        h = np.maximum(h, np.maximum(over,under)*smooth((.191-u)/.071))
    return h


def buckle(u, v):
    """The rounded frame, pin and riveted plate also define the metal in the preview."""
    ring = (abs((u+.108)/.247)**3.4+abs(v/.175)**3.4)**(1/3.4)
    rim = .127*smooth((.292-abs(ring-1.))/.196)
    pin = .171*smooth((.056+.04*u-abs(v-.091*u))/.032)*smooth((.336-abs(u+.109))/.061)
    plate = np.maximum(abs(u-.309)-.104,abs(v)-.095)
    outline = smooth((.064-plate)/.045)
    head = .087*outline + .052*bell((u-.308)/.046)*bell((abs(v)-.070)/.044)
    return np.maximum.reduce([rim,pin,head])


def loft(grid):
    """Join successive loops, close the ends and keep the winding outward."""
    rows, cols, _ = grid.shape
    ids = np.arange(rows*cols).reshape(rows, cols)
    nxt = np.roll(ids, -1, axis=1)
    a, b, c, d = ids[:-1], nxt[:-1], nxt[1:], ids[1:]
    ends = [grid[0].mean(axis=0), grid[-1].mean(axis=0)]
    faces = np.vstack([np.stack((a,b,c), -1).reshape(-1,3), np.stack((a,c,d), -1).reshape(-1,3),
                       np.column_stack((nxt[0], ids[0], np.full(cols, ids.size))),
                       np.column_stack((ids[-1], nxt[-1], np.full(cols, ids.size+1)))])
    mesh = Mesh(np.vstack([grid.reshape(-1,3), ends]), faces)
    if mesh.volume() < 0:
        mesh.faces = faces[:, ::-1]
    return mesh


def reach(points, rays):
    """Distance to the taut cloth that bridges hollows in a body cross section."""
    hull = ConvexHull(points)
    planes = hull.equations
    return (-planes[:, 2, None]/np.maximum(planes[:, :2] @ rays, 1.e-9)).min(axis=0)


@dataclass(frozen=True)
class Tunic:
    length: float = .55
    ease: float = .55
    folds: float = .78
    sleeve: float = .50
    neck: float = .50
    belt: bool = True
    braid: bool = True

    def __post_init__(self):
        for key in ("length", "ease", "folds", "sleeve", "neck"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be between 0 and 1.")


BUILDS = {"Broad": (1.,.74,.50), "Slender": (.12,.38,.51), "Stocky": (.78,.48,.82)}
CUTS = {"Travel": Tunic(), "Long": Tunic(length=.88, sleeve=.18, neck=.26),
        "Short": Tunic(length=.12, ease=.28, folds=.51, sleeve=.92, neck=.12)}

# Keep an entire ring of vertices on either side of each binding. The
# silhouette, woven relief and preview material then share one boundary.
HEM_ROWS = 20
NECK_ROWS = 19
HEM_WIDTH = .485
CUFF_WIDTH = .369
BELT_HALF = .273
BUCKLE_SCALE = 1.57


class Fitting:
    """Cache a set of body sections shared by the tunic, trim and belt."""

    def __init__(self, gender=1., muscle=.74, weight=.50):
        base, targets = mhbase.load()
        v = targets.apply(base.verts, mhbase.macro_weights(gender=gender, muscle=muscle, weight=weight))
        joints = BodyFrame(base, v).joints
        pivot = joints["pelvis"]
        span = (joints["neck"][1]-pivot[1])/5.6
        self.joints = {k: (p-pivot)/span for k,p in joints.items()}
        skin, *eyes = po.character_shells(base, (v-pivot)/span, levels=1, to_z_up=False)
        self.body = skin.mesh
        self.eyes = []
        for eye in eyes:
            lo, hi = eye.mesh.bounds
            self.eyes.append(ellipsoid((lo+hi)*.5-[0.,0.,.011], np.eye(3), (hi-lo)*.55, 20, 30))
        # Spend the extra columns around the laces, where each crossing
        # spans only a few samples on the regular grid.
        a = angles(304)
        self.axis = a-.115*np.sin(4*a)*bell(np.sin(.5*a)/.23)
        self.waist = 1.94
        self.step = .04
        self.bottom = -3.4
        self.sections = self.measure()
        self.hip = cloth_angle(self.axis, self.sections[round(-self.bottom/self.step)])
        self.chest = cloth_angle(self.axis, self.sections[round((3.8-self.bottom)/self.step)])

    def measure(self):
        """Cut the actual body, keeping hands out and spanning both thighs."""
        trunk = solid(self.body).rotate((90, 0, 0))
        shoulder = self.joints["l-shoulder"][0]
        rays = np.array([np.sin(self.axis), np.cos(self.axis)])
        rows = []
        for y in np.arange(self.bottom, 5.83, self.step):
            pieces = trunk.slice(y).to_polygons()
            # Arms join the chest high in the armpit. Limit the last few
            # sections to the shoulder seam, where the sleeves take over.
            limit = shoulder*(1.40-.46*smooth((y-2.9)/.91))
            section = np.vstack([p for p in pieces if np.min(abs(p[:, 0])) < .86*shoulder])
            section = section[abs(section[:, 0]) < limit]*[1, -1]
            rows.append(reach(section, rays))
        rows = gaussian_filter(rows, (2.15, 1.09), mode=("nearest", "wrap"))
        cinch = round((self.waist-self.bottom)/self.step)
        # A hanging panel bridges the hollow under the seat. Above the
        # waist it spans the space from the fullest part of the chest.
        rows[:cinch] = np.maximum.accumulate(rows[:cinch][::-1], axis=0)[::-1]
        for i in range(cinch, round((4.16-self.bottom)/self.step)):
            ramp = np.linspace(0., 1., i-cinch+1)[:, None]
            chord = rows[cinch] + ramp*(rows[i]-rows[cinch])
            rows[cinch:i+1] = np.maximum(rows[cinch:i+1], chord)
        return gaussian_filter(rows, (3.9, .90), mode=("nearest", "wrap"))

    def radius(self, y):
        index = np.broadcast_to(np.arange(len(self.axis)), y.shape)
        return map_coordinates(self.sections, ((y-self.bottom)/self.step, index), order=1, mode="nearest")

    def edges(self, cut):
        """Return the hem, neck and binding width along the cut."""
        a, hip = self.axis, self.hip
        front = np.cos(a)
        hem = -1.16-1.83*cut.length
        bottom = hem+.23*np.sin(a)**2+.095*np.sin(4*hip+.32)
        bottom += cut.folds*(.052*np.sin(9*hip+.8)+.032*np.cos(16*hip-.41))
        top = 5.60-(.58+cut.neck)*np.maximum(front, 0)**5-.11*np.maximum(-front, 0)**3
        # Across the sloping sides of the V a vertical strip appears very
        # narrow. Broaden it there and keep the exposed piping low.
        slope = 5*(.58+cut.neck)*np.maximum(front,0)**4*np.sin(a)
        width = .334+.124*smooth(abs(slope)/1.6)-.133*np.sin(a)**6
        return bottom, top, width

    def tunic(self, cut):
        a = self.axis[None, :]
        front = np.cos(a)
        hip = self.hip[None, :]
        bottom, top, binding_width = self.edges(cut)
        centre = self.belt_line(a)
        hem = np.linspace(bottom, bottom+HEM_WIDTH, HEM_ROWS, endpoint=False)
        neck = np.linspace(top-binding_width, top, NECK_ROWS)
        if cut.belt:
            # Reserve a strip for the belt. Both of its edges share vertices
            # with the cloth, avoiding a boolean through a nearly parallel fold.
            skirt = np.linspace(bottom+HEM_WIDTH, centre[0]-.291, 125)
            chest = np.linspace(centre[0]+.291, top-binding_width, 107, endpoint=False)
            y = np.vstack((hem, skirt, chest, neck))
            skirt_rows = len(hem)+len(skirt)
        else:
            y = np.vstack((hem, np.linspace(bottom+HEM_WIDTH, top-binding_width, 212,
                                            endpoint=False), neck))
        lower, upper = y-bottom, top-y
        waist = y-self.waist
        body = self.radius(y)
        r = body.copy()
        skirt = smooth(-waist/3.3)
        fit = .135+.19*cut.ease
        r += fit + (.082+.19*cut.ease)*skirt
        r -= (fit-.12)*smooth((.69-upper)/.69)
        cinch = y-centre
        if cut.belt:
            r -= (fit-.105)*smooth((.68-abs(cinch))/.454)
        fullness = .76+.49*cut.ease
        folds = hanging_folds(hip,-cinch,fullness)*smooth((.56-cinch)/.95)
        folds += upper_folds(self.chest[None,:], cinch, cut.belt)*fullness
        if cut.belt:
            # A lip of cloth sits on the top edge of the belt.
            folds += .103*bell((cinch-.421-.085*np.sin(4*hip+.4))/.156)
            folds += .057*np.sin(15*hip+.76*np.sin(6*hip)+cinch)*bell((abs(cinch)-.47)/.46)
            folds *= smooth((abs(cinch)-.22)/.15)
        r += cut.folds*folds*smooth(upper/.31)
        # Space the braid by the distance along the edge, including the descent
        # to the point of the neck opening.
        if cut.braid:
            rim = np.column_stack((r[-1]*np.sin(self.axis), top, r[-1]*np.cos(self.axis)))
            lengths = np.linalg.norm(np.roll(rim,-1,axis=0)-rim, axis=1)
            neck = 2*np.pi*np.r_[0.,lengths.cumsum()[:-1]]/lengths.sum()
            binding = trim(upper, neck, 18, binding_width, .71)
            r += trim(lower, hip, 30, HEM_WIDTH)
        else:
            binding = .054*bell((upper-.075)/.06)
            r += .054*bell((lower-.075)/.06)
        r += binding*(1-.31*np.sin(a)**4)
        u = r*np.sin(a)
        r += lacing(u,top[0]-y)*smooth(front)
        # Keep the bottom of a deep pleat clear of the thigh, even at minimum ease.
        r = .5*(r+body+.068+np.hypot(r-body-.068,.022))
        r += .125*bell((y-4.85)/.52)*smooth((abs(np.sin(a))-.62)/.26)
        x, z = r*np.sin(a), r*np.cos(a)
        # A radial allowance vanishes on the almost horizontal shoulder.
        # Give the yoke a vertical allowance over the acromion as well.
        y += .184*smooth((abs(x)-.81)/.65)*bell((y-5.03)/.64)
        # Turn the seam up over the shoulder, then taper it into the armpit.
        sx, sy, sz = self.joints["l-shoulder"]
        seam = abs(x)-sx+.18+.145*bell((y-sy+.20)/.57)
        ridge = .058*bell((seam+.046)/.056)-.014*bell((seam-.041)/.043)
        ridge *= smooth((y-sy+.96)/.53)
        crown = smooth((y-sy+.033)/.76)
        y += ridge*crown
        z += ridge*(1.-.74*crown)*np.tanh((z-sz)/.41)
        grid = np.stack([x,y,z],-1)
        if cut.belt:
            grid = np.concatenate((grid[:skirt_rows], self.belt(centre), grid[skirt_rows:]))
        # Turn the opening in towards the legs and back down inside the chest.
        return loft(np.concatenate(([grid[0]*[.70,1,.70]+[0,.34,0],
                                     grid[0]*[.94,1,.94]+[0,.035,0]], grid,
                                    [grid[-1]*[.89,1,.89]-[0,.028,0],
                                     grid[-1]*[.55,1,.55]-[0,.28,0]])))

    def sleeve(self, cut):
        """Use the shoulder and elbow to take sections normal to the upper arm."""
        shoulder, elbow = (self.joints["l-"+name] for name in ("shoulder", "elbow"))
        axis = unit(elbow-shoulder)
        up = unit(np.cross([0,0,1], axis))
        frame = np.stack([up, np.cross(axis,up), axis])
        arm = solid(self.body).transform(np.column_stack((frame, -frame@shoulder)))
        a = angles(128)[None, :]
        rays = np.vstack((np.cos(a), np.sin(a)))
        end = np.linalg.norm(elbow-shoulder)*(.37+.41*cut.sleeve)
        samples = np.linspace(.76, end, 10)
        rows = []
        for depth in samples:
            loop = min(arm.slice(depth).to_polygons(), key=lambda p: np.linalg.norm(p.mean(axis=0)))
            rows.append(reach(loop, rays))
        length = np.linspace(-.81, end, 96)[:, None]
        cuff = end-length
        r = gaussian_filter(rows, (1.5, 1.), mode=("nearest", "wrap"))
        coords = np.broadcast_arrays((length-.76)/(samples[1]-.76), np.arange(a.size))
        r = map_coordinates(r, coords, order=1, mode="nearest")
        r += .133+.11*cut.ease+.126*bell((length-.095)/.67)
        r += .052*smooth(length/end)*(1.-np.cos(a))
        # Slack hangs under the arm. On top the cloth is pulled from the
        # shoulder to the cuff, with shorter folds fanning around the armpit.
        pull = np.cos(a)
        folds = .042*np.cos(5*a+.81*length+.65*np.sin(2*a))
        folds -= .048*bell((pull-.31+.34*length)/.172)*bell((length-.58)/.56)
        crease = (cuff-.52-.29*pull-.056*np.sin(a))/.115
        folds += (.096*bell(crease)-.053*bell((crease-.97)/.54))*smooth((1.-pull)/.79)
        folds += .07*bell((cuff-.47+.19*pull-.053*np.sin(3*a))/.108)
        r += cut.folds*folds*smooth(cuff/.38)*smooth((length+.25)/.75)
        r += trim(cuff,a,14,CUFF_WIDTH,.81) if cut.braid else .066*bell((cuff-.078)/.065)
        r *= .28+.72*smooth((length+1.03)/1.16)
        grid = np.stack((r*np.cos(a), r*np.sin(a), np.broadcast_to(length,r.shape)), -1)
        grid = np.concatenate((grid, [grid[-1]*[.86,.86,1]-[0,0,.022],
                                     grid[-1]*[.51,.51,1]-[0,0,.30]]))
        return loft(grid@frame + shoulder)

    def belt_line(self, angle):
        return self.waist-.085*np.cos(angle)+.046*np.sin(2*angle)

    def belt(self, centre):
        """Curve a leather band and its buckle over the same waist sections."""
        a = self.axis[None,:]
        t = np.linspace(-1.,1.,37)[:,None]
        v = BELT_HALF*t
        y = centre + v
        r = self.radius(y)+.224
        r += .019*bell((abs(t)-.78)/.078)-.052*smooth((abs(t)-.85)/.15)
        u = np.arctan2(np.sin(a),np.cos(a))*BUCKLE_SCALE
        # The free end passes under a keeper, then tapers beyond the last hole.
        tip = smooth((1.61+u-.118*(v/.20)**2)/.046)
        r += .059*tip*smooth((.209-abs(v))/.038)*smooth((.20-u)/.064)
        r += .103*smooth((.095-abs(u+.603))/.052)*smooth((.28-abs(v))/.056)
        for k in range(3):
            r -= .079*bell((u+.864+.226*k)/.046)*bell(v/.051)
        r += buckle(u,v)
        return np.stack((r*np.sin(a), y, r*np.cos(a)), -1)

    def pieces(self, cut):
        sleeve = self.sleeve(cut)
        parts = {"Tunic": self.tunic(cut), "Left sleeve": sleeve,
                 "Right sleeve": sleeve.scaled([-1,1,1])}
        return parts

    def dressed(self, cut):
        """Keep this body intact for a refit. Fuse only the derived print mesh."""
        parts = [self.body, *self.eyes, *self.pieces(cut).values()]
        figure = md.Manifold.batch_boolean([solid(p) for p in parts], md.OpType.Add)
        # Close trapped pockets behind the eyes. All outer parts must connect.
        outer = [s for s in figure.decompose() if s.volume() > 0]
        if figure.status() != md.Error.NoError or len(outer) != 1 or outer[0].genus():
            raise ValueError("The garment needs one continuous exterior without holes.")
        # Only coalesce the shortest edges. Collapsing a longer edge where
        # the collar touches the neck can fold a neighbouring triangle over.
        mesh = compact(mesh_of(outer[0]), min_length=.00008)
        return retriangulate(mesh, min_cross=2.e-8)

    def millimetres(self, mesh, height=75.):
        """Use the donor's full height even for separate items in the studio."""
        if not np.isfinite(height) or height <= 0:
            raise ValueError("Figure height must be positive.")
        lo, hi = self.body.bounds
        return mesh.translated([0,-lo[1],0]).transform(po.MH_TO_Z_UP).scaled(height/(hi[1]-lo[1]))


def export_figure(mesh, path):
    """Check the saved millimetre mesh before publishing it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp)/path.name
        write_stl(mesh, temp)
        proof = read_stl(temp)
        report = proof.integrity_report()
        volume = solid(proof)
        if not (report["watertight"] and report["outward"] and len(volume.decompose()) == 1
                and volume.genus() == 0):
            raise ValueError(f"Reopened figure failed the STL check. {report}")
        temp.replace(path)
        return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", choices=BUILDS, default="Broad")
    parser.add_argument("--cut", choices=CUTS, default="Travel")
    parser.add_argument("--height", type=float, default=75., help="Standing height in millimetres")
    for key in ("length", "ease", "folds", "sleeve", "neck"):
        parser.add_argument("--"+key, type=float, help="Override the cut, from 0 to 1")
    for key in ("belt", "braid"):
        parser.add_argument("--"+key, action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    options = {k: v for k,v in vars(args).items() if k in vars(CUTS[args.cut]) and v is not None}
    try:
        garment = replace(CUTS[args.cut], **options)
        fit = Fitting(*BUILDS[args.build])
        mesh = fit.millimetres(fit.dressed(garment), args.height)
        saved = export_figure(mesh, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Saved {args.output} with {len(saved.faces):,} triangles at {args.height:g} mm.")
