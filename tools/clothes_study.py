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


def trim(distance, angle, repeats, width):
    """Two piped edges with a raised chevron band between them."""
    across = distance/width
    stripe = np.abs((angle*repeats/(2*np.pi)+.5) % 1-.5)*2
    return (.070*bell((distance-.067)/.056) + .055*bell((distance-width+.043)/.043)
            + .039*bell((across-.34-.36*stripe)/.103))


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
        self.axis = angles(288)
        self.waist = 1.94
        self.step = .04
        self.bottom = -3.4
        self.sections = self.measure()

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

    def tunic(self, cut):
        a = self.axis[None, :]
        front = np.cos(a)
        hem = -1.16-1.83*cut.length
        bottom = hem+.23*np.sin(a)**2+.075*np.sin(5*a+.32)
        top = 5.60-(.58+cut.neck)*np.maximum(front, 0)**5-.11*np.maximum(-front, 0)**3
        centre = self.waist-.052*np.cos(a)+.026*np.sin(2*a)
        if cut.belt:
            # Reserve a strip for the belt. Both of its edges share vertices
            # with the cloth, avoiding a boolean through a nearly parallel fold.
            skirt_rows = 145
            y = np.vstack((np.linspace(bottom[0], centre[0]-.25, skirt_rows),
                           np.linspace(centre[0]+.25, top[0], 116)))
        else:
            y = np.linspace(bottom[0], top[0], 244)
        lower, upper = y-bottom, top-y
        waist = y-self.waist
        body = self.radius(y)
        r = body.copy()
        skirt = smooth(-waist/3.3)
        fit = .135+.19*cut.ease
        r += fit + (.075+.18*cut.ease)*skirt
        r -= (fit-.12)*smooth((.69-upper)/.69)
        cinch = y-centre
        if cut.belt:
            r -= (fit-.096)*smooth((.52-abs(cinch))/.295)
        # Gather cloth below the waist and let the folds diverge as they fall.
        phase = 13*a+.74*np.sin(5*a-.3)+.67*np.sin(2*a+.43)+.37*waist*np.cos(3*a)
        pleat = .112*np.cos(phase)-.038*np.cos(2*phase+.5)
        folds = (.06+1.26*smooth(-waist/2.4))*pleat
        gathers = .14*bell((waist-.49-.09*np.sin(3*a))/.155)
        gathers += .088*bell((waist-.76+.28*np.cos(2*a+.7))/.126)
        gathers += .079*np.sin(9*a+.69*waist)*bell((waist-1.2)/.91)
        gathers += .066*bell((waist-1.1-.48*np.sin(2*a-.55))/.122)*front**2
        gathers += .053*bell((waist+.63-.46*np.cos(3*a+.65))/.145)
        gathers += .077*np.cos(phase+.4*np.sin(4*a))*bell((waist+.63)/.63)
        gathers -= .035*bell((waist-.66-.09*np.sin(3*a))/.083)
        gathers += .054*bell((waist-1.44-.60*np.sin(2*a-.55))/.10)*front**4
        folds += gathers*(1 if cut.belt else .26)
        # Long tension lines run diagonally between the shoulder and the chest.
        folds += .064*bell((abs(np.sin(a))-.45-.13*(y-4.4))/.095)*bell((y-4.31)/.71)
        if cut.belt:
            folds *= smooth((abs(cinch)-.23)/.24)
        r += cut.folds*folds*smooth(upper/.31)
        # Bound the neckline and hem with a rolled edge and a second narrow welt.
        if cut.braid:
            r += trim(lower, a, 32, .468)+trim(upper, a, 22, .32)
        else:
            r += .054*(bell((lower-.075)/.06)+bell((upper-.075)/.06))
        # A short placket runs down from the lowest point of the neckline.
        u = r*np.sin(a)
        fall = top[0,0]-y
        placket = smooth((fall-.12)/.13)*smooth((1.14-fall)/.15)*smooth(front)
        r += placket*(.067*bell((abs(u)-.178)/.05)-.041*bell(u/.061))
        for at in (.445, .754):
            crossing = np.maximum(.103*bell((fall-at-.69*u)/.05), .081*bell((fall-at+.69*u)/.05))
            r += crossing*smooth((.222-abs(u))/.073)*smooth(front)
        # Keep the bottom of a deep pleat clear of the thigh, even at minimum ease.
        r = .5*(r+body+.068+np.hypot(r-body-.068,.022))
        r += .13*bell((y-4.85)/.52)*smooth((abs(np.sin(a))-.62)/.26)
        x, z = r*np.sin(a), r*np.cos(a)
        # A radial allowance vanishes on the almost horizontal shoulder.
        # Give the yoke a vertical allowance over the acromion as well.
        y += .184*smooth((abs(x)-.81)/.65)*bell((y-5.03)/.64)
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
        r += .145+.14*cut.ease+.112*bell((length-.16)/.64)
        r += .067*smooth(length/end)*(1.-np.cos(a))
        folds = .066*np.sin(6*a+.84*length)+.023*np.cos(10*a+.43)
        folds += .09*bell((cuff-.54+.22*np.cos(2*a-.32))/.12)
        r += cut.folds*folds*smooth(cuff/.34)
        r += trim(cuff,a,15,.34) if cut.braid else .066*bell((cuff-.078)/.065)
        r *= .28+.72*smooth((length+1.03)/1.16)
        grid = np.stack((r*np.cos(a), r*np.sin(a), np.broadcast_to(length,r.shape)), -1)
        grid = np.concatenate((grid, [grid[-1]*[.86,.86,1]-[0,0,.022],
                                     grid[-1]*[.51,.51,1]-[0,0,.30]]))
        return loft(grid@frame + shoulder)

    def belt(self, centre):
        """Curve a leather band and its buckle over the same waist sections."""
        a = self.axis[None,:]
        t = np.linspace(-1.,1.,37)[:,None]
        v = .237*t
        y = centre + v
        r = self.radius(y)+.232
        r += .032*bell((abs(t)-.78)/.115)-.039*smooth((abs(t)-.86)/.14)
        u = np.arctan2(np.sin(a),np.cos(a))*r[len(t)//2]
        # Raised rectangular buckle, tongue, keepers and punched holes.
        border = (abs(u/.366)**6 + abs(v/.179)**6)**(1/6)
        r += .132*smooth((.349-abs(border-1))/.23)
        r += .066*bell(v/.042)*smooth((.40-abs(u))/.09)
        r += .07*smooth((.096-abs(abs(u)-.612))/.04)
        for k in range(3):
            r -= .046*bell((u+.84+.21*k)/.048)*bell(v/.047)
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
        # Merge near-coincident vertices at the seams before rounding to STL.
        return retriangulate(compact(mesh_of(outer[0])), min_cross=2.e-8)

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
