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
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull

from .centaur_study import compact, mesh_of, mhbase, po, smooth, solid, unit
from .species_study import retriangulate
from minimaster.character.bodyframe import BodyFrame
from minimaster.character.design import BUILDS, CUTS as CUT_OPTIONS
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


def weave(angle, height, count):
    """Alternate the high thread at each crossing. Both yarns follow the
    panel so the weave turns around a sleeve and down into the pleats.
    """
    u = count*angle + 10*height + .48*np.sin(4*height+7*angle) + .27*np.sin(23*angle)
    v = (2*np.pi/.108)*height - 9*angle + .77*np.sin(8*angle+height) + .36*np.sin(16*height)
    crossing = np.sin(u+.52*np.sin(17*angle))*np.sin(v)
    # Small changes in the yarn spacing break up the long parallel highlights.
    slub = np.sin(33*angle+25*height)*np.cos(41*angle-17*height)
    return .0083*(.36*np.cos(u)+.20*np.cos(v)+.67*crossing+.21*slub)


def stitches(phase):
    """A length of thread with a short gap where it dives under the seam."""
    return smooth((.44-abs((phase+.5) % 1-.5))/.17)


def trim(distance, angle, repeats, width, relief=1.):
    """A band with a turned edge, woven centre and a recessed joining line."""
    t = distance/width
    stripe = np.abs((angle*repeats/(2*np.pi)+.5) % 1-.5)*2
    tape = .092*(.71+.29*smooth(t/.08))*smooth((1.048-t)/.093)
    piping = .041*bell((t-.112)/.108)+.034*bell((t-.88)/.097)
    cord = .057*bell((t-.282-.422*stripe)/.12)
    seam = -.034*bell((t-1.084)/.068)
    return (tape+piping+cord+seam)*relief


def placket(x, fall):
    """Two folded edges and three pairs of eyelets under the separate cords."""
    u = abs(x)
    panel = smooth((fall-.19)/.142)*smooth((1.29-fall)/.134)
    lip = smooth((.314-u)/.045)*smooth((u-.042)/.041)
    h = (.083*lip-.056*bell(x/.049)+.031*bell((u-.277)/.036))*panel
    h += .021*stitches(fall/.13)*bell((u-.242)/.019)*panel
    for y in (.399, .734, 1.069):
        d = np.hypot(u-.167,fall-y)
        h += .041*bell((d-.071)/.027)-.047*bell(d/.042)
    return h


def mounting_plate(u, v):
    """The plate supporting the hinge of the buckle."""
    plate = np.maximum(abs(u-.309)-.104,abs(v)-.095)
    outline = smooth((.064-plate)/.045)
    head = .087*outline + .052*bell((u-.308)/.046)*bell((abs(v)-.070)/.044)
    return head


def loft(grid, *, loop=False):
    """Join successive loops, close the ends and keep the winding outward."""
    rows, cols, _ = grid.shape
    ids = np.arange(rows*cols).reshape(rows, cols)
    nxt = np.roll(ids, -1, axis=1)
    a, b, c, d = ids[:-1], nxt[:-1], nxt[1:], ids[1:]
    points = grid.reshape(-1,3)
    if loop:
        a, b = ids, nxt
        c, d = np.roll(b,-1,axis=0), np.roll(a,-1,axis=0)
    faces = np.vstack([np.stack((a,b,c), -1).reshape(-1,3), np.stack((a,c,d), -1).reshape(-1,3)])
    if not loop:
        ends = [grid[0].mean(axis=0), grid[-1].mean(axis=0)]
        points = np.vstack([points, ends])
        faces = np.vstack([faces, np.column_stack((nxt[0], ids[0], np.full(cols, ids.size))),
                           np.column_stack((ids[-1], nxt[-1], np.full(cols, ids.size+1)))])
    mesh = Mesh(points, faces)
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
    weave: float = .82

    def __post_init__(self):
        for key in ("length", "ease", "folds", "sleeve", "neck", "weave"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be between 0 and 1.")


CUTS = {name: Tunic(**options) for name, options in CUT_OPTIONS.items()}

# Keep an entire ring of vertices on either side of each binding. The
# silhouette, woven relief and preview material then share one boundary.
HEM_ROWS = 25
NECK_ROWS = 24
SKIRT_ROWS = 173
BELT_ROWS = 37
HEM_WIDTH = .485
CUFF_WIDTH = .369
BELT_HALF = .273
BUCKLE_SCALE = 1.57


class Fitting:
    """Cache a set of body sections shared by the tunic, trim and belt."""

    def __init__(self, gender=1., muscle=.74, weight=.50, *, donor=None, measure=True, skin_mesh=None):
        if donor is None:
            base, targets = mhbase.load()
            v = targets.apply(base.verts, mhbase.macro_weights(gender=gender, muscle=muscle, weight=weight))
        else:
            base, v = donor
        joints = BodyFrame(base, v).joints
        pivot = joints["pelvis"]
        span = (joints["neck"][1]-pivot[1])/5.6
        self.pivot, self.span = pivot, span
        self.joints = {k: (p-pivot)/span for k,p in joints.items()}
        skin, *eyes = po.character_shells(base, (v-pivot)/span, levels=1, to_z_up=False)
        self.body = skin.mesh if skin_mesh is None else skin_mesh.translated(-pivot).scaled(1/span)
        self.eyes = []
        for eye in eyes:
            lo, hi = eye.mesh.bounds
            self.eyes.append(ellipsoid((lo+hi)*.5-[0.,0.,.011], np.eye(3), (hi-lo)*.55, 20, 30))
        if not measure:
            return
        # Spend the extra columns around the laces, where each crossing
        # spans only a few samples on the regular grid.
        a = angles(448)
        self.axis = a-.087*np.sin(4*a)*bell(np.sin(.5*a)/.23)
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
            skirt = np.linspace(bottom+HEM_WIDTH, centre[0]-.291, SKIRT_ROWS)
            chest = np.linspace(centre[0]+.291, top-binding_width, 142, endpoint=False)
            y = np.vstack((hem, skirt, chest, neck))
            skirt_rows = len(hem)+len(skirt)
        else:
            y = np.vstack((hem, np.linspace(bottom+HEM_WIDTH, top-binding_width, 325,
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
        # Anchor the shoulder to the untrimmed pattern. Lifting it from
        # the outside of the trim instead can roll the binding inside out.
        shoulder_x = abs(r*np.sin(a))
        # Space the braid by the distance along the edge, including the descent
        # to the point of the neck opening.
        if cut.braid:
            rim = np.column_stack((r[-1]*np.sin(self.axis), top, r[-1]*np.cos(self.axis)))
            lengths = np.linalg.norm(np.roll(rim,-1,axis=0)-rim, axis=1)
            neck = 2*np.pi*np.r_[0.,lengths.cumsum()[:-1]]/lengths.sum()
            binding = trim(upper, neck, 18, binding_width, .81-.28*np.sin(a)**4)
            r += trim(lower, hip, 30, HEM_WIDTH)
        else:
            binding = .054*bell((upper-.075)/.06)
            r += .054*bell((lower-.075)/.06)
        r += binding*(1-.31*np.sin(a)**4)
        # A pair of side seams runs down from the armholes. Let the seam
        # disappear under the hem tape and into the belt.
        seam = np.cos(a)*r-.145
        field = smooth((lower-(HEM_WIDTH if cut.braid else .12))/.086)
        field *= smooth((upper-(binding_width if cut.braid else .12))/.098)
        if cut.belt:
            field *= smooth((abs(cinch)-.293)/.09)
        join = .037*bell((seam-.064)/.047)-.029*bell(seam/.035)
        r += field*join*smooth((3.79-y)/.34)
        if cut.weave:
            cloth = hip+smooth((cinch+.32)/1.5)*(self.chest[None,:]-hip)
            # Keep the cut edges smooth. The placket and the laces have
            # their own surface and sit above the weave.
            plain = smooth((abs(r*np.sin(a))-.28)/.064)+smooth((top[0]-y-1.26)/.09)
            field *= np.clip(plain+smooth(-front), 0, 1)
            r += field*cut.weave*weave(cloth, y, 78)
        u = r*np.sin(a)
        r += placket(u,top[0]-y)*smooth(front)
        # Keep the bottom of a deep pleat clear of the thigh, even at minimum ease.
        r = .5*(r+body+.068+np.hypot(r-body-.068,.022))
        r += .125*bell((y-4.85)/.52)*smooth((abs(np.sin(a))-.62)/.26)
        x, z = r*np.sin(a), r*np.cos(a)
        # A radial allowance vanishes on the almost horizontal shoulder.
        # Give the yoke a vertical allowance over the acromion as well.
        y += .184*smooth((shoulder_x-.81)/.65)*bell((y-5.03)/.64)
        # Turn the seam up over the shoulder, then taper it into the armpit.
        sx, sy, sz = self.joints["l-shoulder"]
        seam = shoulder_x+.125*bell((y-4.85)/.52)*abs(np.sin(a))-sx+.18+.145*bell((y-sy+.20)/.57)
        ridge = .056*smooth((.081-abs(seam+.066))/.061)-.031*bell((seam-.033)/.049)
        ridge += .029*bell((seam+.063)/.038)*stitches((y-.78*z)/.148)
        ridge *= smooth((upper-binding_width-.038)/.22)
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
        a = angles(196)[None, :]
        rays = np.vstack((np.cos(a), np.sin(a)))
        end = np.linalg.norm(elbow-shoulder)*(.37+.41*cut.sleeve)
        samples = np.linspace(.76, end, 10)
        rows = []
        for depth in samples:
            loop = min(arm.slice(depth).to_polygons(), key=lambda p: np.linalg.norm(p.mean(axis=0)))
            rows.append(reach(loop, rays))
        length = np.linspace(-.81, end, 126)[:, None]
        cuff = end-length
        r = gaussian_filter(rows, (1.5, 1.), mode=("nearest", "wrap"))
        coords = np.broadcast_arrays((length-.76)/(samples[1]-.76), np.arange(a.size))
        r = map_coordinates(r, coords, order=1, mode="nearest")
        r += .133+.11*cut.ease+.126*bell((length-.095)/.67)
        r += .052*smooth(length/end)*(1.-np.cos(a))
        # Slack hangs under the arm. On top the cloth is pulled from the
        # shoulder to the cuff, with shorter folds fanning around the armpit.
        pull = np.cos(a)
        # Nip in the underside so the thick cuff cannot touch the ribs
        # again below the armpit and close a tiny passage.
        r -= .123*smooth((-pull-.34)/.60)*smooth((length-.35)/.48)
        folds = .042*np.cos(5*a+.81*length+.65*np.sin(2*a))
        folds -= .048*bell((pull-.31+.34*length)/.172)*bell((length-.58)/.56)
        crease = (cuff-.52-.29*pull-.056*np.sin(a))/.115
        folds += (.096*bell(crease)-.053*bell((crease-.97)/.54))*smooth((1.-pull)/.79)
        folds += .07*bell((cuff-.47+.19*pull-.053*np.sin(3*a))/.108)
        r += cut.folds*folds*smooth(cuff/.38)*smooth((length+.25)/.75)
        r += trim(cuff,a,14,CUFF_WIDTH,.94) if cut.braid else .066*bell((cuff-.078)/.065)
        r += cut.weave*weave(a, length, 38)*smooth((cuff-(CUFF_WIDTH if cut.braid else .12))/.092)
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
        t = np.linspace(-1.,1.,BELT_ROWS)[:,None]
        v = BELT_HALF*t
        y = centre + v
        r = self.radius(y)+.289
        r -= .049*smooth((abs(t)-.86)/.14)
        r -= .021*bell((abs(t)-.70)/.091)
        r += .033*stitches(63*self.hip[None,:]/(2*np.pi))*bell((abs(t)-.70)/.085)
        u = np.arctan2(np.sin(a),np.cos(a))*BUCKLE_SCALE
        # The free end passes under a keeper, then tapers beyond the last hole.
        tip = smooth((1.61+u-.118*(v/.20)**2)/.046)
        r += .059*tip*smooth((.209-abs(v))/.038)*smooth((.20-u)/.064)
        for k in range(3):
            r -= .079*bell((u+.864+.226*k)/.046)*bell(v/.051)
        # The mounting plate is tucked into the strap. Its frame and pin
        # are solid pieces with their own cross sections.
        r += mounting_plate(u,v)
        return np.stack((r*np.sin(a), y, r*np.cos(a)), -1)

    def hardware(self):
        """Bend the metal frame and tongue around the waist, embedding
        their backs into the leather while leaving a hard edge in front.
        """
        def mount(u, v, offset):
            theta = u/BUCKLE_SCALE
            y = self.belt_line(theta)+v
            # Interpolate through column N (the same as zero) at the front
            # closure. Interpolating back to index 0 would sample the rear.
            col = np.interp(theta % (2*np.pi), np.r_[self.axis, 2*np.pi],
                            np.arange(len(self.axis)+1))
            r = map_coordinates(self.sections, ((y-self.bottom)/self.step, col),
                                order=1, mode="grid-wrap") + .287 + offset
            return np.stack((r*np.sin(theta),y,r*np.cos(theta)),-1)

        a = angles(96)[:,None]
        b = angles(16)[None,:]
        q = (abs(np.cos(a))**3.4+abs(np.sin(a))**3.4)**(-1/3.4)
        u = -.112 + (.27+.052*np.cos(b))*q*np.cos(a)
        v = (.181+.052*np.cos(b))*q*np.sin(a)
        frame = loft(mount(u,v,.056+.107*np.sin(b)), loop=True)

        t = np.linspace(0,1,36)[:,None]
        u = -.448+.698*t+0*b
        v = .09*u+(.042+.025*t)*np.cos(b)
        h = .067 + .153*np.sin(b)+.023*bell((t-.13)/.14)
        pin = loft(mount(u,v,h))
        return {"Buckle": frame, "Pin": pin}

    def fastenings(self, tunic, cut):
        """Fit the cords and free strap end to the front of this particular cut."""
        # The front column is the centre of the slit. Ignore the return
        # rings inside the neck and interpolate along the shirt itself.
        slit = tunic.vertices[:-2:len(self.axis)][2:-2]
        neck = self.edges(cut)[1][0]
        parts = {}
        t = np.linspace(-1.,1.,28)[:,None]
        q = np.linspace(-1.,1.,13)[None,:]
        for i, mid in enumerate((.567,.902)):
            for j, side in enumerate((1,-1)):
                # Only one strand rises at each crossing. Both must touch
                # the shirt in the STL, including beneath the crossover.
                x = .174*t-.039*side*q
                y = neck-mid-.174*side*t-.039*q
                centre = np.interp(y,slit[:,1],slit[:,2])
                height = .133+.056*np.sqrt(1.-q*q)+.065*(i==j)*bell(t/.42)
                z = centre+height-.031*t**6
                face = np.stack((x,y,z),-1)
                # A buried flat back keeps the two rounded strands from
                # grazing one another at their crossing.
                back = np.stack((x,y,centre-.092),-1)
                parts[f"Lace {1+2*i+j}"] = loft(np.concatenate((face,back[:,::-1]),axis=1))
        if cut.belt:
            parts.update(self.hardware())
            parts["Strap end"] = self.strap_end(tunic)
        return parts

    def strap_end(self, tunic):
        """The end turns down from the keeper and lies over the hip folds."""
        px,py,pz = tunic.vertices.T
        front = (pz>.18) & (px> -1.58) & (px<-.24) & (py>0.) & (py<2.40)
        surface = LinearNDInterpolator(tunic.vertices[front,:2], pz[front])
        t = np.linspace(0,1,103)[:,None]
        s = np.linspace(-1.,1.,21)[None,:]
        x = -.701-.371*t-.059*np.sin(np.pi*t)+.176*s
        y = self.waist+.102-1.76*t+.15*abs(s)**1.6*t**5-.035*s
        contact = surface(x,y)
        face = gaussian_filter(contact, (2.46,3.), mode="nearest")
        # A shallow crown, burnished edges, two lines of saddle stitching.
        edge = bell((abs(s)-.724)/.121)
        leather = .125-.037*s**2-.039*smooth((abs(s)-.88)/.12)
        leather = leather + edge*(.032*stitches(12*t+.07*s)-.018)
        leather += .058*bell(s/.31)*bell((t-.88)/.035)
        leather += .076*smooth((.054-abs(t-.091))/.023)
        leather *= .47+.53*smooth(t/.043)
        outside = np.stack((x,y,np.maximum(face,contact-.026)+leather),-1)
        inside = np.stack((x,y,contact-.129),-1)
        # Close each end across the width. A single fan from the centre
        # cuts across the curved return at the pointed end.
        grid = np.concatenate((outside,inside[:,::-1]),axis=1)
        n = len(grid[0])
        m = loft(grid)
        a = np.arange(len(s[0])-1)
        caps = np.vstack((np.column_stack((a,a+1,n-2-a)),
                          np.column_stack((a,n-2-a,n-1-a))))
        faces = np.vstack((m.faces[:-2*n], caps, caps[:,::-1]+n*(len(grid)-1)))
        return Mesh(m.vertices[:-2], faces)

    def separate_belt(self, tunic):
        """Close the editable strap behind the front and fill in the shirt
        underneath. The print mesh shares the two boundaries instead.
        """
        grid = tunic.vertices[:-2].reshape(-1, len(self.axis), 3)
        start = 2+HEM_ROWS+SKIRT_ROWS  # two rings turn the hem inward
        stop = start+BELT_ROWS
        shirt = loft(np.concatenate((grid[:start], grid[stop:])))
        belt = grid[start:stop]
        lining = np.stack((grid[stop], grid[start-1]))*[.964,1.,.964]
        lining[:, :, 1] = belt[[-1,0],:,1]
        return shirt, loft(np.concatenate((belt,lining)), loop=True)

    def pieces(self, cut, *, split_belt=False):
        sleeve = self.sleeve(cut)
        parts = {"Tunic": self.tunic(cut), "Left sleeve": sleeve,
                 "Right sleeve": sleeve.scaled([-1,1,1])}
        parts.update(self.fastenings(parts["Tunic"],cut))
        if cut.belt and split_belt:
            parts["Tunic"], parts["Belt"] = self.separate_belt(parts["Tunic"])
        return parts

    def dressed(self, cut):
        """Keep this body intact for a refit. Fuse only the derived print mesh."""
        return self.combine(self.pieces(cut))

    def combine(self, garments):
        parts = [self.body, *self.eyes, *garments.values()]
        figure = md.Manifold.batch_boolean([solid(p) for p in parts], md.OpType.Add)
        # Close trapped pockets behind the eyes. All outer parts must connect.
        outer = [s for s in figure.decompose() if s.volume() > 0]
        if figure.status() != md.Error.NoError or len(outer) != 1 or outer[0].genus():
            raise ValueError("The garment needs one continuous exterior without holes.")
        # Only coalesce the shortest edges. Collapsing a longer edge where
        # the collar touches the neck can fold a neighbouring triangle over.
        mesh = compact(mesh_of(outer[0]), min_length=.00008)
        return retriangulate(mesh, min_cross=4.e-8)

    def millimetres(self, mesh, height=75.):
        """Use the donor's full height even for separate items in the studio."""
        if not np.isfinite(height) or height <= 0:
            raise ValueError("Figure height must be positive.")
        lo, hi = self.body.bounds
        return mesh.translated([0,-lo[1],0]).transform(po.MH_TO_Z_UP).scaled(height/(hi[1]-lo[1]))


def materials(fit, cut, name, vertices):
    """Return the cloth, binding, leather, brass and cord regions of each piece."""
    ids = np.zeros(len(vertices), dtype=int)
    if name == "Tunic":
        x, y, z = vertices.T
        a = np.arctan2(x, z)
        if cut.braid:
            # The loft closes with two return rings at each opening, then
            # appends two cap centres. Follow its rows even over the shoulder.
            rows = ids[:-2].reshape(-1, len(fit.axis))
            rows[:HEM_ROWS+2] = 1
            rows[-NECK_ROWS-1:] = 1
        if cut.belt:
            v = y-fit.belt_line(a)
            ids[abs(v) <= BELT_HALF+1.e-6] = 2
            ids[mounting_plate(a*BUCKLE_SCALE, v) > .042] = 3
    elif name == "Belt":
        x, y, z = vertices.T
        a = np.arctan2(x, z)
        ids.fill(2)
        ids[mounting_plate(a*BUCKLE_SCALE, y-fit.belt_line(a)) > .042] = 3
    elif name in ("Pin", "Buckle"):
        ids.fill(3)
    elif name == "Strap end":
        ids.fill(2)
    elif name.startswith("Lace "):
        ids.fill(4)
    elif cut.braid:
        # Measure along the same shoulder-to-elbow line as the sleeve loft.
        shoulder = fit.joints["l-shoulder"]
        arm = fit.joints["l-elbow"]-shoulder
        mirrored = vertices.copy()
        mirrored[:, 0] = abs(mirrored[:, 0])
        length = np.linalg.norm(arm)
        cuff = length*(.37+.41*cut.sleeve)-(mirrored-shoulder) @ (arm/length)
        ids[cuff < CUFF_WIDTH] = 1
    return ids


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", choices=BUILDS, default="Broad")
    parser.add_argument("--cut", choices=CUTS, default="Travel")
    parser.add_argument("--height", type=float, default=75., help="Standing height in millimetres")
    for key in ("length", "ease", "folds", "sleeve", "neck", "weave"):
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
