"""Compare the earlier relief wing with revised flight feathers and coverts.

    python -m pip install manifold3d==3.5.1 "Pillow>=10.1"
    python tools/wing_plumage_study.py out/plumage.png --check

Both wings use the seated shoulder and rounded elbow on one reference figure.
The optional check samples each exposed wing triangle after union with the body.
"""

import argparse
from pathlib import Path

import manifold3d as md
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from relief_wing_study import ReliefWing, figure, rail, smooth
from wing_shoulder_study import ShoulderPivotRig, solid
from wing_view import WING_TO_WORLD
from minimaster.character import portrait, shading
from minimaster.core.math3d import rot_y, transform_points
from minimaster.core.mesh import Mesh


# The span runs from the back to the hand. The first eight flight feathers form
# the inner fan. The last seven carry progressively deeper slots.
FRONT = [(0, -.85, .84), (.12, -.10, -.35), (.30, 2.10, .03),
         (.49, 4.68, .13), (.65, 6.62, -.17), (.84, 7.90, -.06), (1, 8.78, -.19)]
TRAIL = [(0, -.98, 1.40), (.10, -.85, 3.13), (.25, .88, 4.62),
         (.40, 4.02, 5.11), (.51, 6.69, 4.74), (.595, 8.63, 5.03),
         (.71, 10.46, 4.94), (.80, 12.25, 4.51), (.90, 13.17, 2.94),
         (.95, 12.92, 1.53), (1, 12.01, .49)]
CROWN = [(0, -.62, -.06), (.14, -.31, .20), (.35, .40, .65),
         (.56, 1.07, 1.13), (.71, 1.64, 1.14), (.88, 2.10, .48), (1, 2.30, -1.46)]
HEM = [(0, -.93, -.64), (.12, -.81, -1.86), (.27, -.79, -3.53),
       (.42, -.58, -4.86), (.59, -.22, -5.90), (.73, .26, -6.18),
       (.84, .68, -6.10), (.94, 1.34, -5.18), (1, 1.96, -3.83)]


def roll(distance):
    """A quarter ellipse, from the edge of the skin to the full section."""
    return np.sqrt(1 - np.clip(1 - distance, 0, 1) ** 2)


# Each row has a count, a reach along the chord, a scallop depth and a stagger.
COVERTS = [(18, .176, .075, .31), (14, .312, .119, .88), (11, .512, .171, .21)]
ROW_TIPS = (.155, .32, .54)
FLIGHTS = 15


def covert_grid(span, grid, fold):
    """Reserve the same mesh edges for each tier of covert tips through the fold."""
    hand = smooth((span - .44) / .39)
    reach = (1 - fold) * (1 - .32 * hand) + fold * (.73 - .095 * np.sin(2.59 * np.pi * span))
    scapulars = .062 * np.exp(-((span - .24) / .09) ** 2)
    cuts, domes = [], []
    for count, base, depth, offset in COVERTS:
        phase = span * count + offset + .16 * np.sin(span * 11 + offset * 6)
        single = abs((phase % 1) - .5) * 2
        pair = abs(((phase / 2) % 1) - .5) * 2
        side = (1 - fold) * single + fold * pair
        arc = 1 - .75 * side ** 2.5
        scallop = depth * (1 - arc) * (1 - .30 * fold)
        cut = (base - scallop) * reach + .024 * np.sin(2.41 * phase + 2 * offset) * (1 - .50 * fold)
        cut += scapulars * base / .54
        if cuts:
            cut = np.maximum(cut, cuts[-1] + .074)
        cuts.append(cut)
        domes.append(arc)

    # Interpolate between the three tips and return to uniform chords near
    # the free ends. The minimum gap above keeps the rows in order.
    keys = [0, *ROW_TIPS, .82, 1]
    values = [0, *cuts, .82, 1]
    chord = np.zeros_like(grid)
    for left, right, lo, hi in zip(keys, keys[1:], values, values[1:]):
        chord += (hi - lo) * np.clip((grid - left) / (right - left), 0, 1)
    return chord, domes


def flight_relief(u, t, fold):
    """The narrow advancing vane sits above the edge of the next feather."""
    phase = np.round(FLIGHTS * u, 8)  # keep shared edges on integer boundaries
    vane = phase % 1
    shaft = np.exp(-((vane - .64) / .057) ** 2)
    seam = np.exp(-(np.minimum(vane, 1 - vane) / .086) ** 2)
    lift = .08 * (.37 * np.sin(np.pi * vane) + .63 * (1 - vane))
    spread = lift + .068 * shaft - .072 * seam
    # Occasional splits run obliquely from the edge toward the shaft.
    splits = np.zeros_like(spread)
    for feather, start in [(3, .76), (5, .67), (7, .80), (10, .72), (12, .64)]:
        flank = phase - feather
        cut = t - start - .46 * (.3 - flank)
        splits += np.exp(-(cut / .017) ** 2) * smooth((.46 - flank) / .27) * smooth(flank / .09)
    spread -= .020 * splits
    # As the fan closes, every other seam disappears under its neighbour.
    pair = (phase / 2) % 1
    folded = .038 * np.sin(np.pi * pair) - .022 * np.exp(-(np.minimum(pair, 1 - pair) / .066) ** 2)
    folded += .016 * np.exp(-((pair - .60) / .066) ** 2)
    return ((1 - fold) * spread + fold * folded) * smooth((1 - t) / .105)


def bow(u, chord, fold):
    """Curve the vane, shaft and outline together."""
    arc = np.sin(np.pi * chord) * smooth(u / .19) * smooth((1 - u) / .145)
    sweep = .22 * np.sin(np.pi * u) + .24 * smooth((u - .56) / .22)
    curve = np.stack((.92 * arc * sweep, -.44 * arc * smooth((u - .46) / .4)), axis=2)
    outside = .085 * np.sin(np.pi * chord) * smooth((u - .81) / .19)
    closed = np.stack((.195 * arc + outside, -.06 * arc), axis=2)
    return curve * (1 - fold) + closed * fold


def section(u, t, closed):
    """Profile from the rounded arm to the free edge, at one endpoint of the fold."""
    leading, trailing = (CROWN, HEM) if closed else (FRONT, TRAIL)
    front, rear = [rail(points, u[:, 0]) for points in (leading, trailing)]
    phase = FLIGHTS * u
    hand = smooth((u - .47) / .30)
    if closed:
        edge = abs((phase / 2) % 1 - .5) * 2
        slot = .019 * edge ** 2.8
    else:
        vane = phase % 1
        edge = abs(vane - .5) * 2
        slot = .050 * edge ** 2.8 + .382 * hand * edge ** 1.76
        # Vary the length and cant of adjoining primaries within the fan.
        # Each adjustment dies at the shared boundary of the two vanes.
        slot *= 1 + .13 * (vane - .5) * np.sin(np.pi * vane)
        individual = np.array([0, .009, -.014, .016, .005, -.013, .023, -.016,
                               .025, -.017, .030, .005, -.022, .019, .036])
        station = np.minimum(phase.astype(int), FLIGHTS - 1)
        slot += individual[station] * np.sin(np.pi * vane) ** 2
    along = t - slot * np.maximum(0, (t - .29) / .71) ** 1.25
    lip = roll((1 - u) / .152)
    outline = lip * roll(t / .083) * roll((1 - t) / .048)
    if closed:
        belly = .82 * smooth(u / .39) * (1 - smooth((u - .57) / .49))
        elbow = np.exp(-((u - .366) / .24) ** 2 - ((t - .63) / .34) ** 2)
        depth = .52 - 1.02 * smooth(u / .38) - .11 * np.sin(np.pi * t) + .17 * t - .05 * elbow
        # Bury the inner corner beneath the shoulder before the lower edge
        # rolls out over the elbow.
        depth -= .52 * smooth((t - .37) / .5) * smooth(u / .21) * (1 - smooth((u - .10) / .34))
        depth += .14 * (1 - smooth(u / .125))
        depth += .29 * smooth((u - .69) / .31) * (1 - .56 * t)
        depth -= .07 * smooth((t - .75) / .18) * smooth((u - .46) / .34)
        inner = .30 * np.exp(-((u - .20) / .16) ** 2) * smooth((t - .44) / .35)
        thick = .226 + inner + outline * (belly * (1 - t) ** 1.2 + .39 * elbow + .145)
        camber = .18 * lip * np.sin(np.pi * t)
        # The folded outline was drawn across and down the back. Align the
        # primaries in the shared plane before the shoulder turns the fan.
        turn = rot_y(50)[np.ix_([0, 2], [0, 2])]
        front = (front * [1, -1]) @ turn.T
        rear = (rear * [1, -1]) @ turn.T
    else:
        x = front[:, 0:1] + (rear[:, 0:1] - front[:, 0:1]) * along
        depth = .0069 * np.maximum(0, x) ** 2 - .32 * hand * np.sin(np.pi * along) * along
        camber = (.34 - .25 * u) * np.sin(np.pi * along)
        shoulder = np.exp(-((u - .164) / .134) ** 2 - ((t - .20) / .31) ** 2)
        depth -= .23 * shoulder
        thick = .202 + (1.03 * (1 - .82 * hand) * np.exp(-2.8 * t) * (1 - t) + .49 * shoulder) * outline
    dorsal = depth - camber - .5 * thick
    ventral = depth - camber + .5 * thick
    return front[:, None], rear[:, None], along[:, :, None], np.stack((dorsal, ventral))


class Plumage:
    """A single grid follows the flight feather seams and three rows of covert tips."""
    shape = (FLIGHTS * 14 + 1, 93)

    @staticmethod
    def surface(u, grid, fold):
        t, domes = covert_grid(u[:, :1], grid, fold)
        spread = section(u, t, False)
        folded = section(u, t, True)
        front, rear, along, depths = ((1 - fold) * a + fold * b for a, b in zip(spread, folded))
        xy = front + (rear - front) * along + bow(u, along[:, :, 0], fold)

        height = flight_relief(u, t, fold)
        for i in reversed(range(len(ROW_TIPS))):
            edge = grid - ROW_TIPS[i]
            cap = smooth(.56 - edge / .033)
            dome = domes[i]
            ridge = np.exp(-((dome - .987) / .056) ** 2)
            covert = (.18 - .055 * i) + (.055 + .014 * i) * dome
            covert = covert + .022 * ridge * smooth((edge + .105) / .06) * smooth(-edge / .053)
            height = height * (1 - cap) + cap * covert
            height -= .044 * np.exp(-((edge - .013) / .019) ** 2)
        fade = .66 + .34 * smooth((1 - u) / .28)
        height *= smooth(u / .15) * roll((1 - u) / .093) * smooth(t / .102) * roll((1 - t) / .05) * fade
        height *= 1 - .28 * fold
        depths[0] -= height
        depths[1] += .53 * height
        # Envelope the last digit on the underside and broaden the attachment
        # over the deltoid during the turn.
        depths[1] += .44 * fold ** 3 * np.exp(-((u - .51) / .152) ** 2 - ((t - .39) / .19) ** 2)
        bed = smooth((.34 - u) / .24) * roll(t / .10) * roll((1 - t) / .32)
        depths[1] += .46 * bed * (4 * fold * (1 - fold))
        return xy, depths, t

    @staticmethod
    def rim(u, t, fold):
        """Ease the wrist displacement away from the outside of the folded shield."""
        wrist = (1 - smooth((u - .64) / .36)) * roll(t / .14) * smooth((1 - t) / .45)
        return 1 - fold * (1 - wrist)


def thin_area(mesh, body):
    """Area fractions on the exposed wing, using one inward ray per triangle."""
    wing = solid(mesh).as_original()
    combined = wing + solid(body).as_original()
    skin = combined.to_mesh64()
    # A union retains the source of each face. Only probe the wing triangles
    # that survive the join, but count the body behind them as solid material.
    faces = []
    for i, source in enumerate(skin.run_original_id):
        if source == wing.original_id():
            start, end = skin.run_index[i:i + 2]
            faces.append(skin.tri_verts[start // 3:end // 3])
    if not faces or combined.status() != md.Error.NoError:
        raise ValueError("The body union lost the wing surface")
    exposed = Mesh(skin.vert_properties[:, :3], np.concatenate(faces))
    areas = np.linalg.norm(exposed.face_normals(normalized=False), axis=1)
    scale = 32 / 17.5
    thin = np.zeros(2)
    for centre, normal, area in zip(exposed.triangles().mean(axis=1), exposed.face_normals(), areas):
        hits = combined.ray_cast(centre - 1e-6 * normal, centre - .30 / scale * normal)
        if hits:
            distance = np.linalg.norm(hits[0].position - centre) * scale
            thin[0] += area * (distance < .20)
            thin[1] += area
    return thin / areas.sum()


def render(meshes, centre, radius, azimuth, elevation, size):
    clay = shading.Material(base_color="#a3a09b", roughness=.8, specular=.22)
    lights = shading.LightRig(key=shading.Light((-.73, .56, .42), "#fff6ef", 1.8),
                              fill=shading.Light((.7, .08, .6), "#e1eafa", .31))
    image = portrait.render_portrait([portrait.Shell(m, clay) for m in meshes], size=size,
                                     azimuth=azimuth, elevation=elevation, fit=(centre, radius),
                                     rig=lights, exposure=1, cache=False)
    return Image.fromarray(image[:, :, :3])


def compare(out, check):
    placed, body_at = figure()
    rig = placed.rig.rig
    placed.rig.rig = ShoulderPivotRig(rig.skeleton, rig.pieces)
    wings = [ReliefWing(placed, round_elbow=True, plumage=profile) for profile in (None, Plumage)]
    sheet = Image.new("RGB", (1500, 1080), "#f4f1eb")
    draw = ImageDraw.Draw(sheet)

    def label(x, y, text, size):
        draw.text((x, y), text, fill="#26363c", font=ImageFont.load_default(size=size))

    label(24, 16, "Feather groups through the fold", 34)
    label(24, 65, "Both versions use the seated shoulder and rounded elbow on the same reference figure.", 20)
    for column, name in enumerate(("Earlier relief", "Revised plumage")):
        x = 24 + column * 732
        label(x, 116, name, 25)
        plan = wings[column].rest.transform(WING_TO_WORLD)
        sheet.paste(render([plan], [5.8, 1.95, -.18], 3.72, 0, 84, (720, 338)), (x, 155))

    xf = portrait.MH_TO_Z_UP
    if check:
        print("fold   version    triangles    under 0.2 mm   under 0.3 mm")
    for fold in ([0., .5, 1.] if check else [.5, 1.]):
        body, _ = body_at(fold)
        for col, wing in enumerate(wings):
            part = (wing.rest if fold == 0 else wing.pose(fold)).transform(xf @ placed.matrix)
            if check:
                low, fragile = thin_area(part, body)
                version = "revised" if col else "earlier"
                print(f"{fold:.1f}    {version:9}  {len(part.faces):7}      {low:8.2%}      {fragile:8.2%}")
            x = 24 + col * 732
            if fold == .5:
                label(x, 508, "Half folded", 21)
                shot = render([body, part], transform_points(xf, [4.65, 5.6, -1.4]), 7.6, 171, 8, (442, 493))
                sheet.paste(shot, (x, 545))
            elif fold == 1:
                label(x + 450, 508, "Folded", 21)
                shot = render([body, part], transform_points(xf, [1.48, 3.73, -.85]), 4.2, 175, 8, (270, 493))
                sheet.paste(shot, (x + 450, 545))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    compare(args.out, args.check)
