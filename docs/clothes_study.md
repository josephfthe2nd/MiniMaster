# A fitted tunic

This standalone study fits one garment to three adult bodies in the standing
pose. The character builder and saved characters are unchanged. The four
examples show Travel on Broad, Long on Slender, Short on Stocky and a loose
variation on Broad.

![Four dressed figures with the last facing away.](images/clothes_lineup.jpg)

## Try the cut

Use the same environment and MakeHuman assets as the [species study](species_study.md).
The window needs Tkinter. With the dependencies installed, run
`python tools/clothes_studio.py` from the repository root.

![The tunic controls in the studio.](images/clothes_studio.png)

Choose **Travel**, **Long** or **Short**. Switching the body keeps the cut.
The six sliders change the hem length, sleeve length, neckline depth, ease,
strength of the folds and depth of the weave. **Loose** removes the belt and releases the
gathers at the waist. **Plain** keeps a simple rolled edge. The Pine and Wine
previews colour the fabric so any skin poking through is easier to see.
**Detail** brings the neckline and buckle close to the camera. **Clay**
shows the fused surface. **Export STL** writes the dressed figure at
75 mm, without colour or a base. The window does not save a recipe on exit.

![The four variations rendered from the reopened STLs.](images/clothes_fits.jpg)

The command line also accepts a height in millimetres. Each of the six
sliders ranges from 0 to 1. To reproduce the comparison, run these commands.

```sh
python tools/clothes_study.py out/travel.stl
python tools/clothes_study.py out/long.stl --build Slender --cut Long
python tools/clothes_study.py out/short.stl --build Stocky --cut Short
python tools/clothes_study.py out/loose.stl --length .91 --sleeve .58 --neck .23 --ease .72 --no-belt --no-braid
```

## Separating cloth, leather and metal

![The earlier clay surface, the new clay export and the separate materials under the same lights.](images/clothes_layers.jpg)

**Weave** controls shallow relief on the cloth and sleeves. At zero the
panels are smooth and the stitching, binding and fastenings remain. The
default is 0.82. Try `python tools/clothes_study.py out/smooth.stl --weave 0`
to compare the two STLs. Both use the same grid for the cloth.

The first trial produced long horizontal ridges. The revised thread
crossings are staggered, and the weave stops before the binding and
placket. A recessed line separates the turned trim from the cloth.
The belt carries two lines of short stitches along smoother leather.
The Blender materials add finer surface grain and a metallic reflection
on the buckle. The clay renders show what survives export to STL.

## How it fits

The [reference photographs](appendage_references.md#clothing-study-8) show the
outline of a tunic, how sculptors grouped folds around supports and how the
tongue of a buckle sits over its frame. The lacing and chevron trim are
original design choices.

The fitter measures the morphed body between the pelvis and neck. Horizontal
sections of the torso and thighs give the cloth room to span the space
between the legs. The first hem followed the thighs too closely. The revised
cut hangs from the widest part of the hip and flares towards the hem.
The sleeve sections run perpendicular to the shoulder-to-elbow line. Adding
height over the shoulder closed gaps that radial expansion alone missed.

![The Travel tunic before and after adjusting the drape, sleeves and fittings.](images/clothes_revision.jpg)

In the first cut, equal angles around the spine crowded the folds together
at the back. The fitter now measures distance around the hips and chest.
Each hanging fold has a broad roll, a narrower crease and a path that
shifts as it descends. The shirt gathers above the belt. Releasing the
belt softens those gathers. The sleeves narrow towards the cuff, with
shorter creases under the arms and a seam over each shoulder.

![The revised Travel tunic from three angles.](images/clothes_tunic.jpg)

Each lace is a separate cord. Its rounded face passes over one strand
and the next crossing reverses the order. The buried backs keep the
cords attached to the placket on the printed figure. The buckle frame
and pin curve around the waist. The strap end follows the surface of
the skirt beneath it, with a raised keeper and a stitched edge.

The Blender file separates the body, tunic, sleeves, cords, belt, strap
end, frame and pin. The belt has a closed back and the tunic continues
underneath it. For printing, the belt shares its two boundary rings
with the tunic. This avoids nearly parallel faces inside the waist.
The remaining volumes are joined and the saved STL is checked again.

## Limits and checks

The folds are sculpted from the cut and the positions of the supports. This
study does not simulate moving fabric, fit other poses or provide openings
for wings and tails. The three builds use the same fold paths scaled
to the measured surface of each body.

All four examples reopened with one outward, watertight exterior. Blender
found no degenerate faces or intersections between nonadjacent triangles.
The intersection check also passed for all three cuts on each build,
and for a tight and a loose combination of slider settings on each build.
Subtracting the tightest test garment from each body left five exposed
regions, the head and four limbs. This checks for isolated patches of skin
showing through the cloth.

| Example | Triangles | Samples below 0.2 mm | Samples below 0.3 mm |
| --- | ---: | ---: | ---: |
| Travel | 506,666 | 35 | 111 |
| Long | 498,374 | 25 | 82 |
| Short | 516,388 | 24 | 94 |
| Loose | 476,912 | 22 | 83 |

Each column counts inward rays from the same 30,000 area-weighted samples
on the whole 75 mm figure. The rays estimate local thickness and include
the face, fingers and edges of folds. They do not establish the strength
of the fabric edges or the smallest printable detail. No physical print
was made. The previous Travel model had 301,366 triangles and 23 samples
below 0.2 mm. The added detail increases both the mesh cost and the risk
of fragile features. The weave is exaggerated for visibility at display
size and may disappear at miniature scale.
