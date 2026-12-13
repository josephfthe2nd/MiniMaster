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
The five sliders change the hem length, sleeve length, neckline depth, ease
and strength of the folds. **Loose** removes the belt and releases the
gathers at the waist. **Plain** keeps a simple rolled edge. The Pine and Wine
previews colour the fabric so any skin poking through is easier to see.
**Detail** brings the neckline and buckle close to the camera. **Clay**
shows the fused surface. **Export STL** writes the dressed figure at
75 mm, without colour or a base. The window does not save a recipe on exit.

![The four variations rendered from the reopened STLs.](images/clothes_fits.jpg)

The command line also accepts a height in millimetres. Each of the five
sliders ranges from 0 to 1. To reproduce the comparison, run these commands.

```sh
python tools/clothes_study.py out/travel.stl
python tools/clothes_study.py out/long.stl --build Slender --cut Long
python tools/clothes_study.py out/short.stl --build Stocky --cut Short
python tools/clothes_study.py out/loose.stl --length .91 --sleeve .58 --neck .23 --ease .72 --no-belt --no-braid
```

## How it fits

The [reference photographs](appendage_references.md#clothing-study-5) show the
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

The belt occupies a strip of the tunic surface. Sharing the edge vertices
removed slivers where the first separate belt crossed the folds. The trim,
laces and buckle are raised geometry. The laces cross in alternating
directions. The strap passes through a keeper and ends beyond the punched
holes. The garment has solid backing and
turned edges at the openings. The Blender study keeps the body, tunic and
sleeves editable as separate volumes. The STL exporter joins them and checks
the result after reading it back.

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
| Travel | 301,366 | 23 | 96 |
| Long | 297,738 | 11 | 60 |
| Short | 306,776 | 19 | 101 |
| Loose | 266,792 | 13 | 68 |

Each column counts inward rays from the same 30,000 area-weighted samples
on the whole 75 mm figure. The rays estimate local thickness and include
the face, fingers and edges of folds. They do not establish the strength
of the fabric edges or the smallest printable detail. No physical print
was made.
