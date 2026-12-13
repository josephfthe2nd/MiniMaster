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
**Clay** shows the fused surface. **Export STL** writes the dressed figure at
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

The [two references](appendage_references.md#clothing-study-2) show the
outline of a tunic and how a sculptor groups folds around a support. The
lacing, buckle and chevron trim are original design choices.

The fitter measures the morphed body between the pelvis and neck. Horizontal
sections of the torso and thighs give the cloth room to span the space
between the legs. The first hem followed the thighs too closely. The revised
cut hangs from the widest part of the hip and flares towards the hem.
The sleeve sections run perpendicular to the shoulder-to-elbow line. Adding
height over the shoulder closed gaps that radial expansion alone missed.

![The Travel tunic from three angles.](images/clothes_tunic.jpg)

The belt occupies a strip of the tunic surface. Sharing the edge vertices
removed slivers where the first separate belt crossed the folds. The trim,
laces and buckle are raised geometry. The garment has solid backing and
turned edges at the openings. The Blender study keeps the body, tunic and
sleeves editable as separate volumes. The STL exporter joins them and checks
the result after reading it back.

## Limits and checks

The folds are sculpted from the cut and the positions of the supports. This
study does not simulate moving fabric, fit other poses or provide openings
for wings and tails. The three builds share the same fold pattern.

All four examples reopened with one outward, watertight exterior. Blender
found no degenerate faces or intersections between nonadjacent triangles.
Subtracting the tightest test garment from each body left five exposed
regions, the head and four limbs. This checks for isolated patches of skin
showing through the cloth.

| Example | Triangles | Samples below 0.2 mm | Samples below 0.3 mm |
| --- | ---: | ---: | ---: |
| Travel | 285,840 | 20 | 106 |
| Long | 282,430 | 8 | 46 |
| Short | 290,990 | 19 | 76 |
| Loose | 254,548 | 15 | 88 |

Each column counts inward rays from the same 30,000 area-weighted samples
on the whole 75 mm figure. The rays estimate local thickness and include
the face, fingers and edges of folds. They do not establish the strength
of the fabric edges or the smallest printable detail. No physical print
was made.
