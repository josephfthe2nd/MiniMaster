# Four species studies

These static busts share one adult MakeHuman shoulder reference. The reptilian,
aquatic and lynx studies reshape the same face. The dragon has a new skull and
neck. The character builder, saved documents and existing scatter items are unchanged.

![The four studies rendered in neutral clay.](images/species_busts.jpg)

## Revisiting the three humanoids

The **reptilian** study had four straight spurs and a human ear in the space between
them. A low cheek shield now occupies that space. The three remaining ridges curve
back from the brow and jaw. The muzzle projects farther, the throat bands are shallow
and the scales get smaller where the neck meets the shoulders.

On the **aquatic** study the fin rays used to stop in a straight line on the face.
They now sweep out from behind the cheek scales. The membrane thickens near their
roots and its two sides carry the same ribs. Three curved folds run back from the
throat. The rows over the collarbones are finer and fade out before the folds.

The **lynx** had a projecting upper lip with very little jaw under it. The new lower
jaw supports a pair of rounded whisker pads. The ruff has shorter locks high on the
cheeks and longer ones that turn down under the jaw. The ear rims curl inward. The
neck fur still has more regular spacing than the fur in the portrait reference.

![Earlier and revised profiles from matching cameras.](images/species_revisions.jpg)

![The human reference and the three revised faces.](images/species_faces.jpg)

## Building the dragon

The dragon starts at the shoulder blades. `tools/dragon_head.py` takes horizontal
sections through the reference bust and builds the throat, jaws, eye sockets, swept
horns and their bases in a shared volume. The brow continues into each horn. The
ridges get smaller towards the tips. The scales around the eyes and nostrils give
way to smooth rims. Broader shields turn down the front of the throat.

The first profile had an upturned mouth and a gap behind each eye. The revised jaw
is deeper at the hinge and the lids wrap around the outer corners of the eyes.
Backing the teeth with the jaw closed four small passages while keeping the line
of the mouth visible.

![The dragon from the front, in three-quarter view and from the rear.](images/species_dragon.jpg)

The [reference catalogue](appendage_references.md#species-studies-14) records the
sources. The Canada lynx portrait guided the muzzle and ruff. The monitor and Nile
crocodile photographs informed the jaw, eye position and change in scale size. The
curvature and growth rings of the horns draw on the ibex photographs, including
`horn/A03`. The dragon's proportions and the combination of those forms are original
design choices.

### Seating the eyes

The previous eye was part of the same solid as the face, but its inner corner
projected beyond the cheek. The rim cast a crescent of shadow underneath it.
The brow and cheek now form the two lids. They meet at the corners of a tapered
opening, with a curved eye surface and a vertical slit behind them.

![The previous and revised sockets under the same lights.](images/species_dragon_eyes.jpg)

In the section just beside the pupil, the eye was almost level with the upper lid.
At display size it now sits 0.7 mm behind the upper lid and 0.6 mm behind the lower
one. These are distances along the outward axis of the socket. The regression
test in `tests/test_dragon_eye.py` checks both sides on the reopened STL.

![Matching sections through the exported meshes.](images/species_eye_section.png)

Changing the eye surface also changes the number of vertices available for
sampling scales. To preserve the rest of the sculpt, `tools/dragon_scales.csv`
records the original 596 scale centres on one half of the head and shoulders,
including the midline. The builder reflects the centres off the midline to
cover the other side. The reptilian study still places its scales procedurally.

### Adjusting the dragon's surface

The earlier brow and cheek scales blended into one another. In the revised
sculpt, each plate has a narrow bevel at its boundary. A raised centre line
continues down the snout, and the lower jaw has a row of shields below the
teeth. The shoulders have pointed overlapping tips. The throat has broad
bands with a narrower lip. The horn grooves follow the bend of each horn.

![Before and after in matching clay, with the same cameras and lighting.](images/species_dragon_relief.jpg)

The three controls run from 0 to 1. Each starts at 1. Zero removes the extra
relief on that layer. The underlying horns, teeth and recessed eyes remain.
In the Blender study, select the dragon and open **Object Data Properties**
and **Shape Keys**. The STL contains the full relief as a single solid.

| Blender shape key | Study option | What changes |
| --- | --- | --- |
| Face and neck scales | `--dragon-scales` | The scale bevels, bridge, nostril rims and lower jaw shields. |
| Throat and shoulder plates | `--dragon-plates` | The overlapping shoulder scales and throat bands. |
| Horn and spur grooves | `--dragon-horns` | The growth rings and lengthwise ridges on the horns and cheek spurs. |

The numbers below each render follow the order in the table.

![Low, intermediate and full relief with the same bust and camera.](images/species_dragon_controls.jpg)

`tools/scale_relief.py` samples each layer at the ends and midpoint of each
mesh edge. When the straight edge would miss a detail by more than 0.0135 mm
at display size, both triangles sharing that edge split at the midpoint.
The split decisions use all three layers at full strength, so moving a slider
keeps the same vertex indices. Relief fades in tight creases where raising the
surface could make adjacent scales cross.

## Rebuilding the comparison

The study uses the usual MakeHuman assets. SciPy supplies the scale search and
distance transforms. Manifold3d joins the outer forms and checks the exported solids.
Run the asset fetch only if the assets are missing.

```sh
python -m pip install -e . scipy manifold3d==3.5.1
python tools/fetch_makehuman_assets.py
python tools/species_study.py out/species
python tools/species_study.py out/intermediate dragon --dragon-scales .62 --dragon-plates .54 --dragon-horns .80
```

Optional names after the output folder select individual studies. They are
`human`, `reptile`, `aquatic`, `mammal` and `dragon`. Each produces a binary STL in
millimetres and a three-view PNG rendered from the reopened file. The pictures on
this page are Blender 4.4 renders of the STLs in one clay material. All the relief
is geometry.

## Print checks

Each revised bust exported as one closed shell with no through holes. The Blender
audit found no boundary edges, nonmanifold edges, inconsistent winding or degenerate
faces. A separate check found no intersections between nonadjacent triangles.
The three humanoid busts are 57.14 mm wide. The dragon is 56.13 mm wide at
full relief. All eight combinations of the three controls at their endpoints
and two intermediate combinations passed the intersection check.

The last two columns estimate the fraction of the surface thinner than 0.3 mm.
For each file, 30,000 inward rays started at triangle centres sampled in proportion
to area. The last column rescales those distances to the size of a head and
shoulders on a 32 mm human.

| Study | Height | Triangles | At display size | On a 32 mm human |
| --- | ---: | ---: | ---: | ---: |
| Human reference | 39.17 mm | 141,270 | 0.18% | 3.88% |
| Reptilian | 41.18 mm | 701,840 | 0.53% | 8.72% |
| Aquatic | 45.16 mm | 707,206 | 0.73% | 13.12% |
| Lynx | 44.27 mm | 714,224 | 2.05% | 12.97% |
| Dragon | 49.79 mm | 621,822 | 0.23% | 4.55% |

All four have some samples below 0.2 mm even at display size. The revised dragon
had 19, including 13 on the shoulders. The previous dragon had three. Reducing
the height of the shoulder edges brought this down from 87 in the sharpest trial.
This check estimates local thickness and
does not establish how well shallow relief will resolve. No physical print was made.
A miniature version would need coarser scales, thicker fin edges and fewer exposed
fur tips. The studies use one donor and one pose. Other proportions and moving
poses remain untested.
