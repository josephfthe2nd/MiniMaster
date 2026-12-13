# Three species studies on the same bust

These are static display busts. They start with the same adult MakeHuman mesh, pose
and shoulder cut. The character builder, saved documents and existing scatter items
are unchanged.

![The reptilian, aquatic and lynx busts under the same light.](images/species_busts.jpg)

## What changes under the skin

The reptilian study broadens the jaw and lifts the brow before the scales grow. A
few landmarks set the plates along the eyebrow and cheekbone. A mirrored field of
smaller cells fills the gaps on the skull, neck and shoulders. The first pass looked
like paving stones. Lowering the relief, varying the spacing and letting the plates
give way to curved bands under the chin brought back the underlying muscles.

The aquatic study narrows the jaw and lifts the outer corners of the eyes. The
exposed edge of each scale arcs over the gap in the row below. The rows follow the
collarbones and fade out at the gills. In the first render the fin rays stopped
abruptly on the cheek. The revised fan cups the side of the face and thickens at the
root. The rays and membrane share the same two-sided sheet.

The lynx study brings the muzzle forward and fills out the whisker pads. The first
ruff had uniform tufts and the chest showed a repeating chevron. Short strokes now
run out from the muzzle, longer locks turn down past the jaw and the coat changes
direction over the shoulders. The ears and their tapered tips are continuous. The
ruff still reads as large sculpted clumps in profile.

![The human reference and the three changes to its face and neck.](images/species_faces.jpg)

The [reference catalogue](appendage_references.md#species-studies-9) lists the
photographs used for the cheek plates, scales, fin rays, muzzle, ear cups and ruff.
The proportions and the placement of these features on a human are design choices.

## Rebuilding the comparison

The study uses the usual MakeHuman assets. SciPy is used for the scale centres, and
manifold3d joins the outer forms. Both dependencies are local to this study. Run
the asset fetch only if those assets are missing.

```sh
python -m pip install -e . scipy manifold3d==3.5.1
python tools/fetch_makehuman_assets.py
python tools/species_study.py out/species
```

Optional names after the output folder select individual studies. They are
`human`, `reptile`, `aquatic` and `mammal`. Each produces a binary STL in
millimetres and a three-view PNG rendered from the reopened file. The comparison
images here are Blender 4.4 renders of the same STLs in one clay material. The scales
and fur relief are part of the surface.

## Print checks

Each study exported as one closed shell. The Blender audit found no boundary or
nonmanifold edges, inconsistent winding, degenerate faces or intersections between
nonadjacent triangles. Each bust is 57.14 mm wide at the shoulders.

The last two columns estimate the fraction of the surface thinner than 0.3 mm.
For each file, 30,000 inward rays started at triangle centres sampled in proportion
to area. The last column rescales those distances to the size of the head and
shoulders on a 32 mm human.

| Study | Height | Triangles | At display size | On a 32 mm human |
| --- | ---: | ---: | ---: | ---: |
| Human reference | 39.17 mm | 141,270 | 0.18% | 3.88% |
| Reptilian | 40.79 mm | 721,710 | 0.58% | 8.59% |
| Aquatic | 44.56 mm | 711,888 | 0.64% | 12.23% |
| Lynx | 45.04 mm | 713,304 | 1.44% | 12.80% |

All three have some samples below 0.2 mm even at display size. The check estimates
local thickness and does not tell us how well shallow relief will resolve. No
physical print was made. A miniature version would need coarser scales, thicker
fin edges and fewer exposed fur tips. The masks and facial landmarks fit this one
donor. Other proportions and moving poses remain untested.
