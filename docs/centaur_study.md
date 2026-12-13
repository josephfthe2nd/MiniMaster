# A standing centaur

This study asks whether a human torso can grow out of a horse's shoulders. It uses one
adult figure in a quiet stance. The [character creator](character_creator.md)
now offers this form with shared face controls. The extra leg preset is unchanged.

![Three views of the same standing centaur in neutral clay.](images/centaur_views.jpg)

## Where the two bodies meet

The waist sits just ahead of the horse's shoulder blades. The line of the back turns
down into the withers. At the front, two oblique masses carry the sides of the abdomen
into the shoulders. The breast widens beneath them and divides over the sternum.

The first side view had a smooth back, but the front looked like a column and the
end of the rib cage poked through the chest. Moving that end inward made room for the
pectorals. The two surfaces now share the same cross sections through the waist.
The union is projected back onto those sections to remove the thin ledge that was
visible above the shoulders. The slope is easiest to see in the rear view.

That projection also flattened the abdomen. The front is now shaped after the join,
so the muscle contours can cross it. The paired abdominal muscles narrow below the
navel. The obliques curve inward and the horse's pectorals spread out towards the
forelegs. The first trial left a hard V between the two bodies. Softening the lower
edges and carrying the diagonal forms farther around the chest kept the connection
visible from both sides.

![The original and revised abdomen in the same light.](images/centaur_front_comparison.jpg)

![The front of the chest and the slope of the back into the withers.](images/centaur_waist.jpg)

## What lies under the skin

The leg sections and the guides use the same shoulder, elbow, hip, stifle, hock and
foot landmarks. The shoulder blades slope forward and down. The hind legs turn forward
at the stifle and back at the hock. A slight stagger lets all four feet show in profile.

The guides show the direction of the bones and the volume of the principal muscle
groups. They are static construction geometry. The visible ribs are representative,
and the study omits small bones and much of the musculature. All 18,552 bone guide
vertices and 12,356 muscle guide vertices tested inside the skin in this pose.
Only the outer surface goes into the STL.

![The skeleton guides, muscle volumes and exterior from one camera.](images/centaur_layers.jpg)

The [reference catalogue](appendage_references.md) records the sources and licences.
The side view follows the standing horse in [Stubbs's muscle plate](https://wellcomecollection.org/works/frb9hf2k/images?id=vsugjuef)
(`limb_001`). [Chauveau's skeleton](https://archive.org/details/comparativeanato00chaurich/page/n55)
(`gen_019`) guided the rib cage, hind leg and dock. Cuyer's [front view](https://archive.org/details/artisticanatomyo00cuyeuoft/page/n161)
and [shoulder](https://archive.org/details/artisticanatomyo00cuyeuoft/page/n195)
(`limb_008` and `limb_009`) informed the chest cleft and the angle of the upper arm.
The abdominal guides follow the [external oblique and rectus](https://commons.wikimedia.org/wiki/File:Gray392.png)
and the [lower rib margin](https://commons.wikimedia.org/wiki/File:Gray397.png)
in Gray's Anatomy (`limb_085` and `limb_086`).
The human waist, the turn of the spine and the relative sizes of the two torsos are
design choices.

## Rebuilding the study

The script uses the usual MakeHuman assets and the same optional manifold3d version
as the relief wing study. Run the asset fetch only if the assets are missing.

```sh
python -m pip install -e . manifold3d==3.5.1
python tools/fetch_makehuman_assets.py
python tools/centaur_study.py out/centaur
```

The script writes `centaur.stl` in millimetres, reopens it and renders `pose.png`,
`waist.png`, `front.png` and `layers.png` with the project renderer. The skin and both guide
meshes are also available in `model.npz` in the original Y-up frame. The clay
images on this page were rendered in Blender 4.4 from the reopened STL. Retaining
the denser flank mesh removed small triangular marks in the close views.

At the scale of a 32 mm human the figure measures 13.44 mm across, 41.92 mm from
front to back and 44.17 mm high. All four soles meet the ground. The 615,264 triangles
form one outward closed shell. The Blender audit found no boundary edges, winding
errors or degenerate faces. A separate check found no intersections between
nonadjacent triangles.

The revision moved 15,506 vertices by at most 0.48 mm at this scale. The back,
limbs, head and skeleton kept their original positions. An inward ray from the
centre of each of the 31,653 changed triangles measured at least 0.94 mm.

This is an anatomical proof. Of 30,000 area-weighted inward rays across the whole
figure, 80 measured under 0.2 mm and 201 under 0.3 mm, including the first 80. Most of the shortest
samples were on the head. The fingers also have thin sections. There is no base
or support structure and no physical print has been tested.

![The standing figure in three-quarter view.](images/centaur_standing.jpg)
