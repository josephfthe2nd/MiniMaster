# One character, three outputs

Open **Character** in the studio or launch the same editor directly.
The direct launcher starts with the dressed Traveler when the optional
builders are installed. Open [Sky courier](../examples/sky_courier.mmchar)
to try the fitted tunic, horns and feathered wings together.

![The Sky courier character with a selected wing.](images/creator_editor.png)

## Run it

From the repository root, use Python 3.10 or newer with Tkinter. Install
the extra dependencies and fetch the CC0 assets once.

```sh
python -m pip install -e ".[creator]"
python tools/fetch_makehuman_assets.py
python -m minimaster creator
python -m minimaster creator examples/sky_courier.mmchar
```

On Windows, double-click `MiniMaster-Creator.cmd` after setup. You can
also drop a character file onto the launcher. The basic editor still
runs with NumPy and the CC0 assets. Fitted clothing, busts and alternate
forms need the creator extra.

## Try a round trip

1. Open [Traveler](../examples/traveler.mmchar), choose **Outfit** and
   move **Neck depth**. Switch to **Bust**. The shoulder cut passes
   below the laces and turns upwards beneath the sleeves.
2. Choose **Face**, select **Chin & jaw** and adjust the chin. Use
   **Portrait** and **PNG** for a close-up. Portrait moves the camera.
   It does not change the STL.
3. Click **Full figure**. The edited face, neckline, belt and print
   preferences belong to the same character. Switch to **Print** and
   check the model before exporting. **Save as** writes an editable
   `.mmchar` file. Use Ctrl+Z and Ctrl+Y to undo and redo edits.

![The same traveler as a full figure, bust and portrait.](images/creator_views.jpg)

Drag the picture to orbit, right-drag to pan and scroll to zoom. **Frame**
fits the selected form. Geometry recomputes in the background. A first
build can take several seconds. During a rebuild the old picture may stay
visible until the new one is ready. The editor keeps the last two detailed
meshes for repeated views.

## What switches with the form

| Form | Available outputs | What follows the character |
| --- | --- | --- |
| Human | Full figure, bust and portrait | Body, regional face settings, clothing and appendages. The bust retains head attachments and hides lower ones. |
| Centaur | Full figure, bust and portrait | Face adjustments transfer to the fixed human upper body of the standing centaur. |
| Reptile, Aquatic and Lynx | Bust and portrait | The same facial adjustments deform the finished species surface. Their shoulders and other proportions use the original study. |
| Dragon | Bust and portrait | The dragon keeps its own skull, horn, crest, scale and relief controls. |

![The six forms in the editor.](images/creator_forms.jpg)

Switching away from Human leaves the outfit and appendages in the file.
Returning restores their settings, including poses and enabled states.
The other forms do not yet wear the human outfit or use its attachments.
The editor has no automatic openings for wing or tail roots. Check the
back before printing. The [appendage controls](character_tab.md) still
handle placement, left and right pose controls, hair and scatter.

![The Sky courier from two sides and as a bust.](images/creator_courier.jpg)

## Files and printing

The modeler still uses `.mmp` for primitive scenes and their armatures.
The creator uses `.mmchar`. Body-only documents retain version 1, and
documents with appendages retain version 2 until a creator option is
stored. Version 3 adds the form, selected output, garment, material,
dragon controls and print preferences. The camera is temporary. The
document stores parameters and derives the meshes again on open.

```sh
python -m minimaster character --character examples/traveler.mmchar -o traveler.stl
python -m minimaster character --character examples/traveler.mmchar --bust -o bust.stl
python -m minimaster character --character examples/traveler.mmchar --face -o portrait.png
python -m minimaster character --character examples/sky_courier.mmchar --dragon-preset Ram -o dragon.png
```

Use `--no-bust` to restore the whole human or centaur, and `--form human`
to return from a species study. `--outfit Travel`, `--outfit Long`,
`--outfit Short` and `--outfit off` change the garment. `--fabric Pine`,
`--fabric Wine` and `--fabric Clay` set the preview finish. Pass
`--save-character` to save changes. The detailed human path fits the
garment and the weld to one level of body subdivision. Use the original
body workflow for raw morph files and anatomical layer renders.

A bust includes a plinth and suppresses the separate tabletop base.
Sizes refer to the body or bust including its plinth. Appendages can
extend farther. At a 75 mm body height the Sky courier measures about
95.9 mm to the wing tips. Its 685 closed shells rely on the slicer to
union overlaps. The traveler without appendages or a separate base
exported as one solid in each format. The 75 mm examples passed the
mesh checks. Fine detail, supports and physical strength still need
a test print.
