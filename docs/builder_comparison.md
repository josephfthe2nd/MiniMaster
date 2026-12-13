# What MiniMaster can learn from two character builders

On 13 December 2026 I tried the public editors at [Hero Forge](https://www.heroforge.com/)
and [Eldritch Foundry](https://creator.eldritch-foundry.com/). I used temporary
figures without an account. I did not purchase an export or test a printed
model from either service. The observations below describe the visible
controls and results. The suggestions are design ideas for MiniMaster.

## The first experiment

**Make one character useful at three scales.** Start with the clothed
traveler in the [tunic study](clothes_study.md). Use the same head, body
and garment settings to show a whole figure, a shoulder bust on a plinth
and a portrait crop. Keep the original character intact throughout.

1. Choose a distinctive face and change the tunic neckline. Show all three
   views together so the face and collar can be compared directly.
2. Change the face from the bust view. Going back to the whole figure
   should show the edit and preserve the belt, stance and base.
3. Export the bust as its own closed solid. Reopen it and check the
   underside, attachment to the plinth and any intersected garment layers.
   Changing the output alone should leave the full figure export unchanged.

This is a proposal for a small study. The current [Character tab](character_tab.md)
saves a realistic body and appendages. The tunic, [dragon bust](species_study.md)
and [centaur](centaur_study.md) are separate experiments. Sharing a camera
across those windows would not by itself give them a common editable character.

## What I tried and what I would borrow

| Area | Observed in the public editors | MiniMaster idea |
| --- | --- | --- |
| Starting a character | Eldritch Foundry's Quickstart let me move between a traveler and a chef. The stance, headwear, accessories and ground changed together. | Offer illustrated roles such as courier, scholar and lookout. Let the user apply the complete starter, just its outfit or just its pose. |
| Anatomy | In Hero Forge I selected a human stance, changed the lower body to a centaur and added feathered wings. The face and shirt stayed recognizable. The trousers disappeared and the base grew longer. In Eldritch Foundry, Dragonspawn gave me a coordinated head, body, colors and equipment. | Separate the skeleton and footprint from ancestry and role. Keep the face when changing a lower body. Preview what will be refitted, hidden or replaced and make the change reversible. |
| Face | Hero Forge exposed whole features, broad changes and finer brow edits. Its [Face Customizer guide](https://heroforge.com/content/support-docs/face-customizer-2/) also describes weighted features on compatible heads. Eldritch Foundry exposed eye socket scale, spacing and height for each side. | Select a region on the model. Show a few illustrated starting shapes, then the relevant sliders. Save facial structure with the character and expression with each pose. |
| Movement | In Eldritch Foundry a wing section appeared in Pose after I attached wings. In Hero Forge the advanced pose diagram gained wing targets. I could select an arm or wing for different controls. | Start from the whole gesture. Carry the head, fingers, wings and tail into it. Then expose controls for the selected joint or appendage and allow a local reset. |
| Outfit and equipment | Hero Forge split chest clothing into inner, outer, shoulder and neck choices. Eldritch Foundry grouped carried objects by hand, back and side. | Give a satchel an attachment point and fit it against the belt. A bag on a winged character should offer a hip position if its back position conflicts with a wing root. |
| Finish and base | I selected a hexagonal ruins base in Hero Forge. The same surface had round and square versions. Eldritch Foundry offered separate material families for painting. | Let the user change the ground independently of its outline. Use named material regions across the figure, with per-piece overrides. Keep clay available at every step. |
| Outputs | I switched a posed, winged Dragonspawn to a bust. A plinth appeared and several controls became unavailable. The application warned that items were removed. Switching directly back restored the wings, tail, pose and lower body in that test. | Derive each output from the character. Show what is temporarily hidden before the change, and distinguish a camera crop from a cut and capped printable bust. |

## Where MiniMaster could stand out

The two editors already offer substantial face controls. MiniMaster's most
promising advantage is how it can explain the relationship between anatomy
and print size. The [body adaptation system](creature_anatomy.md) can change
the chest and back when wings are added. Show that change alongside the
wing placement. Then connect the [existing measurements](../minimaster/character/print_report.py)
to the model so selecting a warning frames the affected part.

For the next visual test, compare the same hero in plain clay at 32 mm
and 75 mm. Call out the actual dimensions and offer a reversible adjustment
where a feather edge, strap or horn becomes fragile. Show the original and
adjusted versions side by side before changing the design.
