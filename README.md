# House scale model

A 1:120 scale model of our house and lot, built for a museum-style desk piece. It prints on a Bambu Lab A2L, and there's a web viewer you can orbit around.

- **Viewer:** `index.html` (GitHub Pages, or open it locally through any static server).
- **Print file:** [`prints/house_A2L_1-120.3mf`](prints/house_A2L_1-120.3mf) is a Bambu Studio project with 3 plates.
- **Source:** `build_house.py` holds the geometry in feet and is the source of truth. `build.py` turns it into the pieces, the 3MF and `model.js`.

## Rebuild

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python build.py
```

`build.py` prints a per-piece report showing size, down-facing overhang area, and that each piece is one solid. Edit measurements in `build_house.py`, rerun the build, and commit the regenerated `prints/*.3mf` and `model.js` with your change.

## LEGO version

The same house as a buildable LEGO model: **2,315 real parts** on two 32 x 32 baseplates, framed across the full 64 x 32 studs (about 51 x 26 cm). Scale is 1 stud = 2 ft and 1 plate = 0.8 ft.

- **Viewer:** [`lego/index.html`](lego/index.html) has camera presets, a *Build it* slider that adds one build step at a time, and *Lift the roof* / *Lift upstairs* buttons that swing those sections open on their hinges. It draws the real LDraw part geometry, so it shows exactly what's in the Studio file.
- **Studio file:** [`lego/house.ldr`](lego/house.ldr) is an LDraw model that opens in BrickLink Studio. Under-hung soffit plates step together with the bridging layer above so nothing floats mid-build.
- **Parts list:** [`lego/partslist.csv`](lego/partslist.csv) lists BrickLink item numbers, colour names and quantities (157 lots).

```bash
.venv/bin/python lego/legoize.py        # -> lego/house.ldr, lego/partslist.csv (~3 s)
.venv/bin/python lego/build_viewer.py   # -> lego/model.json (downloads LDraw parts once into lego/.ldraw/)
```

`legoize.py` reads `build_house.py`, so geometry changes carry over to the LEGO version:

- Walls, paving, turf and water come from the colour layers, voxelized per plate, with a tiled sidewalk/apron border framing all 64 x 32 studs.
- Roofs are rebuilt from the same hip/shed parameters as stepped courses of black tiles, read as the house's black Presidential TL (laminated architectural) shingles: each course steps up one plate per stud of run (about 4.8:12 against the real 4:12, the same pitch the old 18° slopes had), so every course leaves a dark shadow line, and the course tiles are cut into uneven 1x2 / 1x3 / 1x4 "tabs" whose seams never line up with the course above or below. Peak heights are unchanged. The solar arrays keep smooth dark blue 18° slopes (5404), with the gap preserved between the two west arrays. Eave courses that overhang open air (the outdoor-kitchen alcove, hip corners) are tied in with a 1x2 or 2x2 plate that reaches under the next course. `ROOF_STYLE = "grille"` in `legoize.py` brings back the old 18° grille slopes (61409).
- The roof and the upstairs open on hinges along the back wall, so you can look inside:
  - The model is three sections that never stud-connect to each other: the ground floor (up to the second-floor line, plus the low roofs), the upstairs (the second floor, with the chimney and the stair tower up to the roof line) and the roof (with the tops of the stair tower and chimney). Every top another section rests on is tiled, so the sections lift apart.
  - A row of white 1x2 hinges (3937 base + 3938 top plate) runs along the back wall under each section: 17 under the upstairs, 15 under the roof.
  - The upstairs stands on a white plate slab (the second floor), the roof on a black plate deck, and both floors have wood-colour (Medium Nougat) tile floors. The rooms are open shells for now; interior walls and furniture need the floor plans.
  - The roof opens to 90°, where its back eave lands on the upstairs' back wall. It tips past its balance point at about 77°, so it stays open.
  - The upstairs opens to about 74°, where a ledge behind its back wall lands on five 2x3 pads sticking out of the ground-floor back wall. That's past its balance point (about 60° with the roof closed on it), so it stays open, and short of the point where a closed roof would tip open by itself (about 77°). Both balance points are estimates from part volumes, not weighed.
  - The 2-storey stair-tower window splits at both seams, and the second-floor slab shows as a white band across it. The header over the big front glass and the balcony's slab hang from the upstairs, so they lift with it. The chimney stands against the upstairs' west wall (a short chase fills the old gap) and lifts with it.
  - `hinge_clashes()` in `legoize.py` swings the sections and reports any part that runs into another.
  - Hollowing the solid house into LEGO walls can leave leftovers, so `tests/test_lego.py` also fails on any 1-stud-wide slot (3 or more studs long, walled on both sides, under a roof or floor) and on any small hole punched through a 1-stud wall.
- Windows are see-through trans-black with nothing behind them, so you can see into the rooms, with a dark sill under each west window; the 5 in frames themselves are too thin for 2 ft studs. The garage door is a 4-column grid of 1x2 trans-clear plates between dark brown rails and stacked-stone piers.
- Stacked stone is Medium Nougat, which matches the caramel filament. Trim bands snap onto the wall face so they run unbroken.
- Paving, water, dark trim, perimeter wall coping and wall tops among the roofs are smooth tiles. Turf keeps its studs.
- Some features are placed by hand:
  - curved corner wall (4x4 macaroni bricks) with a black curved couch of the same piece just inside it, all 4 gates with symmetric pillar caps, the stucco divider wall from the lounge gate to the street, the lounge's curved street corner by the outdoor kitchen with two palms on a dirt bed outside it, and all 7 SW balcony columns
  - spa rim, pergola header/rafters, outdoor TV, and outdoor kitchen / BBQ appliance fronts
  - chimney
  - the furniture, jumper-centred dining chairs and closed white umbrella, and both fire pits (round open-stud rims with centred trans-orange burners)
  - a black Model X and a black Cybertruck parked on the driveway facing the street, built like LEGO's own micro Cybertruck: 4-stud-wide bodies on 2x2 wheel-pin plates (4600) with real rims and tyres (4624 + 3641) in open wheel wells, keyed to the driveway by a hidden 2x2 round-plate post. The Model X has trans-clear headlights, curved 4x1 slopes from windshield to roof, a dark glass rear window and trans-red tail lights; the Cybertruck has a trans-clear light bar and an 18° 4x2 wedge up to a tile-capped peak and back down to the tailgate. Like any micro car the tyres and ride height run big (about 6.4 and 7.2 ft tall against the real 5.4 and 5.8 ft). LEGO has no matte black, so the truck is plain Black.
- Parts are merged in running bond, with joints staggered against the layer below, overhang strips paired onto adjacent walls, and lone 1x1s turned to join neighbouring runs.
- Every part connects to the baseplates stud by stud at the build step it is placed. Unsupported parts inside the house get hidden supports, and stray bits outside are dropped.

Known gaps:
- The street strip in front of the sidewalk is left off.
- The curved wall's radius is 4 studs, which is the largest macaroni brick; the real wall is about 5 studs.
- Hips and valleys are stepped (each course turns the corner one plate higher), not true diagonal lines.
- The connection check is about topology (stud to stud, plus wheels on their wheel pins and hinge tops on their bases), not strength. The hinges are the classic free-turning 1x2 kind, so the sections rest on their stops rather than holding any angle.
- The rooms have no interior walls or furniture yet.

## Tests

```bash
.venv/bin/pytest
```

The suite takes about 15 s. It checks that:

- each piece is one solid, fits the A2L, and stays within its overhang budget;
- colours never overlap inside a piece, and each plate uses at most 4 filaments (AMS Lite);
- every pin has a matching hole, the roof clears the tower and chimney, and the pergola sockets fit the posts;
- patio furniture doesn't collide, and the armchair faces the sectional's corner;
- the 3MF is well formed and `model.js` isn't stale;
- no private words (stored as hashes) or local paths appear in tracked files.
- the LEGO outputs are current, no two parts share a cell, every part connects to the baseplates at every build step, the sections only meet at their hinges and swing to their stops without hitting anything, part/colour combinations are obtainable, and the viewer data matches `lego/house.ldr`.

If Bambu Studio is installed, `tests/test_bambu_slice.py` also slices all three plates with the real CLI and fails if any support is generated. CI runs everything except the slice.

## Pieces and plates (A2L, 330 x 320 mm)

Every piece prints upright or flat-side-down, with **supports off**. Bambu Studio slices all 5 plates without generating any support.

- **Roofs:** separate pieces with flat soffits. The gutter-line lean-tos have boxed soffits, so they print flat on the bed as part of the second floor.
- **Gutter-line cut:** the house is cut at 7.1 ft, so the kitchen and entry alcoves print open-topped.
- **Drop-in pieces:** the perimeter walls (white), the furniture, gates and pergola posts (black) all print separately. Each drops into a pocket in the base shaped like its own footprint (0.8 mm deep for walls, 0.5 mm for the rest), so it lands exactly where it belongs. That keeps the base to gray, green and cyan, plus black for the asphalt strip at the very bottom.
- **Umbrella:** the off-white umbrella prints on its own and glues onto the dining table.
- **Glue-on details:** window glass, west-side window frames, wood ledges, the stone wainscot, the solar panels, and the appliance fronts and BBQ doors print flat on their own plate and glue on.

| Plate | Pieces | Filaments (AMS Lite) | ~Time @ 0.12 mm | Swaps |
|---|---|---|---|---|
| 1 | Site base incl. street edge (310 x 214) | Gray, Mistletoe Green, Cyan, Black | 7.3 h | 69 |
| 2 | Ground floor, 13 perimeter walls, umbrella | Ivory White, Black, Dark Brown | 9.1 h | 27 |
| 3 | Second floor + low roofs | Ivory White, Black, Dark Brown | 11.8 h | 119 |
| 4 | 62 glue-on details | Black, Caramel, Dark Brown, Charcoal | 0.9 h | 15 |
| 5 | Main roof, tower cap, pergola top, 18 furniture pieces, 4 gates, 2 posts | Black only | 3.5 h | 0 |

The total is about 33 h and 535 g, against 25 h and 421 g for a single-colour print. The original one-piece-per-floor version took 49 h and 757 g, with 1,047 colour swaps.

## Assembly

1. **Perimeter walls, gates, furniture and pergola posts** drop into their pockets in the base. Each pocket fits only its own piece. Glue them in place.
2. **Ground floor** onto the base: 5 pins.
3. **Second floor + low roofs** onto the ground floor: 5 pins.
4. **Main roof** drops over the stair tower and chimney (0.2 mm clearance), plus 3 pins.
5. **Tower cap** on the tower: 2 pins.
6. **Pergola top**: sockets slide over the two posts, and the back edge butts against the second-floor wall.
7. **Umbrella** glues onto the center of the dining table.
8. **Glue-on details** (tweezers and a little CA):
   - **Window glass:** each tile drops into its recess with 0.1 mm clearance per side.
   - **West-side frames:** they go around the west windows.
   - **Wood ledges:** they sit on top of the stone wainscots.
   - **Stone panels:** they go against the walls, bottom edge on the base.
   - **Appliance fronts and BBQ doors:** on the outdoor kitchen counters and the patio BBQ.
   - **Solar panels:** on the west and south roof slopes.

   Turn on *Explode pieces* in the viewer and hide groups to see where each part goes.
9. **Trees and succulents:** add bought architectural model trees (1:100–1:150).

## Notes

- Units in `build_house.py` are feet. +x runs north (toward the garage), -y points toward the street, and z is up.
- `bambu/A2L_project_settings.config` holds A2L 0.4 nozzle + 0.12 mm High Quality + PLA Basic, flattened from Bambu Studio 2.9's system profiles. To regenerate it, flatten the profiles with `bambu/resolve_profiles.py`, have the Bambu Studio CLI export any model with them and 8 filaments (`--export-3mf`), and copy that file's `Metadata/project_settings.config`. A test checks that the A2L's own start G-code is present.
