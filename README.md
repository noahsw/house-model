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
