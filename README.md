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

The model is split so that every piece prints flat-side-down, upright, with **supports off**. Bambu Studio slices all three plates without generating any support. Here's how the overhangs were removed:

- Roofs are separate pieces. Hip roofs have flat soffits, so they sit flat on the bed.
- The gutter-line lean-to roofs have boxed (flat) soffits, so they print flat on the bed as part of the second floor.
- The pergola roof prints as its own flat slab.
- The house is cut at the gutter line (7.1 ft), so the kitchen and entry alcoves print open-topped.

| Plate | Pieces | Filaments (AMS Lite slots) | Approx. time @ 0.12 mm |
|---|---|---|---|
| 1 | Site base (310 x 163), pergola top, tower cap | White, Black, Green, Blue | 14 h |
| 2 | Ground floor (234 x 96) | White, Tan (stone), Dark brown (trim) | 13 h |
| 3 | Second floor + low roofs (244 x 103), main roof (185 x 99) | White, Black, Dark brown, Navy (solar) | 21 h |

The project defines 7 filaments, and each plate uses at most 4. Before printing each plate, load those spools and map them in the print dialog. If you don't own tan, dark brown or navy, map those filaments to black or anything close. For a faster print, switch the process to 0.16 mm. Expect about 760 g of filament including purge, mostly white.

## Assembly

The pieces stack in this order. Pins on the lower piece fit holes in the upper one, so each joint only goes together one way. Use CA glue or a thin PLA-safe glue.

1. **Site base** on the table.
2. **Ground floor** onto the base: 5 pins inside the house footprint.
3. **Second floor + low roofs** onto the ground floor: 5 pins.
4. **Main roof** drops over the stair tower and chimney (0.2 mm clearance), plus 3 pins.
5. **Tower cap** on the tower: 2 pins.
6. **Pergola top**: sockets slide over the two pergola posts, and the back edge butts against the second-floor wall.

The viewer's *Explode pieces* slider shows this stack.

## Notes

- Units in `build_house.py` are feet. +x runs north (toward the garage), -y points toward the street, and z is up.
- `bambu/A2L_project_settings.config` holds A2L 0.4 nozzle + 0.12 mm High Quality + PLA Basic, flattened from Bambu Studio 2.9's system profiles. To regenerate it, use `bambu/resolve_profiles.py` and the Bambu Studio CLI.
