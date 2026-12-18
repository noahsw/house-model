"""House model -> a buildable LEGO layout (real parts, LDraw output).

Scale: 1 stud = 2 ft, 1 plate = 0.8 ft (a brick is 2.4 ft), so the lot is 61 x 32 studs on two
32 x 32 baseplates. The street strip in front of the sidewalk is left off.

  - walls, paving, turf and water: build_house.py's colour layers, voxelized per plate
  - roofs: rebuilt from the same hip/shed parameters as 18-degree grille slopes (close to the 4:12 pitch)
  - windows: trans-black; garage door: trans-clear
  - hand-placed: curved corner wall (macaroni bricks), spa, chimney, furniture, fire pits
  - bricks/plates/tiles merged in running bond; exposed paving and water get tiles
  - every part must connect to the baseplates through studs (floating parts are supported or dropped)

Run:  .venv/bin/python lego/legoize.py      -> lego/house.ldr, lego/partslist.csv
Then: .venv/bin/python lego/build_viewer.py -> lego/model.json (fetches LDraw parts once)
"""
import sys, os, math
from collections import Counter, defaultdict
import numpy as np
import shapely
from shapely.geometry import Polygon, box as sbox
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import build_house as bh

STUD, PLATE = 2.0, 0.8
X0, Y0 = -22.6, -34.0
NX, NY = 61, 32
NZ = 44
def ci(x): return int(math.floor((x - X0) / STUD))
def cj(y): return int(math.floor((y - Y0) / STUD))

COL = {  # key: (LDraw code, hex, opacity)
    "white": (15, "#f2f3f2", 1), "black": (0, "#1b2a34", 1), "dkbrown": (308, "#352100", 1),
    "rbrown": (70, "#5f3109", 1), "nougat": (84, "#aa7d55", 1), "ltgray": (71, "#a0a5a9", 1), "dkgray": (72, "#6c6e68", 1),
    "green": (2, "#237841", 1), "azure": (322, "#36aebf", 1), "blue": (272, "#0a3463", 1),
    "tblack": (40, "#635f52", 0.72), "tclear": (47, "#fcfcfc", 0.45), "torange": (57, "#f08f1c", 0.8),
}
TRANS = {"tblack", "tclear", "torange"}

# ------------------------------------------------------------------ voxelize (no roofs, no furniture)
cells = np.array([sbox(X0 + i * STUD, Y0 + j * STUD, X0 + (i + 1) * STUD, Y0 + (j + 1) * STUD)
                  for i in range(NX) for j in range(NY)], dtype=object)
def section(m, z):
    geom = Polygon()
    for loop in m.slice(z).to_polygons():
        if len(loop) >= 3: geom = geom.symmetric_difference(Polygon(loop).buffer(0))
    return geom.buffer(0)
def coverage(m, zs):
    cov = np.zeros(len(cells))
    for z in zs:
        g = section(m, z)
        if g.is_empty: continue
        shapely.prepare(g)
        cov = np.maximum(cov, shapely.area(shapely.intersection(cells, g)) / (STUD * STUD))
    return cov.reshape(NX, NY)

glass = bh.U(bh.glass)
VOX = {   # LEGO colour -> geometry, from build_house.py's colour layers (no roofs, no furniture)
    "white": bh.house_stucco + bh.site_walls,
    "black": bh.pergola + bh.caps + bh.gate,
    "dkbrown": bh.house_trim - glass - bh.U(bh.west_frames),
    "frame": bh.U(bh.west_frames) - glass,
    "tblack": glass,
    "nougat": bh.house_stone,
    "ltgray": bh.site_hardscape - bh.firepit - bh.patio_firepit,
    "green": bh.site_turf,
    "azure": bh.site_water,
}
grid = np.full((NX, NY, NZ), "", dtype=object)
cw = coverage(VOX["azure"], [-0.45]); cl = coverage(VOX["green"], [-0.2]); cg = coverage(VOX["ltgray"], [-0.2, -0.6])
grid[:, :, 0] = np.where(cw > 0.55, "azure", np.where(cl > 0.4, "green", np.where(np.maximum(cg, cl) > 0.2, "ltgray", "")))
TOPZ = 21.0     # roofs are added analytically; the chimney is the only body above this
for k in range(1, NZ):
    z0 = (k - 1) * PLATE
    if z0 > bh.H_UP + 8.5: break
    zs = [z0 + 0.15, z0 + 0.4, z0 + 0.65]
    cov = {n: coverage(m, zs) for n, m in VOX.items()}
    tot = sum(cov.values())
    c = np.full((NX, NY), "", dtype=object)
    for i in range(NX):
        for j in range(NY):
            if tot[i, j] < 0.2: continue
            wall = cov["white"][i, j] + cov["dkbrown"][i, j] + cov["tblack"][i, j] + cov["nougat"][i, j]
            if cov["dkbrown"][i, j] >= 0.15 and cov["dkbrown"][i, j] > cov["tblack"][i, j]: c[i, j] = "dkbrown"   # bands run unbroken over glass slivers
            elif cov["tblack"][i, j] > 0.03 and wall > 0.2: c[i, j] = "tblack"
            elif cov["frame"][i, j] > 0.05 and cov["white"][i, j] + cov["frame"][i, j] > 0.25: c[i, j] = "frame"
            elif cov["dkbrown"][i, j] > 0.05 and cov["white"][i, j] + cov["dkbrown"][i, j] > 0.25: c[i, j] = "dkbrown"
            elif cov["nougat"][i, j] > 0.05: c[i, j] = "nougat"
            elif cov["white"][i, j] >= 0.25: c[i, j] = "white"          # thin garden walls beat the turf beside them
            elif cov["green"][i, j] > 0.3: c[i, j] = "green"
            elif cov["azure"][i, j] > 0.35: c[i, j] = "azure"
            else: c[i, j] = max(cov, key=lambda n: cov[n][i, j])
    grid[:, :, k] = c
print("voxelized")

# ------------------------------------------------------------------ hand fixes
protect = np.zeros(grid.shape, bool)
# spa: 3x3 water one plate below a 1-stud gray rim that is level with the deck (top of layer 2)
si0, sj0 = ci(bh.SPA[0]) + 1, cj(bh.SPA[1])            # water cells (rim on the coping row south, pool-side wall north)
grid[si0 - 1:si0 + 4, sj0 - 1:sj0 + 4, 1:] = ""
grid[si0 - 1:si0 + 4, sj0 - 1:sj0 + 4, 0] = "ltgray"
grid[si0 - 1:si0 + 4, sj0 - 1:sj0 + 4, 1:3] = "ltgray"
grid[si0:si0 + 3, sj0:sj0 + 3, 0] = "azure"
grid[si0:si0 + 3, sj0:sj0 + 3, 1] = "azure"
grid[si0:si0 + 3, sj0:sj0 + 3, 2] = ""

# curved corner wall: real curved "macaroni" bricks (4x4, 1 stud thick) centred on a stud corner near the fire pit
CI, CJ = 4, 6                    # curve centre (stud-grid corner); straight walls continue from i=0 (side street) and j=2 (street)
band = set()
for i in range(0, CI):
    for j in range(CJ - 4, CJ):
        r = math.hypot(i + .5 - CI, j + .5 - CJ)
        grid[i, j, 1:] = ""; grid[i, j, 0] = "ltgray"
        if r < 2.95: grid[i, j, 1] = "ltgray"; grid[i, j, 2] = "green"        # lounge deck inside the curve
        elif r < 4.2: band.add((i, j))
for i in range(0, CI + 3): grid[i, CJ - 5, 1:] = "" if i < CI else grid[i, CJ - 5, 1:]   # nothing outside the curve
grid[0, CJ:CJ + 2, 1:8] = "white"; grid[CI:CI + 2, CJ - 4, 1:8] = "white"             # straight walls meet the curve
# pergola posts (0.8 ft square: too thin to survive the 2 ft voxel test)
pk0 = int(round(bh.PG_Z0 / PLATE)) + 1
for x in (40.2, 59.4):
    grid[ci(x), cj(-24.6), 1:pk0] = "black"
# garage door: frosted glass panel
for i in range(ci(70.0), ci(86.0)):
    for k in range(1, 9):
        if grid[i, cj(-11.9), k] in ("white", "dkbrown", "tblack"): grid[i, cj(-11.9), k] = "tclear"
grid[ci(70.0):ci(86.0), cj(-13.0), 1:9] = ""
for k in (3, 5, 7):                              # dark rails across the frosted door, like the real frame grid
    for i in range(ci(70.0), ci(86.0)):
        if grid[i, cj(-11.9), k] == "tclear": grid[i, cj(-11.9), k] = "dkbrown"
# west-window frames are 5 in thick: at 2 ft a stud they broke into C and L shapes. Keep only a one-plate
# dark sill right under each window; the rest of the frame becomes wall.
fr = grid == "frame"
sill = fr & np.concatenate([np.roll(grid == "tblack", -1, axis=2)[:, :, :-1], np.zeros((NX, NY, 1), bool)], axis=2)
grid[fr] = "white"
grid[sill] = "dkbrown"

# trim bands stand ~5 in proud of the wall, which at 2 ft a stud lands them one stud out with nothing
# underneath (and the support check then drops them in pieces). Snap them onto the wall face instead.
for k in range(2, NZ):
    for i in range(NX):
        for j in range(NY):
            if grid[i, j, k] != "dkbrown" or grid[i, j, k - 1] != "": continue
            for a_, b_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (i + a_, j + b_)
                if 0 <= q[0] < NX and 0 <= q[1] < NY and grid[q[0], q[1], k] in ("white", "tblack", "nougat", "dkbrown") \
                        and grid[q[0], q[1], k - 1] != "":
                    grid[q[0], q[1], k] = "dkbrown"; grid[i, j, k] = ""; break

# walls stand on gray, never on a turf plate peeking out
gw = np.isin(grid[:, :, 1], ["white", "dkbrown", "nougat", "tblack"]) & (grid[:, :, 0] == "green")
grid[:, :, 0][gw] = "ltgray"
# chimney: a clean 2x2 stack sitting on the kitchen roof, rising through the upper roof
CHIM = {(ci(4.6), cj(0.6)), (ci(4.6) + 1, cj(0.6)), (ci(4.6), cj(0.6) + 1), (ci(4.6) + 1, cj(0.6) + 1)}
CH_TOP = int(round((bh.H_UP + 8) / PLATE))
for i in range(ci(4.6) - 1, ci(4.6) + 3):
    for j in range(cj(0.6) - 1, cj(0.6) + 3):
        for k in range(10, NZ):
            if grid[i, j, k] == "white": grid[i, j, k] = ""

# ------------------------------------------------------------------ specials (explicit parts)
specials = []      # dict(pid, col, i, j, k, w, d, h, rot, origin)  origin: 'top' or 'bottom'
spec = np.zeros(grid.shape, bool)
def add(pid, col, i, j, k, w, d, h, rot=None, origin="top"):
    if rot is None: rot = 0 if w >= d else 1
    specials.append(dict(pid=pid, col=col, i=i, j=j, k=k, w=w, d=d, h=h, rot=rot, origin=origin))
    grid[i:i + w, j:j + d, k:k + h] = col
    spec[i:i + w, j:j + d, k:k + h] = True
SLOPE_ROT = {"+j": 0, "+i": 1, "-j": 2, "-i": 3}     # rise direction -> rotation about Y
def cheese(col, i, j, k, rise):
    add("54200", col, i, j, k, 1, 1, 2, SLOPE_ROT[rise], "bottom")
def grille(col, i, j, k, rise):
    w, d = (1, 2) if rise in ("+j", "-j") else (2, 1)
    add("61409", col, i, j, k, w, d, 2, SLOPE_ROT[rise], "bottom")
def chair(i, j, k, rise, col="black"):            # 1x1 plate seat + 1x1 cheese back
    add("3024", col, i, j, k, 1, 1, 1); cheese(col, i, j, k + 1, rise)

DECK = 3            # lounge deck top (layer index of the first part above it)
# pool loungers (head toward the street) + round side table between them
for x in (-7.0, -3.6):
    i = ci(x)
    add("3710", "black", i, cj(-27.0), DECK, 1, 4, 1); cheese("black", i, cj(-27.0), DECK + 1, "-j")
i, j = ci(-5.3), cj(-25.8)
add("6141", "black", i, j, DECK, 1, 1, 1); add("6141", "black", i, j, DECK + 1, 1, 1, 1)
# lounge fire pit: two 2x2 round plates + four flame plates
fi, fj = CI - 1, CJ - 1                      # centred on the curve, inside the sectional
grid[fi:fi + 2, fj:fj + 2, DECK:] = ""
add("4032a", "dkgray", fi, fj, DECK, 2, 2, 1); add("4032a", "dkgray", fi, fj, DECK + 1, 2, 2, 1)
for a in (0, 1):
    for b in (0, 1): add("6141", "torange", fi + a, fj + b, DECK + 2, 1, 1, 1)
# macaroni wall: two curved bricks + a curved tile = 7 plates, same as the straight walls
for k_, pid_ in ((1, "48092"), (4, "48092"), (7, "27507")):
    h_ = 3 if pid_ == "48092" else 1
    specials.append(dict(pid=pid_, col="white", i=CI - 4, j=CJ - 4, k=k_, w=4, d=4, h=h_, rot=1, origin="corner",
                         cells=sorted(band)))
    for (i, j) in band: grid[i, j, k_:k_ + h_] = "white"; spec[i, j, k_:k_ + h_] = True
# curved sectional hugging the wall: seat ring + straight ends along both walls
couch = [(i, j) for i in range(CI) for j in range(CJ - 4, CJ) if 1.5 <= math.hypot(i + .5 - CI, j + .5 - CJ) < 2.95]
couch += [(1, CJ), (1, CJ + 1), (CI, CJ - 3), (CI + 1, CJ - 3)]
for (i, j) in couch:
    if spec[i, j, DECK]: continue
    grid[i, j, DECK:] = ""; grid[i, j, DECK:DECK + 2] = "black"; protect[i, j, DECK:DECK + 2] = True
# pergola lounge: sofa against the wall, coffee table, two armchairs angled in
add("3623", "black", ci(50.0), cj(-15.0), 1, 3, 1, 1); add("3623", "black", ci(50.0), cj(-15.0), 2, 3, 1, 1)
add("3622", "black", ci(50.0), cj(-13.0), 1, 3, 1, 3)
add("3023", "black", ci(51.0), cj(-17.0), 1, 2, 1, 1); add("3069b", "rbrown", ci(51.0), cj(-17.0), 2, 2, 1, 1)
chair(ci(46.3), cj(-19.0), 1, "-i"); chair(ci(56.6), cj(-19.0), 1, "+i")
# NW patio: L sectional, fire pit, armchair, dining table with 8 chairs, grill
for j in range(cj(14.5), cj(24.0) + 1):
    grid[ci(79.0), j, 1:3] = "black"; protect[ci(79.0), j, 1:3] = True          # seat
for j in range(cj(14.5), cj(24.6) + 1):
    grid[ci(81.0), j, 1:4] = "black"; protect[ci(81.0), j, 1:4] = True          # back (north)
for i in range(ci(73.0), ci(79.0)):
    grid[i, cj(23.0), 1:3] = "black"; protect[i, cj(23.0), 1:3] = True          # seat
for i in range(ci(73.0), ci(81.0) + 1):
    grid[i, cj(24.6), 1:4] = "black"; protect[i, cj(24.6), 1:4] = True          # back (west)
pi_, pj_ = ci(75.4) - 1, cj(20.0) - 1
add("4032a", "dkgray", pi_, pj_, 1, 2, 2, 1); add("4032a", "dkgray", pi_, pj_, 2, 2, 2, 1)
for a in (0, 1):
    for b in (0, 1): add("6141", "torange", pi_ + a, pj_ + b, 3, 1, 1, 1)
ax, ay = bh.PATIO_FIREPIT[0] - 4.5 * math.sqrt(0.5), bh.PATIO_FIREPIT[1] - 4.5 * math.sqrt(0.5)
chair(ci(ax), cj(ay), 1, "-i")                # armchair across the fire pit, facing the sectional
ti, tj = ci(88.5), cj(18.6)                      # 2 x 3 table
add("6141", "black", ti, tj + 1, 1, 1, 1, 1); add("6141", "black", ti + 1, tj + 1, 1, 1, 1, 1)   # legs
add("26603", "black", ti, tj, 2, 2, 3, 1)
for b in range(3):
    chair(ti - 1, tj + b, 1, "-i"); chair(ti + 2, tj + b, 1, "+i")
chair(ti + 1, tj - 1, 1, "-j"); chair(ti + 1, tj + 3, 1, "+j")
gi, gj = ci(78.6), cj(10.2)                      # grill in the gap of the BBQ counter
grid[gi:gi + 2, gj, 1:] = ""
add("3004", "black", gi, gj, 1, 2, 1, 3); add("3023", "black", gi, gj, 4, 2, 1, 1); add("2412b", "dkgray", gi, gj, 5, 2, 1, 1)

# ------------------------------------------------------------------ roofs: 18-degree grille slopes
E, H_UP, H_T, E1, FT, BACK, NORTH = bh.EAVE, bh.H_UP, bh.H_TOWER, bh.EAVE1, bh.FIRST_TOP, bh.BACK, bh.NORTH
ROOFS = [  # kind, x0, x1, y0, y1 (incl. eaves), eave z ; shed: y0 = low (street) edge, y1 = wall
    ("hip", 6 - E, 61 + E, -1 - E, BACK + E, H_UP),
    ("hip", 61 - E, 67 + E, 10 - E, BACK + E, H_UP),
    ("hip", 6 - E, 27.2 + E, -7 - E, 11 + E, H_UP),
    ("hip", 39 - E, 61 + E, -9 - E, 11 + E, H_UP),
    ("hip", -0.8 - E, 9 + E, 8 - E, BACK + 0.8 + E, H_UP),
    ("hip", 27.2 - 2.5, 39 + 2.5, -13 - 2.5, -2 + 2.5, H_T),
    ("shed", 6 - E, 27.2 + E, -13 - E, -7, E1),
    ("hip", 0 - 2, 6 + 2, -13 - 2, 8 + 2, E1),
    ("shed", 42.3 - E, 67 + E, -12 - E, -9, E1),
    ("hip", 61 - 0.3, 67 + 0.3, -9 - 0.3, 10 + 0.3, FT),
    ("hip", 67 - 2, NORTH + 2, -12 - 2, 10 + 2, E1),
]
sol = shapely.unary_union([Polygon(l) for l in bh.solar.project().to_polygons() if len(l) >= 3]).buffer(0)
shapely.prepare(sol)
solar_cov = (shapely.area(shapely.intersection(cells, sol)) / (STUD * STUD)).reshape(NX, NY)

def zb_of(z): return int(round(z / PLATE)) + 1
roof_cells = {}     # (i, j) -> (top, zb, d, dirs, rid)
for rid, (kind, x0, x1, y0, y1, z) in enumerate(ROOFS):
    i0, i1 = int(round((x0 - X0) / STUD)), int(round((x1 - X0) / STUD))
    j0, j1 = int(round((y0 - Y0) / STUD)), int(round((y1 - Y0) / STUD))
    zb = zb_of(z)
    for i in range(max(i0, 0), min(i1, NX)):
        for j in range(max(j0, 0), min(j1, NY)):
            if kind == "hip":
                ds = {"+i": i - i0, "-i": i1 - 1 - i, "+j": j - j0, "-j": j1 - 1 - j}
            else:
                ds = {"+j": j - j0}
            d = min(ds.values()); dirs = [k_ for k_, v in ds.items() if v == d]
            top = zb + 1 + 2 * (d // 2) + 2
            cur = roof_cells.get((i, j))
            if cur is None or top > cur[0] or (top == cur[0] and zb > cur[1]):
                roof_cells[(i, j)] = (top, zb, d, dirs, rid)
# lower tiers stay under higher tiers' eaves: keep a second roof per cell if the layers don't overlap
lower = {}
for rid, (kind, x0, x1, y0, y1, z) in enumerate(ROOFS):
    if zb_of(z) > 15: continue
    i0, i1 = int(round((x0 - X0) / STUD)), int(round((x1 - X0) / STUD))
    j0, j1 = int(round((y0 - Y0) / STUD)), int(round((y1 - Y0) / STUD))
    zb = zb_of(z)
    for i in range(max(i0, 0), min(i1, NX)):
        for j in range(max(j0, 0), min(j1, NY)):
            ds = ({"+i": i - i0, "-i": i1 - 1 - i, "+j": j - j0, "-j": j1 - 1 - j} if kind == "hip" else {"+j": j - j0})
            d = min(ds.values()); dirs = [k_ for k_, v in ds.items() if v == d]
            top = zb + 1 + 2 * (d // 2) + 2
            cur = lower.get((i, j))
            if cur is None or top > cur[0]: lower[(i, j)] = (top, zb, d, dirs, rid)
layers_of = defaultdict(list)
for (i, j), v in roof_cells.items(): layers_of[(i, j)].append(v)
for (i, j), v in lower.items():
    hi = roof_cells[(i, j)]
    if hi[1] > v[0] and v not in layers_of[(i, j)]: layers_of[(i, j)].append(v)

body_white = (grid == "white") | (grid == "dkbrown") | (grid == "tblack") | (grid == "nougat")
roofmask = np.zeros(grid.shape, bool)
pierce = set()
INW = {"+i": (1, 0), "-i": (-1, 0), "+j": (0, 1), "-j": (0, -1)}
slope_cells = {}    # (i,j,zb) -> info, for pairing
for (i, j), lst in layers_of.items():
    for (top, zb, d, dirs, rid) in lst:
        if (i, j) in CHIM:
            if zb < 15:
                grid[i, j, zb] = "black"; roofmask[i, j, zb] = True; protect[i, j, zb] = True
                grid[i, j, zb + 1:CH_TOP + 1] = "white"; protect[i, j, zb + 1:CH_TOP + 1] = True
            continue
        if body_white[i, j, top - 1:].any() and body_white[i, j, zb - 3:zb].any() and (grid[i, j, top:] == "white").any():
            pierce.add((i, j)); continue                          # wall/chimney rises through the roof here: wall wins
        clash = any(grid[i, j, k_] not in ("", "white", "dkbrown", "tblack", "nougat") for k_ in range(top - 2, top))
        grid[i, j, zb:top - 2] = "black"; roofmask[i, j, zb:top - 2] = True
        protect[i, j, max(zb, top - 6):top - 2] = True
        if clash:                             # e.g. the pergola deck over the family-room lean-to: pergola wins
            continue
        grid[i, j, top - 2:top] = ""
        slope_cells[(i, j, zb)] = (top, d, dirs, rid)
ridge_d = {}   # each roof's own ridge depth (from its footprint, not from the cells it wins where roofs overlap)
for rid, (kind, x0, x1, y0, y1, z) in enumerate(ROOFS):
    ni = int(round((x1 - X0) / STUD)) - int(round((x0 - X0) / STUD))
    nj = int(round((y1 - Y0) / STUD)) - int(round((y0 - Y0) / STUD))
    ridge_d[rid] = (min(ni, nj) - 1) // 2 if kind == "hip" else nj - 1
    if kind == "hip" and abs(ni - nj) <= 2: ridge_d[rid] += 1     # near-square hip: only the very top gets a full cap
# pair cells into 1x2 grille slopes (outer cell d even + inner neighbour d+1), leftovers get 1x1 cheese
used = set()
for (i, j, zb), (top, d, dirs, rid) in sorted(slope_cells.items(), key=lambda kv: kv[1][1]):
    if (i, j, zb) in used: continue
    col = "blue" if solar_cov[i, j] > 0.3 else "black"
    placed = False
    if d % 2 == 0:
        for dr in dirs:
            a, b = INW[dr]; q = (i + a, j + b, zb)
            if q in slope_cells and q not in used and slope_cells[q][3] == rid and slope_cells[q][1] == d + 1 \
                    and dr in slope_cells[q][2] and slope_cells[q][0] == top:
                lo_i, lo_j = min(i, i + a), min(j, j + b)
                if spec[lo_i:lo_i + 1 + abs(a), lo_j:lo_j + 1 + abs(b), top - 2:top].any(): continue
                grille(col, lo_i, lo_j, top - 2, dr); used |= {(i, j, zb), q}; placed = True; break
    if not placed:
        if spec[i, j, top - 2:top].any(): continue
        # Steep 1x1 slopes here stuck up like teeth. Ridges get a flat cap (plate + tile) level with the
        # slope tops; hip corners and valleys a single tile at mid-slope height, so the hip and valley
        # lines read as shallow flat seams rather than raised steps.
        own = all(slope_cells.get((i + a_, j + b_, zb), (0, 0, 0, -1))[3] == rid for a_, b_ in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if d >= ridge_d[rid] - 1 and own:      # a true ridge, not a spot where another roof cuts in
            grid[i, j, top - 2:top] = "black"; roofmask[i, j, top - 2] = True
        else:
            grid[i, j, top - 2] = "black"
        used.add((i, j, zb))
print("roof slopes:", sum(1 for s in specials if s["pid"] == "61409"), "grille")

# ------------------------------------------------------------------ hollow out
HOUSE2D = np.isin(grid[:, :, 2], ["white", "dkbrown", "nougat", "tblack", "tclear"]) & np.isin(grid[:, :, 6], ["white", "dkbrown", "nougat", "tblack", "tclear"])
filled = grid != ""
inner = np.zeros_like(filled)
inner[1:-1, 1:-1, 1:-1] = (filled[1:-1, 1:-1, 1:-1] & filled[2:, 1:-1, 1:-1] & filled[:-2, 1:-1, 1:-1]
                           & filled[1:-1, 2:, 1:-1] & filled[1:-1, :-2, 1:-1] & filled[1:-1, 1:-1, 2:] & filled[1:-1, 1:-1, :-2])
inner[:, :, 0] = False
remove = inner & ~protect & ~spec & (np.isin(grid, ["white", "dkbrown", "nougat", "tblack"]) | roofmask)   # decks and paving stay solid
grid[remove] = ""
# roof columns: drop structure deeper than the 4 support plates under each slope
for (i, j, zb), (top, d, dirs, rid) in slope_cells.items():
    for k in range(zb, max(zb, top - 6)):
        if grid[i, j, k] == "black" and not spec[i, j, k] and not protect[i, j, k]: grid[i, j, k] = ""
# eave plate kept under the two outer slope courses
for (i, j, zb), (top, d, dirs, rid) in slope_cells.items():
    if d <= 3 and grid[i, j, zb] == "": grid[i, j, zb] = "black"

# walls that rise through a roof (chimney, tower) need a column under them down to something solid
for (i, j) in pierce:
    ks = [k for k in range(4, NZ) if grid[i, j, k] == "white"]
    if not ks: continue
    k = ks[0] - 1
    while k > 0 and grid[i, j, k] == "":
        grid[i, j, k] = "white"; k -= 1

# ------------------------------------------------------------------ merge into standard parts
SIZES1 = {"brick": [1, 2, 3, 4, 6, 8, 10, 12], "plate": [1, 2, 3, 4, 6, 8, 10, 12], "tile": [1, 2, 3, 4, 6, 8]}
SMALL = {"dkbrown", "rbrown", "nougat", "azure", "blue", "dkgray"}
TSIZES = {"tbrick": [1, 2, 4, 6], "tplate": [1, 2, 3, 4]}
PID = {
    "brick": {(1, 1): "3005", (1, 2): "3004", (1, 3): "3622", (1, 4): "3010", (1, 6): "3009", (1, 8): "3008", (1, 10): "6111", (1, 12): "6112",
              (2, 2): "3003", (2, 3): "3002", (2, 4): "3001", (2, 6): "2456", (2, 8): "3007"},
    "plate": {(1, 1): "3024", (1, 2): "3023", (1, 3): "3623", (1, 4): "3710", (1, 6): "3666", (1, 8): "3460", (1, 10): "4477", (1, 12): "60479",
              (2, 2): "3022", (2, 3): "3021", (2, 4): "3020", (2, 6): "3795", (2, 8): "3034"},
    "tile": {(1, 1): "3070b", (1, 2): "3069b", (1, 3): "63864", (1, 4): "2431", (1, 6): "6636", (1, 8): "4162",
             (2, 2): "3068b", (2, 3): "26603", (2, 4): "87079", (2, 6): "69729"},
    "tbrick": {(1, 1): "3005", (1, 2): "3065", (1, 4): "3066", (1, 6): "3067"},
    "tplate": {(1, 1): "3024", (1, 2): "3023", (1, 3): "3623", (1, 4): "3710"},
}
H = {"brick": 3, "tbrick": 3, "plate": 1, "tplate": 1, "tile": 1}
def sizes_for(col, kind):
    if kind in TSIZES: return TSIZES[kind]
    s = SIZES1[kind]
    return [n for n in s if n <= 6] if col in SMALL else s
def pair_ok(col, kind, n):
    return (2, n) in PID[kind] and col not in TRANS and not (col in SMALL and n > 4)
TILE_COLS = {"ltgray", "azure", "black", "dkgray", "dkbrown"}
ROOF2D = np.zeros((NX, NY), bool)
for (i, j) in list(roof_cells) + list(lower): ROOF2D[i, j] = True


def tileable(k):
    """Cells on layer k whose top should be smooth if nothing sits on them: paving, water, black,
    and wall tops among the roofs (bare white studs there read as a building mistake)."""
    return np.isin(grid[:, :, k], list(TILE_COLS)) | ((grid[:, :, k] == "white") & ROOF2D & (k >= 4))


def segment(L, joints, sizes):
    INF = 1e9; dp = [0] + [INF] * L; back = [0] * (L + 1)
    for b in range(1, L + 1):
        for n in sizes:
            if n > b: break
            a = b - n
            c = dp[a] + 1 + (4 if (a > 0 and a in joints) else 0)
            if c < dp[b]: dp[b] = c; back[b] = n
    out, b = [], L
    while b > 0: out.append((b - back[b], back[b])); b -= back[b]
    return out[::-1]

def merge(mask, below, parity, h):
    """mask: 2D keys 'col|kind'. Returns list of (i, j, w, d, key)."""
    xl = np.zeros(mask.shape, int); yl = np.zeros(mask.shape, int)
    for j in range(NY):
        i = 0
        while i < NX:
            if mask[i, j] == "": i += 1; continue
            e = i
            while e < NX and mask[e, j] == mask[i, j]: e += 1
            xl[i:e, j] = e - i; i = e
    for i in range(NX):
        j = 0
        while j < NY:
            if mask[i, j] == "": j += 1; continue
            e = j
            while e < NY and mask[i, e] == mask[i, j]: e += 1
            yl[i, j:e] = e - j; j = e
    orient = np.where((np.minimum(xl, yl) == 1), np.where(xl >= yl, 0, 1), parity)
    # a cell whose run along its direction is just itself would become a lone 1x1 on a single stud:
    # turn it to join a same-colour run the other way instead
    for i in range(NX):
        for j in range(NY):
            key = mask[i, j]
            if key == "": continue
            ax = orient[i, j]
            nb = [(i - 1, j), (i + 1, j)] if ax == 0 else [(i, j - 1), (i, j + 1)]
            if any(0 <= a < NX and 0 <= b < NY and mask[a, b] == key and orient[a, b] == ax for a, b in nb): continue
            other = [(i, j - 1), (i, j + 1)] if ax == 0 else [(i - 1, j), (i + 1, j)]
            if any(0 <= a < NX and 0 <= b < NY and mask[a, b] == key and orient[a, b] == 1 - ax for a, b in other):
                orient[i, j] = 1 - ax
    pieces = []
    for ax in (0, 1):
        A, B = (NX, NY) if ax == 0 else (NY, NX)
        for b_ in range(B):
            a = 0
            while a < A:
                ij = (a, b_) if ax == 0 else (b_, a)
                if mask[ij] == "" or orient[ij] != ax: a += 1; continue
                key = mask[ij]; e = a
                while e < A:
                    q = (e, b_) if ax == 0 else (b_, e)
                    if mask[q] != key or orient[q] != ax: break
                    e += 1
                L = e - a
                cellsr = [((a + t, b_) if ax == 0 else (b_, a + t)) for t in range(L)]
                joints = {t for t in range(1, L) if below[cellsr[t - 1]] == 0 or below[cellsr[t]] == 0 or below[cellsr[t - 1]] != below[cellsr[t]]}
                col, kind = key.split("|")
                for s0, n in segment(L, joints, sizes_for(col, kind)):
                    pieces.append([ax, a + s0, b_, n, key])
                a = e
    # pair parallel neighbours into 2-wide parts
    idx = {(p[0], p[1], p[2], p[3], p[4]): n for n, p in enumerate(pieces)}
    gone = set(); out = []
    for n, (ax, a, b_, L, key) in enumerate(pieces):
        if n in gone: continue
        col, kind = key.split("|")
        m = idx.get((ax, a, b_ + 1, L, key))
        if m is not None and m not in gone and pair_ok(col, kind, L) and L >= 2:
            gone.add(m); wide = 2
        else: wide = 1
        if ax == 0: out.append((a, b_, L, wide, key))
        else: out.append((b_, a, wide, L, key))
    return out

def build():
    parts = []
    pid_map = np.zeros(grid.shape, np.int32)
    for n_, s_ in enumerate(specials):
        pid_map[s_["i"]:s_["i"] + s_["w"], s_["j"]:s_["j"] + s_["d"], s_["k"]:s_["k"] + s_["h"]] = 1_000_000 + n_
    claimed = spec.copy()
    for k in range(NZ):
        below = pid_map[:, :, k - 1] if k > 0 else np.ones((NX, NY), np.int32)
        if k >= 1 and (k - 1) % 3 == 0 and k + 2 < NZ:
            b0, b1, b2 = grid[:, :, k], grid[:, :, k + 1], grid[:, :, k + 2]
            top_exposed = (k + 3 >= NZ) | (grid[:, :, min(k + 3, NZ - 1)] == "")
            ok = (b0 != "") & (b0 == b1) & (b1 == b2) & ~claimed[:, :, k] & ~claimed[:, :, k + 1] & ~claimed[:, :, k + 2]
            ok &= ~(tileable(k + 2) & top_exposed)
            ok &= ~(roofmask[:, :, k] | roofmask[:, :, k + 1] | roofmask[:, :, k + 2])   # roof rings: plates only, so they can bridge steps
            mask = np.where(ok, np.char.add(b0.astype(str), np.where(np.isin(b0, list(TRANS)), "|tbrick", "|brick")), "")
            mask = np.where(ok, mask, "").astype(object)
            for (i, j, w, d, key) in merge(mask, below, ((k - 1) // 3) % 2, 3):
                col, kind = key.split("|")
                parts.append(dict(kind=kind, i=i, j=j, k=k, w=w, d=d, col=col))
                claimed[i:i + w, j:j + d, k:k + 3] = True
                pid_map[i:i + w, j:j + d, k:k + 3] = len(parts)
        lay = grid[:, :, k]
        free = (lay != "") & ~claimed[:, :, k]
        above = grid[:, :, k + 1] if k + 1 < NZ else np.full((NX, NY), "", object)
        tile = tileable(k) & (above == "")
        kinds = np.where(np.isin(lay, list(TRANS)), "|tplate", np.where(tile, "|tile", "|plate"))
        mask = np.where(free, np.char.add(lay.astype(str), kinds), "").astype(object)
        for (i, j, w, d, key) in merge(mask, below, k % 2, 1):
            col, kind = key.split("|")
            parts.append(dict(kind=kind, i=i, j=j, k=k, w=w, d=d, col=col))
            claimed[i:i + w, j:j + d, k] = True
            pid_map[i:i + w, j:j + d, k] = len(parts)

    # ------------------------------------------------------------------ all parts -> LDraw placements
    placed = []   # (pid, col, X, Y, Z, rot, kbottom, h, i, j, w, d)
    for p in parts:
        a, b = sorted((p["w"], p["d"])); pid = PID[p["kind"]][(a, b)]; h = H[p["kind"]]
        placed.append((pid, p["col"], (p["i"] + p["w"] / 2) * 20, -(p["k"] + h) * 8, (p["j"] + p["d"] / 2) * 20,
                       0 if p["w"] >= p["d"] else 1, p["k"], h, p["i"], p["j"], p["w"], p["d"], p["kind"]))
    for s in specials:
        Y = -(s["k"] * 8) if s["origin"] == "bottom" else -(s["k"] + s["h"]) * 8
        kind = "slope" if s["pid"] in ("61409", "54200") else ("tile" if s["pid"] in ("3069b", "26603", "2412b", "27507") else "special")
        if s["origin"] == "corner": X_, Z_ = (s["i"] + s["w"]) * 20, (s["j"] + s["d"]) * 20
        else: X_, Z_ = (s["i"] + s["w"] / 2) * 20, (s["j"] + s["d"] / 2) * 20
        placed.append((s["pid"], s["col"], X_, Y, Z_, s["rot"], s["k"], s["h"],
                       s["i"], s["j"], s["w"], s["d"], kind))
    # two 32x32 baseplates underneath (the model is 61 studs long; 3 spare studs at the north end)
    BASE = [("3811", "ltgray", 16 * 20, 0, 16 * 20, 0, -1, 1, 0, 0, 32, 32, "base"),
            ("3811", "ltgray", 48 * 20, 0, 16 * 20, 0, -1, 1, 32, 0, 32, 32, "base")]
    placed = BASE + placed

    # ------------------------------------------------------------------ checks: floating parts / connectivity
    def studs_up(kind): return kind not in ("tile", "slope")
    occ = {}
    for n, p in enumerate(placed):
        pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind = p
        for a in range(i, i + w):
            for b in range(j, j + d):
                occ[(a, b, k)] = n          # bottom layer cell
    parent = list(range(len(placed)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for n, p in enumerate(placed):
        pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind = p
        if not studs_up(kind): continue
        for a in range(i, i + w):
            for b in range(j, j + d):
                m = occ.get((a, b, k + h))
                if m is not None: parent[find(m)] = find(n)
    roots = Counter(find(n) for n in range(len(placed)))
    main = roots.most_common(1)[0][0]
    floating = [placed[n] for n in range(len(placed)) if find(n) != main]
    return parts, placed, floating, [n for n in range(len(placed)) if find(n) != main]

house2d = HOUSE2D
for it in range(8):
    parts, placed, floating, fidx = build()
    print(f"  pass {it}: {len(placed)} parts, {len(floating)} not attached")
    if not floating: break
    drop_specs = set()
    for p in floating:
        pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind = p
        if kind == "base": continue
        cellsf = [(a_, b_) for a_ in range(i, i + w) for b_ in range(j, j + d)]
        if all(house2d[a_, b_] for a_, b_ in cellsf) and k > 1:
            fillc = "black" if (kind == "slope" or roofmask[i, j, k] or col in TRANS or col == "torange") else col
            for a_, b_ in cellsf:
                z = k - 1
                while z > 0 and grid[a_, b_, z] == "":
                    grid[a_, b_, z] = fillc; protect[a_, b_, z] = True; z -= 1
        else:
            if kind in ("slope", "special", "tile") and any(sp["i"] == i and sp["j"] == j and sp["k"] == k and sp["pid"] == pid for sp in specials):
                for n_, sp in enumerate(specials):
                    if sp["i"] == i and sp["j"] == j and sp["k"] == k and sp["pid"] == pid: drop_specs.add(n_)
            for a_, b_ in cellsf:
                grid[a_, b_, k:k + h] = ""; spec[a_, b_, k:k + h] = False
    specials[:] = [sp for n_, sp in enumerate(specials) if n_ not in drop_specs]
print(f"parts: {len(placed)} ({len(parts)} merged + {len(specials)} special + 2 baseplates); not attached to the base: {len(floating)}")
fl = Counter((p[0], p[1], p[6]) for p in floating)
for kk, v in fl.most_common(12): print("   floating", kk, v)

# ------------------------------------------------------------------ exports
R_ = [np.eye(3), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), np.diag([-1, 1, -1]), np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])]
NAMES = {"3005": "Brick 1x1", "3004": "Brick 1x2", "3622": "Brick 1x3", "3010": "Brick 1x4", "3009": "Brick 1x6", "3008": "Brick 1x8",
         "6111": "Brick 1x10", "6112": "Brick 1x12", "3003": "Brick 2x2", "3002": "Brick 2x3", "3001": "Brick 2x4", "2456": "Brick 2x6",
         "3007": "Brick 2x8", "3024": "Plate 1x1", "3023": "Plate 1x2", "3623": "Plate 1x3", "3710": "Plate 1x4", "3666": "Plate 1x6",
         "3460": "Plate 1x8", "4477": "Plate 1x10", "60479": "Plate 1x12", "3022": "Plate 2x2", "3021": "Plate 2x3", "3020": "Plate 2x4",
         "3795": "Plate 2x6", "3034": "Plate 2x8", "3070b": "Tile 1x1", "3069b": "Tile 1x2", "63864": "Tile 1x3", "2431": "Tile 1x4",
         "6636": "Tile 1x6", "4162": "Tile 1x8", "3068b": "Tile 2x2", "26603": "Tile 2x3", "87079": "Tile 2x4", "69729": "Tile 2x6",
         "3065": "Brick 1x2 without bottom tube", "3066": "Brick 1x4 without bottom tubes", "3067": "Brick 1x6 without bottom tubes",
         "61409": "Slope 18 2x1x2/3 grille", "54200": "Slope 30 1x1x2/3 (cheese)", "6141": "Plate 1x1 round", "4032a": "Plate 2x2 round",
         "2412b": "Tile 1x2 grille", "3811": "Baseplate 32x32", "48092": "Brick round corner 4x4 macaroni wide",
         "27507": "Tile round corner 4x4 macaroni wide"}
CNAME = {"white": "White", "black": "Black", "dkbrown": "Dark Brown", "rbrown": "Reddish Brown", "nougat": "Medium Nougat", "ltgray": "Light Bluish Gray",
         "dkgray": "Dark Bluish Gray", "green": "Green", "azure": "Medium Azure", "blue": "Dark Blue", "tblack": "Trans-Black",
         "tclear": "Trans-Clear", "torange": "Trans-Orange"}
def ldr_text():
    lines = ["0 House in bricks (generated by lego/legoize.py from build_house.py)", "0 Name: house.ldr",
             "0 Author: house-model", "0 !LDRAW_ORG Unofficial_Model"]
    order = sorted(range(len(placed)), key=lambda n: (placed[n][6], placed[n][8], placed[n][9], placed[n][0]))
    last = None
    for n in order:
        pid, col, X, Y, Z, rot, k, h, *_ = placed[n]
        if last is not None and k != last:
            lines.append("0 STEP")          # one build step per plate layer
        last = k
        lines.append(f"1 {COL[col][0]} {X:g} {Y:g} {Z:g} " + " ".join(f"{v:g}" for v in R_[rot].flatten()) + f" {pid}.dat")
    lines.append("0 STEP")
    return "\n".join(lines) + "\n"


BRICKLINK_ID = {"4032a": "4032"}     # LDraw file names that differ from BrickLink item numbers
cnt = Counter((p[0], p[1]) for p in placed)


def partslist_text():
    rows = ["part,description,color,qty"]
    for (pid, col), n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        rows.append(f"{BRICKLINK_ID.get(pid, pid)},{NAMES[pid]},{CNAME[col]},{n}")
    return "\n".join(rows) + "\n"


kinds = Counter(p[12] for p in placed)
print("by kind:", dict(kinds))
print("by colour:", dict(Counter(p[1] for p in placed)))
print("distinct part/colour lots:", len(cnt))

if __name__ == "__main__":
    for name, text in (("house.ldr", ldr_text()), ("partslist.csv", partslist_text())):
        with open(os.path.join(HERE, name), "w") as f:
            f.write(text)
    print("wrote lego/house.ldr and lego/partslist.csv")
