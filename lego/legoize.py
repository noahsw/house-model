"""House model -> a buildable LEGO layout (real parts, LDraw output).

Scale: 1 stud = 2 ft, 1 plate = 0.8 ft (a brick is 2.4 ft), so the 61 x 32 stud lot sits framed on
two 32 x 32 baseplates (64 x 32 studs, with tiled sidewalk/apron borders).

  - walls, paving, turf and water: build_house.py's colour layers, voxelized per plate
  - roofs: rebuilt from the same hip/shed parameters as stepped black tile courses with staggered seams (the
    house's black laminated architectural shingles), smooth 18-degree slopes (5404) for the solar arrays
  - windows: see-through trans-black (no backing, so they show the rooms); garage door: 4-column trans-clear grid
  - the roof and the upstairs swing open on hinges along the back wall (three sections joined only by hinges)
  - hand-placed: curved corner wall (macaroni bricks), spa, chimney, balcony columns, gates & caps,
    pergola beams, outdoor TV, kitchen/BBQ appliance fronts, furniture, closed umbrella, fire pits
  - bricks/plates/tiles merged in running bond; exposed paving, water, trim and wall tops get tiles
  - every part connects to the baseplates through studs at the build step it is placed

Run:  .venv/bin/python lego/legoize.py      -> lego/house.ldr, lego/partslist.csv
Then: .venv/bin/python lego/build_viewer.py -> lego/model.json (fetches LDraw parts once)
"""
import sys, os, math
from collections import Counter, defaultdict, deque
import numpy as np
import shapely
from shapely.geometry import Polygon, box as sbox

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import build_house as bh

STUD, PLATE = 2.0, 0.8
X0, Y0 = -24.6, -34.0       # 1-stud side-street sidewalk on the south + 2-stud border on the north = full 64 x 32
NX, NY = 64, 32
NZ = 44
def ci(x): return int(math.floor((x - X0) / STUD))
def cj(y): return int(math.floor((y - Y0) / STUD))

COL = {  # key: (LDraw code, hex, opacity)
    "white": (15, "#f2f3f2", 1), "black": (0, "#1b2a34", 1), "dkbrown": (308, "#352100", 1),
    "nougat": (84, "#aa7d55", 1), "ltgray": (71, "#a0a5a9", 1), "dkgray": (72, "#6c6e68", 1),
    "green": (2, "#237841", 1), "azure": (322, "#36aebf", 1), "blue": (272, "#0a3463", 1),
    "tblack": (40, "#635f52", 0.72), "tclear": (47, "#fcfcfc", 0.45), "torange": (57, "#f08f1c", 0.8),
    "tred": (36, "#c91a09", 0.75), "rbrown": (70, "#582a12", 1),
}
TRANS = {"tblack", "tclear", "torange", "tred"}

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
grid[0, :, 0] = "ltgray"            # side-street sidewalk framing the south baseplate edge
grid[NX - 2:, :, 0] = "ltgray"      # smooth apron border framing the north baseplate edge
for k in range(1, NZ):
    z0 = (k - 1) * PLATE
    if z0 > bh.H_UP + 8.5: break
    zs = [z0 + 0.15, z0 + 0.4, z0 + 0.65]
    cov = {n: coverage(m, zs) for n, m in VOX.items()}
    tot = sum(cov.values())
    c = np.full((NX, NY), "", dtype=object)
    for i in range(1, NX - 2):
        for j in range(NY):
            if tot[i, j] < 0.2: continue
            wall = cov["white"][i, j] + cov["dkbrown"][i, j] + cov["tblack"][i, j] + cov["nougat"][i, j]
            if cov["dkbrown"][i, j] >= 0.15 and cov["dkbrown"][i, j] > cov["tblack"][i, j]: c[i, j] = "dkbrown"
            elif cov["tblack"][i, j] > 0.03 and wall > 0.2: c[i, j] = "tblack"
            elif cov["frame"][i, j] > 0.05 and cov["white"][i, j] + cov["frame"][i, j] > 0.25: c[i, j] = "frame"
            elif cov["dkbrown"][i, j] > 0.05 and cov["white"][i, j] + cov["dkbrown"][i, j] > 0.25: c[i, j] = "dkbrown"
            elif cov["nougat"][i, j] > 0.05: c[i, j] = "nougat"
            elif cov["white"][i, j] >= 0.25: c[i, j] = "white"
            elif cov["green"][i, j] > 0.3: c[i, j] = "green"
            elif cov["azure"][i, j] > 0.35: c[i, j] = "azure"
            else: c[i, j] = max(cov, key=lambda n: cov[n][i, j])
    grid[:, :, k] = c
print("voxelized")

# ------------------------------------------------------------------ hand fixes
protect = np.zeros(grid.shape, bool)
# spa: a 1-stud gray rim one plate above the pool's coping (level with the lounge turf), 3x3 water one plate below it
si0, sj0 = ci(bh.SPA[0]) + 1, cj(bh.SPA[1])
grid[si0 - 1:si0 + 4, sj0 - 1:sj0 + 4, 1:] = ""
grid[si0 - 1:si0 + 4, sj0 - 1:sj0 + 4, 0:2] = "ltgray"
grid[si0:si0 + 3, sj0:sj0 + 3, 0] = "azure"
grid[si0:si0 + 3, sj0:sj0 + 3, 1] = ""

# curved corner wall: real curved "macaroni" bricks (4x4, 1 stud thick) centred on a stud corner near the fire pit
CI, CJ = 5, 6                    # curve centre (stud-grid corner); straight walls continue from i=1 and j=2
band = set()
for i in range(1, CI):
    for j in range(CJ - 4, CJ):
        r = math.hypot(i + .5 - CI, j + .5 - CJ)
        grid[i, j, 1:] = ""; grid[i, j, 0] = "ltgray"
        if r < 2.95:
            grid[i, j, 1] = "ltgray"
            grid[i, j, 2] = "green"                            # lounge turf (the curved couch stands on it)
        elif r < 4.2: band.add((i, j))
def arc_centre(i, j, w, d, rot=1):
    """The footprint corner a 4x4 curved "macaroni" piece is centred on, for its LDraw rotation (R_[rot])."""
    return {0: (i, j + d), 1: (i + w, j + d), 2: (i + w, j), 3: (i, j)}[rot]
def arc_cells(i, j, w, d, rot=1):
    """Studs under a 4x4 curved "macaroni" piece whose footprint starts at (i, j): the 1-stud ring around the
    footprint corner the curve is centred on, the same band the corner walls use."""
    ci_, cj_ = arc_centre(i, j, w, d, rot)
    return sorted((a, b) for a in range(i, i + w) for b in range(j, j + d)
                  if 2.95 <= math.hypot(a + .5 - ci_, b + .5 - cj_) < 4.2)
for i in range(0, CI + 3):
    if i < CI: grid[i, CJ - 5, 1:] = ""                         # nothing outside the curve on the sidewalk
grid[1, CJ:CJ + 2, 1:8] = "white"; grid[CI:CI + 2, CJ - 4, 1:8] = "white"

# west-window frames: keep a one-plate dark sill right under each window; the rest becomes wall
fr = grid == "frame"
sill = fr & np.concatenate([np.roll(grid == "tblack", -1, axis=2)[:, :, :-1], np.zeros((NX, NY, 1), bool)], axis=2)
grid[fr] = "white"
grid[sill] = "dkbrown"

# trim bands ~5 in proud of the wall snap onto the wall face (skip the overhanging SW balcony skirt, handled cleanly below)
for k in range(2, NZ):
    for i in range(1, NX - 2):
        for j in range(NY):
            if grid[i, j, k] != "dkbrown" or grid[i, j, k - 1] != "": continue
            for a_, b_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (i + a_, j + b_)
                if 0 <= q[0] < NX and 0 <= q[1] < NY and grid[q[0], q[1], k] in ("white", "tblack", "nougat", "dkbrown") \
                        and grid[q[0], q[1], k - 1] != "":
                    grid[q[0], q[1], k] = "dkbrown"; grid[i, j, k] = ""; break
# upper-floor front prairie band (z = 10.2..10.7) sits cleanly on k = 14 without bleeding a corner stud into k = 13
for i in range(ci(39.0), ci(61.5) + 1):
    if grid[i, cj(-9.0), 13] == "dkbrown" and grid[i, cj(-9.0), 14] == "dkbrown":
        grid[i, cj(-9.0), 13] = "white"

# SW balcony: crisp overhanging box (k=10..17) + all 7 columns (4 south + SW corner + 2 west) + trans-black balcony doors
bi0, bi1 = ci(-0.3), ci(8.5)         # i = 12..16
bj0, bj1 = cj(7.5), cj(24.4) - 1     # j = 20..28: flush with the back wall, so nothing sits behind the upstairs hinge line
grid[bi0:bi1 + 1, bj0:bj1 + 1, 10:18] = ""
grid[bi0:bi1 + 1, bj1 + 1, 10:25] = ""   # nothing of the balcony behind the back wall line
for i in range(bi0, bi1 + 1):
    for j in range(bj0, bj1 + 1):
        edge = (i == bi0) or (j == bj1) or (j == bj0 and i < bi1)
        grid[i, j, 11:14] = "white"; protect[i, j, 11:14] = True
        if edge:
            grid[i, j, 10] = "dkbrown"; protect[i, j, 10] = True
            grid[i, j, 14:17] = "white"; protect[i, j, 14:17] = True
            grid[i, j, 17] = "dkbrown"; protect[i, j, 17] = True
# the back columns stand one stud in from the back edge: the roof's hinge line runs along j = bj1 and its eave
# swings down through the top of anything standing on that row
for (ci_, cj_) in [(bi0, 21), (bi0, 23), (bi0, 25), (bi0, 27), (bi0 + 2, bj1 - 1), (bi1, bj1)]:
    grid[ci_, cj_, 14:25] = "white"; protect[ci_, cj_, 14:25] = True
# recessed balcony east wall (i = bi1 = 16) with glass balcony doors (j = 22..26) and window (j = 27)
grid[bi1, 21:29, 14:25] = "white"; protect[bi1, 21:29, 14:25] = True
grid[bi1, 22:26, 14:23] = "tblack"; protect[bi1, 22:26, 14:23] = True
grid[bi1, 27, 17:23] = "tblack"; protect[bi1, 27, 17:23] = True

# front entry recessed double doors (3 studs wide at j = 12, between living-room pier and stair tower)
ei0, ei1 = ci(21.5), ci(26.5)        # i = 23..25
grid[ei0:ei1 + 1, 10:12, 1:10] = ""  # open entry porch alcove
grid[ei0:ei1 + 1, 12, 1:9] = "tblack"; protect[ei0:ei1 + 1, 12, 1:9] = True
grid[ei0:ei1 + 1, 12, 9] = "dkbrown"; protect[ei0:ei1 + 1, 12, 9] = True

# pergola wall & stone bump-out: close diagonal stone corner, keep stone under casements, add corner outdoor TV
grid[ci(49.6):ci(57.6), 11, 1:4] = "nougat"; protect[ci(49.6):ci(57.6), 11, 1:4] = True
grid[ci(58.0), 11, 1:10] = "nougat"; protect[ci(58.0), 11, 1:10] = True
grid[ci(55.5):ci(58.0), 10, 5:8] = "black"; protect[ci(55.5):ci(58.0), 10, 5:8] = True   # outdoor TV in right corner

# garage door: stone piers on both flanks + 4-column frosted glass grid (built from aligned 1x2 trans-clear plates)
gi0, gi1 = ci(70.0), ci(86.0)        # 8 studs wide (i = 47..54)
grid[gi0 - 2:gi0, 11, 1:9] = "nougat"; protect[gi0 - 2:gi0, 11, 1:9] = True
grid[gi1, 11, 1:9] = "nougat"; protect[gi1, 11, 1:9] = True
grid[gi0:gi1, 10, 1:9] = ""
grid[gi0:gi1, 11, 1:9] = "tclear"; protect[gi0:gi1, 11, 1:9] = True
for k in (3, 6, 8):
    grid[gi0:gi1, 11, k] = "dkbrown"

# all 4 gates + symmetric pillars & 1x1 black caps (no j = 1 sidewalk overhangs, no missing boundary-straddling gates)
grid[:, 1, 1:10] = ""                # keep front sidewalk (j = 0..1) clear of overhanging pillar caps
grid[:, 2, 7:10][grid[:, 2, 7:10] == "black"] = ""   # clear voxelized cap bleed-over (e.g. (26, 2, 7)) before setting 1x1 caps
# 1) front pedestrian gate (j = 2) + driveway entrance pillars (j = 2)
fp_l, fp_r = ci(20.5), ci(26.5)
grid[fp_l + 1:fp_r, 2, 1:10] = ""
grid[fp_l, 2, 1:7] = "white"; grid[fp_l, 2, 7] = "black"
grid[fp_r, 2, 1:7] = "white"; grid[fp_r, 2, 7] = "black"
grid[fp_l + 1:fp_r, 2, 1:7] = "black"                            # 2-stud front gate (1 plate below pillar caps)
for dp_i in (ci(66.4), ci(88.5)):
    grid[dp_i, 2, 1:7] = "white"; grid[dp_i, 2, 7] = "black"
# 2) driveway side gate (i = ci(66.4), j = 7..9)
ds_i = ci(66.4)
grid[ds_i, 3:7, 1:6] = "white"; grid[ds_i, 3:7, 6:10] = ""
grid[ds_i, 7, 1:7] = "white"; grid[ds_i, 7, 7] = "black"
grid[ds_i, 8, 1:7] = "black"; grid[ds_i, 8, 7:10] = ""           # gate 1 plate below pillar caps
grid[ds_i, 9, 1:7] = "white"; grid[ds_i, 9, 7] = "black"
# 3) lounge gate (j = 7..10), in line with the outdoor kitchen's counter, so its house-side pillar is
#    offset from the kitchen roof post instead of standing beside it. Between the old gate line and the new one the
#    pool yard opens up: the kitchen walk-through leads out past the roof post onto turf.
old_i = ci(-1.0)                                # where build_house.py has the gate; voxelizes across old_i and old_i + 1
lg_i = ci(bh.KX - bh.OUT_D)                     # the counter's pool-side face
for j in range(3, 11):                          # the old gate line's outer stud becomes the edge of the lounge deck
    grid[old_i, j, :] = grid[old_i - 1, j, :]; protect[old_i, j, :] = False
for i in range(old_i + 1, lg_i):
    for j in range(3, 10):                      # pool-yard turf where the gate and the front yard were
        grid[i, j, 0] = "green"; grid[i, j, 1:] = ""; protect[i, j, :] = False
    grid[i, 10, 0:2] = "ltgray"; grid[i, 10, 2:10] = ""; protect[i, 10, :10] = False   # walk-through under the eave
    grid[i, 2, 1:8] = "white"                   # the taller lounge wall along the street runs on to the divider
grid[lg_i, 7:11, 0] = "ltgray"
grid[lg_i, 7, 1:8] = "white"; grid[lg_i, 7, 8] = "black"; protect[lg_i, 7, 1:9] = True
grid[lg_i, 8:10, 1:3] = "ltgray"; grid[lg_i, 8:10, 3:8] = "black"; protect[lg_i, 8:10, 1:8] = True
grid[lg_i, 10, 1:8] = "white"; grid[lg_i, 10, 8] = "black"; protect[lg_i, 10, 1:9] = True
grid[lg_i, 10, 9:10] = ""                       # the house-side pillar stands clear of the front wall's top course
grid[lg_i, 2, 1:8] = "white"                    # the taller lounge wall along the street runs up to the divider
# stucco divider wall (front yard | lounge) from that pillar straight to the street wall; the 0.7 ft wall is too thin to voxelize
grid[lg_i, 3:7, 1:8] = "white"; protect[lg_i, 3:7, 1:8] = True
# 4) north side-yard gate & wall by the garage (j = 11, closing the gap to the north fence)
sy_i0, sy_i1 = ci(92.0) + 1, ci(99.0)
grid[sy_i0:sy_i0 + 2, 11, 0] = "ltgray"
grid[sy_i0:sy_i0 + 2, 11, 1:8] = "black"; protect[sy_i0:sy_i0 + 2, 11, 1:8] = True
grid[sy_i0 + 2:sy_i1, 11, 0] = "ltgray"
grid[sy_i0 + 2:sy_i1, 11, 1:8] = "white"; protect[sy_i0 + 2:sy_i1, 11, 1:8] = True

# pool coping: a 1-stud ring all the way round the water. Three of its corners voxelized as turf; make them coping.
for i in range(ci(bh.POOL[0] - 1.2), ci(bh.POOL[2] + 1.2 - 0.01) + 1):
    for j in range(cj(bh.POOL[1] - 1.2), cj(bh.POOL[3] + 1.2 - 0.01) + 1):
        if grid[i, j, 0] == "green": grid[i, j, 0] = "ltgray"

# the outdoor kitchen alcove runs all the way to the house's front wall (j = 10). The measured counter stays against
# the back wall; between its end and the front wall is an open walk-through, with a post out by the pool (beside
# the gate's house-side pillar) carrying the kitchen roof. The alcove's back wall runs straight to the front wall.
KP_I, KF_J = ci(1.0), cj(-12.0)                        # post column (pool side), cupboard row (just inside the front wall)
KB_I = ci(9.0) + 1                                     # alcove back wall
for i in range(KP_I, KB_I):
    for j in (KF_J, KF_J + 1):
        grid[i, j, 0:2] = "ltgray"; grid[i, j, 2:10] = ""      # alcove paving, open up to the kitchen roof
grid[KP_I, KF_J, 1:10] = "white"; protect[KP_I, KF_J, 1:10] = True                     # the post
grid[KB_I, KF_J:KF_J + 2, 1:10] = "white"; protect[KB_I, KF_J:KF_J + 2, 1:10] = True   # back wall to the front
# the dark-brown hood on the alcove side makes the wall cell beside it look enclosed, so hollowing used to punch
# a 3-plate hole through the living room wall at j = 16: keep that wall solid
protect[ci(9.0) + 1, cj(-1.0), 7:10] = True
# the alcove's back wall (the living room's pool-side wall) stands one stud further toward the pool, in line with
# the corner of the house's front wall, so no stub of front wall sticks out past it. The counter in front of it
# is one stud deep (2 ft; the measured counter is 2 ft 8 in) and the living room gains that stud
KW_I = KB_I - 1
for j in range(KF_J, KF_J + 7):
    grid[KW_I, j, 1:10] = grid[KB_I, j, 1:10]; protect[KW_I, j, 1:10] = protect[KB_I, j, 1:10]
    grid[KB_I, j, 0:10] = grid[KB_I + 1, j, 0:10]; protect[KB_I, j, 0:10] = False
protect[KW_I, KF_J + 7, 1:10] = True      # keep the corner where it meets the alcove's back wall solid

# outdoor kitchen appliance fronts & NW patio BBQ cabinet doors (black fronts under smooth ltgray countertops)
kx_i = ci(bh.KX - bh.MID_D + 0.5)
for j_app in (13, 15, 16):
    grid[kx_i, j_app, 3:5] = "black"; protect[kx_i, j_app, 3:5] = True
    grid[kx_i, j_app, 5] = "ltgray"; protect[kx_i, j_app, 5] = True
for i_door in (ci(75.5), ci(84.0)):
    grid[i_door, cj(11.0), 2:4] = "black"; protect[i_door, cj(11.0), 2:4] = True
    grid[i_door, cj(11.0), 4] = "ltgray"; protect[i_door, cj(11.0), 4] = True

# walls stand on gray, never on a turf plate peeking out
gw = np.isin(grid[:, :, 1], ["white", "dkbrown", "nougat", "tblack", "black"]) & (grid[:, :, 0] == "green")
grid[:, :, 0][gw] = "ltgray"
# chimney: a clean 2x2 stack sitting on the kitchen roof, rising through the upper roof
CHIM = {(ci(4.6), cj(0.6)), (ci(4.6) + 1, cj(0.6)), (ci(4.6), cj(0.6) + 1), (ci(4.6) + 1, cj(0.6) + 1)}
CH_TOP = int(round((bh.H_UP + 8) / PLATE))
UP_WALL_K = range(int(math.ceil(bh.FLOOR2 / PLATE)), int(bh.H_UP / PLATE))   # upstairs wall layers
for i in range(ci(4.6) - 1, ci(4.6) + 3):
    for j in range(cj(0.6) - 1, cj(0.6) + 3):
        for k in range(10, NZ):
            # clear voxel bleed around the chimney, but never the upstairs wall itself (x >= 6 ft): clearing it
            # used to leave a 1-stud slot down the upstairs wall beside the chimney
            if k in UP_WALL_K and X0 + STUD * (i + 0.5) > 6.0: continue
            if grid[i, j, k] == "white": grid[i, j, k] = ""

# ------------------------------------------------------------------ specials (explicit parts)
specials = []      # dict(pid, col, i, j, k, w, d, h, rot, origin, xz)
spec = np.zeros(grid.shape, bool)
def add(pid, col, i, j, k, w, d, h, rot=None, origin="top", xz=None):
    if rot is None: rot = 0 if w >= d else 1
    specials.append(dict(pid=pid, col=col, i=i, j=j, k=k, w=w, d=d, h=h, rot=rot, origin=origin, xz=xz))
    grid[i:i + w, j:j + d, k:k + h] = col
    spec[i:i + w, j:j + d, k:k + h] = True
    return specials[-1]
SLOPE_ROT = {"+j": 0, "+i": 1, "-j": 2, "-i": 3}
def cheese(col, i, j, k, rise, xz=None):
    add("54200", col, i, j, k, 1, 1, 2, SLOPE_ROT[rise], "bottom", xz=xz)
def slope18(pid, col, i, j, k, rise):
    w, d = (1, 2) if rise in ("+j", "-j") else (2, 1)
    add(pid, col, i, j, k, w, d, 2, SLOPE_ROT[rise], "bottom")
def chair(i, j, k, rise, col="black"):
    add("3024", col, i, j, k, 1, 1, 1); cheese(col, i, j, k + 1, rise)
def fire_bowl(fi, fj, k0):
    """Concrete 2x2 round bowl (4032a + 18674 open-stud rim tile) with a single centred trans-orange burner."""
    grid[fi:fi + 2, fj:fj + 2, k0:] = ""
    add("4032a", "dkgray", fi, fj, k0, 2, 2, 1)
    add("18674", "dkgray", fi, fj, k0 + 1, 2, 2, 1)
    add("6141", "torange", fi + 1, fj + 1, k0 + 2, 1, 1, 1, xz=((fi + 1) * 20, (fj + 1) * 20))

# aligned 4-column 1x2 trans-clear panels across the garage door so vertical mullion seams line up cleanly
for col_idx in range(4):
    for k_glass in (1, 2, 4, 5, 7):
        add("3023", "tclear", gi0 + 2 * col_idx, 11, k_glass, 2, 1, 1, rot=0)

# pergola posts + structural pergola roof (front beam across both posts -> 2x8 rafters to wall -> cross-locked tiles)
TOWER_J0 = cj(-13.0)                 # stair tower front face (j = 10)
pg_i0, pg_i1, pg_j0, pg_j1 = ci(40.2), ci(59.4) - 1, cj(-24.6), 11   # i = 32..41 (10 wide), j = 4..11 (8 deep)
grid[pg_i0:pg_i1 + 3, pg_j0:pg_j1 + 1, 11:15] = ""
grid[pg_i0 - 1, pg_j0:TOWER_J0, 11:15] = ""   # stud column beside the tower: clear only in front of it, so the tower's
                                              # right window jamb (i = pg_i0 - 1, j >= TOWER_J0) stays solid
for x_i in (pg_i0, pg_i1):
    grid[x_i, pg_j0, 1:11] = "black"; protect[x_i, pg_j0, 1:11] = True
add("4477", "black", pg_i0, pg_j0, 11, 10, 1, 1, rot=0)              # front header beam spanning both posts
for r_i in range(pg_i0, pg_i1 + 1, 2):
    add("3034", "black", r_i, pg_j0, 12, 2, 8, 1, rot=1)             # five 2x8 rafters from front beam to house wall
for t_j in range(pg_j0, pg_j1 + 1, 2):
    add("87079", "black", pg_i0, t_j, 13, 4, 2, 1, rot=0)
    add("3068b", "black", pg_i0 + 4, t_j, 13, 2, 2, 1, rot=0)
    add("87079", "black", pg_i0 + 6, t_j, 13, 4, 2, 1, rot=0)

# the lounge's other street corner, by the outdoor kitchen and the gate: curved like the fire-pit corner (the same
# 7-plate macaroni stack). Outside the curve, where the divider wall met the street wall, is a dirt bed with two
# ~10 ft palms that reaches a stud into the front lawn; the lawn's 5-plate street wall runs on to meet the curve
LCI, LCJ = lg_i - 3, 6           # curve centre (stud-grid corner); straight walls continue along j = 2 and i = lg_i
lounge_band, palm_bed = [], [(lg_i + 1, 3), (lg_i + 1, 4)]
for i in range(LCI, LCI + 4):
    for j in range(LCJ - 4, LCJ):
        r = math.hypot(i + .5 - LCI, j + .5 - LCJ)
        grid[i, j, 1:10] = ""; grid[i, j, 0] = "ltgray"; protect[i, j, :10] = False
        if 2.95 <= r < 4.2: lounge_band.append((i, j))
        elif r >= 4.2:
            if j == 2: grid[i, j, 1:6] = "white"                   # the front lawn's street wall, up to the curve
            else: palm_bed.append((i, j))
for k_, pid_ in ((1, "48092"), (4, "48092"), (7, "27507")):
    h_ = 3 if pid_ == "48092" else 1
    specials.append(dict(pid=pid_, col="white", i=LCI, j=LCJ - 4, k=k_, w=4, d=4, h=h_, rot=0, origin="corner",
                         xz=None, cells=sorted(lounge_band)))
    for (i, j) in lounge_band: grid[i, j, k_:k_ + h_] = "white"; spec[i, j, k_:k_ + h_] = True
for (i, j) in palm_bed: grid[i, j, 0] = "dkbrown"; grid[i, j, 1:10] = ""; protect[i, j, :10] = False
def palm(i, j, extra=0, turn=0):
    """A ~10 ft palm: three reddish-brown 1x1 round bricks (plus `extra` round plates), two green 6x5 leaf
    plates crossed at 90 degrees with a 1x1 round plate between them. 12-13 plates = 9.6-10.4 ft."""
    for t in range(3): add("3062b", "rbrown", i, j, 1 + 3 * t, 1, 1, 3)
    k_ = 10
    for t in range(extra): add("6141", "rbrown", i, j, k_, 1, 1, 1); k_ += 1
    add("2417", "green", i, j, k_, 1, 1, 1, rot=turn, xz=((i + .5) * 20, (j + .5) * 20))
    add("6141", "green", i, j, k_ + 1, 1, 1, 1)
    add("2417", "green", i, j, k_ + 2, 1, 1, 1, rot=(turn + 1) % 4, xz=((i + .5) * 20, (j + .5) * 20))
palm(lg_i, 3, extra=1)
palm(lg_i + 1, 4, turn=2)
# the raised lounge is one turf area, a single plate above the pool yard (level with the spa rim and the kitchen floor):
# the old deck, its step border, the strip where the gate used to stand and the turf along the pool's street-side
# wall beside the spa all sit on that one level
for i in range(2, lg_i):
    for j in range(3, 11):
        if grid[i, j, 1] == "white" or spec[i, j, 0:4].any(): continue
        grid[i, j, 0] = "ltgray"; grid[i, j, 1] = "green"; grid[i, j, 2:4] = ""; protect[i, j, 0:4] = False
for j in range(sj0 - 1, sj0 + 6):
    if grid[2, j, 2] == "green": grid[2, j, 1] = "green"; grid[2, j, 2] = ""
DECK = 2            # lounge deck top (layer index of the first part above it)
# pool loungers (head toward the street) + round side table between them, in the middle of the lounge turf with
# room to walk between them and the curved couch
for x in (-7.0, -3.6):
    i = ci(x) + 1
    add("3710", "black", i, cj(-27.0) + 2, DECK, 1, 4, 1); cheese("black", i, cj(-27.0) + 2, DECK + 1, "-j")
i, j = ci(-5.3) + 1, cj(-25.8) + 2
add("6141", "black", i, j, DECK, 1, 1, 1); add("6141", "black", i, j, DECK + 1, 1, 1, 1)
# lounge fire pit
fire_bowl(CI - 1, CJ - 1, DECK)
# macaroni wall: two curved bricks + a curved tile = 7 plates, same as the straight walls
for k_, pid_ in ((1, "48092"), (4, "48092"), (7, "27507")):
    h_ = 3 if pid_ == "48092" else 1
    specials.append(dict(pid=pid_, col="white", i=CI - 4, j=CJ - 4, k=k_, w=4, d=4, h=h_, rot=1, origin="corner",
                         xz=None, cells=sorted(band)))
    for (i, j) in band: grid[i, j, k_:k_ + h_] = "white"; spec[i, j, k_:k_ + h_] = True
# curved sectional hugging the wall: a black curved macaroni brick (the same 4x4 piece as the wall, centred one stud
# in from the wall's centre so it sits just inside it) + a straight 1x1 end along each wall, standing on the turf
COUCH_I, COUCH_J = CI - 3, CJ - 3
couch_arc = arc_cells(COUCH_I, COUCH_J, 4, 4)
specials.append(dict(pid="48092", col="black", i=COUCH_I, j=COUCH_J, k=DECK, w=4, d=4, h=3, rot=1, origin="corner",
                     xz=None, cells=couch_arc))
for (i, j) in couch_arc:
    grid[i, j, DECK - 1] = "green"; grid[i, j, DECK:] = ""; grid[i, j, DECK:DECK + 3] = "black"; spec[i, j, DECK:DECK + 3] = True
for (i, j) in [(COUCH_I, CJ + 1), (CI + 1, COUCH_J)]:
    grid[i, j, DECK - 1] = "green"; grid[i, j, DECK:] = ""; grid[i, j, DECK:DECK + 3] = "black"; protect[i, j, DECK:DECK + 3] = True
# pergola lounge: sofa against the wall, matte-black coffee table, two armchairs angled in
add("3623", "black", ci(50.0), cj(-15.0), 1, 3, 1, 1); add("3623", "black", ci(50.0), cj(-15.0), 2, 3, 1, 1)
add("3622", "black", ci(50.0), cj(-13.0), 1, 3, 1, 3)
add("3023", "black", ci(51.0), cj(-17.0), 1, 2, 1, 1); add("3069b", "black", ci(51.0), cj(-17.0), 2, 2, 1, 1)
chair(ci(46.3), cj(-19.0), 1, "-i"); chair(ci(56.6), cj(-19.0), 1, "+i")
# NW patio: L sectional, fire pit, armchair, dining table with 8 chairs + closed white umbrella, grill
for j in range(cj(14.5), cj(24.0) + 1):
    grid[ci(79.0), j, 1:3] = "black"; protect[ci(79.0), j, 1:3] = True
for j in range(cj(14.5), cj(24.6) + 1):
    grid[ci(81.0), j, 1:4] = "black"; protect[ci(81.0), j, 1:4] = True
for i in range(ci(73.0), ci(79.0)):
    grid[i, cj(23.0), 1:3] = "black"; protect[i, cj(23.0), 1:3] = True
for i in range(ci(73.0), ci(81.0) + 1):
    grid[i, cj(24.6), 1:4] = "black"; protect[i, cj(24.6), 1:4] = True
fire_bowl(ci(75.4) - 1, cj(20.0) - 1, 1)
ax, ay = bh.PATIO_FIREPIT[0] - 4.5 * math.sqrt(0.5), bh.PATIO_FIREPIT[1] - 4.5 * math.sqrt(0.5)
chair(ci(ax), cj(ay), 1, "-i")
ti, tj = ci(88.5), cj(18.6)                      # 2 x 3 dining table with jumper-centred umbrella & end chairs
add("6141", "black", ti, tj + 1, 1, 1, 1, 1); add("6141", "black", ti + 1, tj + 1, 1, 1, 1, 1)
add("3069b", "black", ti, tj, 2, 2, 1, 1, rot=0)
add("15573", "black", ti, tj + 1, 2, 2, 1, 1, rot=0)
add("3069b", "black", ti, tj + 2, 2, 2, 1, 1, rot=0)
umb_xz = ((ti + 1) * 20, (tj + 1.5) * 20)
add("6141", "black", ti + 1, tj + 1, 3, 1, 1, 1, xz=umb_xz)
add("6141", "black", ti + 1, tj + 1, 4, 1, 1, 1, xz=umb_xz)
add("3062b", "white", ti + 1, tj + 1, 5, 1, 1, 3, xz=umb_xz)
add("4589", "white", ti + 1, tj + 1, 8, 1, 1, 3, xz=umb_xz)
for b in range(3):
    chair(ti - 1, tj + b, 1, "-i"); chair(ti + 2, tj + b, 1, "+i")
add("15573", "black", ti, tj - 1, 1, 2, 1, 1, rot=0)
cheese("black", ti + 1, tj - 1, 2, "-j", xz=((ti + 1) * 20, (tj - 0.5) * 20))
add("15573", "black", ti, tj + 3, 1, 2, 1, 1, rot=0)
cheese("black", ti + 1, tj + 3, 2, "+j", xz=((ti + 1) * 20, (tj + 3.5) * 20))
gi, gj = ci(78.6), cj(10.2)                      # grill in the gap of the BBQ counter
grid[gi:gi + 2, gj, 1:] = ""
add("3004", "black", gi, gj, 1, 2, 1, 3); add("3023", "black", gi, gj, 4, 2, 1, 1); add("2412b", "dkgray", gi, gj, 5, 2, 1, 1)

# driveway cars, parked side by side facing the street (nose at low j), built like LEGO's own micro Cybertruck: a black
# body 4 studs wide on two 2x2 wheel-pin plates (4600) with real rims and tyres (4624 + 3641) in open wheel wells.
# 1 stud = 2 ft, 1 plate = 0.8 ft. The 3641 tyres are 3.6 ft across against ~2.9 ft real, so like any micro car the
# wheels and ride height run big: the bodies stand about 6.4 (Model X) and 7.2 ft (Cybertruck) tall against 5.4 / 5.8.
# LEGO makes no matte black, so the Cybertruck is plain Black too; its triangle wedge is what tells them apart.
pin_links = []
def part_at(pid, col, i, j, k, w, d, h, rise, lcz, origin="top"):
    """Place a part whose footprint isn't centred on its LDraw origin: lcz is the footprint centre's offset along
    the part's own Z axis (the axis it rises along), e.g. -30 for the 18-degree 4x2 slope (30363)."""
    rot = SLOPE_ROT[rise]
    dx, dz = {0: (0, lcz), 1: (lcz, 0), 2: (0, -lcz), 3: (-lcz, 0)}[rot]
    add(pid, col, i, j, k, w, d, h, rot, origin, xz=((i + w / 2) * 20 - dx, (j + d / 2) * 20 - dz))
def axle(c, j):
    """4600 at layer 3 over (c..c+1, j..j+1) with a rim + tyre on each pin. The pin is 5 LDU below the plate top
    (Y = -27), so the 18-LDU tyre clears the driveway (top at Y = -8) by 1 LDU; rims and tyres fill no cells."""
    add("4600", "black", c, j, 3, 2, 2, 1, rot=0)
    holder = specials[-1]                                # kept by reference: the repair pass can drop and re-index specials
    X0_, Z0_ = (c + 1) * 20, (j + 1) * 20
    for side, rot in ((-1, 3), (1, 1)):
        for pid, col in (("4624", "ltgray"), ("3641", "black")):
            specials.append(dict(pid=pid, col=col, i=c, j=j, k=3, w=0, d=0, h=0, rot=rot, origin="top",
                                 xz=(X0_ + side * 28, Z0_), y=-27, pin_parent=holder))
def micro_car(i0, j0, L, axles):
    """Chassis + lower body: wheel-pin plates at the axle rows, a 2-wide spine between them standing on two round
    plates (so the car keys onto the driveway), then 2 plates of body, 4 wide, open over the wheels."""
    c = i0 + 1
    for ja in axles: axle(c, ja)
    mid = [jj for jj in range(axles[0] + 2, axles[1])]
    add({2: "3022", 3: "3021"}[len(mid)], "black", c, mid[0], 3, 2, len(mid), 1, rot=1)
    add("4032a", "black", c, mid[0], 1, 2, 2, 1); add("4032a", "black", c, mid[0], 2, 2, 2, 1)
    grid[i0:i0 + 4, j0:j0 + L, 4:6] = "black"
    for ja in axles:                                     # wheel wells: the tyres turn through the outer columns
        grid[i0, ja:ja + 2, 1:6] = ""; grid[i0 + 3, ja:ja + 2, 1:6] = ""
def lamp_row(col, i0, j, k):
    """Lamps at the two outer corners of a 4-wide row, black tile between."""
    add("3070b", col, i0, j, k, 1, 1, 1); add("3069b", "black", i0 + 1, j, k, 2, 1, 1, rot=0); add("3070b", col, i0 + 3, j, k, 1, 1, 1)
# Model X (i = 46..49, j = 2..9): headlights at the nose corners, short hood, curved 4x1 slopes sweeping from the
# windshield over the roof, dark glass rear window, red tail lights
mx_i, mx_j = gi0 - 1, 2
micro_car(mx_i, mx_j, 8, (3, 7))
lamp_row("tclear", mx_i, mx_j, 6)
add("2431", "black", mx_i, mx_j + 1, 6, 4, 1, 1, rot=0)                                    # hood
for a in range(mx_i, mx_i + 4):
    add("61678", "black", a, mx_j + 2, 6, 1, 4, 3, SLOPE_ROT["+j"])     # windshield + roof: low at the hood, high at the back
    cheese("tblack", a, mx_j + 6, 7, "-j")                                 # rear window falling to the tail
add("3710", "black", mx_i, mx_j + 6, 6, 4, 1, 1, rot=0)    # the rear window sits on a plate that bridges the rear wheel wells
lamp_row("tred", mx_i, mx_j + 7, 6)
# Cybertruck (i = 52..55, j = 2..10): white light bar across the nose, then the single triangle - 18-degree 4x2 slopes
# up to a flat-capped peak over the cab and back down to the tailgate
ct_i, ct_j = gi1 - 3, 2
micro_car(ct_i, ct_j, 9, (3, 8))
add("2431", "tclear", ct_i, ct_j, 6, 4, 1, 1, rot=0)                                       # light bar
for a in (ct_i, ct_i + 2):
    part_at("30363", "black", a, ct_j + 1, 6, 2, 4, 3, "+j", -30)
    part_at("30363", "black", a, ct_j + 5, 6, 2, 4, 3, "-j", -30)
add("87079", "black", ct_i, ct_j + 4, 9, 4, 2, 1, rot=0)                                   # peak cap

# ------------------------------------------------------------------ roofs: 18-degree slopes (61409 + smooth 5404 solar)
E, H_UP, H_T, E1, FT, BACK, NORTH = bh.EAVE, bh.H_UP, bh.H_TOWER, bh.EAVE1, bh.FIRST_TOP, bh.BACK, bh.NORTH
ROOFS = [  # kind, x0, x1, y0, y1 (incl. eaves), eave z ; shed: y0 = low (street) edge, y1 = wall
    ("hip", 6 - E, 61 + E, -1 - E, BACK + E, H_UP),
    ("hip", 61 - E, 67 + E, 10 - E, BACK + E, H_UP),
    ("hip", 6 - E, 27.2 + E, -7 - E, 11 + E, H_UP),
    ("hip", 39 - E, 61 + E, -9 - E, 11 + E, H_UP),
    ("hip", -0.8 - E, 9 + E, 8 - E, BACK + 0.8 + E, H_UP),
    ("hip", 27.2 - 2.5, 39 + 2.5, -13 - 2.5, -2 + 2.5, H_T),
    ("shed", 6 - E, 27.2 + E, -13 - E, -7.8, E1),     # ends cleanly at the j=13 upper front wall
    ("hip", 0 - 2, 6 + 2, -13 - 2, 8 + 2, E1),
    ("shed", 42.3 - E, 67 + E, -12 - E, -9, E1),
    ("hip", 61 - 0.3, 67 + 0.3, -9 - 0.3, 10 + 0.3, FT),
    ("hip", 67 - 2, NORTH + 2, -12 - 2, 10 + 2, E1),
]
# measure solar coverage per individual array so the 1 ft gap between the two west arrays isn't merged across i=29
solar_cov = np.zeros((NX, NY))
for comp in bh.solar.decompose():
    poly = shapely.unary_union([Polygon(l) for l in comp.project().to_polygons() if len(l) >= 3]).buffer(0)
    if poly.is_empty: continue
    shapely.prepare(poly)
    solar_cov = np.maximum(solar_cov, (shapely.area(shapely.intersection(cells, poly)) / (STUD * STUD)).reshape(NX, NY))

def zb_of(z): return int(round(z / PLATE)) + 1
roof_meta = {}      # rid -> (kind, ni, nj, W, d_max_even, zb)
for rid, (kind, x0, x1, y0, y1, z) in enumerate(ROOFS):
    i0, i1 = int(round((x0 - X0) / STUD)), int(round((x1 - X0) / STUD))
    j0, j1 = int(round((y0 - Y0) / STUD)), int(round((y1 - Y0) / STUD))
    ni, nj = i1 - i0, j1 - j0; W = min(ni, nj)
    if kind == "shed":
        d_max_even = 2 * ((nj - 2) // 2)
    elif abs(ni - nj) <= 1 and W <= 8:
        d_max_even = 0               # small square pyramid (tower cap): 1 slope course + symmetric stepped cap
    elif W >= 4:
        d_max_even = 2 * ((W - 4) // 4)
    else:
        d_max_even = -2
    roof_meta[rid] = (kind, ni, nj, W, d_max_even, zb_of(z))

ROOF_STYLE = "courses"   # "courses": stepped black tile courses (shingle look); "grille": the old 18-degree grille slopes


def roof_top_for(rid, d, i=None, j=None):
    """(top layer, can_slope) for ring d of roof rid. Shingle courses step 1 plate per stud of run (4.8:12, the
    same pitch as the 18-degree slopes), capped at the same peak heights; solar cells keep smooth 18-degree slopes."""
    top, can_slope = _slope_top(rid, d)
    if ROOF_STYLE == "courses" and not (i is not None and roof_meta[rid][5] >= 20 and solar_cov[i, j] > 0.15):
        return min(roof_meta[rid][5] + 2 + d, top), False
    return top, can_slope


def _slope_top(rid, d):
    kind, ni, nj, W, d_max_even, zb = roof_meta[rid]
    if d <= d_max_even + 1:
        return zb + 1 + 2 * (d // 2) + 2, True
    base_top = (zb + 1 + 2 * (d_max_even // 2) + 2) if d_max_even >= 0 else (zb + 2)
    if kind == "shed":
        return base_top, False
    if abs(ni - nj) <= 1 and W <= 8:
        return base_top + (d - (d_max_even + 1)), False
    # flush cap on square/near-square peaks (no cupola/pinnacle); +1 plate spine only on true elongated centerlines
    elongated = (max(ni, nj) - W >= 2) and (2 * d + 1 >= W) and W >= 5
    return base_top + (1 if elongated else 0), False

roof_cells = {}     # (i, j) -> (top, zb, d, dirs, rid, can_slope)
for rid, (kind, x0, x1, y0, y1, z) in enumerate(ROOFS):
    i0, i1 = int(round((x0 - X0) / STUD)), int(round((x1 - X0) / STUD))
    j0, j1 = int(round((y0 - Y0) / STUD)), int(round((y1 - Y0) / STUD))
    zb = zb_of(z)
    for i in range(max(i0, 1), min(i1, NX - 2)):
        for j in range(max(j0, 0), min(j1, NY)):
            ds = {"+i": i - i0, "-i": i1 - 1 - i, "+j": j - j0, "-j": j1 - 1 - j} if kind == "hip" else {"+j": j - j0}
            d = min(ds.values()); dirs = [k_ for k_, v in ds.items() if v == d]
            top, can_slope = roof_top_for(rid, d, i, j)
            cur = roof_cells.get((i, j))
            if cur is None or top > cur[0] or (top == cur[0] and zb > cur[1]):
                roof_cells[(i, j)] = (top, zb, d, dirs, rid, can_slope)

lower = {}
for rid, (kind, x0, x1, y0, y1, z) in enumerate(ROOFS):
    if zb_of(z) > 15: continue
    i0, i1 = int(round((x0 - X0) / STUD)), int(round((x1 - X0) / STUD))
    j0, j1 = int(round((y0 - Y0) / STUD)), int(round((y1 - Y0) / STUD))
    zb = zb_of(z)
    for i in range(max(i0, 1), min(i1, NX - 2)):
        for j in range(max(j0, 0), min(j1, NY)):
            ds = {"+i": i - i0, "-i": i1 - 1 - i, "+j": j - j0, "-j": j1 - 1 - j} if kind == "hip" else {"+j": j - j0}
            d = min(ds.values()); dirs = [k_ for k_, v in ds.items() if v == d]
            top, can_slope = roof_top_for(rid, d, i, j)
            cur = lower.get((i, j))
            if cur is None or top > cur[0]:
                lower[(i, j)] = (top, zb, d, dirs, rid, can_slope)

layers_of = defaultdict(list)
for (i, j), v in roof_cells.items(): layers_of[(i, j)].append(v)
for (i, j), v in lower.items():
    hi = roof_cells[(i, j)]
    if hi[1] > v[0] and v not in layers_of[(i, j)]: layers_of[(i, j)].append(v)

body_white = (grid == "white") | (grid == "dkbrown") | (grid == "tblack") | (grid == "nougat")
roofmask = np.zeros(grid.shape, bool)
pierce = set()
INW = {"+i": (1, 0), "-i": (-1, 0), "+j": (0, 1), "-j": (0, -1)}
slope_cells = {}    # (i,j,zb) -> (top, d, dirs, rid, can_slope)
for (i, j), lst in layers_of.items():
    for (top, zb, d, dirs, rid, can_slope) in lst:
        if (i, j) in CHIM:
            if zb < 15:
                grid[i, j, zb] = "black"; roofmask[i, j, zb] = True; protect[i, j, zb] = True
                grid[i, j, zb + 1:CH_TOP + 1] = "white"; protect[i, j, zb + 1:CH_TOP + 1] = True
            continue
        if body_white[i, j, top - 1:].any() and body_white[i, j, zb - 3:zb].any() and (grid[i, j, top:] == "white").any():
            pierce.add((i, j)); continue
        clash = any(grid[i, j, k_] not in ("", "white", "dkbrown", "tblack", "nougat") or spec[i, j, k_]
                    for k_ in range(zb, top))
        if clash and spec[i, j, zb:top].any():
            continue                          # structural pergola beams/rafters take precedence cleanly
        end_fill = (top - 2) if can_slope else top
        grid[i, j, zb:end_fill] = "black"; roofmask[i, j, zb:end_fill] = True
        protect[i, j, max(zb, end_fill - 4):end_fill] = True
        if can_slope:
            if any(grid[i, j, k_] not in ("", "white", "dkbrown", "tblack", "nougat") for k_ in range(top - 2, top)):
                continue
            grid[i, j, top - 2:top] = ""
            slope_cells[(i, j, zb)] = (top, d, dirs, rid)

# flashing inside the upper front-door recess (j = 13) so the entry shed roof meets the recessed panel cleanly
for i_rec in range(ci(20.2), ci(27.0)):
    if grid[i_rec, 13, 14] == "":
        grid[i_rec, 10:14, 10:14] = np.where(grid[i_rec, 10:14, 10:14] == "", "black", grid[i_rec, 10:14, 10:14])
        grid[i_rec, 13, 10:14] = "black"; roofmask[i_rec, 13, 10:14] = True; protect[i_rec, 13, 12:14] = True

# pair slope_cells into 1x2 slopes (61409 shingle grille, or smooth 5404 solar), hip/valley seams get mid-slope tile
used = set()
for (i, j, zb), (top, d, dirs, rid) in sorted(slope_cells.items(), key=lambda kv: kv[1][1]):
    if (i, j, zb) in used: continue
    placed_s = False
    if d % 2 == 0:
        for dr in dirs:
            a, b = INW[dr]; q = (i + a, j + b, zb)
            if q in slope_cells and q not in used and slope_cells[q][3] == rid and slope_cells[q][1] == d + 1 \
                    and dr in slope_cells[q][2] and slope_cells[q][0] == top:
                lo_i, lo_j = min(i, i + a), min(j, j + b)
                if spec[lo_i:lo_i + 1 + abs(a), lo_j:lo_j + 1 + abs(b), top - 2:top].any(): continue
                c0, c1 = solar_cov[i, j], solar_cov[q[0], q[1]]
                use_solar = (zb >= 20) and (min(c0, c1) > 0.15) and (c0 + c1 > 0.85)
                if ROOF_STYLE == "courses" and not use_solar: continue      # shingle courses: grille slopes only for solar
                slope18("5404" if use_solar else "61409", "blue" if use_solar else "black", lo_i, lo_j, top - 2, dr)
                used |= {(i, j, zb), q}; placed_s = True; break
    if not placed_s:
        if spec[i, j, top - 2:top].any(): continue
        if ROOF_STYLE == "courses":     # unpaired solar-edge cell: finish it as an ordinary shingle course
            ctop = min(zb + 2 + d, top)
            grid[i, j, zb:ctop] = "black"; roofmask[i, j, zb:ctop] = True
        else:
            grid[i, j, top - 2] = "black"; roofmask[i, j, top - 2] = True
        used.add((i, j, zb))
print("roof slopes:", sum(1 for s in specials if s["pid"] == "61409"), "grille,",
      sum(1 for s in specials if s["pid"] == "5404"), "smooth solar")

# ------------------------------------------------------------------ hollow out
HOUSE2D = np.isin(grid[:, :, 2], ["white", "dkbrown", "nougat", "tblack", "tclear"]) & \
          np.isin(grid[:, :, 6], ["white", "dkbrown", "nougat", "tblack", "tclear"])
# only house mass + roofs count as enclosure (so exterior counters/furniture never undermine adjacent house walls)
enclosure = np.isin(grid, ["white", "dkbrown", "nougat", "tblack", "tclear"]) | roofmask
inner = np.zeros_like(enclosure)
inner[1:-1, 1:-1, 1:-1] = (enclosure[1:-1, 1:-1, 1:-1] & enclosure[2:, 1:-1, 1:-1] & enclosure[:-2, 1:-1, 1:-1]
                           & enclosure[1:-1, 2:, 1:-1] & enclosure[1:-1, :-2, 1:-1]
                           & enclosure[1:-1, 1:-1, 2:] & enclosure[1:-1, 1:-1, :-2])
inner[:, :, 0] = False
# keep an interior bearing wall directly under the recessed 2nd-floor SW balcony wall so the balcony slab isn't cantilevered
inner[bi1, 21:29, 1:14] = False
was_interior = inner.copy()
# never remove thin glazing ('tblack'/'tclear') during hollowing
remove = inner & ~protect & ~spec & (np.isin(grid, ["white", "dkbrown", "nougat"]) | roofmask)
grid[remove] = ""

# roof columns: drop structure deeper than 4 support plates under each slope
for (i, j, zb), (top, d, dirs, rid) in slope_cells.items():
    for k in range(zb, max(zb, top - 6)):
        if grid[i, j, k] == "black" and not spec[i, j, k] and not protect[i, j, k]: grid[i, j, k] = ""
for (i, j, zb), (top, d, dirs, rid) in slope_cells.items():
    if d <= 3 and grid[i, j, zb] == "" and not spec[i, j, zb]: grid[i, j, zb] = "black"; roofmask[i, j, zb] = True

# walls rising through a roof (chimney, stair tower) keep a column down to solid structure
for (i, j) in pierce:
    ks = [k for k in range(4, NZ) if grid[i, j, k] == "white"]
    if not ks: continue
    k = ks[0] - 1
    while k > 0 and grid[i, j, k] == "":
        grid[i, j, k] = "white"; k -= 1
    # close holes the roof slab cut into the wall itself (e.g. the stair tower's left window jamb, where the
    # entry lean-to roof meets the tower face): any gap below the wall's top that isn't hollowed-out interior
    for k in range(ks[0], ks[-1]):
        if grid[i, j, k] == "" and not was_interior[i, j, k] and not spec[i, j, k]:
            grid[i, j, k] = "white"

# ------------------------------------------------------------------ the part of the house that opens
# Upstairs footprint: every column with upstairs wall in it (walls, balcony parapet, chimney, stair tower; low roofs
# don't count), plus everything those walls enclose. The roof hinges open over it and the upstairs hinges open
# over the rooms below it, so its rooms get floors.
upw = np.zeros((NX, NY), bool)
for k in range(14, 25):
    upw |= (grid[:, :, k] != "") & ~roofmask[:, :, k]
def fill_holes(m):
    """Cells of m plus every cell that m encloses (4-connected flood from the border)."""
    out = np.zeros_like(m); dq = deque()
    for i in range(NX):
        for j in range(NY):
            if (i in (0, NX - 1) or j in (0, NY - 1)) and not m[i, j]:
                out[i, j] = True; dq.append((i, j))
    while dq:
        i, j = dq.popleft()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < NX and 0 <= b < NY and not m[a, b] and not out[a, b]:
                out[a, b] = True; dq.append((a, b))
    return ~out
UP_FULL = fill_holes(upw)

# no shadowbox backing behind the glass: the windows are see-through trans-black, so they show the rooms inside

# ------------------------------------------------------------------ hinged sections: the roof and the upstairs open
# The model is three sections that never stud-connect to each other:
#   0  ground floor: everything up to layer 12, plus the low roofs and everything outside the upstairs footprint
#   1  upstairs: layers 13..24 over the upstairs footprint (with the chimney and the stair tower at that height)
#   2  roof: layers 25 and up (with the tops of the stair tower and the chimney)
# A row of 1x2 hinges (3937 base + 3938 top plate) along the back wall joins each section to the one below, so the
# roof swings up and back to show the upstairs rooms and the upstairs swings up and back to show the rooms below.
# Every top that another section rests on is tiled, so the sections lift apart.
# Stops: the roof opens to 90 degrees, where its back eave lands on the upstairs' back wall (it tips past its own
# balance point, about 77 degrees, so it stays open). The upstairs stops at about 72 degrees, where a ledge behind
# its back wall lands on five pads sticking out of the ground-floor back wall: past its balance point (about 60
# degrees, with the roof closed on it) so it stays open, but short of where the closed roof would tip open by
# itself (about 77 degrees). The balance points are estimates from part volumes, not weighed.
UP_K, ROOF_K = 13, 25            # first layer of the upstairs and of the roof
HJ = bj1                         # the hinge row: the back wall (j = 28, back face at j = 29)
HINGE_H = 10                     # the 3937/3938 pivot is 10 LDU below the top of the 3938 plate, mid-stud
HINGE_AXES = {1: (HJ + 0.5, UP_K * 8 - HINGE_H), 2: (HJ + 0.5, ROOF_K * 8 - HINGE_H)}   # (j in studs, height in LDU)
OPEN_DEG = {1: 74, 2: 90}        # where each section comes to rest on its stop (checked by tests/test_lego.py)

# chimney chase: the chimney stands a stud off the upstairs west wall; close that gap so the chimney lifts with
# the upstairs (left on the ground floor it would be in the way of the wall in front of it as that swings up)
chim_i = sorted({c[0] for c in CHIM}); chim_j = sorted({c[1] for c in CHIM})
for j_ in chim_j:
    i_ = chim_i[-1] + 1
    for k in range(UP_K, ROOF_K):
        if grid[i_, j_, k] == "" and not spec[i_, j_, k]: grid[i_, j_, k] = "white"
# below the second floor, fill the same stud from the kitchen roof up, so no closed-in slot is left behind the chimney
for j_ in range(chim_j[0], chim_j[-1] + 2):
    for k in range(10, UP_K):
        if grid[chim_i[-1] + 1, j_, k] == "" and not spec[chim_i[-1] + 1, j_, k]: grid[chim_i[-1] + 1, j_, k] = "white"
UPPER2D = UP_FULL.copy()
for (i_, j_) in CHIM: UPPER2D[i_, j_] = True
for j_ in chim_j: UPPER2D[chim_i[-1] + 1, j_] = True

MOD = np.zeros(grid.shape, np.int8)
MOD[UPPER2D, UP_K:ROOF_K] = 1
MOD[:, :, ROOF_K:] = 2
# anything under the upstairs footprint that hangs from it with air underneath (the header over the front glass,
# the balcony's slab) is part of the upstairs: on the ground floor it would have nothing to stand on
for i in range(NX):
    for j in range(NY):
        if not UPPER2D[i, j] or grid[i, j, UP_K - 1] == "" or spec[i, j, UP_K - 1]: continue
        k0 = UP_K - 1
        while k0 - 1 >= 1 and grid[i, j, k0 - 1] != "" and not spec[i, j, k0 - 1]: k0 -= 1
        if k0 - 1 >= 1:
            MOD[i, j, k0:UP_K] = 1
FORCE_PLATE = np.zeros(grid.shape, bool)   # layers that hold a section together: plates, never bricks or tiles
FLOOR = np.zeros(grid.shape, bool)         # room floors: tiled where nothing stands on them

# upstairs floor: a white plate slab on layer 13 under the whole upstairs (walls stand on it, so it ties every wall,
# the stair tower and the chimney into one piece) and wood-colour tiles on layer 14 in the rooms (light gray on the
# balcony)
lo_i = [i for i in range(NX) if UPPER2D[i, HJ]]
grid[UPPER2D, UP_K] = "white"
roofmask[UPPER2D, UP_K] = False
FORCE_PLATE[UPPER2D, UP_K] = True
# outer walls stand on the slab: close any gap between the slab and a wall or window above it (a window that sat
# on the old solid mass would otherwise leave a slot in the wall)
for i in range(1, NX - 1):
    for j in range(1, NY - 1):
        if not UPPER2D[i, j] or all(UPPER2D[a, b] for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))): continue
        above = [k for k in range(UP_K + 1, ROOF_K) if grid[i, j, k] != ""]
        if above and above[0] > UP_K + 1 and not spec[i, j, UP_K + 1:above[0]].any():
            grid[i, j, UP_K + 1:above[0]] = "white"
for i in range(NX):
    for j in range(NY):
        if UPPER2D[i, j] and grid[i, j, UP_K + 1] == "" and not spec[i, j, UP_K + 1]:
            balc = bi0 < i < bi1 and bj0 < j < bj1
            grid[i, j, UP_K + 1] = "ltgray" if balc else "nougat"; FLOOR[i, j, UP_K + 1] = True
# ground-floor rooms: wood-colour floor tiles on layer 1 (the white floor slab under the hollow rooms)
for i in range(NX):
    for j in range(NY):
        if HOUSE2D[i, j] and grid[i, j, 1] == "white" and grid[i, j, 2] == "" and not spec[i, j, 1:3].any():
            grid[i, j, 1] = "nougat"; FLOOR[i, j, 1] = True

# roof deck: a black plate layer on layer 25 under the whole roof (the roof courses, the solar slopes, the top of the
# stair tower and the chimney all stand on it). Stair-tower walls that carry on up keep their colour, as does glass.
DECK = fill_holes((grid[:, :, ROOF_K] != "") | UPPER2D)
for i in range(NX):
    for j in range(NY):
        if not DECK[i, j]: continue
        c, up = grid[i, j, ROOF_K], grid[i, j, ROOF_K + 1]
        if c in TRANS: continue
        if (i, j) not in CHIM and c in ("white", "dkbrown", "nougat"):
            if up == "":     # the stair tower's base ring around its walls: a roof tile over its deck plate
                grid[i, j, ROOF_K + 1] = "black"; roofmask[i, j, ROOF_K + 1] = True
            elif not roofmask[i, j, ROOF_K + 1]:
                continue                  # stair-tower walls that carry on up
        if c == "" and not (grid[i, j, ROOF_K + 1:] != "").any():
            continue                      # open sky: no deck where nothing covers it
        grid[i, j, ROOF_K] = "black"; roofmask[i, j, ROOF_K] = True
        FORCE_PLATE[i, j, ROOF_K] = True

# a deck plate at the deck's outer edge with nothing on it would show bare studs: roof tile on top
edge_caps = [(i, j) for i in range(1, NX - 1) for j in range(1, NY - 1)
             if FORCE_PLATE[i, j, ROOF_K] and grid[i, j, ROOF_K + 1] == ""
             and any(grid[a, b, ROOF_K] == "" for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)))]
for (i, j) in edge_caps:
    grid[i, j, ROOF_K + 1] = "black"; roofmask[i, j, ROOF_K + 1] = True

# the roof's back eave runs right over the hinge row: tie it to the deck with 2-wide plates across the hinge line
# (the hinge top plates clip into these from below, and the eave is the roof's stop)
# (where the balcony roof's eave reaches a stud further back, the plates cover the last two rows instead)
ev_i = [i for i in range(NX) if DECK[i, HJ] and DECK[i, HJ + 1]]
i = ev_i[0]
while i <= ev_i[-1]:
    j0 = HJ + 1 if DECK[i, HJ + 2] else HJ
    run = 1
    while i + run <= ev_i[-1] and bool(DECK[i + run, HJ + 2]) == (j0 == HJ + 1) and run < 4: run += 1
    n = 4 if run == 4 else (2 if run in (2, 3) else 1)
    if n == 1: add("3023", "black", i, j0, ROOF_K, 1, 2, 1)
    else: add({4: "3020", 2: "3022"}[n], "black", i, j0, ROOF_K, n, 2, 1)
    i += n

# the hinge rows: 3937 bases on two layers + 3938 tops on the third, every 2 studs along the back wall
hinge_links = []                 # (base special, top special) pairs, tied together in build() like wheel pins
def hinge_row(i0, i1, k, lower, upper):
    for i in range(i0, i1 - 1, 2):
        grid[i:i + 2, HJ, k:k + 3] = ""; spec[i:i + 2, HJ, k:k + 3] = False; roofmask[i:i + 2, HJ, k:k + 3] = False
        b = add("3937", "white", i, HJ, k, 2, 1, 2, rot=0); b["y"] = -(k + 3) * 8; b["mod"] = lower
        t = add("3938", "white", i, HJ, k + 2, 2, 1, 1, rot=0); t["mod"] = upper; t["hinge_base"] = b
        MOD[i:i + 2, HJ, k:k + 2] = lower; MOD[i:i + 2, HJ, k + 2] = upper
up_i = [i for i in range(NX) if UPPER2D[i, HJ] and grid[i, HJ, UP_K - 1] != ""]
hinge_row(up_i[0], up_i[-1] + 1, UP_K - 3, 0, 1)
rf_i = [i for i in range(NX) if UPPER2D[i, HJ] and grid[i, HJ, ROOF_K - 1] != "" and grid[i, HJ, ROOF_K - 4] != ""]
hinge_row(rf_i[0], rf_i[-1] + 1, ROOF_K - 3, 1, 2)
print("hinges:", len(up_i) // 2, "upstairs,", len(rf_i) // 2, "roof")

# the upstairs' stop: a ledge one stud deep behind the upstairs back wall, one plate above the floor line (2-wide
# plates through the wall's bottom layer, with tiles on top), lands on five 2x3 pads that stick two studs out of the
# ground-floor back wall five plates further down (through the wall where it has no window)
i = lo_i[0]
while i <= lo_i[-1]:
    n = 4 if lo_i[-1] + 1 - i >= 4 else 2
    add({4: "3020", 2: "3022"}[n], "white", i, HJ, UP_K + 1, n, 2, 1)
    grid[i:i + n, HJ + 1, UP_K + 2] = "white"
    MOD[i:i + n, HJ + 1, UP_K + 1:UP_K + 3] = 1
    i += n
PAD_K = UP_K - 5
pad_i = [i for i in range(lo_i[0], lo_i[-1]) if (grid[i:i + 2, HJ, PAD_K - 1:PAD_K + 2] == "white").all()
         and not spec[i:i + 2, HJ, PAD_K - 1:PAD_K + 2].any() and (grid[i:i + 2, HJ + 1:HJ + 3, 1:UP_K] == "").all()]
for t in np.linspace(lo_i[0], lo_i[-1] - 1, 5):
    i0 = min(pad_i, key=lambda c: abs(c - t))
    add("3021", "white", i0, HJ, PAD_K, 2, 3, 1)

# ------------------------------------------------------------------ merge into standard parts
SIZES1 = {"brick": [1, 2, 3, 4, 6, 8, 10, 12], "plate": [1, 2, 3, 4, 6, 8, 10, 12], "tile": [1, 2, 3, 4, 6, 8]}
SMALL = {"dkbrown", "nougat", "azure", "blue", "dkgray"}
TSIZES = {"tbrick": [1, 2, 4], "tplate": [1, 2, 3, 4], "ttile": [1, 2]}      # 3067 (1x6 trans-black brick) was never released by LEGO
PID = {
    "brick": {(1, 1): "3005", (1, 2): "3004", (1, 3): "3622", (1, 4): "3010", (1, 6): "3009", (1, 8): "3008", (1, 10): "6111", (1, 12): "6112",
              (2, 2): "3003", (2, 3): "3002", (2, 4): "3001", (2, 6): "2456", (2, 8): "3007"},
    "plate": {(1, 1): "3024", (1, 2): "3023", (1, 3): "3623", (1, 4): "3710", (1, 6): "3666", (1, 8): "3460", (1, 10): "4477", (1, 12): "60479",
              (2, 2): "3022", (2, 3): "3021", (2, 4): "3020", (2, 6): "3795", (2, 8): "3034"},
    "tile": {(1, 1): "3070b", (1, 2): "3069b", (1, 3): "63864", (1, 4): "2431", (1, 6): "6636", (1, 8): "4162",
             (2, 2): "3068b", (2, 3): "26603", (2, 4): "87079", (2, 6): "69729"},
    "tbrick": {(1, 1): "3005", (1, 2): "3065", (1, 4): "3066"},
    "tplate": {(1, 1): "3024", (1, 2): "3023", (1, 3): "3623", (1, 4): "3710"},
    "ttile": {(1, 1): "3070b", (1, 2): "3069b"},
}
H = {"brick": 3, "tbrick": 3, "plate": 1, "tplate": 1, "tile": 1, "ttile": 1}
def sizes_for(col, kind):
    if kind in TSIZES: return TSIZES[kind]
    s = SIZES1[kind]
    if col == "green": return [n for n in s if n <= 8]      # 60479 (1x12) & 4477 (1x10) don't exist / are scarce in Green
    return [n for n in s if n <= 6] if col in SMALL else s
def pair_ok(col, kind, n):
    return (2, n) in PID[kind] and col not in TRANS and not (col in SMALL and n > 4)
TILE_COLS = {"ltgray", "azure", "black", "dkgray", "dkbrown"}


def tileable(k):
    """Cells on layer k whose top should be smooth if nothing sits on them: paving, water, black,
    dark trim, and exposed white wall/chimney coping (k >= 4)."""
    return np.isin(grid[:, :, k], list(TILE_COLS)) | ((grid[:, :, k] == "white") & (k >= 4)) | FLOOR[:, :, k]


def seam_layer(k):
    """Cells on layer k with a different section standing right on top: their tops must be smooth (tiles), or the
    sections would clutch together and couldn't swing apart."""
    if k + 1 >= NZ: return np.zeros((NX, NY), bool)
    return (grid[:, :, k] != "") & ~spec[:, :, k] & (grid[:, :, k + 1] != "") & (MOD[:, :, k] != MOD[:, :, k + 1])


def segment(L, joints, sizes, sup_flags=None):
    INF = 1e9; dp = [0] + [INF] * L; back = [0] * (L + 1)
    for b in range(1, L + 1):
        for n in sizes:
            if n > b: break
            a = b - n
            c = dp[a] + 1 + (4 if (a > 0 and a in joints) else 0)
            if sup_flags is not None:
                s_cnt = sum(sup_flags[a:b])
                # heavily penalize completely unsupported pieces or long (>=3) pieces held by only 1 stud
                if s_cnt == 0: c += 30
                elif s_cnt == 1 and n >= 3: c += 15
            if c < dp[b]: dp[b] = c; back[b] = n
    out, b = [], L
    while b > 0: out.append((b - back[b], back[b])); b -= back[b]
    return out[::-1]


def merge(mask, below, parity, h, roof2d=None):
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
    # overhang cells (below == 0): turn perpendicular into a supported run if their current axis has no support nearby
    for i in range(NX):
        for j in range(NY):
            key = mask[i, j]
            if key == "" or below[i, j] != 0: continue
            ax = orient[i, j]
            same_sup = any(0 <= a < NX and 0 <= b < NY and mask[a, b] == key and below[a, b] != 0
                           for a, b in ([(i - 1, j), (i + 1, j), (i - 2, j), (i + 2, j)] if ax == 0
                                        else [(i, j - 1), (i, j + 1), (i, j - 2), (i, j + 2)]))
            orth_sup = any(0 <= a < NX and 0 <= b < NY and mask[a, b] == key and below[a, b] != 0
                           for a, b in ([(i, j - 1), (i, j + 1), (i, j - 2), (i, j + 2)] if ax == 0
                                        else [(i - 1, j), (i + 1, j), (i - 2, j), (i + 2, j)]))
            if roof2d is not None and roof2d[i, j] and not same_sup:
                # shingle-course eave cell: turn it, and the cells between it and the nearest supported cell
                # inward (up to 5 studs), perpendicular, so one plate runs from the eave back over the wall
                for da, db in (((0, 1), (0, -1)) if ax == 0 else ((1, 0), (-1, 0))):
                    path = []
                    for t in range(1, 6):
                        a, b = i + da * t, j + db * t
                        if not (0 <= a < NX and 0 <= b < NY) or mask[a, b] != key: break
                        path.append((a, b))
                        if below[a, b] != 0:
                            orient[i, j] = 1 - ax
                            for c in path: orient[c] = 1 - ax
                            break
                    if orient[i, j] != ax: break
                continue
            if orth_sup and not same_sup:
                orient[i, j] = 1 - ax
    # avoid lone 1x1s: join a perpendicular same-colour run when isolated along orient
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
                sup_flags = [1 if below[c_] != 0 else 0 for c_ in cellsr]
                col, kind = key.split("|")
                for s0, n in segment(L, joints, sizes_for(col, kind), sup_flags):
                    pieces.append([ax, a + s0, b_, n, key])
                a = e
    # pair parallel neighbours into 2-wide parts (prioritizing pairing unsupported overhang strips with supported ones!)
    idx = {(p[0], p[1], p[2], p[3], p[4]): n for n, p in enumerate(pieces)}
    gone = set(); out = []
    def piece_sup(p):
        ax, a, b_, L, _ = p
        return sum(1 for t in range(L) if below[(a + t, b_) if ax == 0 else (b_, a + t)] != 0)
    # pass 1: pair any piece that has 0 support below with an adjacent parallel piece that HAS support below
    for n, p in enumerate(pieces):
        if n in gone or piece_sup(p) > 0: continue
        ax, a, b_, L, key = p
        col, kind = key.split("|")
        if not (pair_ok(col, kind, L) and L >= 2): continue
        for db in (-1, 1):
            m = idx.get((ax, a, b_ + db, L, key))
            if m is not None and m not in gone and piece_sup(pieces[m]) > 0:
                gone.add(n); gone.add(m)
                b_lo = min(b_, b_ + db)
                out.append((a, b_lo, L, 2, key) if ax == 0 else (b_lo, a, 2, L, key))
                break
    # pass 1b (shingle courses): an unsupported eave strip pairs with the strip just inside it even when that strip
    # is longer - the inner strip is split so the overlap becomes one 2-wide plate, which the next course up
    # (a long plate resting on supported cells) then holds in place, the way a stepped LEGO roof interlocks
    if roof2d is not None:
        valid = sorted(n_ for (a_, n_) in PID["plate"] if a_ == 1)
        for n, p in enumerate(pieces):
            ax, a, b_, L, key = p
            if n in gone or piece_sup(p) > 0 or key != "black|plate": continue
            c0 = (a, b_) if ax == 0 else (b_, a)
            if not roof2d[c0] or not ((2, L) in PID["plate"] or L == 1): continue
            for db in (-1, 1):
                cand = [m for m, q in enumerate(pieces) if m not in gone and m != n and q[0] == ax and q[2] == b_ + db
                        and q[4] == key and q[1] <= a and q[1] + q[3] >= a + L]
                if not cand: continue
                m = cand[0]; _, ma, mb, mL, _ = pieces[m]
                left, right = a - ma, ma + mL - (a + L)
                if (left and left not in valid) or (right and right not in valid): continue
                gone.add(n); gone.add(m)
                b_lo = min(b_, b_ + db)
                out.append((a, b_lo, L, 2, key) if ax == 0 else (b_lo, a, 2, L, key))
                for s0, n0 in ((ma, left), (a + L, right)):
                    if n0: out.append((s0, mb, n0, 1, key) if ax == 0 else (mb, s0, 1, n0, key))
                break
    # pass 2: standard parallel pairing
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


TILE_PIDS = {"3070b", "3069b", "63864", "2431", "6636", "4162", "3068b", "26603", "87079", "69729", "2412b", "27507"}
SLOPE_PIDS = {"61409", "5404", "54200"}


_seams = defaultdict(set)    # (layer, axis) -> along-run positions where a shingle-course tile ends


def shingle_tabs(pieces, k):
    """Cut long 1-wide black roof-course tiles into 1x2 / 1x3 / 1x4 'tabs' of uneven length, with no seam right
    above or below a seam in the neighbouring course - the staggered, irregular tab pattern of a laminated
    architectural shingle (Presidential TL) instead of long smooth bars."""
    if ROOF_STYLE != "courses":
        return pieces
    import random
    out = []
    for (i, j, w, d, key) in pieces:
        L, ax = max(w, d), (0 if w >= d else 1)
        if key != "black|tile" or min(w, d) != 1 or not roofmask[i, j, k] or L < 3:
            if key == "black|tile" and min(w, d) == 1:
                a = i if ax == 0 else j
                _seams[(k, ax)].update((a, a + L))
            out.append((i, j, w, d, key)); continue
        a0 = i if ax == 0 else j
        rng = random.Random(k * 1009 + a0 * 31 + (j if ax == 0 else i))
        near = _seams[(k - 1, ax)] | _seams[(k + 1, ax)]
        cuts, a = [a0], a0
        while a0 + L - a > 4:
            opts = [n for n in (2, 3, 4) if a0 + L - (a + n) >= 2 and (a + n) not in near] or \
                   [n for n in (2, 3, 4) if a0 + L - (a + n) >= 2] or [2]
            a += rng.choice(opts); cuts.append(a)
        cuts.append(a0 + L)
        _seams[(k, ax)].update(cuts)
        for s0, s1 in zip(cuts, cuts[1:]):
            out.append((s0, j, s1 - s0, 1, key) if ax == 0 else (i, s0, 1, s1 - s0, key))
    return out


def build():
    _seams.clear()
    parts = []
    pid_map = np.zeros(grid.shape, np.int32)
    for n_, s_ in enumerate(specials):
        if "cells" in s_:
            for (a_, b_) in s_["cells"]: pid_map[a_, b_, s_["k"]:s_["k"] + s_["h"]] = 1_000_000 + n_
        else:
            pid_map[s_["i"]:s_["i"] + s_["w"], s_["j"]:s_["j"] + s_["d"], s_["k"]:s_["k"] + s_["h"]] = 1_000_000 + n_
    claimed = spec.copy()
    for k in range(NZ):
        below = pid_map[:, :, k - 1] if k > 0 else np.ones((NX, NY), np.int32)
        if k >= 1 and (k - 1) % 3 == 0 and k + 2 < NZ:
            b0, b1, b2 = grid[:, :, k], grid[:, :, k + 1], grid[:, :, k + 2]
            top_exposed = (k + 3 >= NZ) | (grid[:, :, min(k + 3, NZ - 1)] == "")
            ok = (b0 != "") & (b0 == b1) & (b1 == b2) & ~claimed[:, :, k] & ~claimed[:, :, k + 1] & ~claimed[:, :, k + 2]
            ok &= ~(tileable(k + 2) & top_exposed)
            ok &= ~(roofmask[:, :, k] | roofmask[:, :, k + 1] | roofmask[:, :, k + 2])
            ok &= (MOD[:, :, k] == MOD[:, :, k + 1]) & (MOD[:, :, k + 1] == MOD[:, :, k + 2]) & ~seam_layer(k + 2)
            ok &= ~(FORCE_PLATE[:, :, k] | FORCE_PLATE[:, :, k + 1] | FORCE_PLATE[:, :, k + 2])
            mask = np.where(ok, np.char.add(b0.astype(str), np.where(np.isin(b0, list(TRANS)), "|tbrick", "|brick")), "")
            mask = np.where(ok, mask, "").astype(object)
            for m_ in (0, 1, 2):
                in_m = MOD[:, :, k] == m_
                if not (in_m & ok).any(): continue
                below_m = np.where(MOD[:, :, k - 1] == m_, below, 0)
                for (i, j, w, d, key) in merge(np.where(in_m, mask, "").astype(object), below_m, ((k - 1) // 3) % 2, 3):
                    col, kind = key.split("|")
                    parts.append(dict(kind=kind, i=i, j=j, k=k, w=w, d=d, col=col))
                    claimed[i:i + w, j:j + d, k:k + 3] = True
                    pid_map[i:i + w, j:j + d, k:k + 3] = len(parts)
        lay = grid[:, :, k]
        free = (lay != "") & ~claimed[:, :, k]
        above = grid[:, :, k + 1] if k + 1 < NZ else np.full((NX, NY), "", object)
        seam = seam_layer(k)
        tile = ((tileable(k) & (above == "")) | seam) & ~FORCE_PLATE[:, :, k]
        trans = np.isin(lay, list(TRANS))
        kinds = np.where(trans, np.where(seam, "|ttile", "|tplate"), np.where(tile, "|tile", "|plate"))
        mask = np.where(free, np.char.add(lay.astype(str), kinds), "").astype(object)
        for m_ in (0, 1, 2):
            in_m = MOD[:, :, k] == m_
            if not (in_m & free).any(): continue
            below_m = np.where(MOD[:, :, k - 1] == m_, below, 0) if k > 0 else below
            mask_m = np.where(in_m, mask, "").astype(object)
            r2d = (roofmask[:, :, k] & ~FORCE_PLATE[:, :, k]) if ROOF_STYLE == "courses" else None   # the deck is plain plates
            for (i, j, w, d, key) in shingle_tabs(merge(mask_m, below_m, k % 2, 1, r2d), k):
                col, kind = key.split("|")
                parts.append(dict(kind=kind, i=i, j=j, k=k, w=w, d=d, col=col))
                claimed[i:i + w, j:j + d, k] = True
                pid_map[i:i + w, j:j + d, k] = len(parts)

    # ------------------------------------------------------------------ all parts -> LDraw placements
    placed = []   # (pid, col, X, Y, Z, rot, kbottom, h, i, j, w, d, kind)
    place_mod = []                # which section each placed part belongs to
    for p in parts:
        a, b = sorted((p["w"], p["d"])); pid = PID[p["kind"]][(a, b)]; h = H[p["kind"]]
        placed.append((pid, p["col"], (p["i"] + p["w"] / 2) * 20, -(p["k"] + h) * 8, (p["j"] + p["d"] / 2) * 20,
                       0 if p["w"] >= p["d"] else 1, p["k"], h, p["i"], p["j"], p["w"], p["d"],
                       "tile" if p["kind"] == "ttile" else p["kind"]))
        place_mod.append(int(MOD[p["i"], p["j"], p["k"]]))
    for s in specials:
        Y = -(s["k"] * 8) if s["origin"] == "bottom" else -(s["k"] + s["h"]) * 8
        if "y" in s: Y = s["y"]           # pin-mounted wheels sit at their pin's height, not on a layer
        kind = "slope" if s["pid"] in SLOPE_PIDS else ("tile" if s["pid"] in TILE_PIDS else ("hinge" if s["pid"] == "3937" else "special"))
        if s.get("xz") is not None: X_, Z_ = s["xz"]
        elif s["origin"] == "corner": X_, Z_ = (v_ * 20 for v_ in arc_centre(s["i"], s["j"], s["w"], s["d"], s["rot"]))
        else: X_, Z_ = (s["i"] + s["w"] / 2) * 20, (s["j"] + s["d"] / 2) * 20
        placed.append((s["pid"], s["col"], X_, Y, Z_, s["rot"], s["k"], s["h"],
                       s["i"], s["j"], s["w"], s["d"], kind))
        place_mod.append(s.get("mod", int(MOD[min(s["i"], NX - 1), min(s["j"], NY - 1), min(s["k"], NZ - 1)])))
    BASE = [("3811", "ltgray", 16 * 20, 0, 16 * 20, 0, -1, 1, 0, 0, 32, 32, "base"),
            ("3811", "ltgray", 48 * 20, 0, 16 * 20, 0, -1, 1, 32, 0, 32, 32, "base")]
    placed = BASE + placed
    place_mod = [0, 0] + place_mod

    # ------------------------------------------------------------------ checks: floating parts / connectivity
    def studs_up(kind): return kind not in ("tile", "slope", "hinge")
    def part_cells(p):
        pid, _, _, _, _, rot, _, _, i, j, w, d, _ = p
        if pid in ("48092", "27507"): return arc_cells(i, j, w, d, rot)
        return [(a, b) for a in range(i, i + w) for b in range(j, j + d)]

    occ = {}
    for n, p in enumerate(placed):
        k = p[6]
        for a, b in part_cells(p):
            occ[(a, b, k)] = n
    parent = list(range(len(placed)))
    adj = defaultdict(list)
    global seam_contacts, place_mods
    seam_contacts = []            # stud joints between two sections (there must be none, or they couldn't open)
    place_mods = place_mod
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for n, p in enumerate(placed):
        k, h, kind = p[6], p[7], p[12]
        if not studs_up(kind): continue
        for a, b in part_cells(p):
            m = occ.get((a, b, k + h))
            if m is not None and place_mod[m] != place_mod[n]:
                seam_contacts.append((n, m)); continue
            if m is not None:
                parent[find(m)] = find(n)
                adj[n].append(m)          # n (below) -> m (above)
                adj[m].append(n)          # m (above) -> n (under-hung below)
    # wheels and tyres hang on wheel pins, not studs: tie each to the part whose pin it is on
    n_spec0 = len(placed) - len(specials)
    global pin_links
    pin_links = []
    spec_index = {id(s_): n_ for n_, s_ in enumerate(specials)}
    for n_, s_ in enumerate(specials):
        if "pin_parent" in s_ and id(s_["pin_parent"]) in spec_index:
            a_, b_ = n_spec0 + n_, n_spec0 + spec_index[id(s_["pin_parent"])]
            pin_links.append((a_, b_))
            parent[find(a_)] = find(b_); adj[a_].append(b_); adj[b_].append(a_)
    # each hinge top plate turns on its base: the only joints between the sections
    global hinge_pairs
    hinge_pairs = []
    for n_, s_ in enumerate(specials):
        if "hinge_base" in s_ and id(s_["hinge_base"]) in spec_index:
            a_, b_ = n_spec0 + n_, n_spec0 + spec_index[id(s_["hinge_base"])]
            hinge_pairs.append((a_, b_))
            parent[find(a_)] = find(b_); adj[a_].append(b_); adj[b_].append(a_)
    roots = Counter(find(n) for n in range(len(placed)))
    main = roots.most_common(1)[0][0]
    floating = [placed[n] for n in range(len(placed)) if find(n) != main]
    return parts, placed, floating, adj


def eave_tie(cellsf, k):
    """Tie a loose shingle-course eave plate (over open air, e.g. the open side of the outdoor-kitchen alcove)
    to the next course in: a 1x2 plate (or a 2x2 at a hip corner) that reaches under the next course, whose
    long plate above then holds it. True if every cell got a tie."""
    def free(a, b): return 0 <= a < NX and 0 <= b < NY and not spec[a, b, k] and grid[a, b, k] == "black"
    def higher(a, b): return 0 <= a < NX and 0 <= b < NY and grid[a, b, k + 2] == "black" and roofmask[a, b, k + 2]
    ok = True
    for (a, b) in cellsf:
        if spec[a, b, k]: continue
        done = False
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if free(a + da, b + db) and higher(a + da, b + db):
                add("3023", "black", min(a, a + da), min(b, b + db), k, 1 + abs(da), 1 + abs(db), 1); done = True; break
        if not done:
            for da, db in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                cs = [(a + da, b), (a, b + db), (a + da, b + db)]
                if all(free(*c) for c in cs) and higher(a + da, b + db):
                    add("3022", "black", min(a, a + da), min(b, b + db), k, 2, 2, 1); done = True; break
        ok &= done
    return ok


house2d = HOUSE2D
for it in range(8):
    parts, placed, floating, adj = build()
    print(f"  pass {it}: {len(placed)} parts, {len(floating)} not attached")
    if not floating: break
    drop_specs = set()
    for p in sorted(floating, key=lambda p: (p[12] == "tile", p[6])):   # plates (and their eave ties) first
        pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind = p
        if os.environ.get("LEGO_DEBUG"): print("    floating:", pid, col, i, j, k, w, d, kind, "mod", MOD[i, j, k])
        if kind == "base": continue
        cellsf = [(a_, b_) for a_ in range(i, i + w) for b_ in range(j, j + d)]
        if ROOF_STYLE == "courses" and kind == "plate" and col == "black" and all(roofmask[a_, b_, k] for a_, b_ in cellsf) \
                and eave_tie(cellsf, k):
            continue
        if ROOF_STYLE == "courses" and kind == "tile" and col == "black" and k > 0 \
                and all(roofmask[a_, b_, k] and spec[a_, b_, k - 1] for a_, b_ in cellsf):
            continue                      # course tile on an eave plate that just got its tie: keep it
        in_rooms = all(UPPER2D[a_, b_] for a_, b_ in cellsf) and MOD[i, j, k] == 0
        if all(house2d[a_, b_] for a_, b_ in cellsf) and k > 1 and not in_rooms:   # no props in the rooms that open
            fillc = "black" if (kind == "slope" or roofmask[i, j, k] or col in TRANS or col == "torange") else col
            for a_, b_ in cellsf:
                z = k - 1
                while z > 0 and grid[a_, b_, z] == "" and not spec[a_, b_, z]:
                    grid[a_, b_, z] = fillc; protect[a_, b_, z] = True; z -= 1
                if os.environ.get("LEGO_DEBUG") and z < k - 1: print("      filled", a_, b_, z + 1, "..", k - 1, fillc, "UPPER2D" if UPPER2D[a_, b_] else "")
        else:
            for n_, sp in enumerate(specials):
                if sp["i"] == i and sp["j"] == j and sp["k"] == k and sp["pid"] == pid: drop_specs.add(n_)
            for a_, b_ in cellsf:
                grid[a_, b_, k:k + h] = ""; spec[a_, b_, k:k + h] = False
    specials[:] = [sp for n_, sp in enumerate(specials) if n_ not in drop_specs]
if ROOF_STYLE == "courses":
    # a course tile dropped by the repair above leaves bare studs on the roof: cap each with a 1x1 tile
    top_occ = set()
    for p in placed:
        if p[12] == "base": continue
        cells_ = arc_cells(p[8], p[9], p[10], p[11], p[5]) if p[0] in ("48092", "27507") else [(a_, b_) for a_ in range(p[8], p[8] + p[10]) for b_ in range(p[9], p[9] + p[11])]
        top_occ |= {(a_, b_, z) for a_, b_ in cells_ for z in range(p[6], p[6] + p[7])}
    bare = [(a_, b_, p[6] + p[7] - 1) for p in placed if p[1] == "black" and p[12] not in ("tile", "slope", "base")
            for a_ in range(p[8], p[8] + p[10]) for b_ in range(p[9], p[9] + p[11])
            if roofmask[a_, b_, p[6] + p[7] - 1] and (a_, b_, p[6] + p[7]) not in top_occ
            and not FORCE_PLATE[a_, b_, p[6] + p[7] - 1]]       # the roof deck's studs are inside the attic
    for (a_, b_, z) in bare:
        add("3070b", "black", a_, b_, z + 1, 1, 1, 1)
    if bare:
        parts, placed, floating, adj = build()
        assert not floating, sorted(set((f[0], f[1], f[8], f[9], f[6]) for f in floating))
print("section joints through studs (must be none):", len(seam_contacts))
print(f"parts: {len(placed)} ({len(parts)} merged + {len(specials)} special + 2 baseplates); not attached to the base: {len(floating)}")


# ------------------------------------------------------------------ causal build steps (zero mid-air parts at every step)
def compute_steps(placed, adj):
    """Assign each part its build step >= k so every part connects directly to parts placed at <= its step."""
    step = [-1 if p[12] == "base" else None for p in placed]
    # Dijkstra / priority propagation from baseplates so every part appears as early as it has stud attachment
    import heapq
    pq = [(-1, n) for n, p in enumerate(placed) if p[12] == "base"]
    heapq.heapify(pq)
    while pq:
        s, n = heapq.heappop(pq)
        if step[n] is not None and s > step[n]: continue
        for m in adj[n]:
            cand = max(s, placed[m][6])
            if step[m] is None or cand < step[m]:
                step[m] = cand
                heapq.heappush(pq, (cand, m))
    return [p[6] if s is None else s for p, s in zip(placed, step)]


part_steps = compute_steps(placed, adj)


# ------------------------------------------------------------------ hinge clearance: open the sections and look for clashes
def _rot(jj, hh, axis, deg):
    """Swing points (j in studs, height in LDU) about a hinge axis along i; positive degrees lift the street side."""
    aj, ah = axis
    t = math.radians(deg); c, s_ = math.cos(t), math.sin(t)
    x, y = (jj - aj) * 20.0, hh - ah
    return aj + (x * c + y * s_) / 20.0, ah + (-x * s_ + y * c)


def hinge_clashes(up_deg=0.0, roof_deg=0.0, placed_=None, mods_=None, eps=0.1):
    """Parts that would run into each other with the upstairs swung open by up_deg and the roof by roof_deg (relative
    to the upstairs). Each moving part is sampled at 27 points per stud cell, pulled eps studs (and eps plates) in from
    its faces, so parts that only touch don't count. Returns [(moving part, part it hits or -1 for the table)]."""
    placed_ = placed if placed_ is None else placed_
    mods_ = place_mods if mods_ is None else mods_
    moving = {1, 2} if up_deg else ({2} if roof_deg else set())
    occ_s = np.full((NX, NY, NZ), -1, np.int32)
    cells, owner = [], []
    for n, p in enumerate(placed_):
        kind, k, h = p[12], p[6], p[7]
        if kind == "base" or p[10] * p[11] * h == 0: continue
        cs = [(a, b) for a in range(p[8], p[8] + p[10]) for b in range(p[9], p[9] + p[11])]
        if mods_[n] in moving:
            for (a, b) in cs:
                for z in range(k, k + h): cells.append((a, b, z)); owner.append(n)
        elif kind != "hinge":           # a hinge base nests round its top plate's knuckle
            for (a, b) in cs: occ_s[a, b, k:k + h] = n
    if not cells: return []
    cells = np.array(cells, float); owner = np.array(owner)
    off = np.array([eps, 0.5, 1 - eps])
    oj, oh = np.meshgrid(off, off, indexing="ij")
    hits = set()
    for oi in off:
        ii = np.floor(cells[:, 0] + oi).astype(int)
        jj = cells[:, 1][:, None] + oj.ravel()[None, :]
        hh = (cells[:, 2][:, None] + oh.ravel()[None, :]) * 8.0
        if roof_deg:
            r = owner[:, None] * 0 + (np.array([mods_[n] for n in owner]) == 2)[:, None]
            j2, h2 = _rot(jj, hh, HINGE_AXES[2], roof_deg)
            jj, hh = np.where(r, j2, jj), np.where(r, h2, hh)
        if up_deg:
            jj, hh = _rot(jj, hh, HINGE_AXES[1], up_deg)
        cj_, ck_ = np.floor(jj).astype(int), np.floor(hh / 8.0).astype(int)
        own = np.broadcast_to(owner[:, None], cj_.shape)
        ib = np.broadcast_to(ii[:, None], cj_.shape)
        table = hh < 0
        inside = (cj_ >= 0) & (cj_ < NY) & (ck_ >= 0) & (ck_ < NZ)
        hit = np.full(cj_.shape, -2, np.int32)
        hit[inside] = occ_s[ib[inside], cj_[inside], ck_[inside]]
        for n, m in zip(own[table].tolist(), [-1] * int(table.sum())): hits.add((n, m))
        sel = hit >= 0
        for n, m in zip(own[sel].tolist(), hit[sel].tolist()): hits.add((n, m))
    return sorted(hits)

# ------------------------------------------------------------------ exports
R_ = [np.eye(3), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), np.diag([-1, 1, -1]), np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])]
NAMES = {"3937": "Hinge Brick 1x2 Base", "3938": "Hinge Brick 1x2 Top Plate", "3005": "Brick 1x1", "3004": "Brick 1x2", "3622": "Brick 1x3", "3010": "Brick 1x4", "3009": "Brick 1x6", "3008": "Brick 1x8",
         "6111": "Brick 1x10", "6112": "Brick 1x12", "3003": "Brick 2x2", "3002": "Brick 2x3", "3001": "Brick 2x4", "2456": "Brick 2x6",
         "3007": "Brick 2x8", "3024": "Plate 1x1", "3023": "Plate 1x2", "3623": "Plate 1x3", "3710": "Plate 1x4", "3666": "Plate 1x6",
         "3460": "Plate 1x8", "4477": "Plate 1x10", "60479": "Plate 1x12", "3022": "Plate 2x2", "3021": "Plate 2x3", "3020": "Plate 2x4",
         "3795": "Plate 2x6", "3034": "Plate 2x8", "3070b": "Tile 1x1", "3069b": "Tile 1x2", "63864": "Tile 1x3", "2431": "Tile 1x4",
         "6636": "Tile 1x6", "4162": "Tile 1x8", "3068b": "Tile 2x2", "26603": "Tile 2x3", "87079": "Tile 2x4", "69729": "Tile 2x6",
         "3065": "Brick 1x2 without bottom tube", "3066": "Brick 1x4 without bottom tubes",
         "61409": "Slope 18 2x1x2/3 grille", "5404": "Slope 18 2x1x2/3", "54200": "Slope 30 1x1x2/3 (cheese)",
         "6141": "Plate 1x1 round", "4032a": "Plate 2x2 round", "18674": "Tile 2x2 round with open stud",
         "15573": "Plate 1x2 with 1 center stud (jumper)", "3062b": "Brick 1x1 round", "4589": "Cone 1x1",
         "2412b": "Tile 1x2 grille", "3811": "Baseplate 32x32", "48092": "Brick round corner 4x4 macaroni wide",
         "27507": "Tile round corner 4x4 macaroni wide",
         "30363": "Slope 18 4x2", "61678": "Slope curved 4x1",
         "2417": "Plant leaves 6x5",
         "4600": "Plate 2x2 with 2 wheel pins", "4624": "Wheel rim 6.4x8", "3641": "Tyre 6/50x8 offset tread"}
CNAME = {"white": "White", "black": "Black", "dkbrown": "Dark Brown", "nougat": "Medium Nougat", "ltgray": "Light Bluish Gray",
         "dkgray": "Dark Bluish Gray", "green": "Green", "azure": "Medium Azure", "blue": "Dark Blue", "tblack": "Trans-Black",
         "tclear": "Trans-Clear", "torange": "Trans-Orange", "tred": "Trans-Red",
         "rbrown": "Reddish Brown"}


def pose(n, up_deg=0.0, roof_deg=0.0):
    """Position and rotation matrix of placed part n with the upstairs and the roof swung open (degrees)."""
    pid, col, X, Y, Z, rot, *_ = placed[n]
    P, R = np.array([X, Y, Z], float), R_[rot].astype(float)
    steps = ([(2, roof_deg)] if place_mods[n] == 2 else []) + ([(1, up_deg)] if place_mods[n] >= 1 else [])
    for sec, deg in steps:
        if not deg: continue
        aj, ah = HINGE_AXES[sec]
        t = math.radians(deg); c, s_ = math.cos(t), math.sin(t)
        M = np.array([[1, 0, 0], [0, c, s_], [0, -s_, c]])      # LDraw: Y down; lifts the street side (small Z)
        A = np.array([0, -ah, aj * 20])
        P, R = M @ (P - A) + A, M @ R
    return P, R


def ldr_text(up_deg=0.0, roof_deg=0.0):
    lines = ["0 House in bricks (generated by lego/legoize.py from build_house.py)", "0 Name: house.ldr",
             "0 Author: house-model", "0 !LDRAW_ORG Unofficial_Model"]
    order = sorted(range(len(placed)), key=lambda n: (part_steps[n], placed[n][6], placed[n][8], placed[n][9], placed[n][0]))
    last = None
    for n in order:
        pid, col, X, Y, Z, rot, k, h, *_ = placed[n]
        st = part_steps[n]
        if last is not None and st != last:
            lines.append("0 STEP")          # one build step per layer; under-hung parts step with their bridge
        last = st
        if up_deg or roof_deg:
            (X, Y, Z), M = pose(n, up_deg, roof_deg)
            lines.append(f"1 {COL[col][0]} {X:.3f} {Y:.3f} {Z:.3f} " + " ".join(f"{v:.5f}" for v in M.flatten()) + f" {pid}.dat")
            continue
        lines.append(f"1 {COL[col][0]} {X:g} {Y:g} {Z:g} " + " ".join(f"{v:g}" for v in R_[rot].flatten()) + f" {pid}.dat")
    lines.append("0 STEP")
    return "\n".join(lines) + "\n"


BRICKLINK_ID = {"4032a": "4032", "3062b": "3062", "4589": "4589b",
                "3068b": "3068", "3069b": "3069", "3070b": "3070", "6141": "4073"}
BL_COLOR = {"white": 1, "black": 11, "dkbrown": 120, "nougat": 150, "ltgray": 86, "dkgray": 85,
            "green": 6, "azure": 156, "blue": 63, "tblack": 251, "tclear": 12, "torange": 98, "tred": 17,
            "rbrown": 88}
cnt = Counter((p[0], p[1]) for p in placed)


def partslist_text():
    rows = ["part,description,color,qty"]
    for (pid, col), n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        rows.append(f"{BRICKLINK_ID.get(pid, pid)},{NAMES[pid]},{CNAME[col]},{n}")
    return "\n".join(rows) + "\n"


def wantedlist_text():
    """BrickLink XML Wanted List for direct upload at https://www.bricklink.com/v2/wanted/upload.page."""
    items = ["<INVENTORY>"]
    for (pid, col), n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        items.append(
            f"  <ITEM><ITEMTYPE>P</ITEMTYPE><ITEMID>{BRICKLINK_ID.get(pid, pid)}</ITEMID>"
            f"<COLOR>{BL_COLOR[col]}</COLOR><MINQTY>{n}</MINQTY></ITEM>"
        )
    items.append("</INVENTORY>")
    return "\n".join(items) + "\n"


kinds = Counter(p[12] for p in placed)
print("by kind:", dict(kinds))
print("by colour:", dict(Counter(p[1] for p in placed)))
print("distinct part/colour lots:", len(cnt))

if __name__ == "__main__":
    for name, text in (("house.ldr", ldr_text()), ("partslist.csv", partslist_text()), ("wantedlist.xml", wantedlist_text())):
        with open(os.path.join(HERE, name), "w") as f:
            f.write(text)
    print("wrote lego/house.ldr, lego/partslist.csv, and lego/wantedlist.xml")
