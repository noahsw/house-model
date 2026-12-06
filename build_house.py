# House scale model — geometry (source of truth). Run build.py to make the prints and viewer.
# Units: feet. Axes: +x = north (garage end), -y = toward the street (east), +y = west (alley), z up.
# x = 0 is the house's south wall (side-street side).
#
# MEASURED (Oct 2026): house 92 ft along the street (south wall -> garage north wall); 36 ft deep
# (family-room front wall -> back wall); single-story gutter line 7.1 ft; pergola 20 x 13 ft;
# pool 32 x 13 ft, coping 3 ft from house south wall and 3 ft from the side-street wall;
# outdoor kitchen 11 ft gutter -> back wall, 12.5 ft counter (32 in / 4 ft deep sections).
# Everything else is proportioned from photos (front, south, west, north side yard, patios).
import math, sys
import numpy as np
from manifold3d import Manifold
import trimesh

PITCH = 0.33            # ~4:12 prairie hips
EAVE = 2.5
EAVE1 = 7.1             # single-story gutter line (measured at garage)
FIRST_TOP = 7.9         # single-story wall plate under the lean-to roofs
FLOOR2 = 10.0           # second-floor level
H_UP = 19.5             # second-floor eave
H_TOWER = 26.5          # stair tower eave (clears the main ridge, per front photos)
BACK = 24.0             # west (back) wall: -12 + 36 measured depth
NORTH = 92.0            # garage north wall: 92 ft measured length
# Window heights line up across the house (fewer odd heights, fewer filament swaps):
# ground-floor windows top out at WIN_HEAD1; upper windows and doors run WIN_SILL2 -> WIN_HEAD2.
WIN_HEAD1, WIN_HEAD2, WIN_SILL2 = 6.8, 17.0, 13.0

def box(x0, y0, z0, x1, y1, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])

def U(parts):
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out

def hip(x0, y0, x1, y1, z, eave=EAVE, pitch=PITCH):
    x0, y0, x1, y1 = x0 - eave, y0 - eave, x1 + eave, y1 + eave
    W, D = x1 - x0, y1 - y0
    m = min(W, D) / 2
    h = m * pitch
    slab = box(x0, y0, z, x1, y1, z + 0.35)
    if W >= D:
        ridge = box(x0 + m - 0.01, y0 + m - 0.01, z + h, x1 - m + 0.01, y0 + m + 0.01, z + h + 0.01)
    else:
        ridge = box(x0 + m - 0.01, y0 + m - 0.01, z + h, x0 + m + 0.01, y1 - m + 0.01, z + h + 0.01)
    return Manifold.batch_hull([slab, ridge])

def shed(x0, x1, y_front, y_wall, z_eave, eave=EAVE, pitch=PITCH):
    """Lean-to roof from a wall (y_wall) sloping down toward the street (y_front); gutter at z_eave."""
    run = (y_wall - y_front) + eave
    low = box(x0 - eave, y_front - eave, z_eave, x1 + eave, y_front - eave + 0.3, z_eave + 0.35)
    high = box(x0 - eave, y_wall - 0.3, z_eave + run * pitch, x1 + eave, y_wall, z_eave + run * pitch + 0.35)
    # boxed (flat) soffit at the gutter line: the roof is a solid wedge with a flat bottom, so it
    # prints flat on the bed instead of as a sloped slab that needs supports under the eave
    soffit = box(x0 - eave, y_front - eave, z_eave, x1 + eave, y_wall, z_eave + 0.01)
    return Manifold.batch_hull([low, high, soffit])

def slab(axis, a, b, u0, u1, z0, z1):
    lo, hi = min(a, b), max(a, b)
    return box(u0, lo, z0, u1, hi, z1) if axis == "y" else box(lo, u0, z0, hi, u1, z1)

# ================= house body (white stucco) =================
body = U([
    # south wing (living, entry, office): low front strip + full-height core
    box(0, -13, 0, 27.2, BACK, FIRST_TOP),          # living-room front flush with the entry pier and tower
    box(6, -7, 0, 27.2, BACK, FLOOR2),
    box(0, 8, 0, 6, BACK, FLOOR2),                  # under the SW balcony
    # middle (family room, kitchen, rear rooms)
    box(27.2, -12, 0, 67, BACK, FIRST_TOP),
    box(58.8, -13.5, 0, 67, -11.9, 7.2),              # stone bump-out right of the TV (photo); tucks under the roof
    box(27.2, -9, 0, 61, BACK, FLOOR2),
    box(61, 10, 0, 67, BACK, FLOOR2),               # two-story rear section behind the garage
    # stair tower
    box(27.2, -13, 0, 39, -2, H_TOWER),
    # garage (single story, low gutter)
    box(67, -12, 0, NORTH, 10, EAVE1 + 0.5),
    # second floor
    box(6, -7, FLOOR2, 27.2, BACK, H_UP),
    box(27.2, -9, FLOOR2, 61, BACK, H_UP),
    box(61, 10, FLOOR2, 67, BACK, H_UP),
    box(18.7, -13, 0, 21.2, -10, 7.0),     # stucco pier left of the entry alcove, flush with the tower face
    # chimney: rises off the kitchen roof, proud of the upper south wall
    box(4.5, 0.5, EAVE1, 8.0, 4.5, H_UP + 8),
])
# SW corner balcony: recessed into the upper floor, open to the south and west
body = body - box(5.9, 8, FLOOR2, 9, BACK + 0.1, H_UP)
# covered outdoor kitchen: alcove in the SE corner of the south wing (11 ft gutter -> back wall)
# kitchen alcove opens to the pool (south) only; the street-side wall is solid (photos)
body = body - box(-0.1, -9.5, 0, 9, 3, EAVE1)   # top at the gutter line: the kitchen hip roof closes it
balcony = U([
    box(-0.8, 8, FLOOR2, 0, BACK + 0.8, FLOOR2 + 3.4),        # south parapet (projects past the wall)
    box(-0.8, BACK, FLOOR2, 9, BACK + 0.8, FLOOR2 + 3.4),     # west parapet
    box(-0.8, 7.2, FLOOR2, 6.0, 8.0, FLOOR2 + 3.4),           # east (street-side) parapet: balcony wraps around
    box(-0.8, 7.2, EAVE1, 6.0, 8.0, FLOOR2),
    box(-0.8, 8, EAVE1, 0, BACK + 0.8, FLOOR2),               # parapet skirt down to the gutter line
    box(-0.8, BACK, EAVE1, 9, BACK + 0.8, FLOOR2),
] + [box(-0.7, y, FLOOR2, 0.3, y + 1.0, H_UP) for y in (8.2, 12.3, 16.4, 20.5)]
  + [box(x, BACK - 0.2, FLOOR2, x + 1.0, BACK + 0.8, H_UP) for x in (-0.7, 3.6, 7.6)])
body = body + balcony

# ================= openings (recessed; dark glass prints black) =================
cuts, glass = [], []
def opening(axis, face, inward, u0, u1, z0, z1, r=0.4, has_glass=True):
    cuts.append(slab(axis, face - inward * 0.1, face + inward * r, u0, u1, z0, z1))
    if has_glass:
        glass.append(slab(axis, face + inward * (r - 0.25), face + inward * r, u0, u1, z0, z1))

# east / street front
opening("y", -13, 1, 9.5, 17.0, 2.65, 6.8)           # living room, 4 panes (sill sits right on the stone ledge)
opening("y", -10, 1, 21.2, 27.0, 0.0, EAVE1, r=2.0)    # front double doors, left of the tower
cuts.append(box(21.2, -13.1, 0, 27.0, -9.9, EAVE1))   # open entry alcove in front of the doors (wall came forward to -13);
                                                      # runs right up to the tower stone: no stucco strip between them
opening("y", -13, 1, 30.3, 35.9, 7.5, 21.0, r=0.5)   # tower window
opening("y", -7, 1, 8.5, 18.0, WIN_SILL2, WIN_HEAD2)           # upper ribbon over living room
cuts.append(box(20.0, -7.1, FLOOR2 + 0.8, 27.2, -5.6, H_UP))   # recessed panel above the front door (photo)
opening("y", -9, 1, 44.0, 50.0, WIN_SILL2, WIN_HEAD2)          # upper ribbon right of tower
# wall under the pergola (photo): swinging french doors, 4 casement windows, TV in the right corner, small window
PERGOLA_OPENINGS = [(43.0, 48.5, 0.0, 7.0), (49.6, 57.6, 2.2, 6.8)]   # french doors; 4 casements (4th behind the TV)
for u0, u1, z0, z1 in PERGOLA_OPENINGS:
    opening("y", -12, 1, u0, u1, z0, z1)
BUMP_WIN = (62.4, 64.0, 3.0, 6.3)                    # mini window on the bump-out face; really sits lower than the casements
opening("y", -13.5, 1, *BUMP_WIN)
opening("y", -12, 1, 70.0, 86.0, 0.0, 6.4, has_glass=False)   # garage door (frosted glass, frame grid below)
# kitchen alcove side wall
opening("y", 3, 1, 2.0, 6.0, 0.8, 6.8)
# west / alley side (side-yard photos, Oct 2026), listed south -> north.
# Every window has a heavy dark wood-grain frame proud of the stucco.
def west_frame(u0, u1, z0, z1, w=0.4, t=0.25):   # t: proud of the stucco (0.6 mm: sturdy enough to glue on)
    return box(u0 - w, BACK - 0.3, z0 - w, u1 + w, BACK + t, z1 + w) - box(u0, BACK - 1, z0, u1, BACK + 1, z1)
WEST_GROUND = [
    (3.6, 5.4, 4.2, WIN_HEAD1),     # small single window near the pool end
    (8.0, 15.0, 2.6, WIN_HEAD1),    # 3-pane casement group
    (23.0, 28.5, 2.6, WIN_HEAD1),   # 2-pane window (electrical panels sit between these two)
    (61.6, 62.9, 1.2, WIN_HEAD1),   # pair of narrow tall windows at the patio end
    (63.7, 65.0, 1.2, WIN_HEAD1),
]
WEST_UPPER = [
    (12.0, 14.4, WIN_SILL2, WIN_HEAD2),   # casement beside the balcony
    (22.0, 24.6, WIN_SILL2, WIN_HEAD2),   # window in the round-topped recess (centred in it)
    (33.0, 35.4, WIN_SILL2, WIN_HEAD2),   # casement
    (44.0, 48.6, WIN_SILL2, WIN_HEAD2),   # 2-pane window
    (55.6, 56.9, WIN_SILL2, WIN_HEAD2),   # narrow
    (63.4, 64.7, WIN_SILL2, WIN_HEAD2),   # narrow, near the north corner
]
west_frames = []
for u0, u1, z0, z1 in WEST_GROUND + WEST_UPPER:
    opening("y", BACK, -1, u0, u1, z0, z1)
    west_frames.append(west_frame(u0, u1, z0, z1))
# one long frame holding three windows separated by stucco panels
GROUP3 = [(36.0, 39.0), (40.2, 42.4), (43.6, 45.8)]
for u0, u1 in GROUP3:
    opening("y", BACK, -1, u0, u1, 2.6, WIN_HEAD1)
west_frames.append(box(35.6, BACK, 2.2, 46.2, BACK + 0.25, WIN_HEAD1 + 0.4) - box(36.0, BACK - 1, 2.6, 45.8, BACK + 1, WIN_HEAD1))
west_frames += [box(u1, BACK, 2.6, u1 + 0.35, BACK + 0.25, WIN_HEAD1) for u0, u1 in GROUP3[:2]]
west_frames += [box(u0 - 0.35, BACK, 2.6, u0, BACK + 0.25, WIN_HEAD1) for u0, u1 in GROUP3[1:]]
# shallow round-topped recess around the upper window
cuts.append(box(21.4, BACK - 0.25, 12.0, 25.2, BACK + 0.1, 18.0))
# south / side-street side
opening("x", 0, 1, 12.0, 20.5, 2.5, 6.8)             # big window under the balcony
opening("x", 0, 1, 4.0, 7.5, 2.5, 6.8)               # window between kitchen and balcony
opening("x", 9, 1, 11.0, 17.0, FLOOR2 + 0.3, WIN_HEAD2)   # balcony doors
opening("x", 9, 1, 19.5, 22.0, WIN_SILL2, WIN_HEAD2)           # balcony window
opening("x", 6, 1, -4.0, -1.0, WIN_SILL2, WIN_HEAD2)           # upper window east of the chimney
# north face of the rear section (onto the NW patio)
opening("x", 67, -1, 12.5, 22.5, 0.0, 7.0)           # bifold doors (head matches the french doors)
opening("x", 67, -1, 16.5, 19.5, WIN_SILL2, WIN_HEAD2)         # upper window
glass += [box(x - 0.2, -11.85, 0, x + 0.2, -11.6, 6.4) for x in (70.2, 74, 78, 82, 85.8)]
glass += [box(70, -11.85, z - 0.2, 86, -11.6, z + 0.2) for z in (1.6, 3.2, 4.8, 6.2)]
body = body - U(cuts)

# ================= black: roofs + pergola =================
ROOF_UP = U([       # one piece, flat bottom at H_UP; keyed over the tower and chimney
    # satellite: main ridge runs north-south over the rear (west) two-story block,
    # with separate smaller hips over the front (east) upper-floor sections
    hip(6, -1, 61, BACK, H_UP),                       # main rear hip (long N-S ridge)
    hip(61, 10, 67, BACK, H_UP),                      # upper rear section behind the garage
    hip(6, -7, 27.2, 11, H_UP),                       # front hip, upper floor left of the tower
    hip(39, -9, 61, 11, H_UP),                        # front hip, upper floor right of the tower
    hip(-0.8, 8, 9, BACK + 0.8, H_UP),                # over the SW balcony
])
ROOF_TOWER = hip(27.2, -13, 39, -2, H_TOWER, eave=2.5)   # tower cap
ROOF_LOW = U([      # gutter-line roofs: print with the second floor, flat on the bed
    shed(6, 27.2, -13, -7, EAVE1),                    # entry / living lean-to
    hip(0, -13, 6, 8, EAVE1, eave=2.0),               # outdoor kitchen hip (gutter 11 ft from back wall)
    shed(42.3, 67, -12, -9, EAVE1),                   # family-room lean-to, starts at the pergola's south edge
    hip(61, -9, 67, 10, FIRST_TOP, eave=0.3),         # low infill between upper floor and garage
    hip(67, -12, NORTH, 10, EAVE1, eave=2.0),         # garage hip
])
roofs = ROOF_UP + ROOF_TOWER + ROOF_LOW
# measured 20 x 13 ft, solid top; sits above the lean-to roof and ties into the upper wall (photo)
PG_Z0, PG_Z1 = 9.4, 10.5
PERGOLA_POSTS = [(39.8, -25.0), (59.0, -25.0)]      # 0.8 ft square
pergola_top = box(39.8, -25, PG_Z0, 59.8, -9, PG_Z1)
pergola_posts = U([box(x, y, 0, x + 0.8, y + 0.8, PG_Z0) for x, y in PERGOLA_POSTS])
pergola = pergola_top + pergola_posts

# ================= solar panels (satellite + side-street photo) =================
SOLAR_T = 0.22   # panel thickness (ft)
def panel(roof, x0, y0, x1, y1, t=SOLAR_T):
    """Panel that follows the roof surface exactly inside the footprint, so it can't float or overhang."""
    prism = box(x0, y0, -50, x1, y1, 100)
    return (roof.translate([0, 0, t]) ^ prism) - roof.translate([0, 0, -0.03])   # sunk 0.03 ft so it fuses
solar = U([
    panel(ROOF_UP, 19.0, 15.5, 34.0, 23.5),   # two long runs down the west slope
    panel(ROOF_UP, 35.0, 15.5, 50.0, 23.5),
    panel(ROOF_UP, -2.0, 11.0, 2.0, 21.0),    # small array facing the side street
])
# ================= dark trim (prairie bands) =================
trim = U([
    box(27.0, -13.2, 6.6, 39.2, -2, 7.1),                     # tower band
    box(6, -7.2, FLOOR2 + 0.2, 27.2, -6.8, FLOOR2 + 0.7),     # upper-floor bands
    box(39, -9.2, FLOOR2 + 0.2, 61, -8.8, FLOOR2 + 0.7),
    box(-1.0, 7.8, FLOOR2 + 3.3, 0.0, BACK + 1.0, FLOOR2 + 3.7),  # balcony parapet cap + base band
    box(-1.0, 7.0, FLOOR2 + 3.3, 6.0, 8.0, FLOOR2 + 3.7),          # cap + band on the east return
    box(-1.0, 7.0, FIRST_TOP - 0.2, 6.0, 8.0, FIRST_TOP + 0.3),
    box(-1.0, BACK, FLOOR2 + 3.3, 9, BACK + 1.0, FLOOR2 + 3.7),
    box(-1.0, 7.8, FIRST_TOP - 0.2, 0.0, BACK + 1.0, FIRST_TOP + 0.3),
    box(-1.0, BACK, FIRST_TOP - 0.2, 9, BACK + 1.0, FIRST_TOP + 0.3),
] + glass + west_frames)

# ================= stone wainscot =================
STONE_PARTS = [   # each prints as a flat glue-on panel (listed in priority order where they overlap)
    box(0.1, -13.3, 0, 21.2, -12.9, 2.3),         # one straight wainscot from the south corner to the entry alcove
    box(27.0, -13.2, 0, 39.2, -12.8, 3.4),        # tower base
    box(58.6, -13.75, 0, 67.0, -13.35, 7.0) - box(BUMP_WIN[0], -14, BUMP_WIN[2], BUMP_WIN[1], -13, BUMP_WIN[3]),   # bump-out face
    box(58.6, -13.75, 0, 59.0, -11.9, 7.0),       # bump-out side
    # whole wall under the pergola is stacked stone, floor to gutter, around the openings
    box(39.2, -12.25, 0, 67.0, -11.85, 7.0)
        - U([box(u0, -13, z0 if z0 > 0 else -1, u1, -11, z1) for u0, u1, z0, z1 in PERGOLA_OPENINGS]),
    box(86.0, -12.2, 0, 87.6, -11.8, 6.4),        # stone pier right of the garage door
    box(67.0, -12.2, 0, 70.0, -11.8, 6.4),        # stone strip left of the garage door
]
stone = U(STONE_PARTS)

# ================= site =================
X0, X1, Y0, Y1 = -22.6, 99.6, -34, BACK + 6.2     # side-street wall .. north fence; sidewalk edge .. alley wall
# street edge in front of the lot: sidewalk (Y0..-30), parkway, curb, gutter, then a strip of asphalt
PARKWAY_Y, CURB_Y, GUTTER_Y, STREET_Y = -40.0, -40.5, -42.0, -54.0
STREET_Z = -0.5                                    # 6 in curb reveal
base = box(X0, CURB_Y, -1.0, X1, Y1, 0) + box(X0, STREET_Y, -1.0, X1, CURB_Y, STREET_Z)
asphalt = box(X0, STREET_Y, STREET_Z - 0.25, X1, GUTTER_Y, STREET_Z)
DRIVE_X = (67.0, 88.0)
# driveway apron ramps down through the parkway to a curb cut at the gutter
apron = Manifold.batch_hull([box(DRIVE_X[0], Y0 - 0.05, -1, DRIVE_X[1], Y0, 0),
                             box(DRIVE_X[0], CURB_Y, -1, DRIVE_X[1], CURB_Y + 0.05, STREET_Z)])
base = base - box(DRIVE_X[0], CURB_Y, -0.9, DRIVE_X[1], Y0, 0.1) + apron

# pool yard (south side, along the side street): coping 3 ft from the house and 3 ft from the side-street wall
POOL = (-17.2, -10, -4.2, 22)                     # x0, y0, x1, y1 (water)
SPA = (-17.2, -10, -10.2, -2)
pool_cut = box(POOL[0], POOL[1], -0.6, POOL[2], POOL[3], 0.5)
coping_outer = box(POOL[0] - 1.2, POOL[1] - 1.2, 0, POOL[2] + 1.2, POOL[3] + 1.2, 0.12)
coping = coping_outer - pool_cut
SW = 0.4   # spa wall: thin, so wall + coping matches the 1.2 ft pool coping
spa_wall = box(SPA[0], SPA[1], -0.6, SPA[2], SPA[3], 1.5) - box(SPA[0] + SW, SPA[1] + SW, -1, SPA[2] - SW, SPA[3] - SW, 2)
water = (box(POOL[0], POOL[1], -0.6, POOL[2], POOL[3], -0.3) - box(SPA[0], SPA[1], -1, SPA[2], SPA[3], 2)) \
        + box(SPA[0] + SW, SPA[1] + SW, -0.6, SPA[2] - SW, SPA[3] - SW, 1.15)

# raised lounge with fire pit, east of the pool
LZ = 1.5                        # fire-pit deck: level with the spa top and the high coping (photos)
FP = (-12.5, -19.9)                     # fire pit = center of the curved corner wall and curved couch
R_WALL = 9.4                            # curved wall inner radius: tangent to the side-street and street walls
corner_outside = box(-23, -31, -2, FP[0], FP[1], 8) - Manifold.cylinder(10, R_WALL, R_WALL, 96).translate([FP[0], FP[1], -2])
curved_wall = (Manifold.cylinder(5.0, R_WALL + 0.7, R_WALL + 0.7, 96) - Manifold.cylinder(5.4, R_WALL, R_WALL, 96).translate([0, 0, -0.2])) \
              .translate([FP[0], FP[1], 0]) ^ box(-23, -31, 0, FP[0], FP[1], 5.0)
STEP_NOTCH = box(-9.0, -15.0, -1, -1.7, -12.9, LZ + 1)     # lower turf patch + L-shaped steps cut into the deck corner
# the lawn stops at the spa's 1.2 ft coping (y = POOL[1] - 1.2) and at the step border (x = -10), in straight lines
lounge_turf = (box(-20.9, -28.8, LZ - 0.4, -2.2, -13.5, LZ) + box(-21.9, -13.6, LZ - 0.4, -10.0, POOL[1] - 1.2, LZ)) - corner_outside - STEP_NOTCH
# 1 ft concrete border along the top of both step runs; the deck turf starts behind it
lounge_turf = lounge_turf - box(-10.0, -16.0, -1, -1.7, -11.0, LZ + 1)
# deck runs right up to the spa: its coping continues along the spa's east side at the same height
lounge = (box(-21.4, -29.3, 0, -1.7, -13, LZ) + box(-21.9, -13.0, 0, -9.0, -11.2, LZ)
          + box(-18.4, -11.2, 0, -9.0, -10.0, LZ)) - lounge_turf - corner_outside - STEP_NOTCH
# two steps down from the deck to the pool yard, on the house side of the spa only
# L-shaped steps (photo): one run along the deck edge, one at 90 degrees running to the spa coping
lounge_steps = U([box(-9.0, -15.0, 0, -1.7, -14.4, LZ * 2 / 3), box(-9.0, -14.4, 0, -1.7, -13.8, LZ / 3),
                  box(-9.0, -15.0, 0, -8.4, -11.2, LZ * 2 / 3), box(-8.4, -14.4, 0, -7.8, -11.2, LZ / 3)])
step_patch_turf = box(-7.8, -13.8, -0.4, -1.7, -11.2, 0)      # lower turf patch inside the L
# side-street side of the pool (photos): a raised, tiled bond-beam with coping steps down in three
# terraces from spa height toward the west end; the strip behind each step is raised turf
WALL_IN = -21.9
TERRACES = [(-11.8, 1.0, 1.5), (1.0, 12.5, 0.95), (12.5, POOL[3] + 1.2, 0.4)]   # (y0, y1, coping top)
coping_steps = U([box(WALL_IN, y0, 0, POOL[0], y1, h - 0.2) + box(POOL[0] - 1.2, y0, h - 0.25, POOL[0], y1, h)
                  for y0, y1, h in TERRACES])
# turf sits 0.15 ft below its coping, except on the top terrace, where it runs level into the lounge lawn
terrace_turf = U([box(WALL_IN, y0, h - 0.4, POOL[0] - 1.2, y1, h if h >= LZ else h - 0.15) for y0, y1, h in TERRACES])
# the coping keeps its full 1.2 ft alongside the spa too, so its outer edge runs straight past it
firepit = Manifold.cylinder(1.3, 1.9, 1.6, 40).translate([FP[0], FP[1], LZ])

def lounger(cx, y_foot, y_head):
    w = 2.3
    seat = box(cx - w/2, y_head, LZ, cx + w/2, y_foot, LZ + 1.2)
    back = Manifold.batch_hull([box(cx - w/2, y_head, LZ + 1.2, cx + w/2, y_head + 2.4, LZ + 1.3),
                                box(cx - w/2, y_head, LZ + 2.9, cx + w/2, y_head + 0.4, LZ + 3.0)])
    return seat + back

def curved_couch(r_in=6.4, r_out=8.7, a0=150, a1=285, n=32):     # backs up against the curved wall
    def pts(rs, ts, h):
        return Manifold.batch_hull([box(FP[0] + r * math.cos(t), FP[1] + r * math.sin(t), LZ,
                                        FP[0] + r * math.cos(t) + 0.01, FP[1] + r * math.sin(t) + 0.01, LZ + h)
                                    for r in rs for t in ts])
    parts = []
    for i in range(n):
        ts = (math.radians(a0 + (a1 - a0) * i / n), math.radians(a0 + (a1 - a0) * (i + 1) / n))
        parts += [pts((r_in, r_out - 0.6), ts, 1.4), pts((r_out - 0.6, r_out), ts, 2.8)]
    return U(parts)

# under the pergola (photo): sofa against the wall, coffee table, two armchairs angled in, TV
def armchair(cx, cy, ang):
    a = box(-1.4, -1.4, 0, 1.4, 1.4, 1.5) + box(-1.4, 0.8, 1.5, 1.4, 1.4, 2.6) \
        + box(-1.4, -1.4, 1.5, -0.9, 1.4, 2.1) + box(0.9, -1.4, 1.5, 1.4, 1.4, 2.1)
    return a.rotate([0, 0, ang]).translate([cx, cy, 0])
pergola_furniture = U([
    box(48.6, -15.0, 0, 55.4, -12.3, 1.5), box(48.6, -12.9, 1.5, 55.4, -12.3, 2.7),     # sofa + back
    box(48.6, -15.0, 1.5, 49.1, -12.3, 2.1), box(54.9, -15.0, 1.5, 55.4, -12.3, 2.1),   # sofa arms
    box(50.3, -18.0, 0, 53.7, -16.0, 1.2),                                              # coffee table
    armchair(46.3, -19.0, 160), armchair(56.6, -19.0, 200),                             # armchairs facing in
])
tv = box(55.2, -12.55, 3.4, 58.5, -12.2, 5.6)
# dark wood ledges capping the stone wainscots (photos)
ledges = box(0.1, -13.6, 2.3, 21.4, -12.8, 2.65) + box(27.0, -13.5, 3.4, 39.2, -12.8, 3.75)

furniture = U([lounger(-3.6, -20.0, -26.8), lounger(-7.0, -20.0, -26.8), curved_couch(), pergola_furniture,
               Manifold.cylinder(1.8, 0.9, 0.9, 24).translate([-5.3, -25.8, LZ])])

# outdoor kitchen (measured)
KX = 9.0
CY0, CY1 = -9.5, 3.0
OUT_D, MID_D, CT = 32 / 12, 4.0, 0.8 + 3.0
kitchen = U([
    box(-2, -10, 0, KX, 3, 0.8),
    box(KX - OUT_D, CY0, 0.8, KX, CY0 + 3.5, CT),
    box(KX - MID_D, CY0 + 3.5, 0.8, KX, CY1 - 3.5, CT),
    box(KX - OUT_D, CY1 - 3.5, 0.8, KX, CY1, CT),
])
appliances = U([
    box(KX - MID_D - 0.15, -4.4, 1.0, KX - MID_D, -2.1, CT - 0.3),
    box(KX - OUT_D - 0.15, CY0 + 0.6, 1.0, KX - OUT_D, CY0 + 2.9, CT - 0.3),
    box(KX - OUT_D - 0.15, CY1 - 2.9, 1.0, KX - OUT_D, CY1 - 0.6, CT - 0.3),
])
hood = box(KX - 0.25, -5.75, CT + 1.0, KX, -1.25, EAVE1)   # hangs on the alcove's back wall: prints with the house

# NW patio behind the garage: BBQ counter on the garage's back wall, sectional + fire pit, dining set
bbq = box(73, 10, 0, 87, 12.3, 3.0) - box(78.5, 9.9, -1, 81.5, 12.4, 4)
grill = box(78.6, 10.2, 0, 81.4, 12.2, 3.9)
bbq_doors = box(74.5, 12.3, 0.6, 77, 12.45, 2.4) + box(83, 12.3, 0.6, 85.5, 12.45, 2.4)
PATIO_FIREPIT = (76.0, 19.0)
patio_firepit = Manifold.cylinder(1.3, 1.1, 1.1, 32).translate([*PATIO_FIREPIT, 0])
# closed patio umbrella: an open canopy would be a disc on a hair-thin pole (unprintable)
umbrella = Manifold.cylinder(1.6, 0.4, 0.4, 24).translate([90.0, 21.75, 2.5]) \
           + Manifold.cylinder(5.4, 0.62, 0.12, 24).translate([90.0, 21.75, 4.1])
def dining_chair(cx, cy, back_dir):
    bx, by = back_dir
    seat = box(cx - 0.65, cy - 0.65, 0, cx + 0.65, cy + 0.65, 1.5)
    if bx: back = box(cx + (0.35 if bx > 0 else -0.65), cy - 0.65, 1.5, cx + (0.65 if bx > 0 else -0.35), cy + 0.65, 3.0)
    else:  back = box(cx - 0.65, cy + (0.35 if by > 0 else -0.65), 1.5, cx + 0.65, cy + (0.65 if by > 0 else -0.35), 3.0)
    return seat + back
TBL = (88.5, 18.6, 91.5, 24.9)   # 3 x 6.3 ft dining table: 3 chairs per long side, 1 per end
dining = U([box(88.9, 19.2, 0, 91.1, 24.3, 2.2), box(TBL[0], TBL[1], 2.2, TBL[2], TBL[3], 2.5)]
           + [dining_chair(87.6, y, (-1, 0)) for y in (19.7, 21.75, 23.8)]
           + [dining_chair(92.4, y, (1, 0)) for y in (19.7, 21.75, 23.8)]
           + [dining_chair(90.0, 17.7, (0, -1)), dining_chair(90.0, 25.8, (0, 1))])
SECTIONAL_CORNER = (79.0, 22.0)   # inside corner of the L
sectional = U([
    box(79.0, 14.5, 0, 81.5, 24.5, 1.4), box(80.8, 14.5, 0, 81.5, 24.5, 2.6), # long leg (back to the north)
    box(73.0, 22.0, 0, 79.0, 24.5, 1.4), box(73.0, 23.8, 0, 80.8, 24.5, 2.6), # short leg (back to the west; runs into the corner seat)
])
# armchair across the fire pit from the sectional's inside corner, angled to face that corner
patio_armchair = armchair(PATIO_FIREPIT[0] - 4.5 * math.sqrt(0.5), PATIO_FIREPIT[1] - 4.5 * math.sqrt(0.5), 135)
patio_furniture = U([sectional, patio_armchair, dining, grill])

# turf
front_lawn = (box(-0.3, -29.3, -0.4, 27.0, -10.2, 0) + box(27.0, -29.3, -0.4, 39.2, -13.2, 0)
              + box(39.2, -29.3, -0.4, 66.4, -12.2, 0)) \
             - box(39.5, -25.3, -1, 60.3, -12, 1) - box(21.2, -14.2, -1, 27.0, -9.9, 1)   # front yard fully turfed; concrete porch at the door
yard_turf = box(-21.4, -11.8, -0.4, 0, BACK + 5.5, 0) \
            - box(POOL[0] - 1.2, POOL[1] - 1.2, -1, POOL[2] + 1.2, POOL[3] + 1.2, 1) - box(-2, -10, -1, 0, 3, 1)
north_turf = box(89.6, -29.3, -0.4, 99.0, -12.3, 0)                       # turf yard next to the driveway
side_turf = box(97.0, -11.6, -0.4, 99.0, BACK + 5.5, 0)                    # strip along the north fence
patio_turf = box(67.0, BACK + 3.0, -0.4, 97.0, BACK + 5.5, 0)              # strip along the west wall
parkway = box(X0, PARKWAY_Y, -0.4, X1, Y0, 0) - box(DRIVE_X[0], -60, -1, DRIVE_X[1], 0, 1)
lawn = parkway + front_lawn + yard_turf + lounge_turf + north_turf + side_turf + patio_turf + terrace_turf + step_patch_turf
base = base - lawn - pool_cut

WY = BACK + 5.5                                                           # alley wall inner face
# Perimeter walls print as separate white pieces that drop into grooves in the base (so the base can
# print in gray). Each entry is one piece; caps go with the pillar they sit on.
WALLS = [
    ("alley wall", box(-22.6, WY, 0, 99.6, Y1, 5.0)),
    ("north fence", box(99.0, -30, 0, 99.6, WY, 5.0)),
    ("side-street wall", box(-22.6, FP[1], 0, -21.9, WY, 5.0)),
    ("curved corner wall", curved_wall),
    ("lounge wall", box(FP[0], -30, 0, -1, -29.3, 5.0) + box(-1, -30, 0, -0.3, -18.6, 5.0)),   # + divider: front yard | lounge
    ("street wall, south", box(-0.3, -30, 0, 20.15, -29.3, 3.5) + box(20.15, -30.5, 0, 22.15, -28.8, 4.8)),
    ("street wall, middle", box(25.75, -30.5, 0, 27.75, -28.8, 4.8) + box(27.75, -30, 0, 65.6, -29.3, 3.5)
                            + box(65.6, -30.5, 0, 67.2, -28.8, 4.8)),
    ("driveway divider wall", box(66.4, -28.8, 0, 67.0, -19.8, 3.5) + box(66.1, -19.8, 0, 67.3, -18.2, 4.8)),
    ("side-gate pillar", box(66.1, -15.0, 0, 67.3, -13.5, 4.8)),
    ("lounge-gate pillar, street side", box(-1.35, -18.6, 0, 0.1, -17.8, 5.6)),
    ("lounge-gate pillar, house side", box(-1.35, -14.1, 0, 0.1, -13.0, 5.6)),
    ("north yard wall", box(88.0, -30.5, 0, 89.6, -28.8, 4.8) + box(89.6, -30, 0, 99.0, -29.3, 3.0)),
    ("side-yard wall", box(95.5, -12.3, 0, 99.0, -11.6, 5.0)),
]
walls = U([w for _, w in WALLS])
PILLARS = [(20.15, 2.0), (25.75, 2.0), (65.6, 1.6), (88.0, 1.6)]   # gate pair (centered on door), driveway pair
pillars = U([box(x, -30.5, 0, x + w, -28.8, 4.8) for x, w in PILLARS])
caps = U([box(x - 0.25, -30.75, 4.8, x + w + 0.25, -28.55, 5.2) for x, w in PILLARS]
         + [box(65.85, -20.05, 4.8, 67.55, -17.95, 5.2), box(65.85, -15.25, 4.8, 67.55, -13.25, 5.2), box(-1.6, -18.85, 5.6, 0.35, -17.55, 6.0), box(-1.6, -14.35, 5.6, 0.35, -12.75, 6.0)])
gate = U([box(22.15, -29.95, 0, 25.75, -29.35, 5.0),                    # arched front gate
          box(-0.95, -17.8, 0, -0.35, -14.1, 5.0),                     # lounge gate
          box(66.4, -18.2, 0, 67.0, -15.0, 5.0),                       # side gate from the pergola yard to the driveway
          box(92.0, -12.3, 0, 95.5, -11.7, 5.5)])                    # side-yard gate by the garage
driveway = box(DRIVE_X[0], Y0, -0.3, DRIVE_X[1], -12, 0.0)   # flush with the sidewalk

# ================= layers (render colors), split into house and site =================
# Every layer is disjoint. House layers print as the ground-floor / second-floor / roof pieces;
# site layers print as the base. build.py slices these into printable pieces.
house_roof = roofs
house_solar = solar
house_trim = (trim + ledges + hood) - house_roof
house_stone = stone - house_roof - house_trim
house_stucco = body - house_roof - house_trim - house_stone - house_solar
house_all = house_stucco + house_trim + house_stone + house_roof + house_solar

site_walls = (walls + pillars) - house_all          # printed as WALLS pieces, not with the base
site_caps = caps
site_details = (gate + furniture + appliances + patio_furniture + bbq_doors + pergola_posts) - house_all - site_walls - caps
site_turf = lawn
site_water = water
site_street = asphalt
site_hardscape = (base + driveway + coping + coping_steps + spa_wall + lounge + lounge_steps + firepit + kitchen
                  + bbq + patio_firepit) - house_all - site_walls - site_details - site_turf - site_water - site_street

HOUSE_LAYERS = {"walls": house_stucco, "trim": house_trim, "stone": house_stone, "roof": house_roof, "solar": house_solar}
# The base prints gray/green/blue (+ the black asphalt strip at the bottom). Furniture, gates and pergola
# posts (site_details) print separately in black and drop into pockets; the off-white umbrella prints
# separately and glues onto the dining table.
SITE_LAYERS = {"site": site_hardscape, "turf": site_turf, "water": site_water, "street": site_street}
