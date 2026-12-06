"""Build the printable pieces, the A2L project 3MF, and the web viewer data.

    .venv/bin/python build.py            # writes prints/*.3mf and model.js, prints a per-piece report

Geometry lives in build_house.py (feet). This script:
  1. cuts the house into pieces that each print flat-side-down with no supports,
  2. splits off the perimeter walls (they drop into grooves in the base) and the small dark/caramel/charcoal
     details (windows, frames, stone, solar) as flat glue-on parts, which saves ~600 colour swaps,
  3. adds alignment pins (on the lower piece) and matching holes (in the upper piece),
  4. lays everything out on Bambu Lab A2L plates (330 x 320 mm) and writes a Bambu Studio project,
  5. writes model.js for index.html (assembled + exploded view, in the actual print colours).
"""
import base64, json, math, os, sys, uuid, zipfile
from xml.sax.saxutils import escape
import numpy as np
from manifold3d import Manifold, JoinType
import build_house as H
from build_house import box, U, EAVE1, H_UP, H_TOWER

SCALE = 120                       # 1:120 -> the lot is ~310 mm wide, one-piece base
MM = 304.8 / SCALE                # mm per model foot
BED = (330.0, 320.0)              # A2L printable area
ft = lambda mm: mm / MM           # mm -> model feet

PIN_R, PIN_H = ft(1.0), ft(2.0)   # 2 mm pins, 2 mm tall
HOLE_R, HOLE_D = ft(1.25), ft(2.5)  # 0.25 mm radial clearance, 0.5 mm deeper than the pin
KEY_CLEAR = ft(0.2)               # roof slides over the tower and chimney with this gap
SOCKET, SOCKET_CLEAR = ft(1.5), ft(0.15)
GROOVE_D, GROOVE_CLEAR = ft(0.8), ft(0.15)   # perimeter walls sit 0.8 mm deep in the base
POCKET_D = ft(0.5)                # furniture, gates and posts sit 0.5 mm deep
INSERT_CLEAR = ft(0.1)            # window glass drops into its recess with 0.1 mm per side

BIG = 1e3
def below(m, z):  # exact plane cuts (a box's top would land a hair off z and leave paper-thin skins)
    return m.trim_by_plane([0, 0, -1], -z)
def above(m, z):
    return m.trim_by_plane([0, 0, 1], z)
EMPTY = Manifold()
def clean(m, min_vol=1e-3):
    """Drop zero-volume slivers left where faces just touch.

    Also resets the mesh's provenance (as_original): manifold3d otherwise keeps a record of every
    source mesh through each boolean, and in a loop that record roughly doubles every step (we hit 8 GB)."""
    parts = [c for c in m.decompose() if c.volume() > min_vol]
    return U(parts).as_original() if parts else EMPTY
cyl = lambda x, y, z0, h, r: Manifold.cylinder(h, r, r, 32).translate([x, y, z0])

# ---------------------------------------------------------------- filaments
# One project list; each plate uses at most 4 (AMS Lite). Swap spools between plates.
# Hex values are Bambu's own colour codes (Bambu Studio's filaments_color_codes.json, the same
# colours the AMS reads off each spool's RFID tag), so Bambu Studio can map slots automatically.
# Exception: Bambu codes Charcoal as #000000, same as Black; it gets a dark gray here so the
# viewer and the slicer keep the solar panels apart from the black roof.
FILAMENTS = [  # (name, hex)
    ("PLA Matte Ivory White 11100 (stucco walls)", "#FFFFFF"),
    ("PLA Basic Black 10101 (roofs, furniture, gates, caps, street)", "#000000"),
    ("PLA Basic Mistletoe Green 10502 (turf)", "#3F8E43"),
    ("PLA Basic Cyan 10603 (water)", "#0086D6"),
    ("PLA Matte Caramel 11803 (stacked stone)", "#AE835B"),
    ("PLA Matte Dark Brown 11801 (window glass, frames, trim)", "#7D6556"),
    ("PLA Matte Charcoal 11101 (solar panels)", "#3A3A3A"),
    ("PLA Basic Gray 10103 (concrete, pavers, coping)", "#8E9089"),
]
LAYER_FILAMENT = {"walls": 1, "details": 2, "roof": 2, "street": 2, "turf": 3, "water": 4,
                  "stone": 5, "trim": 6, "solar": 7, "site": 8}

# ---------------------------------------------------------------- pieces
# Each piece keeps its layers in world (model) coordinates for the viewer; `rot` turns it into its
# printing orientation (applied before it is moved onto the plate).
I3 = np.eye(3)
pieces = {}
def piece(key, label, plate, layers, blurb, tier, group=None, rot=I3):
    pieces[key] = dict(label=label, plate=plate, blurb=blurb, tier=tier, group=group or label, rot=np.array(rot),
                       layers={k: c for k, c in ((k, clean(v, 1e-5)) for k, v in layers.items()) if not c.is_empty()})

body = H.body.as_original()
house_all = H.house_all.as_original()
# small dark parts that print flat on their own plate and glue on
glass = U(H.glass)
frames = U(H.west_frames) - body   # whatever isn't buried in the wall (reaches back into the round-topped recess)
ledges = H.ledges - body
hood = H.hood - body
trim_in_house = H.house_trim - glass - U(H.west_frames) - H.ledges - H.hood    # prairie bands, balcony caps

piece("site", "Site base", 1, dict(H.SITE_LAYERS),
      "Yard, street edge, pool and pavers. Walls, furniture, gates and posts drop into its pockets.", tier=0)
piece("ground", "Ground floor", 2, {
    "walls": below(body - trim_in_house, EAVE1),
    "trim": below(trim_in_house, EAVE1),
}, "House walls up to the gutter line (7.1 ft). Sits on the site base.", tier=1)
piece("upper", "Second floor + low roofs", 3, {
    "walls": above(body - H.ROOF_LOW - trim_in_house, EAVE1),
    "roof": H.ROOF_LOW,
    "trim": above(trim_in_house - H.ROOF_LOW, EAVE1),
}, "Second floor, stair tower, chimney, balcony, and the gutter-line roofs (garage, kitchen, lean-tos), "
   "which print flat on the bed.", tier=2)
tower_key = box(27.2 - KEY_CLEAR, -13 - KEY_CLEAR, H_UP - 1, 39 + KEY_CLEAR, -2 + KEY_CLEAR, BIG)
chimney_key = box(4.5 - KEY_CLEAR, 0.5 - KEY_CLEAR, H_UP - 1, 8.0 + KEY_CLEAR, 4.5 + KEY_CLEAR, BIG)
piece("roof", "Main roof", 5, {"roof": H.ROOF_UP - tower_key - chimney_key},
      "All the upper hips in one piece. It drops over the tower and chimney, which line it up.", tier=3)
piece("tower_cap", "Tower cap", 5, {"roof": H.ROOF_TOWER}, "Hip roof on top of the stair tower.", tier=4)
piece("pergola", "Pergola top", 5, {"roof": H.pergola_top},
      "Solid pergola roof. Sockets underneath fit over the two posts.", tier=1)

# ---------------------------------------------------------------- drop-in pieces (walls, furniture)
# Pieces that stand on the base print separately and drop into a pocket the shape of their footprint,
# so they land exactly where they belong: white perimeter walls, and the black furniture, gates and
# pergola posts (which lets the base print without black).
dropins = []   # (key, footprint solid, z of the surface it stands on, depth)

def dropin(key, label, plate, layers, blurb, group, depth, foot):
    """foot: the part that stands on the base; it gets a plug reaching `depth` below where it stands."""
    z0 = foot.bounding_box()[2]
    plug = Manifold.extrude(foot.project(), depth + 0.01).translate([0, 0, z0 - depth])
    layers = dict(layers); first = next(iter(layers))
    layers[first] = layers[first] + plug
    piece(key, label, plate, layers, blurb, tier=0.5, group=group)
    dropins.append((key, foot, z0, depth))

caps_left = [c for c in H.caps.decompose()]
taken = EMPTY
for i, (name, w) in enumerate(H.WALLS):
    w = clean(w - taken - house_all)
    taken = (taken + w).as_original()
    mine = [c for c in caps_left if not (c.translate([0, 0, -0.02]) ^ w).is_empty()]
    caps_left = [c for c in caps_left if all(c is not m for m in mine)]
    dropin(f"wall_{i:02d}", name[0].upper() + name[1:], 2, {"walls": w, "details": U(mine) if mine else EMPTY},
           "White stucco wall; drops into its groove in the base.", "Perimeter walls", GROOVE_D, w)
assert not caps_left, "a pillar cap has no wall under it"
wall_keys = [k for k, *_ in dropins]

# black furniture, gates and posts: anything thin and hung on a vertical face (appliance fronts, BBQ
# doors) is a flat glue-on detail instead (see below)
flat_black = []
posts = U([box(x, y, 0, x + 0.8, y + 0.8, H.PG_Z0 + SOCKET) for x, y in H.PERGOLA_POSTS])
for i, c in enumerate(clean(H.site_details + posts).decompose()):
    b = np.array(c.bounding_box()); ext = b[3:] - b[:3]
    if min(ext[0], ext[1]) < 0.3 and b[2] > 0.5:
        flat_black.append(c); continue
    if not (c ^ H.gate).is_empty():
        group, blurb = "Gates", "Black gate; drops into its slot between the pillars."
    elif not (c ^ posts).is_empty():
        group, blurb = "Pergola posts", "Drops into its pocket; the pergola top's sockets fit over it."
    else:
        group, blurb = "Furniture", "Black furniture; drops into its pocket in the base."
    dropin(f"furn_{i:02d}", f"{group} #{i}", 5, {"details": c}, blurb, group, POCKET_D, c)

# the off-white umbrella stands on the dining table
piece("umbrella", "Umbrella", 2, {"walls": H.umbrella}, "Off-white closed umbrella; glue it onto the dining table.",
      tier=0.5)

# grooves/pockets: each footprint (plus clearance) is cut into the base, and nothing in the base may
# touch a drop-in piece above where it stands
site = pieces["site"]["layers"]
cuts = []
for key, foot, z0, depth in dropins:
    whole = U(list(pieces[key]["layers"].values()))
    cuts.append(Manifold.extrude(foot.project().offset(GROOVE_CLEAR, JoinType.Miter), depth + 0.02)
                .translate([0, 0, z0 - depth - 0.01]))
    cuts.append(Manifold.extrude(whole.project().offset(GROOVE_CLEAR, JoinType.Miter), 40).translate([0, 0, z0]))
cut = U(cuts).as_original()
for k in list(site):
    site[k] = clean(site[k] - cut, 1e-5)

# ---------------------------------------------------------------- glue-on details (print flat)
def rot_to(v, target=(0, 0, -1)):
    """Rotation matrix taking unit vector v onto target."""
    v = np.asarray(v, float) / np.linalg.norm(v); t = np.asarray(target, float)
    c = float(v @ t)
    if c > 1 - 1e-9:
        return I3.copy()
    if c < -1 + 1e-9:   # opposite: rotate 180 degrees about any perpendicular axis
        a = np.cross(v, [1, 0, 0]) if abs(v[0]) < 0.9 else np.cross(v, [0, 1, 0])
        a /= np.linalg.norm(a)
        return 2 * np.outer(a, a) - I3
    a = np.cross(v, t); s = np.linalg.norm(a); a /= s
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return I3 + s * K + (1 - c) * K @ K

def face_out(m, host):
    """The outward-facing normal of a thin wall-mounted part: its thin axis, signed away from the host."""
    b = np.array(m.bounding_box()); ext = b[3:] - b[:3]
    ax = int(np.argmin(ext)); n = np.zeros(3); n[ax] = 1
    probe = lambda s: (m.translate(list(s * n * (ext[ax] + 0.1))) ^ host).volume()
    return n if probe(1) <= probe(-1) else -n

def shrink_in_plane(m, normal, d):
    b = np.array(m.bounding_box()); lo, hi = b[:3].copy(), b[3:].copy()
    for i in range(3):
        if abs(normal[i]) < 0.5:
            lo[i] += d; hi[i] -= d
    lo[np.abs(normal) > 0.5] -= 1; hi[np.abs(normal) > 0.5] += 1
    return m ^ box(*lo, *hi)

wall_pieces = U([U(list(pieces[k]["layers"].values())) for k in wall_keys]).as_original()
details = []   # (group, layer, world solid, visible normal)
for c in glass.decompose():
    n = face_out(c, body)
    details.append(("Windows & trim", "trim", shrink_in_plane(c, n, INSERT_CLEAR), n))
for c in frames.decompose():
    details.append(("Windows & trim", "trim", c, np.array([0, 1, 0])))
for c in (ledges + hood).decompose():
    details.append(("Windows & trim", "trim", c, face_out(c, body)))
taken = EMPTY
for part in H.STONE_PARTS:
    for c in clean(part - body - wall_pieces - taken).decompose():   # e.g. the side-gate pillar wins over the bump-out stone
        details.append(("Stone panels", "stone", c, face_out(c, body)))
    taken = (taken + part).as_original()
site_host = H.site_hardscape.as_original()
for c in flat_black:
    details.append(("Appliance fronts & BBQ doors", "details", c, face_out(c, site_host)))
for c in (H.solar - H.ROOF_UP).decompose():
    v, f = (np.asarray(c.to_mesh().vert_properties)[:, :3], np.asarray(c.to_mesh().tri_verts))
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    up = nrm[nrm[:, 2] > 0].sum(axis=0)
    details.append(("Solar panels", "solar", c, up / np.linalg.norm(up)))

for i, (group, layer, m, n) in enumerate(details):
    zc = (m.bounding_box()[2] + m.bounding_box()[5]) / 2
    tier = 3 if layer == "solar" else (1 if zc < EAVE1 else 2)
    piece(f"detail_{i:03d}", f"{group} #{i}", 4, {layer: m}, "Prints flat, face down; glue on.", tier=tier,
          group=group, rot=rot_to(n))

# ---------------------------------------------------------------- pins
def solid(p):
    return U(list(p["layers"].values()))

def contained(m, probe):
    return abs((m ^ probe).volume() - probe.volume()) < 1e-6 * max(1, probe.volume()) + 1e-6

def add_pins(lower, upper, z, pts, layer_lo="walls", layer_up="walls"):
    lo, up = pieces[lower], pieces[upper]
    s_lo, s_up = solid(lo), solid(up)
    placed = []
    for x, y in pts:
        seat = cyl(x, y, z - ft(1.0), ft(1.0), HOLE_R + ft(0.6))     # lower piece must be solid under the pin
        hole_zone = cyl(x, y, z, HOLE_D + ft(0.6), HOLE_R + ft(0.6))  # upper piece must be solid around the hole
        if not (contained(s_lo, seat) and contained(s_up, hole_zone)):
            print(f"  ! skipped pin {lower}->{upper} at ({x}, {y})"); continue
        pin = cyl(x, y, z - 0.01, PIN_H + 0.01, PIN_R)
        for k in lo["layers"]:     # the pin belongs to one colour only (e.g. the tower's trim band is under one)
            lo["layers"][k] = (lo["layers"][k] + pin if k == layer_lo else lo["layers"][k] - pin).as_original()
        for k in up["layers"]:
            up["layers"][k] = (up["layers"][k] - cyl(x, y, z - 0.05, HOLE_D + 0.05, HOLE_R)).as_original()
        placed.append((x, y))
    assert len(placed) >= 2, f"need 2+ pins between {lower} and {upper}"
    return placed

PINS = {
    "site->ground": add_pins("site", "ground", 0.0, [(14, 16), (45, 16), (64, 18), (80, -2), (33, -8)], layer_lo="site"),
    "ground->upper": add_pins("ground", "upper", EAVE1, [(14, 16), (45, 16), (64, 18), (80, -2), (33, -8)]),
    "upper->roof": add_pins("upper", "roof", H_UP, [(15, 16), (45, 16), (64, 18)], layer_up="roof"),
    "upper->tower_cap": add_pins("upper", "tower_cap", H_TOWER, [(30.5, -9.5), (35.5, -5.5)], layer_up="roof"),
}
# pergola: the posts (drop-in pieces, extended above PG_Z0) run up into blind sockets in the pergola top
perg = pieces["pergola"]["layers"]
for x, y in H.PERGOLA_POSTS:
    perg["roof"] = perg["roof"] - box(x - SOCKET_CLEAR, y - SOCKET_CLEAR, H.PG_Z0 - 0.05,
                                      x + 0.8 + SOCKET_CLEAR, y + 0.8 + SOCKET_CLEAR, H.PG_Z0 + SOCKET + ft(0.3))

# ---------------------------------------------------------------- print geometry
def arrays(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3], np.asarray(mesh.tri_verts, dtype=np.int64)

def oriented(p):
    """Layers in printing orientation (feet), min corner at the origin."""
    if "_oriented" not in p:
        R = p["rot"]
        mat = [[*R[0], 0], [*R[1], 0], [*R[2], 0]]
        lay = {k: m.transform(mat) for k, m in p["layers"].items()}
        b = U(list(lay.values())).bounding_box()
        p["_oriented"] = {k: m.translate([-b[0], -b[1], -b[2]]) for k, m in lay.items()}
    return p["_oriented"]

def print_solid(p):
    if "_solid" not in p or p.get("_solid_of") is not p.get("_oriented"):
        p["_solid"] = U(list(oriented(p).values())); p["_solid_of"] = p["_oriented"]
    return p["_solid"]

def bounds(p):
    """(x0, y0, z0, x1, y1, z1) in feet, printing orientation."""
    if "_bounds" not in p or p.get("_bounds_of") is not p.get("_oriented"):
        p["_bounds"] = print_solid(p).bounding_box(); p["_bounds_of"] = oriented(p) and p["_oriented"]
    return p["_bounds"]

def size_mm(p):
    b = bounds(p)
    return (b[3] - b[0]) * MM, (b[4] - b[1]) * MM, (b[5] - b[2]) * MM

def overhang_report(key, p):
    """Down-facing area that isn't on the bed. Shallow recesses and bridges show up as small numbers."""
    v, f = arrays(print_solid(p))
    v = v * MM
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    zc = (a[:, 2] + b[:, 2] + c[:, 2]) / 3
    down = (nz < -0.85) & (zc > 0.05)   # steeper than ~30 deg from horizontal, off the bed
    return area[down].sum()

# ---------------------------------------------------------------- layout on A2L plates
GAP = 6.0
PRIME_TOWER = {i: (280, 15) for i in range(1, 6)}   # front-right corner
KEEPOUT = (268.0, 92.0)   # x >= 268 and y <= 92 mm stay clear for the prime tower and its purge
PLATE_NAMES = {1: "1 - Site base", 2: "2 - Ground floor, perimeter walls, umbrella",
               3: "3 - Second floor", 4: "4 - Glue-on details (windows, frames, stone, solar, appliances)",
               5: "5 - Black: roofs, pergola top, furniture, gates, posts"}
LAYOUT = {i: [k for k, p in pieces.items() if p["plate"] == i] for i in PLATE_NAMES}

RZ90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
for p in pieces.values():   # long side along X packs best
    w, d, _ = size_mm(p)
    if d > w + 0.5:
        p["rot"] = RZ90 @ p["rot"]; p.pop("_oriented", None)

placement = {}   # key -> (x_mm, y_mm) of the piece's min corner on its plate
for plate, keys in LAYOUT.items():
    order = sorted(keys, key=lambda k: (-size_mm(pieces[k])[1], -size_mm(pieces[k])[0]))
    y_top, x, row_d = BED[1] - GAP, GAP, 0.0
    for k in order:
        w, d, _ = size_mm(pieces[k])
        def limit(depth):
            return KEEPOUT[0] - GAP if y_top - depth < KEEPOUT[1] else BED[0] - GAP
        if x + w > limit(max(d, row_d)):
            y_top -= row_d + GAP; x, row_d = GAP, 0.0
        placement[k] = (x, y_top - d)
        assert y_top - d >= 0 and x + w <= limit(d) + 1e-6, f"plate {plate} is full at {pieces[k]['label']}"
        x += w + GAP; row_d = max(row_d, d)

def plate_origin(i, n):   # Bambu Studio lays plates out on a grid with a 1/5 plate gap
    cols = math.ceil(math.sqrt(n) - 1e-9)
    col, row = i % cols, i // cols
    return col * BED[0] * 1.2, -row * BED[1] * 1.2

# ---------------------------------------------------------------- Bambu Studio project 3MF
def project_settings():
    """A2L 0.4 + 0.12 mm High Quality + PLA Basic, resolved by Bambu Studio (bambu/resolve_profiles.py)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bambu", "A2L_project_settings.config")) as fh:
        cfg = json.load(fh)
    n = len(FILAMENTS)
    base_n = len(cfg["filament_settings_id"])
    for k, v in list(cfg.items()):      # per-filament arrays (nozzle temps, fans, ...): size them to our list
        if isinstance(v, list) and len(v) == base_n:
            cfg[k] = (v * n)[:n]
    cfg["filament_self_index"] = [str(i + 1) for i in range(n)]
    for k in ("different_settings_to_system", "inherits_group"):   # printer + process + one per filament
        cfg[k] = cfg[k][:2] + [""] * n if k == "inherits_group" else [""] * (n + 2)
    cfg["filament_colour"] = [h for _, h in FILAMENTS]
    # purge volumes (mm3): going light after dark needs the most. Bambu Studio recalculates these
    # if you press "Flushing volumes" in the GUI; these are just sane starting values.
    lum = [sum(int(h[i:i + 2], 16) * w for i, w in ((1, .299), (3, .587), (5, .114))) / 255 for _, h in FILAMENTS]
    cfg["flush_volumes_matrix"] = [str(0 if i == j else round(120 + 520 * max(0, lum[j] - lum[i]) + 80 * abs(lum[j] - lum[i])))
                                   for i in range(n) for j in range(n)]
    cfg["flush_volumes_vector"] = ["140"] * (2 * n)
    cfg["wipe_tower_x"] = [str(PRIME_TOWER[i][0]) for i in LAYOUT]
    cfg["wipe_tower_y"] = [str(PRIME_TOWER[i][1]) for i in LAYOUT]
    cfg["enable_support"] = "0"
    return json.dumps(cfg, indent=4)

def write_3mf(path):
    n_plates = len(LAYOUT)
    objs_xml, comps, build, settings_obj, plates = [], [], [], [], {p: [] for p in LAYOUT}
    mesh_id, obj_id, ident = 1, 1000, 1
    for key, p in pieces.items():
        comp_xml, parts_cfg = [], []
        for layer, m in oriented(p).items():
            v, f = arrays(m)
            v = v * MM
            verts = "".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
            tris = "".join(f'<triangle v1="{i}" v2="{j}" v3="{k}"/>' for i, j, k in f)
            objs_xml.append(f'<object id="{mesh_id}" p:UUID="{uuid.uuid4()}" type="model"><mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh></object>')
            comp_xml.append(f'<component p:path="/3D/Objects/object_1.model" objectid="{mesh_id}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>')
            parts_cfg.append(f'''    <part id="{mesh_id}" subtype="normal_part">
      <metadata key="name" value="{layer}"/>
      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>
      <metadata key="extruder" value="{LAYER_FILAMENT[layer]}"/>
    </part>''')
            mesh_id += 1
        comps.append(f'<object id="{obj_id}" p:UUID="{uuid.uuid4()}" type="model"><components>{"".join(comp_xml)}</components></object>')
        ox, oy = plate_origin(p["plate"] - 1, n_plates)
        px, py = placement[key]
        build.append(f'<item objectid="{obj_id}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 {ox + px:.4f} {oy + py:.4f} 0" printable="1"/>')
        first = LAYER_FILAMENT[next(iter(p["layers"]))]
        settings_obj.append(f'''  <object id="{obj_id}">
    <metadata key="name" value="{escape(p['label'], {'"': '&quot;'})}"/>
    <metadata key="extruder" value="{first}"/>
{chr(10).join(parts_cfg)}
  </object>''')
        plates[p["plate"]].append(f'''    <model_instance>
      <metadata key="object_id" value="{obj_id}"/>
      <metadata key="instance_id" value="0"/>
      <metadata key="identify_id" value="{ident}"/>
    </model_instance>''')
        obj_id += 1; ident += 1
    ns = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
          'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
          'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p"')
    root_model = (f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" {ns}>'
                  '<metadata name="Application">BambuStudio-02.09.02.62</metadata>'
                  '<metadata name="BambuStudio:3mfVersion">1</metadata>'
                  '<metadata name="Title">House scale model 1:120</metadata>'
                  f'<resources>{"".join(comps)}</resources><build p:UUID="{uuid.uuid4()}">{"".join(build)}</build></model>')
    sub_model = f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" {ns}><resources>{"".join(objs_xml)}</resources><build/></model>'
    plate_xml = "\n".join(f'''  <plate>
    <metadata key="plater_id" value="{i}"/>
    <metadata key="plater_name" value="{escape(PLATE_NAMES[i], {'"': '&quot;'})}"/>
    <metadata key="locked" value="false"/>
{chr(10).join(plates[i])}
  </plate>''' for i in LAYOUT)
    config = f'<?xml version="1.0" encoding="UTF-8"?>\n<config>\n{chr(10).join(settings_obj)}\n{plate_xml}\n</config>\n'
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/><Default Extension="config" ContentType="text/xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/_rels/3dmodel.model.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/Objects/object_1.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", root_model)
        z.writestr("3D/Objects/object_1.model", sub_model)
        z.writestr("Metadata/model_settings.config", config)
        z.writestr("Metadata/project_settings.config", project_settings())

# ---------------------------------------------------------------- viewer data
def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

def write_viewer(path):
    boxes = np.array([solid(p).bounding_box() for p in pieces.values()])
    bb = [*boxes[:, :3].min(axis=0), *boxes[:, 3:].max(axis=0)]
    out = dict(scale=SCALE, center=[(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2], street_y=(H.GUTTER_Y + H.STREET_Y) / 2,
               street_z=H.STREET_Z, size_mm=[round((bb[3] - bb[0]) * MM), round((bb[4] - bb[1]) * MM), round((bb[5] - bb[2]) * MM)],
               filaments=[dict(name=n, hex=h) for n, h in FILAMENTS], layer_filament=LAYER_FILAMENT,
               plates=PLATE_NAMES, pieces=[])
    for key, p in pieces.items():
        w, d, h = size_mm(p)
        layers = {}
        for layer, m in p["layers"].items():
            v, f = arrays(m)
            layers[layer] = dict(v=b64(v.astype(np.float32)), i=b64(f.astype(np.uint32)))
        out["pieces"].append(dict(key=key, label=p["label"], group=p["group"], plate=p["plate"], blurb=p["blurb"],
                                  tier=p["tier"], size_mm=[round(w), round(d), round(h, 1)], layers=layers))
    with open(path, "w") as fh:
        fh.write("// generated by build.py, do not edit\nwindow.MODEL = " + json.dumps(out, separators=(",", ":")) + ";\n")

if __name__ == "__main__":
    os.makedirs("prints", exist_ok=True)
    print(f"scale 1:{SCALE}  ({MM:.3f} mm per ft)")
    print(f"{'piece':<34}{'plate':>5}  {'size mm (w x d x h)':<22}{'overhang mm2':>13}  parts")
    groups = {}
    for key, p in pieces.items():
        if p["group"] != p["label"] and p["plate"] == 4:
            groups.setdefault(p["group"], []).append(p); continue
        w, d, h = size_mm(p)
        comps = sum(c.volume() > 1e-5 for c in solid(p).decompose())
        print(f"{p['label']:<34}{p['plate']:>5}  {w:5.0f} x {d:4.0f} x {h:4.1f}      {overhang_report(key, p):8.0f}    {comps}")
    for g, ps in groups.items():
        hs = [size_mm(p)[2] for p in ps]
        print(f"{g + f' ({len(ps)} parts)':<34}{4:>5}  max height {max(hs):.2f} mm")
    for k, v in PINS.items():
        print(f"pins {k}: {len(v)}")
    write_3mf("prints/house_A2L_1-120.3mf")
    write_viewer("model.js")
    print("wrote prints/house_A2L_1-120.3mf and model.js")
