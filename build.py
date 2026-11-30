"""Build the printable pieces, the A2L project 3MF, and the web viewer data.

    .venv/bin/python build.py            # writes prints/*.3mf and model.js, prints an overhang report

Geometry lives in build_house.py (feet). This script:
  1. cuts the house into pieces that each print flat-side-down with no supports,
  2. adds alignment pins (on the lower piece) and matching holes (in the upper piece),
  3. lays the pieces out on Bambu Lab A2L plates (330 x 320 mm) and writes a Bambu Studio project,
  4. writes model.js for index.html (assembled + exploded view).
"""
import base64, json, math, os, sys, uuid, zipfile
import numpy as np
from manifold3d import Manifold
import build_house as H
from build_house import box, U, EAVE1, H_UP, H_TOWER

SCALE = 120                       # 1:120 -> the whole lot is ~310 x 163 mm, one-piece base
MM = 304.8 / SCALE                # mm per model foot
BED = (330.0, 320.0)              # A2L printable area
ft = lambda mm: mm / MM           # mm -> model feet

PIN_R, PIN_H = ft(1.0), ft(2.0)   # 2 mm pins, 2 mm tall
HOLE_R, HOLE_D = ft(1.25), ft(2.5)  # 0.25 mm radial clearance, 0.5 mm deeper than the pin
KEY_CLEAR = ft(0.2)               # roof slides over the tower and chimney with this gap
SOCKET, SOCKET_CLEAR = ft(1.5), ft(0.15)

BIG = 1e3
def below(m, z):  # exact plane cuts (a box's top would land a hair off z and leave paper-thin skins)
    return m.trim_by_plane([0, 0, -1], -z)
def above(m, z):
    return m.trim_by_plane([0, 0, 1], z)
def clean(m, min_vol=1e-3):
    """Drop zero-volume slivers left where faces just touch."""
    parts = [c for c in m.decompose() if c.volume() > min_vol]
    return U(parts) if parts else EMPTY
cyl = lambda x, y, z0, h, r: Manifold.cylinder(h, r, r, 32).translate([x, y, z0])
EMPTY = Manifold()

# ---------------------------------------------------------------- pieces
# Filaments: one project list; each plate uses at most 4 (AMS Lite). Swap spools between plates.
FILAMENTS = [  # (name, hex)
    ("White (stucco, walls, hardscape)", "#F2F0EB"),
    ("Black (roofs, furniture, gates)", "#1E1F22"),
    ("Green (turf)", "#5C8A45"),
    ("Blue (water)", "#3F97CF"),
    ("Tan (stacked stone)", "#9A7B5B"),
    ("Dark brown (window trim, glass)", "#3A2F2B"),
    ("Navy (solar panels)", "#1E2B48"),
]
LAYER_FILAMENT = {"walls": 1, "site": 1, "details": 2, "roof": 2, "turf": 3, "water": 4,
                  "stone": 5, "trim": 6, "solar": 7}

body, trim, stone = H.body, H.house_trim, H.house_stone

pieces = {}
def piece(key, label, plate, layers, blurb):
    pieces[key] = dict(label=label, plate=plate, blurb=blurb,
                       layers={k: c for k, c in ((k, clean(v)) for k, v in layers.items()) if not c.is_empty()})

piece("site", "Site base", 1, dict(H.SITE_LAYERS),
      "Yard, pool, walls, furniture and pergola posts. Everything else glues on top.")
piece("ground", "Ground floor", 2, {
    "walls": below(body - trim - stone, EAVE1),
    "trim": below(trim, EAVE1),
    "stone": below(stone, EAVE1),
}, "House walls up to the gutter line (7.1 ft). Sits on the site base.")
piece("upper", "Second floor + low roofs", 3, {
    "walls": above(body - H.ROOF_LOW - trim - stone, EAVE1),
    "roof": H.ROOF_LOW,
    "trim": above(trim - H.ROOF_LOW, EAVE1),
    "stone": above(stone - H.ROOF_LOW, EAVE1),
}, "Second floor, stair tower, chimney, balcony, and the gutter-line roofs (garage, kitchen, lean-tos), which print flat on the bed.")
tower_key = box(27.2 - KEY_CLEAR, -13 - KEY_CLEAR, H_UP - 1, 39 + KEY_CLEAR, -2 + KEY_CLEAR, BIG)
chimney_key = box(4.5 - KEY_CLEAR, 0.5 - KEY_CLEAR, H_UP - 1, 8.0 + KEY_CLEAR, 4.5 + KEY_CLEAR, BIG)
piece("roof", "Main roof", 3, {
    "roof": H.ROOF_UP - H.solar - tower_key - chimney_key,
    "solar": H.solar - tower_key - chimney_key,
}, "All the upper hips in one piece. It drops over the tower and chimney, which line it up.")
piece("tower_cap", "Tower cap", 1, {"roof": H.ROOF_TOWER}, "Hip roof on top of the stair tower.")
piece("pergola", "Pergola top", 1, {"roof": H.pergola_top}, "Solid pergola roof. Sockets underneath fit over the two posts.")

# ---------------------------------------------------------------- pins
def solid(m):
    return U(list(m["layers"].values()))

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
            lo["layers"][k] = lo["layers"][k] + pin if k == layer_lo else lo["layers"][k] - pin
        for k in up["layers"]:
            up["layers"][k] = up["layers"][k] - cyl(x, y, z - 0.05, HOLE_D + 0.05, HOLE_R)
        placed.append((x, y))
    assert len(placed) >= 2, f"need 2+ pins between {lower} and {upper}"
    return placed

PINS = {
    "site->ground": add_pins("site", "ground", 0.0, [(14, 16), (45, 16), (64, 18), (80, -2), (33, -8)], layer_lo="site"),
    "ground->upper": add_pins("ground", "upper", EAVE1, [(14, 16), (45, 16), (64, 18), (80, -2), (33, -8)]),
    "upper->roof": add_pins("upper", "roof", H_UP, [(15, 16), (45, 16), (64, 18)], layer_up="roof"),
    "upper->tower_cap": add_pins("upper", "tower_cap", H_TOWER, [(30.5, -9.5), (35.5, -5.5)], layer_up="roof"),
}
# pergola: posts run up into blind sockets in the pergola top
site, perg = pieces["site"]["layers"], pieces["pergola"]["layers"]
for x, y in H.PERGOLA_POSTS:
    site["details"] = site["details"] + box(x, y, H.PG_Z0 - 0.01, x + 0.8, y + 0.8, H.PG_Z0 + SOCKET)
    perg["roof"] = perg["roof"] - box(x - SOCKET_CLEAR, y - SOCKET_CLEAR, H.PG_Z0 - 0.05,
                                      x + 0.8 + SOCKET_CLEAR, y + 0.8 + SOCKET_CLEAR, H.PG_Z0 + SOCKET + ft(0.3))

# ---------------------------------------------------------------- mesh helpers
def arrays(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3], np.asarray(mesh.tri_verts, dtype=np.int64)

def bounds(p):
    return solid(p).bounding_box()   # (x0, y0, z0, x1, y1, z1) in feet

def overhang_report(key, p):
    """Down-facing area that isn't on the bed. Shallow recesses and bridges show up as small numbers."""
    v, f = arrays(solid(p))
    v = (v - v.min(axis=0)) * MM
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    zc = (a[:, 2] + b[:, 2] + c[:, 2]) / 3
    down = (nz < -0.85) & (zc > 0.05)   # steeper than ~30 deg from horizontal, off the bed
    # widest unsupported span: largest down-facing face measured on its short side
    return area[down].sum()

# ---------------------------------------------------------------- layout on A2L plates
GAP = 6.0
def size_mm(p):
    b = bounds(p)
    return (b[3] - b[0]) * MM, (b[4] - b[1]) * MM, (b[5] - b[2]) * MM

LAYOUT = {   # plate -> rows from the back of the bed; the front-right is left free for the prime tower
    1: [["site"], ["pergola", "tower_cap"]],
    2: [["ground"]],
    3: [["upper"], ["roof"]],
}
PLATE_NAMES = {1: "1 - Site base, pergola top, tower cap", 2: "2 - Ground floor", 3: "3 - Second floor + main roof"}
placement = {}   # key -> (x_mm, y_mm) of the piece's min corner on its plate
for plate, rows in LAYOUT.items():
    y_top = BED[1] - GAP
    for row in rows:
        depth = max(size_mm(pieces[k])[1] for k in row)
        x = GAP
        for k in row:
            w, d, _ = size_mm(pieces[k])
            placement[k] = (x, y_top - d)
            x += w + GAP
        assert x - GAP <= BED[0] - GAP + 1e-6, f"plate {plate} row too wide"
        y_top -= depth + GAP
    assert y_top >= 0, f"plate {plate} too deep"

def plate_origin(i, n):   # Bambu Studio lays plates out on a grid with a 1/5 plate gap
    cols = math.ceil(math.sqrt(n) - 1e-9)
    col, row = i % cols, i // cols
    return col * BED[0] * 1.2, -row * BED[1] * 1.2

# ---------------------------------------------------------------- Bambu Studio project 3MF
PRIME_TOWER = {1: (280, 15), 2: (280, 15), 3: (280, 15)}   # front-right corner, clear of the pieces

def project_settings():
    """A2L 0.4 + 0.12 mm High Quality + PLA Basic, resolved by Bambu Studio (bambu/resolve_profiles.py)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bambu", "A2L_project_settings.config")) as fh:
        cfg = json.load(fh)
    n = len(FILAMENTS)
    for k, v in list(cfg.items()):      # per-filament arrays: size them to our filament list
        if isinstance(v, list) and len(v) == len(cfg["filament_settings_id"]) and k.startswith("filament"):
            cfg[k] = (v * n)[:n]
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
        b = bounds(p)
        comp_xml, parts_cfg = [], []
        for part_i, (layer, m) in enumerate(p["layers"].items(), start=1):
            v, f = arrays(m)
            v = (v - np.array(b[:3])) * MM         # piece-local mm, min corner at the origin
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
    <metadata key="name" value="{p['label']}"/>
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
    <metadata key="plater_name" value="{PLATE_NAMES[i]}"/>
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
    bb = U([solid(p) for p in pieces.values()]).bounding_box()
    order = {"site": 0, "ground": 1, "pergola": 1, "upper": 2, "roof": 3, "tower_cap": 4}
    out = dict(scale=SCALE, center=[(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2],
               size_mm=[round((bb[3] - bb[0]) * MM), round((bb[4] - bb[1]) * MM), round((bb[5] - bb[2]) * MM)],
               filaments=[dict(name=n, hex=h) for n, h in FILAMENTS], layer_filament=LAYER_FILAMENT,
               plates=PLATE_NAMES, pieces=[])
    for key, p in pieces.items():
        w, d, h = size_mm(p)
        layers = {}
        for layer, m in p["layers"].items():
            v, f = arrays(m)
            layers[layer] = dict(v=b64(v.astype(np.float32)), i=b64(f.astype(np.uint32)))
        out["pieces"].append(dict(key=key, label=p["label"], plate=p["plate"], blurb=p["blurb"], tier=order[key],
                                  size_mm=[round(w), round(d), round(h)], layers=layers))
    with open(path, "w") as fh:
        fh.write("// generated by build.py, do not edit\nwindow.MODEL = " + json.dumps(out, separators=(",", ":")) + ";\n")

if __name__ == "__main__":
    os.makedirs("prints", exist_ok=True)
    print(f"scale 1:{SCALE}  ({MM:.3f} mm per ft)")
    print(f"{'piece':<26}{'plate':>5}  {'size mm (w x d x h)':<22}{'overhang mm2':>13}  parts")
    for key, p in pieces.items():
        w, d, h = size_mm(p)
        comps = sum(c.volume() > 1e-3 for c in solid(p).decompose())
        print(f"{p['label']:<26}{p['plate']:>5}  {w:5.0f} x {d:4.0f} x {h:4.0f}       {overhang_report(key, p):8.0f}    {comps}")
    for k, v in PINS.items():
        print(f"pins {k}: {len(v)}")
    write_3mf("prints/house_A2L_1-120.3mf")
    write_viewer("model.js")
    print("wrote prints/house_A2L_1-120.3mf and model.js")
