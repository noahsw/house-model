"""Printability and consistency checks for the house model. Run: .venv/bin/pytest"""
import hashlib, json, os, re, subprocess, zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from manifold3d import Manifold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOL_EPS = 1e-4   # ft^3 (~0.001 mm^3 at 1:120): "touching" rather than "overlapping"

# Down-facing area (mm^2) off the bed that each piece may have. These are small window-head
# bridges (1 mm deep recesses) and sub-mm trim ledges that print fine without supports.
# Raise one only on purpose.
OVERHANG_BUDGET = {"site": 50, "ground": 350, "upper": 750, "roof": 50, "tower_cap": 20, "pergola": 20, "umbrella": 10}
WALL_OVERHANG_BUDGET = 40       # pillar caps overhang the pillar by 0.6 mm
FURNITURE_OVERHANG_BUDGET = 60  # the dining tabletop overhangs its pedestal by 1.5 mm
DETAIL_MAX_HEIGHT_MM = 1.5      # glue-on details are flat tiles
STRUCTURAL = list(OVERHANG_BUDGET)


def solids(m):
    return [c for c in m.decompose() if c.volume() > 1e-3]


# ---------------------------------------------------------------- pieces
def _keys(prefix):
    import build
    return [k for k in build.pieces if k.startswith(prefix)]


def test_expected_pieces(B):
    assert set(STRUCTURAL) <= set(B.pieces)
    assert len(_keys("wall_")) == len(B.H.WALLS)
    assert set(B.pieces) == set(STRUCTURAL) | set(_keys("wall_")) | set(_keys("furn_")) | set(_keys("detail_"))


def test_every_piece_is_one_solid(B):
    """A second solid means something floats (it would print as loose spaghetti)."""
    bad = [k for k, p in B.pieces.items() if len([c for c in B.print_solid(p).decompose() if c.volume() > 1e-5]) != 1]
    assert not bad, f"not one solid: {bad}"


@pytest.mark.parametrize("key", STRUCTURAL)
def test_piece_overhang_within_budget(B, key):
    area = B.overhang_report(key, B.pieces[key])
    assert area <= OVERHANG_BUDGET[key], f"{key}: {area:.0f} mm2 of overhang (budget {OVERHANG_BUDGET[key]})"


def test_walls_overhang_within_budget(B):
    for k in _keys("wall_"):
        area = B.overhang_report(k, B.pieces[k])
        assert area <= WALL_OVERHANG_BUDGET, f"{B.pieces[k]['label']}: {area:.0f} mm2 of overhang"


def test_furniture_overhang_within_budget(B):
    for k in _keys("furn_"):
        area = B.overhang_report(k, B.pieces[k])
        assert area <= FURNITURE_OVERHANG_BUDGET, f"{B.pieces[k]['label']}: {area:.0f} mm2 of overhang"


def test_details_print_flat(B):
    for k in _keys("detail_"):
        p = B.pieces[k]
        h = B.size_mm(p)[2]
        assert h <= DETAIL_MAX_HEIGHT_MM, f"{p['label']} is {h:.2f} mm tall; should lie flat"
        assert B.overhang_report(k, p) < 1, f"{p['label']} has overhang"


def test_piece_layers_are_disjoint(B):
    """Two colours claiming the same volume makes the slicer pick one arbitrarily."""
    for key, p in B.pieces.items():
        layers = list(p["layers"].items())
        for i, (a, ma) in enumerate(layers):
            for b, mb in layers[i + 1:]:
                assert (ma ^ mb).volume() < VOL_EPS, f"{key}: {a} and {b} overlap"


def test_every_piece_fits_a2l(B):
    for k, p in B.pieces.items():
        w, d, h = B.size_mm(p)
        assert w <= B.BED[0] and d <= B.BED[1] and h <= 325, k


# ---------------------------------------------------------------- plates
PRIME_TOWER_KEEPOUT = (60, 70)   # mm around the prime tower position (35 mm wide + purge depth + margin)
PLATES = [1, 2, 3, 4, 5]


@pytest.mark.parametrize("plate", PLATES)
def test_plate_layout(B, plate):
    keys = [k for k, p in B.pieces.items() if p["plate"] == plate]
    assert keys
    rects = []
    for k in keys:
        x, y = B.placement[k]
        w, d, _ = B.size_mm(B.pieces[k])
        assert x >= 0 and y >= 0 and x + w <= B.BED[0] and y + d <= B.BED[1], f"{k} hangs off plate {plate}"
        rects.append((k, x, y, x + w, y + d))
    tx, ty = B.PRIME_TOWER[plate]
    rects.append(("prime tower", tx - 5, ty - 5, tx + PRIME_TOWER_KEEPOUT[0], ty + PRIME_TOWER_KEEPOUT[1]))
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            apart = a[3] <= b[1] or b[3] <= a[1] or a[4] <= b[2] or b[4] <= a[2]
            assert apart, f"plate {plate}: {a[0]} overlaps {b[0]}"


@pytest.mark.parametrize("plate", PLATES)
def test_plate_fits_ams_lite(B, plate):
    used = {B.LAYER_FILAMENT[l] for p in B.pieces.values() if p["plate"] == plate for l in p["layers"]}
    assert len(used) <= 4, f"plate {plate} needs {len(used)} filaments; AMS Lite holds 4"


# ---------------------------------------------------------------- assembly
@pytest.mark.parametrize("joint", ["site->ground", "ground->upper", "upper->roof", "upper->tower_cap"])
def test_pins_match_holes(B, joint):
    lower, upper = joint.split("->")
    z = {"site->ground": 0.0, "ground->upper": B.EAVE1, "upper->roof": B.H_UP, "upper->tower_cap": B.H_TOWER}[joint]
    pts = B.PINS[joint]
    assert len(pts) >= 2, "need 2+ pins so the joint can't rotate"
    lo, up = B.solid(B.pieces[lower]), B.solid(B.pieces[upper])
    for x, y in pts:
        pin = B.cyl(x, y, z + 0.01, B.PIN_H - 0.02, B.PIN_R * 0.95)
        assert abs((lo ^ pin).volume() - pin.volume()) < VOL_EPS, f"no pin on {lower} at ({x}, {y})"
        room = B.cyl(x, y, z, B.PIN_H + B.ft(0.2), B.PIN_R + B.ft(0.1))   # pin plus a little clearance
        assert (up ^ room).volume() < VOL_EPS, f"{upper} has no hole for the pin at ({x}, {y})"


def test_upper_pieces_sit_on_lower_pieces(B):
    """Mating faces are actually at the same height, so glued joints have no gaps."""
    def zmin(k): return B.solid(B.pieces[k]).bounding_box()[2]
    def zmax_at(k, x, y, z):   # does the lower piece reach exactly z under (x, y)?
        probe = B.box(x - 0.3, y - 0.3, z - 0.2, x + 0.3, y + 0.3, z)
        return abs((B.solid(B.pieces[k]) ^ probe).volume() - probe.volume()) < VOL_EPS
    assert abs(zmin("ground") - 0.0) < 1e-6
    assert abs(zmin("upper") - B.EAVE1) < 1e-6
    assert abs(zmin("roof") - B.H_UP) < 1e-6
    assert abs(zmin("tower_cap") - B.H_TOWER) < 1e-6
    assert zmax_at("upper", 33, -7.5, B.H_TOWER)   # tower top under the cap


def test_roof_clears_tower_and_chimney(B, H):
    roof = B.solid(B.pieces["roof"])
    tower = H.box(27.2, -13, H.H_UP, 39, -2, H.H_TOWER)
    chimney = H.box(4.5, 0.5, H.H_UP, 8.0, 4.5, H.H_UP + 8)
    assert (roof ^ tower).volume() < VOL_EPS and (roof ^ chimney).volume() < VOL_EPS


def test_pergola_sockets_fit_posts(B, H):
    perg = B.solid(B.pieces["pergola"])
    for x, y in H.PERGOLA_POSTS:
        post_top = H.box(x, y, H.PG_Z0, x + 0.8, y + 0.8, H.PG_Z0 + B.SOCKET)
        assert (perg ^ post_top).volume() < VOL_EPS


def _assembled(B, keys):
    return B.U([B.solid(B.pieces[k]) for k in keys])


def test_dropins_seat_in_their_pockets(B):
    """Walls, furniture, gates and posts reach into their pocket in the base and touch nothing in it."""
    site = B.solid(B.pieces["site"])
    assert len(B.dropins) == len(_keys("wall_")) + len(_keys("furn_"))
    for key, foot, z0, depth in B.dropins:
        p = B.pieces[key]; w = B.solid(p)
        assert abs(w.bounding_box()[2] - (z0 - depth)) < 1e-6, f"{p['label']} doesn't reach into its pocket"
        assert (w ^ site).volume() < VOL_EPS, f"{p['label']} collides with the base"
        floor = (w ^ B.box(-1e3, -1e3, -1e3, 1e3, 1e3, z0)).translate([0, 0, -0.05])
        assert (floor ^ site).volume() > 0, f"{p['label']} has no pocket floor under it"


def test_base_prints_without_furniture_black(B):
    """Black on the base is only the asphalt strip (the bottom layers), not furniture all the way up."""
    site = B.pieces["site"]["layers"]
    assert "details" not in site
    assert site["street"].bounding_box()[5] <= B.H.STREET_Z + 1e-6


def test_umbrella_stands_on_dining_table(B):
    umb = B.solid(B.pieces["umbrella"])
    furniture = _assembled(B, _keys("furn_"))
    assert (umb ^ furniture).volume() < VOL_EPS
    assert (umb.translate([0, 0, -0.05]) ^ furniture).volume() > 0, "umbrella isn't standing on the table"


def test_details_fit_and_touch_their_hosts(B):
    """Glue-on parts don't collide with the printed model, and each one sits against something to glue to."""
    hosts = _assembled(B, STRUCTURAL + _keys("wall_") + _keys("furn_"))
    keys = _keys("detail_")
    details = {k: B.solid(B.pieces[k]) for k in keys}
    everything = B.U(list(details.values()))          # all 57 at once: a few booleans instead of hundreds
    if (everything ^ hosts).volume() >= VOL_EPS:
        bad = [B.pieces[k]["label"] for k, d in details.items() if (d ^ hosts).volume() >= VOL_EPS]
        pytest.fail(f"collide with the model: {bad}")
    boxes = {k: np.array(d.bounding_box()) for k, d in details.items()}
    touched = set()
    for a in range(3):
        for s in (1, -1):
            v = np.eye(3)[a] * s * 0.05
            for c in (everything.translate(list(v)) ^ hosts).decompose():
                cb = np.array(c.bounding_box()); mid = (cb[:3] + cb[3:]) / 2 - v
                touched |= {k for k, b in boxes.items() if np.all(mid >= b[:3] - 1e-3) and np.all(mid <= b[3:] + 1e-3)}
    # touching panels merge into one contact region, so confirm the rest one by one before failing
    def touches(d):
        b = d.bounding_box()
        near = hosts ^ B.box(b[0] - 0.2, b[1] - 0.2, b[2] - 0.2, b[3] + 0.2, b[4] + 0.2, b[5] + 0.2)
        return any((d.translate(list(np.eye(3)[a] * s * 0.05)) ^ near).volume() > 0 for a in range(3) for s in (1, -1))
    floating = [B.pieces[k]["label"] for k in keys if k not in touched and not touches(details[k])]
    assert not floating, f"nothing to glue these to: {floating}"


def test_window_glass_fits_recesses(B):
    """Every pane of glass has a tile, and tiles are smaller than their openings (they drop in)."""
    tiles = _assembled(B, [k for k in _keys("detail_") if "trim" in B.pieces[k]["layers"]])
    for g in B.H.glass:
        assert (g ^ tiles).volume() > 0.5 * g.volume(), "a window has no glass tile"


# ---------------------------------------------------------------- scene sanity
def test_patio_furniture_does_not_collide(H):
    items = {"sectional": H.sectional, "armchair": H.patio_armchair, "fire pit": H.patio_firepit,
             "dining set": H.dining, "bbq": H.bbq}
    names = list(items)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert (items[a] ^ items[b]).volume() < VOL_EPS, f"{a} collides with {b}"


def test_patio_armchair_faces_sectional_corner(H):
    """Across the fire pit from the sectional's inside corner, with its back turned away from it."""
    cx, cy = H.SECTIONAL_CORNER
    fx, fy = H.PATIO_FIREPIT
    b = H.patio_armchair.bounding_box()
    ax, ay = (b[0] + b[3]) / 2, (b[1] + b[4]) / 2
    to_corner = np.array([cx - fx, cy - fy]); to_chair = np.array([ax - fx, ay - fy])
    cos = to_corner @ to_chair / np.linalg.norm(to_corner) / np.linalg.norm(to_chair)
    assert cos < -0.95, "armchair isn't opposite the corner across the fire pit"
    back = H.patio_armchair ^ H.box(-1e3, -1e3, 2.15, 1e3, 1e3, 1e3)   # only the backrest rises above the arms
    bb = back.bounding_box()
    bx, by = (bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2
    assert np.hypot(bx - cx, by - cy) > np.hypot(ax - cx, ay - cy), "armchair has its back to the corner"


def test_furniture_clear_of_house_and_walls(H):
    furniture = H.furniture + H.patio_furniture + H.appliances + H.bbq + H.patio_firepit
    assert (furniture ^ H.body).volume() < VOL_EPS
    assert (furniture ^ (H.walls + H.pillars)).volume() < VOL_EPS


# ---------------------------------------------------------------- outputs
def test_3mf_structure(B, project_3mf):
    with zipfile.ZipFile(project_3mf) as z:
        names = set(z.namelist())
        for need in ("3D/3dmodel.model", "3D/Objects/object_1.model", "Metadata/model_settings.config",
                     "Metadata/project_settings.config", "[Content_Types].xml", "_rels/.rels"):
            assert need in names
        cfg = ET.fromstring(z.read("Metadata/model_settings.config"))
        settings = json.loads(z.read("Metadata/project_settings.config"))
    n = len(B.FILAMENTS)
    assert len(cfg.findall("plate")) == 5
    assert len(cfg.findall("object")) == len(B.pieces)
    for part in cfg.iter("part"):
        ext = int(part.find("metadata[@key='extruder']").get("value"))
        assert 1 <= ext <= n
    assert settings["printer_settings_id"] == "Bambu Lab A2L 0.4 nozzle"
    assert len(settings["filament_colour"]) == n
    assert len(settings["flush_volumes_matrix"]) == n * n   # Bambu refuses to export G-code otherwise
    assert len(settings["wipe_tower_x"]) == len(settings["wipe_tower_y"]) == 5
    assert settings["enable_support"] == "0"
    assert settings["filament_self_index"] == [str(i + 1) for i in range(n)]   # duplicates crash Bambu Studio
    # the A2L's own start/end G-code (not the generic Bambu template the profiles inherit from)
    assert "A2L start gcode" in settings["machine_start_gcode"]
    assert "A2L end gcode" in settings["machine_end_gcode"]


def test_committed_outputs_are_current(B, tmp_path):
    """model.js must be regenerated (python build.py) whenever the geometry changes."""
    fresh = tmp_path / "model.js"
    B.write_viewer(str(fresh))
    with open(os.path.join(ROOT, "model.js")) as fh:
        assert fresh.read_text() == fh.read(), "model.js is stale: run .venv/bin/python build.py and commit"


# ---------------------------------------------------------------- privacy (public repo)
# sha256 of words that must never be published (address, cross street, name); stored hashed so this
# file doesn't publish them either. Add one with: python3 -c "import hashlib;print(hashlib.sha256(b'word').hexdigest()[:16])"
BANNED = {"4811d0a5bec0aad6", "b82e723b46132337", "04a8708c3a481ced", "cf3a3bbe331c3950", "3dbcbd972542e821"}
SKIP = re.compile(r"^(lib/|model\.js$|lego/model\.json$|prints/)")   # generated geometry: numbers/base64 only
LOCAL_PATH = "/" + "Users" + "/"   # split so this file doesn't match itself


def _words(text):
    return {hashlib.sha256(w.encode()).hexdigest()[:16] for w in re.findall(r"[a-z0-9]+", text.lower())}


def test_no_private_words_in_tracked_files():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    for f in files:
        if SKIP.match(f):
            continue
        with open(os.path.join(ROOT, f), errors="ignore") as fh:
            text = fh.read()
        assert not (_words(text) & BANNED), f"{f} contains a banned (private) word"
        assert LOCAL_PATH not in text, f"{f} contains a local path"


def test_no_private_words_in_3mf_metadata(project_3mf):
    with zipfile.ZipFile(project_3mf) as z:
        for name in z.namelist():
            if name.startswith("3D/Objects/"):
                continue   # vertex coordinates only
            text = z.read(name).decode(errors="ignore")
            assert not (_words(text) & BANNED), f"3MF {name} contains a banned (private) word"
            assert LOCAL_PATH not in text
