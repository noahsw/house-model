"""Printability and consistency checks for the house model. Run: .venv/bin/pytest"""
import hashlib, json, os, re, subprocess, zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from manifold3d import Manifold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOL_EPS = 1e-4   # ft^3 (~0.001 mm^3 at 1:120): "touching" rather than "overlapping"

# Down-facing area (mm^2) off the bed that each piece may have. These are small window-head
# bridges and sub-mm trim ledges that print fine without supports. Raise one only on purpose.
OVERHANG_BUDGET = {"site": 250, "ground": 450, "upper": 400, "roof": 50, "tower_cap": 20, "pergola": 20}


def solids(m):
    return [c for c in m.decompose() if c.volume() > 1e-3]


# ---------------------------------------------------------------- pieces
def test_expected_pieces(B):
    assert set(B.pieces) == set(OVERHANG_BUDGET)


@pytest.mark.parametrize("key", list(OVERHANG_BUDGET))
def test_piece_is_one_solid(B, key):
    """A second solid means something floats (it would print as loose spaghetti)."""
    assert len(solids(B.solid(B.pieces[key]))) == 1


@pytest.mark.parametrize("key", list(OVERHANG_BUDGET))
def test_piece_overhang_within_budget(B, key):
    area = B.overhang_report(key, B.pieces[key])
    assert area <= OVERHANG_BUDGET[key], f"{key}: {area:.0f} mm2 of overhang (budget {OVERHANG_BUDGET[key]})"


@pytest.mark.parametrize("key", list(OVERHANG_BUDGET))
def test_piece_layers_are_disjoint(B, key):
    """Two colours claiming the same volume makes the slicer pick one arbitrarily."""
    layers = list(B.pieces[key]["layers"].items())
    for i, (a, ma) in enumerate(layers):
        for b, mb in layers[i + 1:]:
            assert (ma ^ mb).volume() < VOL_EPS, f"{key}: {a} and {b} overlap"


@pytest.mark.parametrize("key", list(OVERHANG_BUDGET))
def test_piece_fits_a2l(B, key):
    w, d, h = B.size_mm(B.pieces[key])
    assert w <= B.BED[0] and d <= B.BED[1] and h <= 325


# ---------------------------------------------------------------- plates
PRIME_TOWER_KEEPOUT = (60, 70)   # mm around the prime tower position (35 mm wide + purge depth + margin)


@pytest.mark.parametrize("plate", [1, 2, 3])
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


@pytest.mark.parametrize("plate", [1, 2, 3])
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
    assert len(cfg.findall("plate")) == 3
    assert len(cfg.findall("object")) == len(B.pieces)
    for part in cfg.iter("part"):
        ext = int(part.find("metadata[@key='extruder']").get("value"))
        assert 1 <= ext <= n
    assert settings["printer_settings_id"] == "Bambu Lab A2L 0.4 nozzle"
    assert len(settings["filament_colour"]) == n
    assert len(settings["flush_volumes_matrix"]) == n * n   # Bambu refuses to export G-code otherwise
    assert len(settings["wipe_tower_x"]) == len(settings["wipe_tower_y"]) == 3
    assert settings["enable_support"] == "0"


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
SKIP = re.compile(r"^(lib/|model\.js$|prints/)")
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
