"""Checks for the LEGO version (lego/): committed outputs are current and the layout is buildable."""
import contextlib, io, json, os, sys
from collections import Counter
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEGO = os.path.join(ROOT, "lego")


@pytest.fixture(scope="session")
def L():
    """lego/legoize.py, imported once (it lays out every part at import, ~3 s)."""
    sys.path.insert(0, LEGO)
    with contextlib.redirect_stdout(io.StringIO()):
        import legoize
    return legoize


def _read(name):
    with open(os.path.join(LEGO, name)) as fh:
        return fh.read()


def test_lego_outputs_are_current(L):
    """house.ldr, partslist.csv and wantedlist.xml must be regenerated when the geometry changes."""
    assert L.ldr_text() == _read("house.ldr"), "lego/house.ldr is stale: run .venv/bin/python lego/legoize.py"
    assert L.partslist_text() == _read("partslist.csv"), "lego/partslist.csv is stale: run lego/legoize.py"
    assert L.wantedlist_text() == _read("wantedlist.xml"), "lego/wantedlist.xml is stale: run lego/legoize.py"


def test_every_part_connects_to_the_baseplates(L):
    """Through studs, part by part, all the way down. A part that connects to nothing falls off."""
    assert not L.floating, f"{len(L.floating)} parts don't connect: {[(p[0], p[1], p[6]) for p in L.floating[:10]]}"


def test_no_two_parts_share_a_cell(L):
    occ = Counter()
    for pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind in L.placed:
        if pid in ("48092", "27507"):
            continue   # curved corner pieces only fill the arc inside their 4 x 4 footprint
        for a in range(i, i + w):
            for b in range(j, j + d):
                for z in range(k, k + h):
                    occ[(a, b, z)] += 1
    clash = [c for c, n in occ.items() if n > 1]
    assert not clash, f"{len(clash)} cells hold two parts, e.g. {clash[:5]}"


def test_parts_fit_the_baseplates(L):
    for pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind in L.placed:
        assert 0 <= i and i + w <= 64 and 0 <= j and j + d <= 32, f"{pid} at {(i, j)} hangs off the baseplates"


def test_parts_list_matches_the_model(L):
    ldr = [line.split() for line in _read("house.ldr").splitlines() if line.startswith("1 ")]
    rows = [r.split(",") for r in _read("partslist.csv").splitlines()[1:]]
    assert sum(int(r[-1]) for r in rows) == len(ldr) == len(L.placed)
    assert all(t[-1][:-4] in L.NAMES for t in ldr), "unknown part in house.ldr"


def test_viewer_data_matches_the_model(L):
    """lego/model.json (from lego/build_viewer.py) must hold the same parts as house.ldr."""
    data = json.loads(_read("model.json"))
    assert data["total"] == len(L.placed), "lego/model.json is stale: run .venv/bin/python lego/build_viewer.py"
    drawn = Counter({k: len(v) for k, v in data["inst"].items()})
    expected = Counter(f"{p[0]}|{p[1]}" for p in L.placed if p[0] != "3811")
    assert drawn == expected, "lego/model.json is stale: run .venv/bin/python lego/build_viewer.py"


def test_viewer_has_a_colour_for_every_part(L):
    """The 3D viewer builds a material per colour from model.json; a part whose colour isn't in that table stops
    the whole page loading ("The 3D model couldn't load")."""
    data = json.loads(_read("model.json"))
    used = {k.split("|")[1] for k in data["inst"]}
    assert used <= set(data["colors"]), f"model.json has parts in colours it has no material for: {sorted(used - set(data['colors']))}"


def test_every_build_step_is_connected(L):
    """At every STEP in house.ldr (and position of the viewer slider), no placed part floats in mid-air.
    Parts connect stud to stud, except wheels and tyres, which hang on a plate's wheel pins (L.pin_links)."""
    def cells_of(p):
        if p[0] in ("48092", "27507"):
            return L.arc_cells(p[8], p[9], p[10], p[11], p[5])
        return [(a, b) for a in range(p[8], p[8] + p[10]) for b in range(p[9], p[9] + p[11])]

    for s in sorted(set(L.part_steps)):
        idx = [n for n, st in enumerate(L.part_steps) if st <= s]
        occ = {(a, b, L.placed[n][6]): pos for pos, n in enumerate(idx) for a, b in cells_of(L.placed[n])}
        par = list(range(len(idx)))
        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for pos, n in enumerate(idx):
            p = L.placed[n]
            if p[12] in ("tile", "slope", "hinge"):
                continue
            for a, b in cells_of(p):
                m = occ.get((a, b, p[6] + p[7]))
                if m is not None:
                    par[find(m)] = find(pos)
        where = {n: pos for pos, n in enumerate(idx)}
        for a, b in L.pin_links:           # wheels and tyres hang on wheel pins, placed with their holder
            assert L.part_steps[a] == L.part_steps[b], "a wheel is placed at another step than its wheel-pin plate"
            if a in where and b in where:
                par[find(where[a])] = find(where[b])
        for a, b in L.hinge_pairs:         # a hinge top plate turns on its base: the only joint between sections
            if a in where and b in where:
                par[find(where[a])] = find(where[b])
        roots = {find(pos) for pos, n in enumerate(idx) if L.placed[n][12] == "base"}
        floating = [L.placed[idx[pos]][0] for pos in range(len(idx)) if find(pos) not in roots]
        assert not floating, f"step {s} places {len(floating)} mid-air parts: {floating[:5]}"


def test_sections_lift_apart(L):
    """The ground floor, the upstairs and the roof never clutch each other through studs: every top that another
    section rests on is tiled, so the roof and the upstairs can swing open on their hinges."""
    assert not L.seam_contacts, f"{len(L.seam_contacts)} stud joints between sections, e.g. " + \
        str([(L.placed[a][0], L.placed[a][8:10], L.placed[a][6]) for a, b in L.seam_contacts[:5]])
    assert len(L.hinge_pairs) == 32
    for top, base in L.hinge_pairs:
        assert L.place_mods[top] == L.place_mods[base] + 1, "a hinge must join a section to the one under it"


WALLISH = ["white", "nougat", "dkbrown", "tblack", "tclear"]   # house walls and glass


def test_no_hidden_slots_in_the_house(L):
    """Hollowing the house must not leave a 1-stud-wide corridor: an empty run of 3 or more studs, under a roof or
    floor, with wall on both sides. Real rooms are wider than a stud, so a slot like that is always a leftover of
    the conversion (like the strip by the outdoor kitchen, or the notch beside the chimney)."""
    import numpy as np
    g = L.grid
    house = L.HOUSE2D | L.UPPER2D
    solid, empty = np.isin(g, WALLISH), g == ""
    covered = np.zeros(g.shape, bool)              # something above in the same column
    for k in range(g.shape[2] - 2, -1, -1):
        covered[:, :, k] = covered[:, :, k + 1] | (g[:, :, k + 1] != "")
    found = []
    for k in range(2, L.ROOF_K):
        for i in range(1, L.NX - 1):
            for j in range(1, L.NY - 1):
                if not (empty[i, j, k] and covered[i, j, k] and house[i, j]):
                    continue
                for di, dj in ((0, 1), (1, 0)):     # a run along j has walls at i - 1 and i + 1, and vice versa
                    walled = lambda p, q: (solid[p - dj, q - di, k] and solid[p + dj, q + di, k])
                    if not walled(i, j):
                        continue
                    if empty[i - di, j - dj, k] and walled(i - di, j - dj):
                        continue                        # count each run once, from its first stud
                    n = 0
                    while empty[i + n * di, j + n * dj, k] and walled(i + n * di, j + n * dj):
                        n += 1
                    if n >= 3:
                        found.append((i, j, k, n, "along j" if dj else "along i"))
    assert not found, f"{len(found)} hidden 1-stud slots (i, j, layer, length): {found[:8]}"


def test_no_holes_through_walls(L):
    """No small hole punched through a 1-stud wall: up to 4 empty layers in a wall column, with wall below, above
    and on both sides along the wall, and open air on both faces. Windows are glass and doors reach the floor."""
    import numpy as np
    g = L.grid
    solid, empty = np.isin(g, WALLISH), g == ""
    found = []
    for i in range(1, L.NX - 1):
        for j in range(1, L.NY - 1):
            k = 2
            while k < L.ROOF_K:
                if not (empty[i, j, k] and solid[i, j, k - 1]):
                    k += 1
                    continue
                top = k
                while top < g.shape[2] - 1 and empty[i, j, top]:
                    top += 1
                if solid[i, j, top] and top - k <= 4:
                    for along, across in ((((i - 1, j), (i + 1, j)), ((i, j - 1), (i, j + 1))),
                                          (((i, j - 1), (i, j + 1)), ((i - 1, j), (i + 1, j)))):
                        if all(solid[p[0], p[1], q] for p in along for q in range(k, top)) and \
                           all(empty[p[0], p[1], q] for p in across for q in range(k, top)):
                            found.append((i, j, k, top - k))
                k = top
    assert not found, f"{len(found)} holes through walls (i, j, layer, height): {found[:8]}"


def test_hinged_sections_swing_clear(L):
    """The roof swings 90 degrees and the upstairs (with the roof closed or open) swings to its stop without running
    into anything, and each stops there: a couple of degrees further, its stop lands on the wall or pads below."""
    up, roof = L.OPEN_DEG[1], L.OPEN_DEG[2]
    for a in range(0, roof + 1, 5):
        assert not L.hinge_clashes(0, a), f"the roof hits something at {a} degrees"
    for a in list(range(0, up, 5)) + [up]:
        assert not L.hinge_clashes(a, 0), f"the upstairs (roof closed) hits something at {a} degrees"
        assert not L.hinge_clashes(a, roof), f"the upstairs (roof open) hits something at {a} degrees"
    assert L.hinge_clashes(0, roof + 2), "the roof has no stop"
    hits = L.hinge_clashes(up + 2, 0)
    assert hits and {L.placed[m][0] for _, m in hits} == {"3021"}, "the upstairs should stop on its pads"


def test_open_poses_keep_parts_in_place(L):
    """ldr_text's open poses only move the swinging sections."""
    import numpy as np
    for n in range(len(L.placed)):
        P, R = L.pose(n, L.OPEN_DEG[1], L.OPEN_DEG[2])
        if L.place_mods[n] == 0:
            assert np.allclose(P, L.placed[n][2:5])
    assert len(L.ldr_text(L.OPEN_DEG[1], 0).splitlines()) == len(L.ldr_text().splitlines())


UNOBTAINABLE = {
    ("3067", "Trans-Black"),   # Brick 1x6 without bottom tubes was never released in Trans-Black
    ("60479", "Green"),        # Plate 1x12 was never released in standard Green
    ("4477", "Green"),         # Plate 1x10 in standard Green is scarce/retired
}


INVALID_BL_IDS = {"3068b", "3069b", "3070b", "6141", "4032a", "3062b", "4589"}


def test_parts_exist_in_chosen_colors():
    rows = [r.split(",") for r in _read("partslist.csv").splitlines()[1:]]
    bad = [(r[0], r[2]) for r in rows if (r[0], r[2]) in UNOBTAINABLE]
    assert not bad, f"unobtainable BrickLink part/colour combinations: {bad}"
    bad_ids = sorted({r[0] for r in rows if r[0] in INVALID_BL_IDS})
    assert not bad_ids, f"LDraw-only IDs in partslist.csv (need BRICKLINK_ID mapping): {bad_ids}"


def test_round_plate_keeps_lower_cylinder():
    """ldraw.flatten must keep inverted exterior skirts (m[1,1] < 0) on 1x1 round plates (6141.dat)."""
    sys.path.insert(0, LEGO)
    import ldraw
    if os.path.exists(os.path.join(ldraw.CACHE, "parts", "6141.dat")):
        tris, _ = ldraw.flatten("6141.dat")
        assert float(tris[:, :, 1].max() - tris[:, :, 1].min()) >= 7.9, "6141.dat lost its lower cylinder skirt"


def test_front_pillar_caps_do_not_overhang(L):
    """All 4 front pillar caps (front gate + driveway entrance) must be 1x1 black tiles directly on white pillars."""
    caps = [p for p in L.placed if p[1] == "black" and p[6] == 7 and p[9] == 2]
    assert len(caps) == 4, f"expected 4 front pillar caps at j=2, k=7; found {caps}"
    for pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind in caps:
        assert (pid, w, d) == ("3070b", 1, 1), f"front pillar cap at ({i}, {j}, {k}) is {pid} ({w}x{d}), not 1x1 3070b"
        assert L.grid[i, 2, 6] == "white", f"front pillar cap at ({i}, {j}, {k}) is not above a white pillar cell"


def test_ldraw_outer_faces_wound_outward():
    """ldraw.flatten must honour BFC CW/CCW, INVERTNEXT, and mirrored transforms so outer brick faces aren't inverted."""
    import numpy as np
    sys.path.insert(0, LEGO)
    import ldraw
    for pid in ("3005", "3009", "6112", "4477", "60479", "4162"):
        if not os.path.exists(os.path.join(ldraw.CACHE, "parts", f"{pid}.dat")):
            continue
        tris, _ = ldraw.flatten(f"{pid}.dat")
        zmin, zmax = tris[:, :, 2].min(), tris[:, :, 2].max()
        xmin, xmax = tris[:, :, 0].min(), tris[:, :, 0].max()
        for tri in tris:
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if np.allclose(tri[:, 2], zmax):
                assert n[2] >= -1e-3, f"{pid} has inward +Z face"
            if np.allclose(tri[:, 2], zmin):
                assert n[2] <= 1e-3, f"{pid} has inward -Z face"
            if np.allclose(tri[:, 0], xmax):
                assert n[0] >= -1e-3, f"{pid} has inward +X face"
            if np.allclose(tri[:, 0], xmin):
                assert n[0] <= 1e-3, f"{pid} has inward -X face"
