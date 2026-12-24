"""Build lego/model.json for the brick viewer (lego/index.html) from legoize.py's part placements.

Uses the real LDraw geometry of every part (fetched once into lego/.ldraw/), so the viewer draws
exactly what lego/house.ldr contains. Studs are instanced separately; studs covered by another part
and underside tubes are left out to keep the file small.

Run:  .venv/bin/python lego/build_viewer.py   (re-runs legoize, ~3 s)
"""
import base64, contextlib, io, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ldraw
with contextlib.redirect_stdout(io.StringIO()):
    import legoize

placed, part_steps, NX, NY = legoize.placed, legoize.part_steps, legoize.NX, legoize.NY
sections = legoize.place_mods      # 0 ground floor, 1 upstairs, 2 roof: the viewer swings 1 and 2 open on their hinges
ldraw.fetch(sorted({p[0] + ".dat" for p in placed}))

ldc = ldraw.colours()
CODE = {"white": 15, "black": 0, "dkbrown": 308, "ltgray": 71, "dkgray": 72, "green": 2, "azure": 322, "tred": 36,
        "blue": 272, "nougat": 84, "tblack": 40, "tclear": 47, "torange": 57, "rbrown": 70}
missing = sorted({p[1] for p in placed} - set(CODE))
assert not missing, f"the viewer has no colour for {missing}: add it to CODE"   # a part with no colour stops the page loading
colors = {k: [ldc[c][0], round(max(ldc[c][1], 0.55), 2) if ldc[c][1] < 1 else 1] for k, c in CODE.items()}
colors["black"][0] = "#1e1f22"        # LDConfig black (#1B2A34) renders blue-ish; use a neutral black
colors["green"][0] = "#2e7d3b"        # realistic LEGO Green plastic (closer to Mistletoe Green than neon #00852B)
colors["tblack"] = ["#2b2d30", 0.5]   # smoked glass you can see the rooms through, like real Trans-Black
colors["tclear"] = ["#e8eef2", 0.7]   # frosted garage door

R = [np.eye(3), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), np.diag([-1, 1, -1]), np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])]
geoms, bbox = {}, {}
for pid in sorted({p[0] for p in placed}):
    if pid == "3811":
        continue                       # baseplates are drawn as a slab (their studs are instanced)
    T, _ = ldraw.flatten(pid + ".dat")
    geoms[pid] = base64.b64encode(np.round(T.reshape(-1) * 10).astype("<i2").tobytes()).decode()
    P = T.reshape(-1, 3)
    bbox[pid] = [float(np.ptp(P[:, a])) for a in range(3)]

occ = set()
for pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind in placed:
    cells = legoize.arc_cells(i, j, w, d, rot) if pid in ("48092", "27507") else [(a, b) for a in range(i, i + w) for b in range(j, j + d)]
    for a, b in cells:
        for z in range(k, k + h):
            occ.add((a, b, z))
inst, studs = {}, {}
for idx, (pid, col, X, Y, Z, rot, k, h, i, j, w, d, kind) in enumerate(placed):
    st, sec = part_steps[idx], sections[idx]
    if pid != "3811":
        inst.setdefault(pid + "|" + col, []).append([X, Y, Z, rot, st, sec])
    for s in ldraw.flatten(pid + ".dat")[1]:
        p = R[rot] @ np.array(s) + np.array([X, Y, Z])
        if (int(np.floor(p[0] / 20)), int(np.floor(p[2] / 20)), k + h) in occ:
            continue                   # covered by the part above
        studs.setdefault(col, []).append([round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 1), st, sec])
for v in list(inst.values()) + list(studs.values()):
    v.sort(key=lambda r: r[-2])       # by build step, so the viewer's build slider never shows floating parts

data = {"nx": NX, "ny": NY, "total": len(placed), "maxk": max(part_steps) + 1,
        "colors": colors, "geoms": geoms, "bbox": bbox,
        # hinge axes (LDraw Y, Z of the pivot line, which runs along X) and how far each section swings open
        "hinges": {str(sec): [-ah, aj * 20, legoize.OPEN_DEG[sec]] for sec, (aj, ah) in legoize.HINGE_AXES.items()}, "inst": dict(sorted(inst.items())), "studs": dict(sorted(studs.items()))}
with open(os.path.join(HERE, "model.json"), "w") as f:
    json.dump(data, f, separators=(",", ":"))
print(f"wrote lego/model.json: {len(placed)} parts, {sum(len(v) for v in studs.values())} visible studs")
