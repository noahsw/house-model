"""LDraw parts library helpers: fetch parts on demand and flatten them to triangles.

Parts come from a GitHub mirror of the official LDraw library and are cached in lego/.ldraw/
(gitignored). Only build_viewer.py needs them; legoize.py works without network access.
"""
import concurrent.futures as cf
import functools
import os
import urllib.request

import numpy as np

MIRRORS = (
    "https://raw.githubusercontent.com/gkjohnson/ldraw-parts-library/master/complete/ldraw/",
    "https://library.ldraw.org/library/official/",
)
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ldraw")
UA = {"User-Agent": "house-model-ldraw/1.0"}


def _candidates(ref):
    r = ref.replace("\\", "/").lower()
    if r.startswith("s/"):
        return ["parts/" + r]
    if r.startswith(("48/", "8/")):
        return ["p/" + r]
    return ["parts/" + r, "p/" + r]


def _get(ref):
    for c in _candidates(ref):
        path = os.path.join(CACHE, c)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return c, open(path, encoding="utf-8", errors="replace").read()
    for base in MIRRORS:
        for c in _candidates(ref):
            try:
                req = urllib.request.Request(base + c, headers=UA)
                data = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
            except Exception:
                continue
            os.makedirs(os.path.dirname(os.path.join(CACHE, c)), exist_ok=True)
            open(os.path.join(CACHE, c), "w", encoding="utf-8").write(data)
            return c, data
    return None, None


def _refs(text):
    return [" ".join(t[14:]) for t in (line.split() for line in text.splitlines()) if len(t) >= 15 and t[0] == "1"]


def fetch(roots, extra=("LDConfig.ldr",)):
    """Download the given part files and everything they reference (subparts, primitives)."""
    for name in extra:
        path = os.path.join(CACHE, name)
        if not os.path.exists(path):
            os.makedirs(CACHE, exist_ok=True)
            req = urllib.request.Request(MIRRORS[0] + name, headers=UA)
            open(path, "wb").write(urllib.request.urlopen(req, timeout=30).read())
    seen, frontier, missing = set(), [r.lower() for r in roots], []
    with cf.ThreadPoolExecutor(16) as ex:
        while frontier:
            batch = [r for r in set(frontier) if r not in seen]
            seen.update(batch)
            frontier = []
            for r, (c, data) in zip(batch, ex.map(_get, batch)):
                if data is None:
                    missing.append(r)
                else:
                    frontier += [x.lower() for x in _refs(data)]
    if missing:
        raise FileNotFoundError(f"LDraw files not found: {missing}")


def _find(ref):
    for c in _candidates(ref):
        path = os.path.join(CACHE, c)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(ref)


VIS_STUDS = {"stud.dat", "stud2.dat", "stud2a.dat"}          # drawn as instanced studs by the viewer
UNDERSIDE = {"stud3.dat", "stud3a.dat", "stud4.dat", "stud4a.dat", "stud4h.dat", "stud4o.dat", "stud6.dat",
             "stud6a.dat", "stud12.dat", "stud16.dat", "stud4f1s.dat", "stud4f2n.dat"}   # hidden interior tubes


@functools.lru_cache(None)
def flatten(ref, invert=False):
    """(triangles [n,3,3] in LDraw units, upright top-stud positions) for one part, BFC-oriented outward."""
    tris, studs = [], []
    local_cw, inv_next = False, False
    for line in open(_find(ref), encoding="utf-8", errors="replace"):
        t = line.split()
        if not t:
            continue
        if t[0] == "0" and len(t) >= 2 and t[1] == "BFC":
            if "INVERTNEXT" in t[2:]:
                inv_next = True
            if "CW" in t[2:]:
                local_cw = True
            elif "CCW" in t[2:]:
                local_cw = False
            continue
        if t[0] == "1" and len(t) >= 15:
            v = list(map(float, t[2:14]))
            m, o = np.array(v[3:12]).reshape(3, 3), np.array(v[0:3])
            name = " ".join(t[14:]).lower().replace("\\", "/")
            sub_inv = inv_next
            inv_next = False
            if name in UNDERSIDE and m[1, 1] > 0:
                continue
            if name in VIS_STUDS:
                if m[1, 1] > 0:
                    studs.append(o)
                continue
            st, ss = flatten(name, invert ^ sub_inv)
            if len(st):
                st = st @ m.T + o
                if np.linalg.det(m) < 0:
                    st = st[:, [0, 2, 1], :]
                tris.append(st)
            studs += [m @ np.array(p) + o for p in ss]
        elif t[0] == "3":
            tri = np.array(list(map(float, t[2:11]))).reshape(1, 3, 3)
            if invert ^ local_cw:
                tri = tri[:, [0, 2, 1], :]
            tris.append(tri)
            inv_next = False
        elif t[0] == "4":
            q = np.array(list(map(float, t[2:14]))).reshape(4, 3)
            pair = np.stack([q[[0, 1, 2]], q[[0, 2, 3]]])
            if invert ^ local_cw:
                pair = pair[:, [0, 2, 1], :]
            tris.append(pair)
            inv_next = False
    tris = np.concatenate([x.reshape(-1, 3, 3) for x in tris]) if tris else np.zeros((0, 3, 3))
    return tris, [tuple(float(c) for c in p) for p in studs]


def colours():
    """LDraw colour code -> ('#rrggbb', alpha 0..1) from LDConfig.ldr."""
    import re
    out = {}
    for line in open(os.path.join(CACHE, "LDConfig.ldr"), encoding="utf-8"):
        m = re.search(r"!COLOUR\s+(\S+)\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})(.*?ALPHA\s+(\d+))?", line)
        if m:
            out[int(m.group(2))] = ("#" + m.group(3).lower(), int(m.group(5)) / 255 if m.group(5) else 1.0)
    return out
