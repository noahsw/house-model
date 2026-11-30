"""Slice every plate with the real Bambu Studio CLI and check that no supports are generated.

Skipped automatically where Bambu Studio isn't installed (e.g. CI). Takes ~15 s.
"""
import os, re, subprocess, sys
import pytest

BAMBU = "/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not os.path.exists(BAMBU), reason="Bambu Studio not installed")]


@pytest.fixture(scope="module")
def gcode(B, project_3mf, tmp_path_factory):
    out = tmp_path_factory.mktemp("slice")
    subprocess.run([sys.executable, os.path.join(ROOT, "bambu", "resolve_profiles.py"), str(out)], check=True,
                   capture_output=True)
    fil = str(out / "filament.json")
    r = subprocess.run([BAMBU, "--debug", "1",
                        "--load-settings", f"{out / 'machine.json'};{out / 'process.json'}",
                        "--load-filaments", ";".join([fil] * len(B.FILAMENTS)),
                        "--slice", "0", "--outputdir", str(out), str(project_3mf)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"Bambu Studio failed to slice (exit {r.returncode}):\n{r.stdout[-2000:]}"
    return {i: (out / f"plate_{i}.gcode").read_text() for i in B.LAYOUT}


@pytest.mark.parametrize("plate", [1, 2, 3, 4, 5])
def test_plate_slices_without_supports(gcode, plate):
    features = set(re.findall(r"^; FEATURE: (.+)$", gcode[plate], re.M))
    assert features, "no extrusion features found"
    assert not any("support" in f.lower() for f in features), f"plate {plate} has support: {features}"


@pytest.mark.parametrize("plate", [1, 2, 3, 4, 5])
def test_plate_uses_at_most_four_filaments(gcode, plate):
    tools = set(re.findall(r"^M620 S(\d+)A?$", gcode[plate], re.M)) - {"65535"}
    assert len(tools) <= 4, f"plate {plate} switches between {sorted(tools)}"   # 0 = single-colour plate
