import os, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def B():
    """build.py, imported once (it builds all the geometry at import, ~1 s)."""
    os.chdir(ROOT)
    import build
    return build


@pytest.fixture(scope="session")
def H(B):
    import build_house
    return build_house


@pytest.fixture(scope="session")
def project_3mf(B, tmp_path_factory):
    path = tmp_path_factory.mktemp("prints") / "house.3mf"
    B.write_3mf(str(path))
    return path
