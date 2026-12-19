"""V7l: `zeemap map` writes the surface field of one parameter set (SPEC.md CLI-5).

The configuration is V7's (tests/test_v7_cli.py): a centred dipole of 400 MG, axis 60 degrees from the rotation axis,
u = 0.5, phases 0 and 0.5. The map's field must be the field model's own at the written points, its |B| must reach the
dipole's polar 400 MG and equatorial 200 MG, its mu columns must be n . p of the run's observers, and `--modes`
must take the vector of the named mode.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from test_v7_cli import MD_TRUE, U_TRUE, config_text
from zeemap import cli
from zeemap.config import ConfigError
from zeemap.field import get_model
from zeemap.fieldmap import field_vector
from zeemap.surface import observers

pytestmark = pytest.mark.tier1


@pytest.fixture(scope="module")
def cfg_path(synth_lib, tmp_path_factory):
    root = tmp_path_factory.mktemp("zeemap_map")
    os.symlink(synth_lib, root / "synth", target_is_directory=True)
    (root / "inj").mkdir()
    p = root / "truth.toml"
    p.write_text(config_text("inj"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ZEEMAP_DATA", str(root))
        assert cli.main(["inject", str(p), "-o", str(root / "inj"), "--noise", "none"]) == 0
    return root, p


def _points(a):
    lat, lon = np.radians(a[:, 0]), np.radians(a[:, 1])
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def test_v7l_map_field_and_observers(cfg_path, tmp_path):
    root, p = cfg_path
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ZEEMAP_DATA", str(root))
        assert cli.main(["map", str(p), "-o", str(tmp_path)]) == 0
    head = (tmp_path / "map.dat").read_text().splitlines()[0].lstrip("# ").split()
    assert head == ["lat_deg", "lon_deg", "Bx_MG", "By_MG", "Bz_MG", "B_MG", "Br_MG", "mu_ph0.000", "mu_ph0.500"]
    a = np.loadtxt(tmp_path / "map.dat")
    pts = _points(a)
    theta = np.concatenate([MD_TRUE, [0.0, 0.0, 0.0, 1.0], np.zeros(6), [U_TRUE]])  # md, bq, aq, mo, c, u
    B = get_model("dqo").evaluate(pts, theta)
    assert np.allclose(a[:, 2:5], B, rtol=1e-6, atol=1e-6)
    assert np.allclose(a[:, 5], np.linalg.norm(B, axis=1), rtol=1e-6)
    assert np.allclose(a[:, 6], np.sum(B * pts, axis=1), rtol=1e-6, atol=1e-6)
    assert a[:, 5].max() == pytest.approx(400.0, rel=2e-3) and a[:, 5].min() == pytest.approx(200.0, rel=2e-3)
    n = observers(U_TRUE, [0.0, 0.5])
    assert np.allclose(a[:, 7:9], pts @ n.T, atol=1e-6)
    j = json.loads((tmp_path / "map.json").read_text())
    assert j["field"] == "dqo" and j["source"] == "configuration" and np.allclose(j["theta"], theta)
    assert j["incl_deg"] == pytest.approx(60.0)


def test_v7l_map_takes_the_mode_vector(cfg_path, tmp_path):
    root, p = cfg_path
    names = get_model("dqo").names
    vec = dict(zip(names, np.concatenate([[0.0, 0.0, 300.0], [0.0, 0.0, 0.0, 1.0], np.zeros(6), [1.0]])))
    other = {k: 0.0 for k in names} | {"md_z": 100.0, "aq_z": 1.0, "u": 1.0}
    modes = tmp_path / "modes.json"  # ids from 1, as report.mode_entry writes them
    modes.write_text(json.dumps({"names": names, "modes": [{"id": 1, "vector": vec}, {"id": 2, "vector": other}]}))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ZEEMAP_DATA", str(root))
        assert cli.main(["map", str(p), "-o", str(tmp_path / "m"), "--modes", str(modes)]) == 0  # default: mode 1
        assert cli.main(["map", str(p), "-o", str(tmp_path / "m2"), "--modes", str(modes), "--mode", "2"]) == 0
        assert cli.main(["map", str(p), "-o", str(tmp_path / "m3"), "--modes", str(modes), "--mode", "3"]) == 2
    a = np.loadtxt(tmp_path / "m" / "map.dat")
    assert a[:, 5].max() == pytest.approx(300.0, rel=2e-3)
    j = json.loads((tmp_path / "m" / "map.json").read_text())
    assert j["source"].endswith("modes.json mode 1") and j["incl_deg"] == pytest.approx(0.0)
    assert np.loadtxt(tmp_path / "m2" / "map.dat")[:, 5].max() == pytest.approx(100.0, rel=2e-3)


def test_v7l_map_needs_md_and_u(tmp_path):
    with pytest.raises(ConfigError, match="parameters.u"):
        field_vector({"model": {"field": "dqo"}, "parameters": {"md": {"value": [0.0, 0.0, 300.0]}}})


def test_v7l_map_png_when_matplotlib(cfg_path, tmp_path):
    pytest.importorskip("matplotlib")
    root, p = cfg_path
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ZEEMAP_DATA", str(root))
        assert cli.main(["map", str(p), "-o", str(tmp_path)]) == 0
    assert (tmp_path / "map.png").stat().st_size > 10000
    assert math.isfinite(json.loads((tmp_path / "map.json").read_text())["B_max_MG"])
