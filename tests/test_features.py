"""Έλεγχος των μεγεθών σε συνθετικά σήματα με γνωστή απάντηση."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motorgrid.features import extract  # noqa: E402

FS = 50_000


def machine(phi=np.pi / 3, i2=0.0, h5=0.0, f=50.0, sec=1.0, vph=100.0, ii=2.0):
    t = np.arange(int(sec * FS)) / FS
    w = 2 * np.pi * f * t
    d = [0, -2 * np.pi / 3, 2 * np.pi / 3]
    va, vb, vc = (np.sqrt(2) * vph * np.cos(w + k) for k in d)
    i = [np.sqrt(2) * ii * (np.cos(w + k - phi) + i2 * np.cos(w - k) + h5 * np.cos(5 * (w + k))) for k in d]
    return np.column_stack([va - vb, vb - vc, vc - va]), np.column_stack(i)


@pytest.mark.parametrize("f", [50.0, 49.95, 50.04])
def test_power(f):
    w = extract(*machine(f=f), FS, 0, 1)[0]
    assert w["P"] == pytest.approx(300, rel=1e-3)
    assert w["Q"] == pytest.approx(600 * np.sin(np.pi / 3), rel=1e-3)
    assert w["PF"] == pytest.approx(0.5, abs=1e-3)
    assert w["V"] == pytest.approx(100 * np.sqrt(3), rel=1e-3)
    assert w["f"] == pytest.approx(f, abs=1e-3)


def test_unbalance_and_harmonics():
    w = extract(*machine(i2=0.2, h5=0.03), FS, 0, 1)[0]
    assert w["IUF"] == pytest.approx(20, abs=0.05)
    assert w["I5"] == pytest.approx(3, abs=0.1)
    assert w["VUF"] == pytest.approx(0, abs=0.01)


def test_open_phase():
    v, i = machine()
    i[:, 1], i[:, 2] = 0, -i[:, 0]
    assert extract(v, i, FS, 0, 1)[0]["IUF"] == pytest.approx(100, abs=0.1)


def test_machine_model():
    from motorgrid.machine import MACHINES, balanced, open_phase, rated

    for m in MACHINES.values():
        _, r = rated(m)
        assert abs(1800 * (1 - r["s"]) / m[7] - 1) < 0.01          # δημοσιευμένες στροφές
        a = open_phase(m, 1.0)                                     # ακίνητος δρομέας, δύο φάσεις
        assert abs(a["T"]) < 1e-6                                  # χωρίς ροπή εκκίνησης
        assert np.isclose(a["I"] / balanced(m, 1.0)["I"], np.sqrt(3) / 2)


def test_feeder():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_feeder_protection import IB, SB, VB, run

    r = run({})
    assert IB == pytest.approx(SB / (np.sqrt(3) * VB))
    assert r["V2_pct"] == 0 and 90 < r["V_houses_pct"] < 103
    # ανοικτή φάση: η αρνητική συνιστώσα αυξάνει το ρεύμα και την ασυμμετρία
    assert run({}, 0.05)["I_max_A"] > r["I_max_A"] and run({}, 0.05)["V2_pct"] > 0
