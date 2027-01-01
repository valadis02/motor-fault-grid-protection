"""Υπολογισμοί μόνιμης κατάστασης για κινητήρες 37 kW, 373 kW και 1,68 MW."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motorgrid.machine import MACHINES, balanced, impedance, open_phase, rated, solve  # noqa: E402

RES = ROOT / "results"


def main():
    base, loss, fric = [], [], []
    for name, m in MACHINES.items():
        tn, r = rated(m)
        st = balanced(m, 1.0)
        base.append((name, m[1], r["P"] / 1e3, r["Q"] / 1e3, r["I"], 1800 * (1 - r["s"]), m[7],
                     st["I"] / r["I"], np.hypot(st["P"], st["Q"]) / 1e6,
                     abs(impedance(m, r["s"]) / impedance(m, 2 - r["s"]))))
        for k in np.arange(0.2, 1.01, 0.05):
            b = solve(balanced, m, lambda s: k * tn)
            o = solve(open_phase, m, lambda s: k * tn)
            loss.append((name, k, b["I"] / r["I"], o["I"] / r["I"], o["I"] / b["I"],
                         100 * (o["P"] / b["P"] - 1), 100 * (o["Q"] / b["Q"] - 1)))
        for d in (0.005, 0.01, 0.02, 0.05):
            b = solve(balanced, m, lambda s: 0.75 * tn)
            o = solve(balanced, m, lambda s: (0.75 + d) * tn)
            fric.append((name, 100 * d, 100 * (o["P"] / b["P"] - 1), (o["P"] - b["P"]) / 1e3,
                         100 * (o["Q"] / b["Q"] - 1)))
    out = {
        "large_base": pd.DataFrame(base, columns=["motor", "V", "P_kW", "Q_kvar", "I_A", "rpm", "rpm_published",
                                                  "I_start_ratio", "S_start_MVA", "I2_per_V2"]),
        "large_open_phase": pd.DataFrame(loss, columns=["motor", "load", "I_before_pu", "I_after_pu", "I_ratio",
                                                        "dP_pct", "dQ_pct"]),
        "large_friction": pd.DataFrame(fric, columns=["motor", "extra_torque_pct", "dP_pct", "dP_kW", "dQ_pct"]),
    }
    for k, t in out.items():
        t.round(3).to_csv(RES / f"{k}.csv", index=False)
        print(k, "\n", t.round(2).to_string(), "\n")


def plant_bus(s_mva=10.0, load=0.75):
    """Ανοικτή φάση σε έναν κινητήρα που τροφοδοτείται από βιομηχανικό ζυγό συνολικής ισχύος S."""
    t = pd.read_csv(RES / "large_open_phase.csv")
    b = pd.read_csv(RES / "large_base.csv").set_index("motor")
    rows = []
    for name in MACHINES:
        r = t[(t.motor == name) & np.isclose(t.load, load)].iloc[0]
        s_line = np.sqrt(3) * b.loc[name, "V"] * r.I_after_pu * b.loc[name, "I_A"]
        i2 = s_line / np.sqrt(3) / (s_mva * 1e6)          # |I2| = |I|/sqrt(3)
        rows.append({"motor": name, "I2_bus_pct": 100 * i2,
                     "dP_kW": r.dP_pct / 100 * b.loc[name, "P_kW"] * load})
    d = pd.DataFrame(rows)
    d.round(3).to_csv(RES / "large_plant_bus.csv", index=False)
    print(d)


if __name__ == "__main__":
    main()
    plant_bus()
