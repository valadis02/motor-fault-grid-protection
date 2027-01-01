"""Τάξη μεγέθους της επιβάρυνσης του δικτύου που αποφεύγεται με έγκαιρη ανίχνευση."""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
b = pd.read_csv(RES / "large_base.csv").set_index("motor")
o = pd.read_csv(RES / "large_open_phase.csv")
rows = []
for m in b.index:
    r = o[(o.motor == m) & np.isclose(o.load, 0.5)].iloc[0]
    s2 = np.sqrt(3) * b.V[m] * r.I_after_pu * b.I_A[m] / np.sqrt(3) / 1e6     # MVA αρνητικής ακολουθίας
    for ssc in (50, 100, 250):
        rows.append({"motor": m, "Ssc_MVA": ssc, "V2_pct": 100 * s2 / ssc,
                     "start_dip_pct": 100 * b.S_start_MVA[m] / (b.S_start_MVA[m] + ssc)})
t = pd.DataFrame(rows).round(2)
t.to_csv(RES / "benefit_voltage.csv", index=False)
print(t)
