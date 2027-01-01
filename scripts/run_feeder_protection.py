"""Ενδεικτική γραμμή 20 kV: τι παθαίνει όταν ένας κινητήρας 1,68 MW έχει βλάβη, και τι αποφεύγεται.

Υποσταθμός -- 5 km -- κατοικίες Α, Βιομηχανία Α -- 5 km -- Βιομηχανία Β -- 3 km -- κατοικίες Β
Παραδοχές: R=0,22 και X=0,35 Ω/km, όριο γραμμής 400 A, ισχύς βραχυκύκλωσης στον ζυγό 250 MVA,
μετασχηματιστής 2,5 MVA / 6% σε κάθε μεγάλο κινητήρα, υπόλοιπα φορτία σταθερής ισχύος.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motorgrid.machine import MACHINES, balanced, impedance, open_phase, rated, solve  # noqa: E402

SB, VB, LIMIT = 10e6, 20e3, 400.0
ZB, IB = VB**2 / SB, SB / (np.sqrt(3) * VB)
ZL = (0.22 + 0.35j) / ZB
KM = [5, 5, 3]
ZS = 1j * SB / 250e6
ZT = 0.06j * SB / 2.5e6
M = MACHINES["1,68 MW"]
ZMB = M[1] ** 2 / SB
# κατοικίες Α + υπόλοιπη Βιομηχανία Α, υπόλοιπη Βιομηχανία Β, κατοικίες Β (MVA)
LOADS = np.array([2.5 + 0.8j + 1.2 + 0.5j, 1.6 + 0.7j, 2.2 + 0.7j]) * 1e6 / SB
A2 = np.exp(-2j * np.pi / 3)


def run(motors, neg=0j):
    """motors: {κόμβος: αγωγιμότητα ή ισχύς ('S', s)}. neg: αρνητική συνιστώσα στον κόμβο 1 (pu)."""
    v = np.ones(3, complex)
    for _ in range(400):
        i = np.conj(LOADS / v)
        for k, items in motors.items():
            for kind, x in items:
                i[k] += np.conj(x / v[k]) if kind == "S" else v[k] * x
        flow = np.array([i.sum(), i[1:].sum(), i[2]])
        new = 1.03 - ZS * flow[0] - np.cumsum([ZL * L * f for L, f in zip(KM, flow)])
        v = 0.5 * v + 0.5 * new
    assert abs(new - v).max() < 1e-4
    ph = [abs(flow[0] * np.exp(-2j * np.pi * n / 3) + neg * np.exp(2j * np.pi * n / 3)) for n in range(3)]
    v2 = abs(neg) * abs(ZS + ZL * (KM[0] + KM[1]))
    loss = 3 * sum((ZL.real * L * (abs(f) ** 2 + (abs(neg) ** 2 if n < 2 else 0)))
                   for n, (L, f) in enumerate(zip(KM, flow))) * SB / 3 / 1e3
    return {"I_max_A": max(ph) * IB, "loading_pct": 100 * max(ph) * IB / LIMIT,
            "V_B_pct": 100 * abs(v[1]), "V_houses_pct": 100 * abs(v[2]), "V2_pct": 100 * v2, "loss_kW": loss}


def main():
    tn, _ = rated(M)
    sc = lambda r: (r["P"] + 1j * r["Q"]) / SB
    ok = sc(solve(balanced, M, lambda s: 0.9 * tn))
    o = solve(open_phase, M, lambda s: 0.9 * tn)
    i1 = o["I"] / np.sqrt(3) / (SB / (np.sqrt(3) * M[1]))
    stall = 1 / (impedance(M, 1.0) / ZMB + ZT)
    n = {"Κανονική λειτουργία": ({0: [("S", ok)], 1: [("S", ok)]}, 0),
         "Ανοικτή φάση σε έναν κινητήρα": ({0: [("S", ok)], 1: [("S", sc(o))]}, -A2.conjugate() * i1 * np.exp(-1j * np.angle(sc(o)))),
         "Μπλοκάρισμα ενός κινητήρα": ({0: [("S", ok)], 1: [("Y", stall)]}, 0),
         "Ταυτόχρονη επανεκκίνηση δύο κινητήρων": ({0: [("Y", stall)], 1: [("Y", stall)]}, 0),
         "Έγκαιρη αποσύνδεση του κινητήρα": ({0: [("S", ok)]}, 0),
         "Διαδοχική επανεκκίνηση": ({0: [("S", ok)], 1: [("Y", stall)]}, 0),
         "Διαδοχική, με ομαλό εκκινητή (3 φορές το ονομαστικό)": ({0: [("S", ok)], 1: [("Y", stall * 3 / 6.4)]}, 0)}
    t = pd.DataFrame({k: run(*a) for k, a in n.items()}).T
    t.index.name = "scenario"
    t.round(2).to_csv(ROOT / "results" / "feeder_protection.csv")
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
