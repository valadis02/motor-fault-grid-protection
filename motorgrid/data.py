"""Φόρτωση του dataset των Thomas κ.ά. (2025), doi:10.6084/m9.figshare.27216219.

Κάθε αρχείο: 1.000.000 x 9 στα 50 kHz, στήλες x, y, z, I1, I2, I3, V1, V2, V3.
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

FS = 50_000

# αριθμός καταγραφής -> (κινητήρας, σενάριο, ροπή φορτίου Nm, δημοσιευμένη ταχύτητα rpm)
RECORDINGS = {
    1: ("healthy", "no_load", 0.0, 1428),
    2: ("healthy", "phase_loss", 0.0, 1366),
    3: ("healthy", "load_0.4", 0.4, 1389),
    4: ("healthy", "load_0.8", 0.8, 1260),
    5: ("healthy", "locked_1ph", 0.0, 0),
    6: ("faulty", "no_load", 0.0, 1311),
    7: ("faulty", "phase_loss", 0.0, 1254),
    8: ("faulty", "load_0.4", 0.4, 1279),
    9: ("faulty", "load_0.8", 0.8, 1101),
    10: ("faulty", "locked_1ph", 0.0, 0),
}

# Σταθερά offset των αισθητήρων: μέσοι όροι όσο ο κινητήρας είναι εκτός τάσης
# (καταγραφή 1, 0-7 s).
_OFFSETS = None


def _raw(path):
    return loadmat(path)["data"]


def load(rec, data_dir="data"):
    """Επιστρέφει (v, i): πολικές τάσεις [vab, vbc, vca] και ρεύματα [ia, ib, ic].

    Τα κανάλια V1..V3 είναι πολικές τάσεις: όταν ανοίγει η φάση Β, οι V1 και V2
    γίνονται το μισό της V3. Οι αισθητήρες ρεύματος έχουν αντίστροφη φορά (η
    μετρούμενη ισχύς βγαίνει αρνητική), γι' αυτό αλλάζει το πρόσημο.
    """
    global _OFFSETS
    data_dir = Path(data_dir)
    if _OFFSETS is None:
        _OFFSETS = _raw(data_dir / "FILE_1.mat")[: 7 * FS, 3:9].mean(axis=0)
    d = _raw(data_dir / f"FILE_{rec}.mat")[:, 3:9] - _OFFSETS
    return d[:, 3:6].copy(), -d[:, 0:3]
