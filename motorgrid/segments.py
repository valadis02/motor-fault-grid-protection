"""Διαστήματα μόνιμης κατάστασης (s) που χρησιμοποιούνται σε όλα τα πειράματα."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from .data import FS, RECORDINGS, load
from .features import extract

# όνομα: (καταγραφή, αρχή, τέλος, κλάση)
SEGMENTS = {
    "H0a": (1, 11.0, 20.0, "healthy"),
    "H0b": (2, 0.2, 6.9, "healthy"),
    "H4": (3, 2.0, 20.0, "healthy"),
    "H8": (4, 2.0, 20.0, "healthy"),
    "B0a": (6, 12.0, 20.0, "bearing"),
    "B0b": (7, 0.2, 9.0, "bearing"),
    "B4": (8, 2.0, 20.0, "bearing"),
    "B8": (9, 2.0, 20.0, "bearing"),
    "H-1ph": (2, 9.5, 17.4, "phase_loss"),
    "B-1ph": (7, 12.0, 16.0, "phase_loss"),
    "H-lock": (5, 12.0, 15.0, "locked"),
}

PQ = ["P", "Q", "PF"]
CURRENT = ["IUF", "THDi", "I3", "I5", "I7", "I11", "I13", "TIHDi", "ISB",
           "Prip_lo", "Prip_100"]
VOLTAGE = ["V", "VUF", "THDv", "V3", "V5", "V7", "V11", "V13"]


def _one(item, data_dir):
    name, (rec, t0, t1, cls) = item
    v, i = load(rec, data_dir)
    d = pd.DataFrame(extract(v, i, FS, t0, t1, cycles=10))
    d.insert(0, "segment", name)
    d.insert(1, "class", cls)
    d.insert(2, "torque", RECORDINGS[rec][2])
    return d


def feature_table(data_dir="data", workers=4):
    with ProcessPoolExecutor(workers) as ex:
        return pd.concat(ex.map(partial(_one, data_dir=data_dir), SEGMENTS.items()),
                         ignore_index=True)
