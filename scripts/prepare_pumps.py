"""Μετατρέπει τα CSV των αντλιών (4TU, doi:10.4121/2b61183e-c14f-4131-829b-cc4822c369d0)
σε data/pumps/*.npy με σχήμα (μετρήσεις, 300000, 6): i1, i2, i3 (A), v1, v2, v3 (V), 20 kHz.

Χρήση: κατεβάστε το αρχείο (21 GB), αποσυμπιέστε το Dataset.7z και από αυτό τον φάκελο
"Electric" (31 GB), έπειτα:  python scripts/prepare_pumps.py /διαδρομή/Electric
Κρατά έως 14 ισαπέχουσες μετρήσεις των 15 s ανά κατάσταση.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.csv as pc

OUT = Path(__file__).resolve().parents[1] / "data" / "pumps"


def convert(folder):
    motor, speed, cond = folder.parts[-3:]
    x = []
    for ch in range(1, 7):
        t = pc.read_csv(folder / f"Electric_{motor}_{speed}_time-{cond}-ch{ch}.csv",
                        read_options=pc.ReadOptions(use_threads=False, block_size=1 << 24))
        n = t.num_columns - 1
        keep = np.unique(np.linspace(0, n - 1, min(n, 14)).round().astype(int))
        x.append(np.stack([t.column(int(k) + 1).to_numpy().astype(np.float32) for k in keep]))
    np.save(OUT / f"{motor}_{speed}_{cond.replace(' ', '-')}.npy", np.stack(x, axis=-1))
    return folder.name, n


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(sys.argv[1])
    todo = [d for s in ("Motor-2/100", "Motor-2/50", "Motor-4/70") for d in sorted((root / s).iterdir())
            if any(d.glob("*.csv"))]
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(convert, todo):
            print(*r)
