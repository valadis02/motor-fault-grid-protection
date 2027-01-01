"""Έλεγχος του Πίνακα 4: γιατί οι ψευδείς συναγερμοί διαφέρουν από τον στόχο 0,5.

Επαναλαμβάνει τη σύγκριση του run_grid_ml.py και δίνει (α) τους ψευδείς συναγερμούς ανά βιομηχανία
και (β) τον εντοπισμό αν το όριο κάθε μεθόδου ρυθμιζόταν εκ των υστέρων ώστε να δίνει ακριβώς 0,5
στις βιομηχανίες ελέγχου (διαγνωστικό, όχι εφικτό στην πράξη).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import run_grid_ml as G


def main():
    with ProcessPoolExecutor(4) as ex:
        r = list(ex.map(G.one, range(G.N)))
        d = pd.concat([a for a, _ in r], ignore_index=True)
        ev = pd.concat([b for _, b in r], ignore_index=True)
        g = pd.Series(np.random.default_rng(0).permutation(G.N) % 4)[d["plant"]].values
        jobs = [(d, g == k, n, f) for n, f in G.METHODS.items() if isinstance(f, list) for k in range(4)]
        res = list(ex.map(G.fold_scores, jobs))
    post = (d["t"] >= G.TRAIN * G.STEP).values
    p, t, lab = (d[c].values for c in ("plant", "t", "lab"))
    out = []
    for name, f in G.METHODS.items():
        margin, cal = np.zeros(len(d)), []
        for k in range(4):
            te = g == k
            if isinstance(f, str):
                ref = d[~te & post]
                sr, s = ref[f].values, d.loc[te, f].values
            else:
                _, _, s, sr, ref = res[[i for i, q in enumerate(jobs) if q[2] == name][k]]
            thr = G.threshold(sr, ref)
            cal.append(G.rate(G.alarms(sr, thr, ref["plant"].values, ref["t"].values), *(ref[c].values for c in ("plant", "t", "lab"))))
            margin[te] = s - thr
        row = {"method": name, "calibration": np.mean(cal)}
        ref = pd.DataFrame({"plant": p, "t": t, "lab": lab})[post]
        for tag, thr in (("", 0.0), ("_equal", G.threshold(margin[post], ref))):
            al = G.alarms(margin, thr, p, t)
            x = [G.rate(al[post & (p == j)], p[post & (p == j)], t[post & (p == j)], lab[post & (p == j)]) for j in range(G.N)]
            row["false" + tag] = G.rate(al[post], p[post], t[post], lab[post])
            row["median_plant" + tag], row["top4_share" + tag] = np.median(x), np.sort(x)[-4:].sum() / sum(x)
            hit = [al[e.plant * G.DAYS * G.STEP + e.a: e.plant * G.DAYS * G.STEP + e.b].any() for e in ev.itertuples()]
            for k, v in pd.Series(hit).groupby(ev["kind"]).mean().items():
                row[k + tag] = 100 * v
        out.append(row)
    o = pd.DataFrame(out).set_index("method")
    o.round(2).to_csv(G.RES / "grid_ml_calibration.csv")
    print(o.round(2).T.to_string())


if __name__ == "__main__":
    main()
