"""Ένα έτος στο δίκτυο αναφοράς CIGRE μέσης τάσης (20 kV): τι αποφεύγει κάθε μέθοδος.

Δίκτυο: create_cigre_network_mv του pandapower. Τα 8 δημοσιευμένα βιομηχανικά/εμπορικά φορτία
αντικαθίστανται από 11 βιομηχανίες με κινητήρες. Οι κατοικίες ακολουθούν ημερήσια καμπύλη.
Οι μέθοδοι εκπαιδεύονται στις 40 βιομηχανίες του run_grid_ml.py, καμία από τις οποίες δεν
ανήκει στο δίκτυο. Επαναλαμβάνεται για πολλά ανεξάρτητα έτη.

Παραδοχές: συχνότητες ανωμαλιών RATE, χρόνος αντίδρασης REACT, και ότι κάθε ανωμαλία που δεν
αντιμετωπίζεται καταλήγει στο τέλος της σε απρόβλεπτη διακοπή και απευθείας επανεκκίνηση.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_grid_ml as G  # noqa: E402
from motorgrid.machine import MACHINES, balanced, rated  # noqa: E402

warnings.filterwarnings("ignore")
YEARS, STEP, TRAIN = 10, G.STEP, G.TRAIN
DAYS = TRAIN + 365
BUSES = [1, 1, 1, 12, 12, 12, 3, 7, 9, 13, 14]
# ανά βιομηχανία και έτος. Ρουλεμάν: 0,071 βλάβες/κινητήρα x 44% (IEEE 1985) x 6 κινητήρες
RATE = {"open": 0.5, "process": 1.0, "leak": 2.0, "bearing": 0.19}
REACT = {"open": 2, "process": 96, "leak": 16, "bearing": 96}     # τέταρτα από τον συναγερμό ως την ενέργεια
SUP = {"Απλό ML: ταξινομητής": G.RAW + ["hour"],
       "Αναμενόμενη, χωρίς παραγωγή": G.cols("r_"),
       "Αναμενόμενη, με παραγωγή": G.cols("p_") + ["prod"]}


def random_year(rng, on, comp):
    """Τυχαίοι χρόνοι (Poisson), χωρίς επικάλυψη στην ίδια βιομηχανία."""
    ev = [(k, int(rng.integers(TRAIN * STEP, len(on) - G.LENGTH[k] - STEP))) for k, r in RATE.items()
          for _ in range(rng.poisson(r))]
    end = 0
    for kind, a in sorted(ev, key=lambda e: e[1]):
        a = max(a, end)
        while a < len(on) and not on[a]:
            a += 1
        if a + G.LENGTH[kind] < len(on):
            yield kind, a
            end = a + G.LENGTH[kind] + STEP


def scores(d, models):
    G.residuals(d, G.CTX, "r_")
    G.residuals(d, G.CTX + ["prod"], "p_")
    q = d[d["t"] < TRAIN * STEP]
    d["rule"] = np.maximum(d["P"] / q["P"].quantile(.999), d["IUF"] / q["IUF"].quantile(.999))
    d["open_rule"] = d["IUF"] / q["IUF"].quantile(.999)
    x = G.RAW + ["hour"]
    d["if"] = -IsolationForest(n_estimators=100, random_state=0).fit(q[x]).score_samples(d[x])
    for k, m in models.items():
        d[k] = 1 - m.predict_proba(d[SUP[k]])[:, 0]
    return d


def prepare(j):
    return scores(G.plant(j, G.tables())[0], {})


def fit(args):
    k, x, y = args
    return k, HGC(max_iter=120, learning_rate=0.08, class_weight="balanced", random_state=0).fit(x, y)


def one(args):
    year, i, models, thr = args
    big = BUSES[i] in (1, 12)
    d, ev = G.plant(year * 100 + i, G.tables(), DAYS, random_year,
                    (0.45, 0.4, 0.15) if big else (0.9, 0.1, 0.0), seed=500_000)
    d = scores(d, models)
    p, t, lab = d["plant"].values, d["t"].values, d["lab"].values
    al = {k: G.alarms(d[s].values, thr[k], p, t) for k, s in
          {"Σταθερά όρια": "rule", "Απλό ML: Isolation Forest": "if", **{k: k for k in SUP}}.items()}
    rule = G.alarms(d["open_rule"].values, thr["open_rule"], p, t)
    for k in ("Αναμενόμενη, χωρίς παραγωγή", "Αναμενόμενη, με παραγωγή"):
        al[k] = al[k] | rule
    rng = np.random.default_rng(year * 100 + i)
    rows, post = [], t >= TRAIN * STEP
    healthy = (lab == 0) & post
    for k, a in al.items():
        days = np.unique(t[a & healthy] // STEP)
        rows.append({"year": year, "i": i, "method": k, "kind": "false", "hit": len(days)})
        for e in ev.itertuples():
            L, r = e.b - e.a, REACT[e.kind]
            h = np.flatnonzero(a[e.a:e.b])
            # πόσες φορές θα πετύχαινε κατά τύχη: ίδια διάρκεια σε υγιή διαστήματα
            z = [s for s in rng.integers(TRAIN * STEP, len(d) - L, 60) if (lab[s:s + L] == 0).all()]
            rows.append({"year": year, "i": i, "method": k, "kind": e.kind, "hit": len(h) > 0,
                         "avoided": len(h) > 0 and h[0] + r < L, "size": e.size, "end": e.b, "share": e.share,
                         "chance": np.mean([a[s:s + L - r].any() for s in z]) if z else np.nan})
    S = ev["Srated_MVA"].iloc[0] if len(ev) else np.nan
    hourly = d.loc[post, ["P", "Q"]].values
    return rows, (year, i, S, hourly)


def resid(t):
    """Ημερήσια καμπύλη κατοικιών (μέγιστο το βράδυ), αιχμή στο 90% του δημοσιευμένου φορτίου."""
    h = (t % STEP) / 4
    return 0.90 * (0.45 + 0.20 * np.exp(-((h - 13) / 3.0) ** 2) + 0.55 * np.exp(-((h - 20.5) / 2.2) ** 2))


def grid_effect(rows, loads):
    """Επανεκκίνηση του κινητήρα στο δίκτυο CIGRE: υπερφόρτωση ή τάση κάτω από 0,90;"""
    import pandapower as pp
    import pandapower.networks as nw
    net = nw.create_cigre_network_mv()
    ci = net.load.index[net.load["name"].str.contains("CI")]
    net.load.loc[ci, ["p_mw", "q_mvar"]] = 0
    res_ix = net.load.index.difference(ci)
    p0, q0 = net.load.loc[res_ix, "p_mw"].copy(), net.load.loc[res_ix, "q_mvar"].copy()
    ix = [pp.create_load(net, b, 0, 0) for b in BUSES]
    st = [pp.create_load(net, b, 0, 0, const_z_p_percent=100, const_z_q_percent=100) for b in BUSES]
    start = {}
    for k, m in MACHINES.items():
        r = balanced(m, 1.0)
        start[k] = ((r["P"] + 1j * r["Q"]) / 1e6, (rated(m)[1]["P"]) / 1e6)
    L = {(y, i): (S, x) for y, i, S, x in loads}

    def solve(y, t, i=None, size=None, soft=1.0):
        g = resid(t)
        net.load.loc[res_ix, "p_mw"], net.load.loc[res_ix, "q_mvar"] = p0 * g, q0 * g
        net.load.loc[st, ["p_mw", "q_mvar"]] = 0
        for j in range(len(BUSES)):
            S, x = L[(y, j)]
            S = np.nan_to_num(S, nan=1.0)
            net.load.loc[ix[j], ["p_mw", "q_mvar"]] = S * x[min(t - TRAIN * STEP, len(x) - 1)]
        if size:
            z = start[size][0] * soft
            net.load.loc[st[i], ["p_mw", "q_mvar"]] = z.real, z.imag
        pp.runpp(net, numba=False)
        return (max(net.res_line.loading_percent.max(), net.res_trafo.loading_percent.max()),
                net.res_bus.vm_pu.iloc[1:].min(), net.res_bus.vm_pu.values.copy())

    out = {}
    e = rows[(rows.kind != "false")].drop_duplicates(["year", "i", "end"])
    for r in e.itertuples():
        t = int(r.end)
        l0, v0, b0 = solve(r.year, t)
        l1, v1, b1 = solve(r.year, t, r.i, r.size)
        night = (t // STEP) * STEP + 12                                   # 03:00, ομαλός εκκινητής
        _, _, n0 = solve(r.year, night)
        l2, v2, n1 = solve(r.year, night, r.i, r.size, 0.5)
        out[(r.year, r.i, r.end)] = (l0, v0, l1, v1, l2, v2, 100 * (b0 - b1).max(), 100 * (n0 - n1).max())
    return out


def main():
    with ProcessPoolExecutor(4) as ex:
        d = pd.concat(ex.map(prepare, range(G.N)), ignore_index=True)
        a = d[d["t"] >= TRAIN * STEP]
        half = a["plant"] % 2 == 0
        models = dict(ex.map(fit, [(k, a.loc[half, c], a.loc[half, "lab"]) for k, c in SUP.items()]))
        ref = a[~half]
        thr = {"Σταθερά όρια": G.threshold(a["rule"].values, a), "Απλό ML: Isolation Forest": G.threshold(a["if"].values, a),
               "open_rule": G.threshold(a["open_rule"].values, a, 0.1)}
        for k, m in models.items():
            # οι προτεινόμενες έχουν και τον κανόνα ασυμμετρίας, οπότε μένει μικρότερο περιθώριο ψευδών
            far = 0.5 if k.startswith("Απλό") else 0.4
            thr[k] = G.threshold(1 - m.predict_proba(ref[SUP[k]])[:, 0], ref, far)
        r = list(ex.map(one, [(y, i, models, thr) for y in range(YEARS) for i in range(len(BUSES))]))
    rows = pd.DataFrame([q for a, _ in r for q in a])
    eff = grid_effect(rows, [b for _, b in r])
    f = rows.kind != "false"
    E = np.array([eff[(q.year, q.i, q.end)] for q in rows[f].itertuples()])
    for n, k in enumerate(("load0", "v0", "load1", "v1", "load2", "v2", "dip", "dip_planned")):
        rows.loc[f, k] = E[:, n]
    rows.to_csv(RES / "year_events.csv", index=False, float_format="%.3f")
    summary(rows)


def summary(rows):
    e = rows[rows.kind != "false"].copy()
    e["avoided"] = e["avoided"].astype(bool)
    viol = lambda l, v: (l > 100) | (v < 0.90)
    e["grid"] = viol(e.load1, e.v1) & ~viol(e.load0, e.v0)
    e["grid_planned"] = viol(e.load2, e.v2)
    e["dip3"], e["dip3_planned"] = e["dip"] > 3, e["dip_planned"] > 3
    e["over0"] = e.load0 > 100
    out = []
    for k, g in e.groupby("method", sort=False):
        y = g.groupby("year")
        fa = rows[(rows.method == k) & (rows.kind == "false")].groupby("year")["hit"].sum()
        av, det = y["avoided"].sum(), y["hit"].sum()
        out.append({"method": k, "anomalies": y.size().mean(), "detected": det.mean(), "avoided": av.mean(),
                    "avoided_min": av.min(), "avoided_max": av.max(), "by_chance": y["chance"].sum().mean(),
                    "outages": (y.size() - av).mean(),
                    "grid_events": g[g.grid & ~g.avoided].groupby("year").size().reindex(range(YEARS), fill_value=0).mean(),
                    "grid_events_none": g[g.grid].groupby("year").size().reindex(range(YEARS), fill_value=0).mean(),
                    "dips": (g.dip3 & ~g.avoided).sum() / YEARS + (g.dip3_planned & g.avoided).sum() / YEARS,
                    "dips_none": g.dip3.sum() / YEARS,
                    "grid_planned": (g.grid_planned & g.avoided).sum() / YEARS,
                    "false_alarms": fa.mean(),
                    **{f"{c}_{w}": h[w].sum() / YEARS for c, h in g.groupby("kind") for w in ("avoided",)}})
    t = pd.DataFrame(out).set_index("method")
    t["n_open"], t["n_process"], t["n_leak"], t["n_bearing"] = [
        (e[e.method == e.method.iloc[0]].kind == c).sum() / YEARS for c in ("open", "process", "leak", "bearing")]
    t.round(2).to_csv(RES / "year_summary.csv")
    print(t.round(2).T.to_string())
    print(e[e.method == e.method.iloc[0]][["load0", "v0", "load1", "v1", "load2", "v2", "dip", "dip_planned"]].describe().round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        YEARS = int(sys.argv[1])
    main()
