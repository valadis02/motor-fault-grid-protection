"""Προσομοίωση: ο διαχειριστής μετρά κάθε βιομηχανία στο σημείο σύνδεσης (ανά 15 λεπτά).

40 βιομηχανίες, 3-9 κινητήρες η καθεμία, 90 ημέρες (30 υγιείς για εκμάθηση, 60 με βλάβες).
Οι ηλεκτρικές τιμές κάθε κινητήρα προκύπτουν από το μοντέλο του machine.py. Οι βλάβες:
  open     ανοικτή φάση σε κινητήρα με φορτίο έως 55% (το ρεύμα μένει κοντά στο ονομαστικό), 2 ώρες
  process  σταδιακή πτώση ισχύος αντλίας έως -30% σε 5 ημέρες και άλλες 5 σταθερή
  leak     συμπιεστής που δουλεύει 12% του χρόνου και μένει συνεχώς σε φορτίο, 24 ώρες
  bearing  αύξηση ισχύος έως +2% σε 10 ημέρες
Όλες οι μέθοδοι ρυθμίζονται στο ίδιο ποσοστό ψευδών συναγερμών, σε άλλες βιομηχανίες.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
from motorgrid.machine import MACHINES, balanced, open_phase, rated, solve  # noqa: E402

N, DAYS, TRAIN, STEP = 40, 90, 30, 96
FAULTS = ["open", "process", "leak", "bearing"]
LENGTH = {"open": 8, "process": 10 * 96, "leak": 96, "bearing": 10 * 96}      # τέταρτα της ώρας
SIZES = list(MACHINES)
GRID = np.arange(0.1, 1.101, 0.05)
H3_OPEN = 0.18         # 3η αρμονική στην ανοικτή φάση, μετρημένη στον εργαστηριακό κινητήρα


def tables():
    out = {}
    for k, m in MACHINES.items():
        tn, r = rated(m)
        b = [solve(balanced, m, lambda s, x=x: x * tn) for x in GRID]
        o = [solve(open_phase, m, lambda s, x=x: x * tn) or {"P": np.nan, "Q": np.nan, "I": np.nan} for x in GRID]
        out[k] = {"P": [x["P"] for x in b], "Q": [x["Q"] for x in b], "Po": [x["P"] for x in o],
                  "Qo": [x["Q"] for x in o], "S2o": [m[1] * x["I"] for x in o],     # sqrt(3) V |I2| = V |I|
                  "Io": [x["I"] / r["I"] for x in o],
                  "Srated": np.hypot(r["P"], r["Q"]),
                  "k2": {"37 kW": 7.5, "373 kW": 5.2, "1,68 MW": 6.4}[k]}
    return out


def ar(rng, n, rho, sd):
    e = rng.normal(0, sd * np.sqrt(1 - rho**2), n)
    e[0] = rng.normal(0, sd)
    return lfilter([1], [1, -rho], e)


def single_cycle(rng, on, comp):
    """Κάθε είδος βλάβης από μία φορά, με δύο υγιείς ημέρες ανάμεσα."""
    start = TRAIN * STEP + rng.integers(0, 3 * STEP)
    for f in rng.permutation(4):
        kind = FAULTS[f]
        a = start if kind in ("process", "bearing") else -(-start // STEP) * STEP + int(rng.integers(8 * 4, 13 * 4))
        while kind in ("open", "leak") and not on[a]:
            a += STEP
        yield kind, a
        start = a + LENGTH[kind] + 2 * STEP


def plant(j, tab, days=DAYS, schedule=single_cycle, p_size=(0.55, 0.33, 0.12), seed=1000):
    rng = np.random.default_rng(seed + j)
    n = days * STEP
    t = np.arange(n)
    hour, dow = (t % STEP) / 4, (t // STEP) % 7
    shift = rng.choice(["24h", "2", "1"], p=[0.45, 0.3, 0.25])
    on = np.ones(n, bool) if shift == "24h" else (dow < (6 if shift == "2" else 5)) & (hour >= 6) & (
        hour < (22 if shift == "2" else 15))
    prod = np.clip(0.8 + 0.12 * np.sin(2 * np.pi * (hour - 9) / 24) + ar(rng, n, 0.98, 0.10), 0.3, 1.15)
    v = 1 + ar(rng, n, 0.95, 0.012)
    v2 = np.abs(0.6 + ar(rng, n, 0.97, 0.2)) * np.exp(1j * rng.uniform(0, 6.28))   # % ασυμμετρία τάσης
    m = rng.integers(3, 10)
    size = rng.choice(3, m, p=p_size)
    base, comp = rng.uniform(0.4, 0.95, m), rng.random(m) < 0.25
    comp[0], comp[1] = False, True                         # τουλάχιστον μία αντλία και ένας συμπιεστής
    size[1] = min(size[1], 1)
    events, lab = [], np.zeros(n, int)
    mult, opened, forced = np.ones((m, n)), np.zeros((m, n), bool), np.zeros((m, n), bool)
    for kind, a in schedule(rng, on, comp):
        f, length = FAULTS.index(kind), LENGTH[kind]
        k = int(rng.choice(np.flatnonzero(comp if kind == "leak" else ~comp)))
        s = slice(a, min(a + length, n))
        ramp = np.minimum(np.arange(s.stop - s.start) / (5 * STEP), 1)
        if kind == "process":
            mult[k, s] = 1 - 0.30 * ramp
        elif kind == "bearing":
            mult[k, s] = 1 + 0.02 * np.arange(s.stop - s.start) / length
        elif kind == "open":
            opened[k, s] = True
        else:
            forced[k, s] = True
        lab[s] = f + 1
        events.append((j, kind, s.start, s.stop, k, SIZES[size[k]]))
    P, Q, S2, H = np.zeros(n), np.zeros(n), np.zeros(n, complex), np.zeros(n)
    Srated = sum(tab[SIZES[q]]["Srated"] for q in size)
    for k in range(m):
        T = tab[SIZES[size[k]]]
        x = np.clip(base[k] * prod * (1 + ar(rng, n, 0.9, 0.03)), 0.1, 1.05)
        if comp[k]:
            x = np.full(n, base[k])
        if opened[k].any():
            x = np.where(opened[k], np.minimum(x, 0.55), x)
        x = np.clip(x * mult[k], 0.1, 1.1)
        run = on.astype(float)
        if comp[k]:                                        # μέσος χρόνος υπό φορτίο στο τέταρτο
            run = run * np.clip(0.12 * prod / 0.8 + rng.normal(0, 0.04, n), 0, 1)
            run = np.where(forced[k] & on, 1.0, run)
        p, q = np.interp(x, GRID, T["P"]), np.interp(x, GRID, T["Q"]) * v**2
        o = opened[k] & on
        p = np.where(o, np.interp(x, GRID, T["Po"]), p)
        q = np.where(o, np.interp(x, GRID, T["Qo"]), q)
        P, Q = P + p * run, Q + q * run
        S2 += np.where(o, 0, run) * T["k2"] * v2 / 100 * T["Srated"]
        S2 += np.where(o, np.interp(x, GRID, T["S2o"]), 0) * np.exp(1j * (2.1 + rng.uniform(-0.3, 0.3)))
        H += np.where(o, np.interp(x, GRID, T["S2o"]) * H3_OPEN, 0)
    other = 0.12 * Srated * (0.4 + 0.6 * on) * (1 + ar(rng, n, 0.95, 0.10))
    P, Q = P + other, Q + 0.33 * other
    S2 += 0.05 * other * np.exp(1j * ar(rng, n, 0.98, 1.0))
    S = np.hypot(P, Q)
    base_h = (0.035 + 0.01 * rng.random()) * S * (1 + ar(rng, n, 0.95, 0.10))
    e = lambda a: 1 + rng.normal(0, a, n)                  # σφάλμα μέτρησης
    d = pd.DataFrame({"plant": j, "t": t, "hour": hour, "dow": dow, "P": P / Srated * e(.003),
                      "Q": Q / Srated * e(.005), "I2": np.abs(S2) / Srated * e(.01), "IUF": 100 * np.abs(S2) / S,
                      "THD": 100 * np.hypot(H, base_h) / S, "V": v, "V2": np.abs(v2),
                      "prod": prod * on * e(.02), "lab": lab, "on": on})
    ev = pd.DataFrame(events, columns=["plant", "kind", "a", "b", "motor", "size"])
    ev["share"] = [100 * tab[z]["Srated"] / Srated for z in ev["size"]]
    ev["Srated_MVA"] = Srated / 1e6
    return d, ev


RAW = ["P", "Q", "I2", "IUF", "THD", "V", "V2"]
CTX = ["hour", "dow", "V", "V2"]
TARGET = ["P", "Q", "I2", "THD"]


def residuals(d, ctx, tag):
    """Μοντέλο αναμενόμενης λειτουργίας ανά βιομηχανία, από τις 30 πρώτες υγιείς ημέρες."""
    tr = d["t"] < TRAIN * STEP
    x = d[ctx]
    for c in TARGET:
        m = HGR(max_iter=80, learning_rate=0.1, min_samples_leaf=30)
        fold = (d["t"] // STEP % 3).values                 # σφάλμα εκτός εκπαίδευσης για την κλίμακα
        r_tr = np.concatenate([d.loc[tr & (fold == k), c] - m.fit(x[tr & (fold != k)], d.loc[tr & (fold != k), c])
                               .predict(x[tr & (fold == k)]) for k in range(3)])
        z = (d[c] - m.fit(x[tr], d.loc[tr, c]).predict(x)) / r_tr.std()
        d[f"{tag}{c}"] = z
        if c == "P":
            d[f"{tag}exp"] = d[c] - z * r_tr.std()
        d[f"{tag}{c}_d"] = z.rolling(STEP, min_periods=8).mean()
        d[f"{tag}{c}_h"] = z.rolling(4, min_periods=1).mean()
    return [f"{tag}{c}{s}" for c in TARGET for s in ("", "_h", "_d")]


def one(j):
    d, ev = plant(j, tables())
    residuals(d, CTX, "r_")
    residuals(d, CTX + ["prod"], "p_")
    tr = d["t"] < TRAIN * STEP
    q = d.loc[tr]
    lo, hi = q["P"].quantile(.001), q["P"].quantile(.999)
    d["s_rule"] = np.maximum(d["P"] / hi, d["IUF"] / q["IUF"].quantile(.999))
    d["s_if"] = -IsolationForest(n_estimators=100, random_state=0).fit(q[RAW + ["hour"]]).score_samples(d[RAW + ["hour"]])
    return d, ev


def cols(tag):
    return [f"{tag}{c}{s}" for c in TARGET for s in ("", "_h", "_d")]


def fold_scores(args):
    d, te, name, feats = args
    a = d[~te & (d["t"] >= TRAIN * STEP)]
    m = HGC(max_iter=120, learning_rate=0.08, class_weight="balanced", random_state=0)
    # άγνωστες βιομηχανίες: εσωτερικό μισό για εκπαίδευση, μισό για ρύθμιση του ορίου
    half = a["plant"].values % 2 == 0
    m.fit(a.loc[half, feats], a.loc[half, "lab"])
    s = lambda z: 1 - m.predict_proba(z[feats])[:, 0]
    return name, d.index[te], s(d[te]), s(a[~half]), a[~half][["plant", "t", "lab"]]


def alarms(s, thr, plant, t):
    """Συναγερμοί που διαρκούν δύο συνεχόμενα τέταρτα, ομαδοποιημένοι ανά 24ωρο."""
    x = pd.DataFrame({"p": plant, "t": t, "a": s > thr})
    x["a"] = x["a"] & x.groupby("p")["a"].shift(fill_value=False)
    return x["a"].values


def rate(al, plant, t, lab):
    h = al & (lab == 0)
    days = pd.Series(plant[h].astype(str)) + "_" + pd.Series((t[h] // STEP).astype(str))
    healthy = (lab == 0).sum() / STEP / 30
    return days.nunique() / healthy                        # ημέρες με ψευδή συναγερμό ανά βιομηχανία-μήνα


def threshold(s, ref, far=0.5):
    lo, hi = s.min(), s.max()
    p, t, l = (ref[c].values for c in ("plant", "t", "lab"))
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rate(alarms(s, mid, p, t), p, t, l) > far else (lo, mid)
    return hi


METHODS = {"Σταθερά όρια": "s_rule", "Isolation Forest": "s_if", "Ταξινομητής": RAW + ["hour"],
           "Αναμενόμενη λειτουργία + ταξινομητής": cols("r_"),
           "Το ίδιο, με στοιχεία παραγωγής": cols("p_") + ["prod"]}


def main():
    with ProcessPoolExecutor(4) as ex:
        r = list(ex.map(one, range(N)))
        d = pd.concat([a for a, _ in r], ignore_index=True)
        ev = pd.concat([b for _, b in r], ignore_index=True)
        rng = np.random.default_rng(0)
        # ένα τετραγωνικό σχέδιο: 4 ομάδες βιομηχανιών, καθεμία ελέγχεται μία φορά
        g = pd.Series(rng.permutation(N) % 4)[d["plant"]].values
        jobs = [(d, g == k, n, f) for n, f in METHODS.items() if isinstance(f, list) for k in range(4)]
        res = list(ex.map(fold_scores, jobs))
    post = (d["t"] >= TRAIN * STEP).values
    rows, summ = [], []
    for name, f in METHODS.items():
        al = np.zeros(len(d), bool)
        for k in range(4):
            te = g == k
            if isinstance(f, str):
                ref = d[~te & post]
                thr, s = threshold(ref[f].values, ref), d.loc[te, f].values
            else:
                _, _, s, sr, ref = res[[i for i, q in enumerate(jobs) if q[2] == name][k]]
                thr = threshold(sr, ref)
            al[te] = alarms(s, thr, d.loc[te, "plant"].values, d.loc[te, "t"].values)
        x = d[post]
        far = rate(al[post], x["plant"].values, x["t"].values, x["lab"].values)
        d["al"] = al
        for i in range(len(ev)):
            e = ev.loc[i]
            base = e.plant * DAYS * STEP
            hit = np.flatnonzero(al[base + e.a: base + e.b])
            rows.append({**e.to_dict(), "method": name, "hit": len(hit) > 0,
                         "delay_h": hit[0] / 4 if len(hit) else np.nan})
        summ.append((name, far))
    t = pd.DataFrame(rows)
    t.round(2).to_csv(RES / "grid_ml_events.csv", index=False)
    s = t.groupby(["method", "kind"], sort=False)["hit"].mean().mul(100).unstack()
    s = s.join(t.groupby(["method", "kind"], sort=False)["delay_h"].median().unstack().add_suffix("_delay_h"))
    s["false_per_month"] = pd.Series(dict(summ))
    s.round(2).to_csv(RES / "grid_ml.csv")
    print(s.round(1).to_string())
    t["bin"] = pd.cut(t["share"], [0, 5, 20, 100], labels=["<5%", "5-20%", ">20%"])
    b = t.groupby(["method", "kind", "bin"], observed=True, sort=False)["hit"].agg(["mean", "size"])
    b["mean"] *= 100
    b.round(1).to_csv(RES / "grid_ml_share.csv")
    print(b["mean"].unstack().round(0).to_string(), "\n", b["size"].unstack().head(4))
    # παράδειγμα: βλάβη διεργασίας σε κινητήρα 10-25% της βιομηχανίας (η τελευταία μέθοδος του βρόχου)
    cont = d.groupby("plant")["on"].mean() == 1
    q = t[t.plant.map(cont) & (t.method == list(METHODS)[-1]) & (t.kind == "process") & t.hit & t.share.between(10, 25)
          & (t.delay_h > 12)].iloc[0]
    w = d[(d["plant"] == q.plant) & d["t"].between(q.a - 2 * STEP, q.b + 2 * STEP)]
    w[["t", "P", "p_exp", "p_P_d", "lab", "al"]].round(4).to_csv(RES / "grid_ml_example.csv", index=False)
    print(q)


if __name__ == "__main__":
    main()
