"""Σύγκριση μεθόδων ανίχνευσης σε πραγματικές μετρήσεις: αντλίες και συμπιεστής.

Αντλίες: κάθε υγιής περίοδος μένει με τη σειρά εκτός εκπαίδευσης. Οι μέθοδοι με επίβλεψη
ελέγχονται σε στάδιο βλάβης που δεν έχουν δει.
Συμπιεστής: εκπαίδευση χωρίς επίβλεψη στον Φεβρουάριο, με επίβλεψη αφήνοντας μία βλάβη εκτός.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_compressor import FAILURES, LOADED  # noqa: E402

RES = ROOT / "results"
FEATS = ["P", "Q", "PF", "IUF", "THDi", "I5", "I7"]
PROCESS = ("impeller", "cavitation")


class Maha:
    def fit(self, x):
        self.s = StandardScaler().fit(x)
        self.m = LedoitWolf().fit(self.s.transform(x))
        return self

    def score_samples(self, x):
        return -self.m.mahalanobis(self.s.transform(x))


UNSUP = {"Mahalanobis": Maha,
         "Isolation Forest": lambda: IsolationForest(n_estimators=200, random_state=0),
         "One-Class SVM": lambda: make_pipeline(StandardScaler(), OneClassSVM(nu=0.02, gamma="scale"))}
SUP = {"Λογιστική παλινδρόμηση": lambda: make_pipeline(StandardScaler(), LogisticRegression(
           max_iter=3000, class_weight="balanced")),
       "Random Forest": lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=0, n_jobs=1)}


def pumps_set(only):
    d = pd.read_csv(RES / "pump_features.csv")
    out = []
    for name, g in d[d["set"] == only].groupby("set"):
        H = ["healthy-1", "healthy-2", "healthy-3"]
        proc = [c for c in g.cond.unique() if c.startswith(PROCESS)]
        mech = [c for c in g.cond.unique() if not c.startswith(PROCESS) and not c.startswith("healthy")
                and c != "new-motor"]
        for h in H:
            tr, te = g[g.cond.isin(set(H) - {h})], g[g.cond == h]
            ref = tr["P"].mean()
            hit = {"Όριο ±3% στην ισχύ": lambda x: (x["P"] / ref - 1).abs() > 0.03}
            for k, f in UNSUP.items():
                m = f().fit(tr[FEATS].values)
                q = np.quantile(m.score_samples(tr[FEATS].values), 0.01)
                hit[k] = lambda x, m=m, q=q: pd.Series(m.score_samples(x[FEATS].values) < q, index=x.index)
            for k, f in hit.items():
                for kind, cs in (("υγιής", [h]), ("διεργασία", proc), ("μηχανική", mech)):
                    for c in cs:
                        out.append((name, k, kind, c, 100 * f(g[g.cond == c]).mean()))
            for k, f in SUP.items():
                for kind, cs in (("διεργασία", proc), ("μηχανική", mech)):
                    for c in cs:                      # το στάδιο c δεν υπάρχει στην εκπαίδευση
                        a = pd.concat([tr, g[g.cond.isin(set(cs) - {c})]])
                        m = f().fit(a[FEATS].values, ~a.cond.str.startswith("healthy"))
                        out.append((name, k, kind, c, 100 * m.predict(g[g.cond == c][FEATS].values).mean()))
                        out.append((name, k, f"υγιής ({kind})", h, 100 * m.predict(te[FEATS].values).mean()))
    return out


def pumps_table(out):
    t = pd.DataFrame(out, columns=["set", "method", "kind", "cond", "alarm_pct"])
    t.round(2).to_csv(RES / "ml_pumps_detail.csv", index=False)
    s = t.groupby(["set", "method", "kind"])["alarm_pct"].mean().unstack().round(1)
    s.to_csv(RES / "ml_pumps.csv")
    print(s.to_string())


def windows():
    """Μεγέθη της τελευταίας ώρας, κάθε 10 λεπτά, μόνο από το ρεύμα του κινητήρα."""
    d = pd.read_csv(ROOT / "data" / "metropt3.csv", usecols=["timestamp", "Motor_current"],
                    parse_dates=["timestamp"]).set_index("timestamp")["Motor_current"]
    load = d > LOADED
    b = pd.DataFrame({"n": d.resample("10min").size(), "load": load.resample("10min").mean(),
                      "starts": (load & ~load.shift(fill_value=False)).resample("10min").sum(),
                      "I": d.where(load).resample("10min").median(), "mean": d.resample("10min").mean(),
                      "std": d.resample("10min").std()})
    r = b.rolling(6, min_periods=6)
    w = pd.DataFrame({"load": r["load"].mean(), "load_min": r["load"].min(), "starts": r["starts"].sum(),
                      "I": b["I"].ffill(limit=6).rolling(6, min_periods=1).median(), "mean": r["mean"].mean(),
                      "std": r["std"].mean()})
    w = w[(b["n"].rolling(6).min() >= 30)].dropna()
    w.index = w.index + pd.Timedelta("10min")          # τέλος παραθύρου
    return w


def compressor():
    w = windows()
    f = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in FAILURES]
    lab = np.zeros(len(w), int)
    for k, (a, b) in enumerate(f):
        lab[(w.index > a) & (w.index <= b + pd.Timedelta("1h"))] = k + 1
    feb = w.index < "2020-03-01"
    test = ~feb
    score = {"Όριο: φορτίο πάνω από 50% της ώρας": (w["load"].values, 0.5)}
    for k, g in UNSUP.items():
        m = g().fit(w[feb].values)
        s = -m.score_samples(w.values)
        score[k] = (s, s[feb].max())                   # κανένας συναγερμός στον Φεβρουάριο
    for k, g in SUP.items():
        s = np.zeros(len(w))
        week = w.index.isocalendar().week.values.astype(int)
        for j in range(1, 5):                          # μία βλάβη και το 1/4 των εβδομάδων εκτός
            out = (lab == j) | ((lab == 0) & (week % 4 == j - 1))
            m = g().fit(w[~out].values, lab[~out] > 0)
            s[out] = m.predict_proba(w[out].values)[:, 1]
        score[k] = (s, 0.5)
    rows = []
    for k, (s, q) in score.items():
        al = pd.Series(s > q, index=w.index)[test]
        l = lab[test]
        delay = []
        for j, (a, _) in enumerate(f, 1):
            x = al[(l == j) & al.values]
            delay.append((x.index[0] - a).total_seconds() / 60 if len(x) else np.nan)
        o = al[(l == 0) & al.values].index.to_series()
        ev = int((o.diff() > pd.Timedelta("6h")).sum() + (len(o) > 0))
        rows.append((k, np.isfinite(delay).sum(), *delay, ev, o.dt.date.nunique(),
                     100 * al[l == 0].mean()))
    t = pd.DataFrame(rows, columns=["method", "detected", "d1", "d2", "d3", "d4", "events_outside",
                                    "days_outside", "time_outside_pct"]).round(1)
    t.to_csv(RES / "ml_compressor.csv", index=False)
    print(len(w), "\n", t.to_string())


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        jobs = [ex.submit(pumps_set, n) for n in ("Motor-2_100", "Motor-2_50", "Motor-4_70")]
        c = ex.submit(compressor)
        pumps_table([r for j in jobs for r in j.result()])
        c.result()
