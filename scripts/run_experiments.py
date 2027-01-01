"""Όλα τα πειράματα της εργασίας. Γράφει πίνακες CSV/JSON στο results/."""
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motorgrid.data import FS, RECORDINGS, load  # noqa: E402
from motorgrid.features import A, extract, grid_frequency, phasors, sequences, synchronise  # noqa: E402
from motorgrid.segments import CURRENT, PQ, SEGMENTS, VOLTAGE, feature_table  # noqa: E402

DATA, RES = ROOT / "data", ROOT / "results"
SEED = 0
VREF = 275.0
HEALTHY = ["H0a", "H0b", "H4", "H8"]
BEARING = ["B0a", "B0b", "B4", "B8"]


# --- 1. Αποτύπωμα στο δίκτυο -------------------------------------------------
def characterise(df):
    cols = ["V", "I", "P", "Q", "PF", "VUF", "IUF", "THDi", "THDv", "I3", "I5", "I7"]
    t = df.groupby("segment", sort=False)[cols].mean()
    t.round(4).to_csv(RES / "characterisation.csv")
    return t


# --- 2. Τόπος P-Q ------------------------------------------------------------
def circle(p, q):
    """Κύκλος από σημεία (διάγραμμα κύκλου ασύγχρονης μηχανής), ελάχιστα τετράγωνα."""
    M = np.column_stack([2 * p, 2 * q, np.ones_like(p)])
    a, b, c = np.linalg.lstsq(M, p**2 + q**2, rcond=None)[0]
    return a, b, np.sqrt(c + a * a + b * b)


def pq_locus(df):
    d = df[df["class"].isin(["healthy", "bearing"])].copy()
    k = (VREF / d["V"]) ** 2
    d["Pn"], d["Qn"] = d["P"] * k, d["Q"] * k
    m = d.groupby("segment", sort=False)[["Pn", "Qn"]].mean()
    a, b, r = circle(m.loc[HEALTHY, "Pn"].values, m.loc[HEALTHY, "Qn"].values)
    m["Q_circle"] = b - np.sqrt(r**2 - (m["Pn"] - a) ** 2)
    m["residual_var"] = m["Qn"] - m["Q_circle"]
    m["residual_pct"] = 100 * m["residual_var"] / m["Qn"]
    m.round(3).to_csv(RES / "pq_locus.csv")
    return m, (a, b, r)


# --- 3. Ταχύτητα από το ρεύμα (γραμμές f - fr, f + fr) -----------------------
def sensorless_speed():
    rows = []
    for name in HEALTHY + BEARING:
        rec, t0, t1, _ = SEGMENTS[name]
        v, i = load(rec, DATA)
        sl = slice(int(t0 * FS), int(t1 * FS))
        f = grid_frequency(v[sl, 2], FS)
        w = np.hanning(sl.stop - sl.start)[:, None]
        n = 4 * len(w)
        s = np.sqrt((np.abs(np.fft.rfft(i[sl] * w, n=n, axis=0)) ** 2).mean(axis=1))
        fr_axis = np.fft.rfftfreq(n, 1 / FS)
        # άθροισμα των δύο πλευρικών γραμμών για κάθε υποψήφια συχνότητα δρομέα
        cand = np.arange(17.0, 24.8, 0.01)
        score = np.interp(f - cand, fr_axis, s) * np.interp(f + cand, fr_axis, s)
        fr = cand[np.argmax(score)]
        # οι δημοσιευμένες ταχύτητες των 2 και 7 αφορούν τη λειτουργία με δύο φάσεις
        pub = RECORDINGS[rec][3] if rec not in (2, 7) else np.nan
        rows.append((name, 60 * fr, pub, 100 * (1 - 2 * fr / f)))
    t = pd.DataFrame(rows, columns=["segment", "rpm_est", "rpm_published", "slip_pct"])
    t.round(2).to_csv(RES / "speed.csv", index=False)
    return t


# --- 4. Απώλεια φάσης: καθυστέρηση και ψευδείς συναγερμοί --------------------
def sliding_iuf(i, step=50, n=1000):
    """IUF κυλιόμενου παραθύρου ενός κύκλου ανά 1 ms. Χρόνος = τέλος παραθύρου."""
    ref = np.exp(-2j * np.pi * 50 * np.arange(len(i)) / FS)[:, None]
    c = np.vstack([np.zeros((1, 3)), np.cumsum(i * ref, axis=0)])
    end = np.arange(n, len(i) + 1, step)
    p = (c[end] - c[end - n]).T * np.sqrt(2) / n
    ip, in_ = sequences(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        iuf = 100 * np.abs(in_) / np.abs(ip)
    iuf[np.sqrt((np.abs(p) ** 2).mean(axis=0)) < 0.1] = 0.0   # κινητήρας εκτός
    return end / FS, iuf


def loss_interval(i):
    """Διάστημα στο οποίο το ρεύμα της φάσης Β μένει μηδενικό (όριο 0.06 A σε μέσο όρο 1 ms)."""
    ib = np.convolve(i[:, 1], np.ones(50) / 50, "same")
    big = np.flatnonzero(np.abs(ib) > 0.06)
    k = np.argmax(np.diff(big))
    return big[k] / FS, big[k + 1] / FS


def phase_loss():
    traces, events = {}, {}
    for rec in (1, 2, 3, 4, 6, 7, 8, 9):
        _, i = load(rec, DATA)
        traces[rec] = sliding_iuf(i)
        if rec in (2, 7):
            events[rec] = loss_interval(i)
    rows = []
    for thr in (10, 20, 30, 40, 50):
        for hold in (0, 20):
            r = {"threshold_pct": thr, "hold_ms": hold}
            fa_s = 0.0
            fa_n = 0
            for rec, (t, u) in traces.items():
                al = u > thr
                if hold:   # συναγερμός μόνο αν η υπέρβαση διαρκεί `hold` ms
                    al = np.convolve(al, np.ones(hold + 1), "full")[: len(al)] >= hold + 0.5
                quiet = np.ones(len(t), bool)
                if rec in events:
                    a, b = events[rec]
                    r[f"delay_ms_rec{rec}"] = 1000 * (t[np.argmax(al & (t > a))] - a)
                    quiet = (t < a) | (t > b + 0.02 + hold / 1000)
                fa = al & quiet
                fa_s += fa.sum() * 1e-3
                fa_n += int((np.diff(np.r_[0, fa.astype(int)]) == 1).sum())
            r["false_alarms"], r["false_alarm_s"] = fa_n, fa_s
            rows.append(r)
    t = pd.DataFrame(rows)
    t.round(3).to_csv(RES / "phase_loss.csv", index=False)
    np.savez_compressed(RES / "iuf_traces.npz",
                        **{f"r{k}": np.vstack(v) for k, v in traces.items()},
                        events=np.array([events[2], events[7]]))
    return t, events


# --- 5. Ανίχνευση ανωμαλιών χωρίς επίβλεψη ----------------------------------
class Mahalanobis:
    def fit(self, x):
        self.c = LedoitWolf().fit(x)
        return self

    def score_samples(self, x):
        return -self.c.mahalanobis(x)


def detectors():
    return {
        "Mahalanobis": Mahalanobis(),
        "Isolation Forest": IsolationForest(n_estimators=300, random_state=SEED),
        "One-Class SVM": OneClassSVM(nu=0.01, gamma="scale"),
    }


def unsupervised(df):
    feats = PQ + CURRENT
    groups = {"0": ["H0a", "H0b"], "0.4": ["H4"], "0.8": ["H8"]}
    part = df.groupby("segment").cumcount() / df.groupby("segment")["t"].transform("size")
    rows = []
    # Σενάριο Α: όλα τα φορτία γνωστά, εκπαίδευση στο πρώτο 60% κάθε καταγραφής
    # Σενάριο Β: ένα φορτίο λείπει από την εκπαίδευση
    plans = [("A", None)] + [("B", g) for g in groups]
    for plan, out in plans:
        known = [s for g, ss in groups.items() if g != out for s in ss]
        train = df["segment"].isin(known) & (part < 0.6)
        sc = StandardScaler().fit(df.loc[train, feats])
        xtr = sc.transform(df.loc[train, feats])
        tests = {"healthy (known loads)": df["segment"].isin(known) & (part >= 0.6)}
        if out:
            tests["healthy (unseen load)"] = df["segment"].isin(groups[out])
        for s in ("B0a", "B0b", "B4", "B8", "H-1ph", "B-1ph"):
            tests[s] = df["segment"] == s
        for name, det in detectors().items():
            det.fit(xtr)
            thr = np.quantile(det.score_samples(xtr), 0.01)
            for tn, m in tests.items():
                flag = det.score_samples(sc.transform(df.loc[m, feats])) < thr
                rows.append((plan, out or "-", name, tn, int(m.sum()), 100 * flag.mean()))
    t = pd.DataFrame(rows, columns=["scenario", "left_out", "detector", "test", "n", "flagged_pct"])
    t.round(2).to_csv(RES / "unsupervised.csv", index=False)
    return t


# --- 6. Ταξινόμηση με επίβλεψη και έλεγχος διαρροής --------------------------
def models():
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RF": RandomForestClassifier(200, random_state=SEED, n_jobs=4),
    }


def supervised(df):
    d = df[df["class"].isin(["healthy", "bearing"])].reset_index(drop=True)
    y = (d["class"] == "bearing").astype(int).values
    seg = d["segment"].values
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    sets = {"PQ": PQ, "current": CURRENT, "PQ+current": PQ + CURRENT, "voltage": VOLTAGE}
    rows, detail = [], []
    for sn, cols in sets.items():
        x = d[cols].values
        for mn, mk in models().items():
            rnd = balanced_accuracy_score(y, cross_val_predict(mk, x, y, cv=cv))
            pair = []
            for h, b in itertools.product(HEALTHY, BEARING):
                # οι δύο καταγραφές χωρίς φορτίο κάθε κινητήρα κρύβονται μαζί
                hh = ["H0a", "H0b"] if h.startswith("H0") else [h]
                bb = ["B0a", "B0b"] if b.startswith("B0") else [b]
                if h == "H0b" or b == "B0b":
                    continue
                te = np.isin(seg, hh + bb)
                mk.fit(x[~te], y[~te])
                acc = balanced_accuracy_score(y[te], mk.predict(x[te]))
                pair.append(acc)
                detail.append((sn, mn, hh[0][:2], bb[0][:2], acc))
            rows.append((sn, mn, 100 * rnd, 100 * np.mean(pair), 100 * np.min(pair)))
    t = pd.DataFrame(rows, columns=["features", "model", "random_split", "unseen_load_mean", "unseen_load_min"])
    t.round(2).to_csv(RES / "supervised.csv", index=False)
    pd.DataFrame(detail, columns=["features", "model", "healthy_out", "bearing_out", "bal_acc"]
                 ).round(4).to_csv(RES / "supervised_detail.csv", index=False)

    # Αυθαίρετες ετικέτες ανά καταγραφή: 35 διαφορετικοί χωρισμοί των 8 τμημάτων
    segs = HEALTHY + BEARING
    x = d[PQ + CURRENT].values
    accs = []
    for c in itertools.combinations(segs[1:], 3):
        yy = np.isin(seg, (segs[0],) + c).astype(int)
        real = set((segs[0],) + c) == set(HEALTHY)
        if real:
            continue
        clf = RandomForestClassifier(50, random_state=SEED, n_jobs=4)
        accs.append(balanced_accuracy_score(yy, cross_val_predict(clf, x, yy, cv=cv)))
    ctrl = {"n": len(accs), "mean": 100 * np.mean(accs), "min": 100 * np.min(accs)}
    return t, ctrl


# --- 7. Παρατηρησιμότητα στον κοινό ζυγό (ημισυνθετικό) ----------------------
def current_phasors(name, cycles=10):
    """Φασιθέτες ρεύματος ανά παράθυρο, με αναφορά φάσης τη V_ca."""
    rec, t0, t1, _ = SEGMENTS[name]
    v, i = load(rec, DATA)
    v, i = v[int(t0 * FS): int(t1 * FS)], i[int(t0 * FS): int(t1 * FS)]
    f = grid_frequency(v[:, 2], FS)
    L, out, a = cycles * FS / f, [], 0.0
    while a + L + 3 < len(v):
        s = slice(int(a), int(a + L) + 3)
        V = phasors(synchronise(v[s], f, FS, cycles))[cycles]
        I = phasors(synchronise(i[s], f, FS, cycles))[cycles]
        out.append(I * np.exp(-1j * np.angle(V[2])))
        a += L
    return np.array(out)


def feeder(max_n=200, trials=400):
    rng = np.random.default_rng(SEED)
    pool = [current_phasors(s) for s in HEALTHY]
    lost = current_phasors("H-1ph")
    pre = current_phasors("H0b")
    rows = []
    for n in (1, 2, 5, 10, 20, 50, 100, max_n):
        iuf0, iuf1, d_ok, d_ev = [], [], [], []
        for _ in range(trials):
            tot0 = np.zeros(3, complex)
            tot1 = np.zeros(3, complex)
            for _ in range(n - 1):
                p = pool[rng.integers(len(pool))]
                k = rng.integers(len(p) - 1)
                tot0 += p[k]
                tot1 += p[k + 1]
            k = rng.integers(len(pre) - 1)
            before, same, after = tot0 + pre[k], tot1 + pre[k + 1], tot1 + lost[rng.integers(len(lost))]
            q = [sequences(z) for z in (before, same, after)]
            iuf0.append(100 * abs(q[1][1]) / abs(q[1][0]))
            iuf1.append(100 * abs(q[2][1]) / abs(q[2][0]))
            d_ok.append(abs(q[1][1] - q[0][1]))
            d_ev.append(abs(q[2][1] - q[0][1]))
        rows.append((n, np.mean(iuf0), np.mean(iuf1), 1000 * np.quantile(d_ok, 0.99),
                     1000 * np.quantile(d_ev, 0.01)))
    t = pd.DataFrame(rows, columns=["n_motors", "iuf_normal", "iuf_fault", "dI2_normal_p99_mA",
                                    "dI2_fault_p01_mA"])
    t.round(3).to_csv(RES / "feeder.csv", index=False)
    return t


# --- 8. Εκκίνηση -------------------------------------------------------------
def startup():
    rows = []
    for rec in (1, 6):
        v, i = load(rec, DATA)
        n = 1000
        irms = np.sqrt((i.reshape(-1, n, 3) ** 2).mean(axis=(1, 2)))
        p = (v[:, 0] * i[:, 0] - v[:, 1] * i[:, 2]).reshape(-1, n).mean(axis=1)
        on = int(np.argmax(irms > 0.1))
        ss = irms[-100:].mean()
        dur = int(np.flatnonzero(irms[on:] > 1.1 * ss)[-1]) + 1
        rows.append((rec, irms.max(), irms.max() / ss, dur / 50, p[on:on + dur].sum() / 50))
    t = pd.DataFrame(rows, columns=["rec", "I_start_rms", "ratio", "duration_s", "energy_J"])
    t.round(3).to_csv(RES / "startup.csv", index=False)
    return t


def stall(events):
    """Μετά την απώλεια φάσης: ο κινητήρας συνεχίζει ή σταματά;

    Σε ακίνητο δρομέα δεν επάγεται τάση στην ανοικτή φάση, άρα |Vab|/|Vca| = 0.5
    και η αντίσταση |Vca|/|Ia| ισούται με εκείνη της καταγραφής 5 (ακίνητος).
    """
    def track(rec):
        v, i = load(rec, DATA)
        r = lambda x: np.sqrt((x.reshape(-1, 1000) ** 2).mean(axis=1))  # noqa: E731
        t = (np.arange(1000) + 1) / 50
        return t, r(v[:, 0]) / np.maximum(r(v[:, 2]), 1), r(v[:, 2]) / np.maximum(r(i[:, 0]), 0.01), r(i[:, 0])
    t, _, z, _ = track(5)
    rows = [("5", np.nan, z[(t > 12) & (t < 15)].mean(), np.nan, np.nan)]
    for rec, (a, b) in events.items():
        t, ratio, z, ia = track(rec)
        end = (t > b - 2) & (t < b - 0.1)
        hit = np.flatnonzero((t > a) & (t < b) & (ratio < 0.51))
        rows.append((str(rec), ratio[end].mean(), z[end].mean(), ia[end].mean() / ia[(t > 1) & (t < 6)].mean(),
                     t[hit[0]] - a if len(hit) else np.nan))
    t = pd.DataFrame(rows, columns=["rec", "Vab_over_Vca", "Z_ohm", "I_ratio", "time_to_stall_s"])
    t.round(3).to_csv(RES / "stall.csv", index=False)
    return t


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    RES.mkdir(exist_ok=True)
    df = feature_table(DATA)
    df.round(6).to_csv(RES / "features.csv", index=False)
    summary = {"windows": df["segment"].value_counts(sort=False).to_dict()}
    print(characterise(df).round(3).T.to_string(), "\n")
    m, circ = pq_locus(df)
    summary["circle"] = [float(c) for c in circ]
    print(m.round(2), circ, "\n")
    print(sensorless_speed().round(1), "\n")
    t, ev = phase_loss()
    summary["phase_loss_events"] = {str(k): [float(x) for x in v] for k, v in ev.items()}
    print(t.round(2).to_string(), ev, "\n")
    print(stall(ev).round(2), "\n")
    u = unsupervised(df)
    print(u.pivot_table(index=["scenario", "left_out", "test"], columns="detector",
                        values="flagged_pct", sort=False).round(1).to_string(), "\n")
    s, ctrl = supervised(df)
    summary["arbitrary_labels"] = ctrl
    print(s.round(1), ctrl, "\n")
    print(feeder().round(2), "\n")
    print(startup().round(2))
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
