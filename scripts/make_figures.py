"""Γραφήματα της εργασίας (PDF, διανυσματικά) από τα results/ και τα data/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motorgrid.data import FS, load  # noqa: E402
from motorgrid.segments import SEGMENTS  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "results" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "axes.titlesize": 9, "axes.titlelocation": "left",
    "pdf.fonttype": 42,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=130)
    plt.close(fig)


def waveforms():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for a, (rec, t0, title) in zip(ax, [(4, 10, "Υγιής, 0,8 Nm"), (9, 10, "Βλάβη ρουλεμάν, 0,8 Nm"),
                                        (2, 12, "Υγιής, ανοικτή φάση Β")]):
        _, i = load(rec, ROOT / "data")
        s = slice(int(t0 * FS), int((t0 + 0.04) * FS))
        for k, (c, n) in enumerate(zip((BLUE, ORANGE, AQUA), "ABC")):
            a.plot(np.arange(s.stop - s.start) / FS * 1000, i[s, k], color=c, label=f"Φάση {n}")
        a.set_title(title)
        a.set_xlabel("Χρόνος (ms)")
    ax[0].set_ylabel("Ρεύμα (A)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"waveforms.{ext}", dpi=130, bbox_inches="tight")
    plt.close(fig)


def pq():
    m = pd.read_csv(RES / "pq_locus.csv", index_col=0)
    a, b, r = json.loads((RES / "summary.json").read_text())["circle"]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    p = np.linspace(55, 295, 200)
    ax.plot(p, b - np.sqrt(r**2 - (p - a) ** 2), color=GREY, lw=1.2, ls="--",
            label="Κύκλος από τα υγιή σημεία")
    for names, c, mk, lab in ((["H0a", "H0b", "H4", "H8"], BLUE, "o", "Υγιής"),
                              (["B0a", "B0b", "B4", "B8"], ORANGE, "s", "Βλάβη ρουλεμάν")):
        ax.plot(m.loc[names, "Pn"], m.loc[names, "Qn"], mk, color=c, ms=8, mec="white", label=lab)
    txt = {"H0a": ("0 Nm", (-2, -15)), "H4": ("0,4 Nm", (-4, -15)), "H8": ("0,8 Nm", (4, -14)),
           "B0a": ("0 Nm", (-22, 9)), "B4": ("0,4 Nm", (-34, 9)), "B8": ("0,8 Nm", (-42, 4))}
    for n, (t, o) in txt.items():
        ax.annotate(t, m.loc[n, ["Pn", "Qn"]], xytext=o, textcoords="offset points",
                    color=GREY, fontsize=8)
    ax.set_xlabel("Ενεργός ισχύς P (W), ανηγμένη στα 275 V")
    ax.set_ylabel("Άεργος ισχύς Q (var)")
    ax.legend(loc="upper left")
    save(fig, "pq_locus")


def phase_loss():
    z = np.load(RES / "iuf_traces.npz")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.3, 1]})
    for (rec, c, lab), ev in zip(((2, BLUE, "Υγιής"), (7, ORANGE, "Βλάβη ρουλεμάν")), z["events"]):
        t, u = z[f"r{rec}"]
        ax[0].plot(t[::20], np.minimum(u[::20], 110), color=c, label=lab)
        m = (t > ev[0] - 0.01) & (t < ev[0] + 0.04)
        ax[1].plot((t[m] - ev[0]) * 1000, u[m], color=c, label=lab)
    for a in ax:
        a.axhline(30, color=GREY, lw=1, ls="--")
        a.set_ylim(0, 115)
    ax[0].text(0.2, 34, "όριο 30%", color=GREY, fontsize=8)
    ax[0].set(xlabel="Χρόνος (s)", ylabel="Ασυμμετρία ρεύματος I₂/I₁ (%)", title="Όλη η καταγραφή")
    ax[1].set(xlabel="Χρόνος από το άνοιγμα της φάσης (ms)", title="Γύρω από το συμβάν")
    ax[1].legend(loc="lower right")
    save(fig, "phase_loss")


def leakage():
    s = pd.read_csv(RES / "supervised.csv").query("model=='LR'").set_index("features")
    names = {"PQ": "P, Q, cosφ", "current": "Φάσμα και\nασυμμετρία ρεύματος",
             "PQ+current": "Όλα τα μεγέθη\nτου κινητήρα", "voltage": "Μόνο τάση\n(αρνητικός έλεγχος)"}
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    x = np.arange(4)
    for k, (col, c, lab) in enumerate((("random_split", BLUE, "Τυχαίος διαχωρισμός παραθύρων"),
                                       ("unseen_load_mean", ORANGE, "Άγνωστο φορτίο στον έλεγχο"))):
        v = s.loc[list(names), col].values
        ax.bar(x + (k - 0.5) * 0.36, v, 0.33, color=c, label=lab)
        for xx, vv in zip(x, v):
            ax.text(xx + (k - 0.5) * 0.36, vv + 1.5, f"{vv:.1f}".replace(".", ","), ha="center", fontsize=8)
    ax.axhline(50, color=GREY, lw=1, ls="--")
    ax.text(3.47, 51.5, "τύχη", color=GREY, fontsize=8, ha="left")
    ax.set_xlim(-0.5, 3.75)
    ax.set_xticks(x, names.values())
    ax.set_ylabel("Ισοσταθμισμένη ακρίβεια (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 25))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "leakage")


def feeder():
    t = pd.read_csv(RES / "feeder.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(t.n_motors, t.iuf_fault, "-o", color=ORANGE, ms=5, label="Ένας κινητήρας χωρίς φάση")
    ax[0].plot(t.n_motors, t.iuf_normal, "-o", color=BLUE, ms=5, label="Κανονική λειτουργία")
    ax[0].axhline(30, color=GREY, lw=1, ls="--")
    ax[0].text(200, 32, "όριο 30%", color=GREY, fontsize=8, ha="right")
    ax[0].set(xscale="log", ylabel="I₂/I₁ στον ζυγό (%)", title="Σχετική ασυμμετρία")
    ax[1].plot(t.n_motors, t.dI2_fault_p01_mA, "-o", color=ORANGE, ms=5)
    ax[1].plot(t.n_motors, t.dI2_normal_p99_mA, "-o", color=BLUE, ms=5)
    ax[1].set(xscale="log", yscale="log", ylabel="|ΔI₂| (mA)", title="Μεταβολή σε 200 ms")
    for a in ax:
        a.set_xticks([1, 10, 100], ["1", "10", "100"])
        a.set_xlabel("Πλήθος κινητήρων στον ζυγό")
    ax[1].set_yticks([1, 10, 100], ["1", "10", "100"])
    ax[0].legend(loc="upper right")
    save(fig, "feeder")


GROUPS = [("Υγιής", "healthy"), ("Ρουλεμάν", "bearing"), ("Μπάρα δρομέα", "broken"),
          ("Βραχυκύκλωμα στάτη", "stator"), ("Χαλαρή έδραση", ("soft", "loose")),
          ("Φθορά πτερωτής", "impeller")]
GROUPS4 = [("Υγιής", "healthy"), ("Απευθυγράμμιση", "align"), ("Αζυγοσταθμία", "unbalance"),
           ("Ζεύξη", "coupling"), ("Κυρτός άξονας", "bent"),
           ("Σπηλαίωση, αναρρόφηση", "cavitation-suction"),
           ("Σπηλαίωση, κατάθλιψη", "cavitation-discharge")]


def pumps():
    d = pd.read_csv(RES / "pump_conditions.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1]})
    for a, groups, sets, title in (
            (ax[0], GROUPS, (("Motor-2_100", BLUE, "o", "100% στροφές", -0.13),
                             ("Motor-2_50", ORANGE, "s", "50% στροφές", 0.13)), "Αντλία 11 kW"),
            (ax[1], GROUPS4, (("Motor-4_70", BLUE, "o", "70% στροφές", 0),), "Αντλία 22 kW")):
        for name, c, mk, lab, off in sets:
            g = d[d.set == name]
            for k, (_, pre) in enumerate(groups):
                v = g[g.cond.str.startswith(pre)]["dP_pct"]
                a.plot(v, np.full(len(v), k + off), mk, color=c, ms=5.5, mec="white", mew=0.6,
                       label=lab if k == 0 else None)
        a.axvspan(-1.5, 1.5, color=GRID, lw=0, zorder=0)
        a.set_yticks(range(len(groups)), [n for n, _ in groups])
        a.invert_yaxis()
        a.set(title=title, xlabel="Μεταβολή ενεργού ισχύος (%)")
        a.grid(axis="y", visible=False)
    ax[0].legend(loc="lower left", fontsize=8, handletextpad=0.2, bbox_to_anchor=(0, 0.52))
    ax[0].set_xlim(-10.5, 4)
    save(fig, "pumps")


def compressor():
    d = pd.read_csv(RES / "compressor_daily.csv", parse_dates=["day"])
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    fail = pd.to_datetime(["2020-04-18", "2020-05-30", "2020-06-05", "2020-06-06", "2020-06-07",
                           "2020-07-15"])
    f = d.day.isin(fail)
    ax.bar(d.day[~f], 100 * d["mean"][~f], width=0.9, color=BLUE, label="Χωρίς καταγεγραμμένη βλάβη")
    ax.bar(d.day[f], 100 * d["mean"][f], width=1.6, color=ORANGE, label="Ημέρα με καταγεγραμμένη διαρροή αέρα")
    ax.set_ylabel("Χρόνος υπό φορτίο (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xticks(pd.date_range("2020-02-01", "2020-09-01", freq="MS"),
                  ["Φεβ", "Μαρ", "Απρ", "Μάι", "Ιουν", "Ιουλ", "Αυγ", "Σεπ"])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    save(fig, "compressor")


def open_phase_large():
    t = pd.read_csv(RES / "large_open_phase.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for (m, g), c in zip(t.groupby("motor", sort=False), (BLUE, ORANGE, AQUA)):
        ax[0].plot(100 * g.load, 100 * g.I_after_pu, color=c, label=m)
        ax[1].plot(100 * g.load, g.dP_pct, color=c, label=m)
    ax[0].axhline(100, color=GREY, lw=1, ls="--")
    ax[0].text(101, 89, "ονομαστικό ρεύμα", ha="right", color=GREY, fontsize=8)
    ax[0].set(xlabel="Φορτίο (%)", ylabel="Ρεύμα (% του ονομαστικού)", title="Ρεύμα στις δύο φάσεις που μένουν")
    ax[1].set(xlabel="Φορτίο (%)", ylabel="Μεταβολή P (%)", title="Μεταβολή ενεργού ισχύος", ylim=(0, 11))
    ax[1].legend(loc="upper left")
    save(fig, "open_phase_large")


def fingerprint():
    """Μεταβολή P, Q και THD ανά βλάβη στις δύο αντλίες (μετρημένα)."""
    d = pd.read_csv(RES / "pump_conditions.csv")
    a, c = d[d.set == "Motor-2_100"].set_index("cond"), d[d.set == "Motor-4_70"].set_index("cond")
    rows = []
    for t, pre, lab in ((a, "bearing", "Ρουλεμάν"), (a, "broken", "Μπάρα δρομέα"), (a, "stator", "Βραχυκύκλωμα στάτη"),
                        (c, "align", "Απευθυγράμμιση"), (c, "bent", "Κυρτός άξονας"),
                        (a, "impeller-3", "Φθορά πτερωτής (3ο στάδιο)"),
                        (c, "cavitation-suction-2", "Σπηλαίωση (2ο στάδιο)"),
                        (c, "cavitation-suction-4", "Σπηλαίωση (4ο στάδιο)")):
        x = t[t.index.str.startswith(pre)]
        h = t.loc[["healthy-1", "healthy-2", "healthy-3"]]
        rows.append((lab, x.dP_pct.mean(), x.dQ_pct.mean(), x.THDi.mean() - h.THDi.mean()))
    r = pd.DataFrame(rows, columns=["lab", "P", "Q", "THD"])
    r.round(2).to_csv(RES / "fingerprint.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for x, (k, t, u, lim) in zip(ax, (("P", "Ενεργός ισχύς", "Μεταβολή (%)", (-66, 18)),
                                      ("Q", "Άεργος ισχύς", "Μεταβολή (%)", (-14.5, 7)),
                                      ("THD", "Αρμονικές ρεύματος", "Μεταβολή THD (μονάδες %)", (-1.7, 2.0)))):
        x.barh(r.lab, r[k], color=np.where(r.lab.str.contains("πτερ|Σπηλ"), ORANGE, BLUE), height=0.62)
        x.axvline(0, color=GREY, lw=0.8)
        for j, v in enumerate(r[k]):
            x.annotate(f"{v:+.1f}".replace(".", ",").replace("-", "−"), (v, j), xytext=(3 if v >= 0 else -3, 0),
                       textcoords="offset points", ha="left" if v >= 0 else "right", va="center", fontsize=7.5)
        x.set(title=t, xlabel=u, xlim=lim)
        x.grid(axis="y", visible=False)
    ax[0].invert_yaxis()
    save(fig, "fingerprint")


SHORT = {"Σταθερά όρια": "Σταθερά όρια", "Isolation Forest": "Isolation Forest",
         "Ταξινομητής": "Ταξινομητής στις\nαρχικές μετρήσεις",
         "Αναμενόμενη λειτουργία + ταξινομητής": "Αναμενόμενη\nλειτουργία",
         "Το ίδιο, με στοιχεία παραγωγής": "Αναμενόμενη λειτουργία\nκαι στοιχεία παραγωγής"}


def grid_ml():
    d = pd.read_csv(RES / "grid_ml.csv", index_col=0)
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True)
    for a, (k, t) in zip(ax, (("open", "Απώλεια φάσης"), ("leak", "Διαρροή αέρα"), ("process", "Βλάβη αντλίας"),
                              ("bearing", "Ρουλεμάν"))):
        v = d.loc[list(SHORT), k]
        a.barh(list(SHORT.values()), v, color=[BLUE] * 4 + [ORANGE], height=0.62)
        for j, x in enumerate(v):
            a.text(x + 3, j, f"{int(x + 0.5)}", va="center", fontsize=8)
        a.set(title=t, xlim=(0, 100), xticks=[0, 50, 100])
        a.grid(axis="y", visible=False)
        if k in ("bearing", "process"):
            a.axvline(15, color=GREY, lw=1, ls="--")
    ax[3].text(24, 0.62, "τύχη", color=GREY, fontsize=7.5)
    ax[0].invert_yaxis()
    ax[0].tick_params(axis="y", labelsize=8)
    fig.supxlabel("Συμβάντα που εντοπίστηκαν (%)", fontsize=9, color=GREY)
    save(fig, "grid_ml")


def grid_share():
    d = pd.read_csv(RES / "grid_ml_share.csv")
    d = d[d.method == "Το ίδιο, με στοιχεία παραγωγής"].pivot(index="bin", columns="kind", values="mean")
    d = d.loc[["<5%", "5-20%", ">20%"]]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for k, (c, col, lab) in enumerate((("open", BLUE, "Απώλεια φάσης"), ("process", ORANGE, "Βλάβη αντλίας"),
                                       ("leak", AQUA, "Διαρροή αέρα"))):
        x = np.arange(3) + (k - 1) * 0.27
        ax.bar(x, d[c], 0.24, color=col, label=lab)
        for xx, v in zip(x, d[c]):
            ax.text(xx, v + 2, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(3), ["κάτω από 5%", "5% έως 20%", "πάνω από 20%"])
    ax.set(xlabel="Μέγεθος του κινητήρα ως ποσοστό της βιομηχανίας", ylabel="Εντοπισμός (%)", ylim=(0, 125))
    ax.set_yticks(range(0, 101, 25))
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    save(fig, "grid_share")


def grid_example():
    d = pd.read_csv(RES / "grid_ml_example.csv")
    f = d[d.lab == 2].t
    x = (d.t - f.min()) / 96
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.7), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    ax[0].plot(x, 100 * d.p_exp, color=GREY, lw=1, label="Αναμενόμενη")
    ax[0].plot(x, 100 * d.P, color=BLUE, lw=1, label="Μετρημένη")
    ax[0].set(ylabel="P (% ονομαστικής)")
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + 0.25 * (hi - lo))
    ax[0].legend(ncol=2, loc="upper left")
    ax[1].plot(x, d.p_P_d, color=ORANGE)
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set(xlabel="Ημέρες από την αρχή της βλάβης", ylabel="Υπόλοιπο 24 ωρών\n(τυπ. αποκλίσεις)")
    t0 = x[(d.lab == 2) & d.al].min()
    for a in ax:
        a.axvspan(0, (f.max() - f.min()) / 96, color="#fdeee5", lw=0, zorder=0)
        a.axvline(t0, color=INK, lw=1.2, ls="--")
    ax[1].text(t0 + 0.1, ax[1].get_ylim()[0] * 0.12 + ax[1].get_ylim()[1] * 0.88, "ειδοποίηση", fontsize=8, va="top")
    save(fig, "grid_example")


def feeder_protection():
    d = pd.read_csv(RES / "feeder_protection.csv", index_col=0)
    lab = ["Κανονική λειτουργία", "Ανοικτή φάση", "Μπλοκάρισμα κινητήρα", "Ταυτόχρονη επανεκκίνηση\nδύο κινητήρων",
           "Έγκαιρη αποσύνδεση", "Διαδοχική επανεκκίνηση\nμε ομαλό εκκινητή"]
    d = d.drop(index="Διαδοχική επανεκκίνηση")
    col = [BLUE, ORANGE, ORANGE, ORANGE, AQUA, AQUA]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for a, k, lim, t, xl in ((ax[0], "loading_pct", 100, "Φόρτιση γραμμής", (0, 185)),
                             (ax[1], "V_houses_pct", 90, "Τάση στις κατοικίες", (70, 100))):
        a.barh(lab, d[k] - xl[0], left=xl[0], color=col, height=0.62)
        a.axvline(lim, color=INK, lw=1.2, ls="--")
        for j, v in enumerate(d[k]):
            a.text(max(v, lim if abs(v - lim) < 16 and v < lim else v) + (xl[1] - xl[0]) * 0.015, j, f"{v:.0f}", va="center", fontsize=8)
        a.set(title=t, xlim=xl, xlabel="% του ορίου" if lim == 100 else "% της ονομαστικής (άξονας από 70%)")
        a.grid(axis="y", visible=False)
    ax[0].invert_yaxis()
    save(fig, "feeder_protection")


def year():
    t = pd.read_csv(RES / "year_summary.csv", index_col=0)
    e = pd.read_csv(RES / "year_events.csv")
    e = e[e.kind != "false"]
    keys = ["Απλό ML: ταξινομητής", "Απλό ML: Isolation Forest", "Σταθερά όρια", "Αναμενόμενη, με παραγωγή"]
    lab = ["Χωρίς διαχείριση", "Ταξινομητής", "Isolation Forest", "Σταθερά όρια", "Προτεινόμενη προσέγγιση"]
    n = t.anomalies.iloc[0]
    av = np.r_[0, t.loc[keys, "avoided"]]
    dips = np.r_[t.dips_none.iloc[0], t.loc[keys, "dips"]]
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1.7, 1])
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    a.barh(lab, av, color=AQUA, height=0.62, label="Αποφεύχθηκαν")
    a.barh(lab, n - av, left=av, color=ORANGE, height=0.62, edgecolor="white", label="Κατέληξαν σε διακοπή")
    num = lambda v: f"{v:.1f}".replace(".", ",")
    for j, v in enumerate(av):
        if v:
            a.text(v / 2, j, num(v), va="center", ha="center", fontsize=8)
        a.text(v + (n - v) / 2, j, num(n - v), va="center", ha="center", fontsize=8)
    a.set(title="Ανωμαλίες ανά έτος", xlim=(0, n * 1.02))
    a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.12), fontsize=8)
    b.barh(lab, dips, color=[GREY, BLUE, BLUE, BLUE, AQUA], height=0.62)
    for j, v in enumerate(dips):
        b.text(v + 0.06, j, num(v), va="center", fontsize=8)
    b.set(title="Βυθίσεις τάσης ανά έτος", xlim=(0, 3.9))
    b.set_yticks(range(5), [""] * 5)
    for x in (a, b):
        x.invert_yaxis()
        x.grid(axis="y", visible=False)
    y = e[e.method == keys[-1]].groupby("year")["avoided"].agg(["sum", "size"])
    ref = y.mean()
    yr = ((y - ref) ** 2).sum(axis=1).idxmin()                    # το έτος πιο κοντά στον μέσο όρο
    for j, k in enumerate([None] + keys):
        g = e[(e.method == (k or keys[0])) & (e.year == yr)]
        x = (g.end - 30 * 96) / 96 / 30.42
        ok = g.avoided.astype(bool) & (k is not None)
        c.plot(x[ok], np.full(ok.sum(), j), "o", color=AQUA, ms=6, mec="white", mew=0.6)
        c.plot(x[~ok], np.full((~ok).sum(), j), "X", color=ORANGE, ms=6, mec="white", mew=0.6)
    c.set_yticks(range(5), [f"{q} ({int(v)}/{len(g)})" for q, v in zip(lab, [0] + [
        e[(e.method == k) & (e.year == yr)].avoided.astype(bool).sum() for k in keys])])
    c.invert_yaxis()
    c.set(title="Ένα τυπικό έτος, κάθε σημείο μία ανωμαλία",
          xlabel="Μήνας", xlim=(-0.2, 12.2), ylim=(4.5, -0.5))
    c.set_xticks(range(0, 13, 2))
    save(fig, "year")
    print("τυπικό έτος", yr)


def information():
    """Το κεντρικό μήνυμα: η πληροφορία και όχι ο αλγόριθμος αλλάζει τον εντοπισμό."""
    d = pd.read_csv(RES / "grid_ml.csv", index_col=0)["process"]
    names = ["Isolation Forest", "Σταθερά όρια", "Αναμενόμενη λειτουργία + ταξινομητής", "Ταξινομητής",
             "Το ίδιο, με στοιχεία παραγωγής"]
    lab = ["Isolation Forest", "Σταθερά όρια", "Αναμενόμενη λειτουργία", "Ταξινομητής",
           "Αναμενόμενη λειτουργία\nκαι στοιχεία παραγωγής"]
    y = [0, 1, 2, 3, 4.5]
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    ax.barh(y, d[names], color=[BLUE] * 4 + [ORANGE], height=0.66)
    for a, v in zip(y, d[names]):
        ax.text(v + 1, a, f"{int(v + 0.5)}%", va="center", fontsize=9)
    ax.plot([34, 35.5, 35.5, 34], [-0.33, -0.33, 3.33, 3.33], color=GREY, lw=1)
    ax.text(37, 1.5, "μόνο ηλεκτρικές μετρήσεις:\nάλλος αλγόριθμος, ίδια πληροφορία", va="center", fontsize=8.5)
    ax.text(80, 4.5, "ίδιος αλγόριθμος,\nκαλύτερη πληροφορία", va="center", fontsize=8.5)
    ax.set_yticks(y, lab)
    ax.set(xlim=(0, 112), xlabel="Βλάβες αντλίας που εντοπίστηκαν (%)", xticks=[0, 25, 50, 75, 100])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    save(fig, "information")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (waveforms, pq, phase_loss, leakage, feeder, pumps, compressor, open_phase_large,
              fingerprint, grid_ml, grid_share, grid_example, feeder_protection, year, information):
        f()
