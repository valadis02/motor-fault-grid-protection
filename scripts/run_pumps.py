"""Αντλίες 11 kW και 22 kW με επαγόμενες βλάβες (Bruinsma κ.ά., 2024)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from motorgrid.features import sequences  # noqa: E402

RES, FS, SEC = ROOT / "results", 20_000, 5
FEATS = ["P", "Q", "PF", "IUF", "THDi", "I5", "I7"]


def features(x):
    """Μεγέθη ενός παραθύρου. x: (n, 6) με ρεύματα γραμμής και φασικές τάσεις."""
    n = len(x)
    t, w = np.arange(n) / FS, np.hanning(n)
    nfft = 1 << 18
    k = int(np.abs(np.fft.rfft(x[:, 3] * w, nfft))[: int(120 * nfft / FS)].argmax())
    a, b, c = np.log(np.abs(np.fft.rfft(x[:, 3] * w, nfft))[k - 1: k + 2])
    f = (k + 0.5 * (a - c) / (a - 2 * b + c)) * FS / nfft

    def ph(h):
        return (x * (np.exp(-2j * np.pi * h * f * t) * w)[:, None]).sum(axis=0) * np.sqrt(2) / w.sum()

    p1 = ph(1)
    i, v = p1[:3], p1[3:]
    s = (v * np.conj(i)).sum()
    ip, in_ = sequences(i)
    if abs(in_) > abs(ip):
        ip, in_ = in_, ip
    i1 = np.sqrt((np.abs(i) ** 2).mean())
    h = {k: np.sqrt((np.abs(ph(k)[:3]) ** 2).mean()) for k in range(2, 26)}
    return {"f": f, "V": np.sqrt(3) * np.abs(v).mean(), "I": np.sqrt((x[:, :3] ** 2).mean(axis=0)).mean(),
            "P": (x[:, :3] * x[:, 3:]).sum(axis=1).mean(), "Q": s.imag, "PF": s.real / abs(s),
            "IUF": 100 * abs(in_) / abs(ip), "THDi": 100 * np.sqrt(sum(q * q for q in h.values())) / i1,
            "I5": 100 * h[5] / i1, "I7": 100 * h[7] / i1}


def sideband(x, f, slip=(0.012, 0.019)):
    """Πλευρικές γραμμές f(1±2s) σε dB. Η ολίσθηση βρίσκεται από τις γραμμές f±fr."""
    w = np.hanning(len(x))
    nfft = 1 << 20
    z = np.sqrt((np.abs(np.fft.rfft(x[:, :3] * w[:, None], nfft, axis=0)) ** 2).mean(axis=1))
    z, fr = 20 * np.log10(z / z[: int(120 * nfft / FS)].max()), np.fft.rfftfreq(nfft, 1 / FS)

    def peak(q, tol):
        return z[int((q - tol) * nfft / FS): int((q + tol) * nfft / FS) + 1].max()

    s = np.arange(*slip, 0.0002)
    rot = f / 2 * (1 - s)
    s = s[np.argmax([peak(f - r, 0.03) + peak(f + r, 0.03) for r in rot])]
    return 100 * s, (peak(f * (1 - 2 * s), 0.08) + peak(f * (1 + 2 * s), 0.08)) / 2


def one(path):
    x = np.load(path).astype(float)
    motor, speed, cond = path.stem.split("_")
    rows, sb = [], []
    for k, m in enumerate(x):
        m = m - m.mean(axis=0)
        for j in range(0, 15, SEC):
            rows.append({"set": f"{motor}_{speed}", "cond": cond, "k": k,
                         **features(m[j * FS: (j + SEC) * FS])})
        if motor == "Motor-2" and speed == "100":
            sb.append((cond, k, *sideband(m, np.mean([r["f"] for r in rows[-3:]]))))
    return rows, sb


def main():
    paths = sorted((ROOT / "data" / "pumps").glob("*.npy"))
    rows, sb = [], []
    with ProcessPoolExecutor(4) as ex:
        for r, s in ex.map(one, paths):
            rows += r
            sb += s
    d = pd.DataFrame(rows)
    d.round(5).to_csv(RES / "pump_features.csv", index=False)
    b = pd.DataFrame(sb, columns=["cond", "k", "slip_pct", "sideband_dB"])
    b = b.groupby("cond")["sideband_dB"].agg(["median", "min", "max", "size"])
    b.round(1).to_csv(RES / "pump_sidebands.csv")
    print(b.round(1).to_string())

    out, det = [], []
    for name, g in d.groupby("set"):
        m = g.groupby("cond").mean(numeric_only=True)
        ref = m.loc[["healthy-1", "healthy-2", "healthy-3"]].mean()
        t = pd.DataFrame({"set": name, "P": m["P"], "Q": m["Q"], "PF": m["PF"], "I": m["I"],
                          "dP_pct": 100 * (m["P"] / ref["P"] - 1), "dQ_pct": 100 * (m["Q"] / ref["Q"] - 1),
                          "IUF": m["IUF"], "THDi": m["THDi"]})
        h = t[t.index.str.startswith("healthy")]["dP_pct"]
        t["outside_healthy_band"] = (t["dP_pct"] < h.min()) | (t["dP_pct"] > h.max())
        out.append(t.reset_index())
        # ανιχνευτής εκπαιδευμένος στις δύο πρώτες υγιείς περιόδους
        tr = g[g["cond"].isin(["healthy-1", "healthy-2"])]
        sc = StandardScaler().fit(tr[FEATS])
        lw = LedoitWolf().fit(sc.transform(tr[FEATS]))
        thr = np.quantile(lw.mahalanobis(sc.transform(tr[FEATS])), 0.99)
        fl = pd.Series(lw.mahalanobis(sc.transform(g[FEATS])) > thr, index=g["cond"])
        det.append((100 * fl.groupby(level=0).mean()).rename(name))
    out = pd.concat(out)
    out.round(3).to_csv(RES / "pump_conditions.csv", index=False)
    det = pd.concat(det, axis=1)
    det.round(1).to_csv(RES / "pump_detector.csv")
    print(out.round(2).to_string(), "\n", det.round(0).to_string())


if __name__ == "__main__":
    main()
