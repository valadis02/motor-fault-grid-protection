"""Ηλεκτρικά μεγέθη δικτύου από κυματομορφές τάσης και ρεύματος."""
import numpy as np

A = np.exp(2j * np.pi / 3)
F0 = 50.0


def grid_frequency(v, fs):
    """Συχνότητα δικτύου από τη μετατόπιση φάσης της θεμελιώδους."""
    n = int(fs / F0)
    k = len(v) // n
    ref = np.exp(-2j * np.pi * F0 * np.arange(k * n) / fs)
    ph = (v[: k * n] * ref).reshape(k, n).mean(axis=1)
    slope = np.polyfit(np.arange(k) / F0, np.unwrap(np.angle(ph)), 1)[0]
    return F0 + slope / (2 * np.pi)


def synchronise(x, f, fs, cycles, spc=1000):
    """Επαναδειγματοληψία σε ακέραιο πλήθος κύκλων (spc δείγματα ανά κύκλο)."""
    t = np.arange(cycles * spc) / spc / f * fs
    idx = np.arange(len(x))
    return np.column_stack([np.interp(t, idx, x[:, k]) for k in range(x.shape[1])])


def phasors(x):
    """Ενεργές τιμές φασματικών γραμμών (rms, μιγαδικές)."""
    return np.fft.rfft(x, axis=0) * np.sqrt(2) / len(x)


def sequences(p):
    """Θετική και αρνητική συνιστώσα τριφασικού φασιθέτη."""
    return (p[0] + A * p[1] + A**2 * p[2]) / 3, (p[0] + A**2 * p[1] + A * p[2]) / 3


def window_features(v, i, cycles, hmax=40):
    """Χαρακτηριστικά ενός συγχρονισμένου παραθύρου `cycles` κύκλων."""
    V, I = phasors(v), phasors(i)
    V1, I1 = V[cycles], I[cycles]
    # Θεώρημα Blondel για τριπολικό σύστημα: S = Vab Ia* + Vcb Ic*
    s = V1[0] * np.conj(I1[0]) - V1[1] * np.conj(I1[2])
    p = v[:, 0] * i[:, 0] - v[:, 1] * i[:, 2]
    vp, vn = sequences(V1)
    ip, in_ = sequences(I1)
    f = {
        "V": np.abs(vp),
        "I": np.sqrt((i**2).mean(axis=0)).mean(),
        "P": p.mean(),
        "Q": s.imag,
        "PF": s.real / abs(s),
        "VUF": 100 * abs(vn) / abs(vp),
        "IUF": 100 * abs(in_) / abs(ip),
    }
    # Αρμονικές, μέσος όρος (rms) των τριών φάσεων, % της θεμελιώδους
    i1 = np.sqrt((np.abs(I1) ** 2).mean())
    v1 = np.sqrt((np.abs(V1) ** 2).mean())
    hi = np.sqrt((np.abs(I[cycles * np.arange(2, hmax + 1)]) ** 2).mean(axis=1))
    hv = np.sqrt((np.abs(V[cycles * np.arange(2, hmax + 1)]) ** 2).mean(axis=1))
    f["THDi"] = 100 * np.sqrt((hi**2).sum()) / i1
    f["THDv"] = 100 * np.sqrt((hv**2).sum()) / v1
    for h in (3, 5, 7, 11, 13):
        f[f"I{h}"] = 100 * hi[h - 2] / i1
        f[f"V{h}"] = 100 * hv[h - 2] / v1
    # Ενδιάμεσες αρμονικές του ρεύματος έως 1 kHz (χωρίς τις γραμμές k*50 Hz)
    if cycles >= 10:
        m = np.sqrt((np.abs(I[: 20 * cycles]) ** 2).mean(axis=1))
        df = F0 / cycles
        fr = np.arange(len(m)) * df
        inter = (np.arange(len(m)) % cycles != 0) & (fr > 4)
        f["TIHDi"] = 100 * np.sqrt((m[inter] ** 2).sum()) / i1
        side = ((fr >= 20) & (fr <= 35)) | ((fr >= 65) & (fr <= 80))
        f["ISB"] = 100 * np.sqrt((m[side] ** 2).sum()) / i1
        # Κυμάτωση στιγμιαίας ισχύος
        ps = np.abs(np.fft.rfft(p)) * np.sqrt(2) / len(p)
        fp = np.arange(len(ps)) * df
        f["Prip_lo"] = 100 * np.sqrt((ps[(fp > 1) & (fp < 45)] ** 2).sum()) / p.mean()
        f["Prip_100"] = 100 * ps[2 * cycles] / p.mean()
    return f


def extract(v, i, fs, t0, t1, cycles=10, step=None):
    """Χαρακτηριστικά σε διαδοχικά παράθυρα του διαστήματος [t0, t1] s."""
    v, i = v[int(t0 * fs): int(t1 * fs)], i[int(t0 * fs): int(t1 * fs)]
    f = grid_frequency(v[:, 2], fs)
    length = cycles * fs / f
    step = step or cycles
    out, start = [], 0.0
    while start + length + 2 < len(v):
        a = int(start)
        b = a + int(length) + 3
        w = window_features(synchronise(v[a:b], f, fs, cycles),
                            synchronise(i[a:b], f, fs, cycles), cycles)
        w["t"] = t0 + (start + length) / fs   # χρόνος στο τέλος του παραθύρου
        w["f"] = f
        out.append(w)
        start += step * fs / f
    return out
