"""Μοντέλο μόνιμης κατάστασης ασύγχρονου κινητήρα (ισοδύναμο κύκλωμα T).

Παράμετροι: πίνακας Krause / Sudhoff, Purdue EE595S (60 Hz, 4 πόλοι). Ένα κύκλωμα
δρομέα, χωρίς κορεσμό, επιδερμικό φαινόμενο και σταθερές απώλειες.
"""
import numpy as np

# όνομα: (ισχύς W, πολική τάση V, rs, Xls, XM, Xlr, rr, ονομαστική rpm)
MACHINES = {
    "37 kW": (50 * 746, 460, 0.087, 0.302, 13.08, 0.302, 0.228, 1705),
    "373 kW": (500 * 746, 2300, 0.262, 1.206, 54.02, 1.206, 0.187, 1773),
    "1,68 MW": (2250 * 746, 2300, 0.029, 0.226, 13.04, 0.226, 0.022, 1786),
}
WS = 2 * np.pi * 60 / 2


def impedance(m, s):
    _, _, rs, xs, xm, xr, rr, _ = m
    zr = rr / s + 1j * xr
    return rs + 1j * xs + 1j * xm * zr / (1j * xm + zr)


def _torque(m, i, s):
    """Ροπή (Nm) τριφασικής συνιστώσας με ρεύμα στάτη i και ολίσθηση s."""
    _, _, _, _, xm, xr, rr, _ = m
    ir = i * 1j * xm / (rr / s + 1j * (xm + xr))
    return 3 * np.abs(ir) ** 2 * rr / s / WS


def balanced(m, s, v=1.0):
    vph = v * m[1] / np.sqrt(3)
    i = vph / impedance(m, s)
    sc = 3 * vph * np.conj(i)
    return {"s": s, "T": _torque(m, i, s), "I": np.abs(i), "P": sc.real, "Q": sc.imag}


def open_phase(m, s):
    """Ανοικτή φάση Β: οι δύο ακολουθίες σε σειρά με την πολική τάση V_ac."""
    z1, z2 = impedance(m, s), impedance(m, 2 - s)
    i = m[1] / (z1 + z2)              # ρεύμα γραμμής των δύο υγιών φάσεων
    i12 = i / np.sqrt(3)              # |I1| = |I2| = |I| / sqrt(3)
    t = _torque(m, i12, s) - _torque(m, i12, 2 - s)
    sc = m[1] * np.conj(i)
    return {"s": s, "T": t, "I": np.abs(i), "P": sc.real, "Q": sc.imag}


def solve(fn, m, torque_of_s, smax=0.5):
    """Μικρότερη ολίσθηση όπου η ροπή καλύπτει το φορτίο. None αν δεν υπάρχει."""
    s = np.geomspace(1e-5, smax, 40000)
    t = fn(m, s)["T"] - torque_of_s(s)
    k = np.flatnonzero((t[1:] >= 0) & (t[:-1] < 0))
    return None if len(k) == 0 else fn(m, s[k[0] + 1])


def rated(m):
    tn = m[0] / (2 * np.pi * m[7] / 60)
    return tn, solve(balanced, m, lambda s: tn)
