"""MetroPT-3: συμπιεστής συρμού σε κανονική λειτουργία, Φεβρουάριος-Αύγουστος 2020.

Χρησιμοποιείται μόνο το ρεύμα του κινητήρα. Δεδομένα: doi:10.24432/C5VW3R, το CSV
αποθηκεύεται ως data/metropt3.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FAILURES = [("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
            ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00")]
LOADED = 4.7     # A, ανάμεσα στο ρεύμα χωρίς φορτίο (3,8) και με φορτίο (6,0)


def main():
    d = pd.read_csv(ROOT / "data" / "metropt3.csv", usecols=["timestamp", "Motor_current"],
                    parse_dates=["timestamp"])
    t, i = d["timestamp"], d["Motor_current"]
    load = i > LOADED
    gap = t.diff() > pd.Timedelta("60s")
    run = ((load != load.shift()) | gap).cumsum()
    r = d.assign(load=load).groupby(run).agg(start=("timestamp", "first"), end=("timestamp", "last"),
                                             load=("load", "first"), I=("Motor_current", "median"))
    r["min"] = (r["end"] - r["start"]).dt.total_seconds() / 60
    r = r[r["load"]]
    f = pd.DataFrame(FAILURES, columns=["start", "end"]).apply(pd.to_datetime)

    def failure_of(row):
        hit = f.index[(f["start"] <= row["end"]) & (f["end"] >= row["start"])]
        return hit[0] + 1 if len(hit) else 0

    r["failure"] = r.apply(failure_of, axis=1)
    normal = r[r["failure"] == 0]
    rows = []
    for limit in (15, 30, 60, 120):
        a = r[r["min"] > limit]
        delays = []
        for k in f.index:
            c = a[a["failure"] == k + 1]
            delays.append((c["start"].iloc[0] + pd.Timedelta(minutes=limit) - f["start"][k]
                           ).total_seconds() / 60 if len(c) else np.nan)
        other = a[a["failure"] == 0]
        rows.append((limit, sum(~np.isnan(delays)), *delays, len(other), other["start"].dt.date.nunique()))
    out = pd.DataFrame(rows, columns=["limit_min", "detected", "d1", "d2", "d3", "d4",
                                      "alarms_outside", "days_outside"])
    out.round(1).to_csv(RES / "compressor_rule.csv", index=False)
    a = r[r["min"] > 30].drop(columns="load")
    a.round(2).to_csv(RES / "compressor_long_runs.csv", index=False)
    stats = {"n_runs": len(r), "median_min": normal["min"].median(), "p99_min": normal["min"].quantile(.99),
             "I_normal": normal[normal["min"] < 15]["I"].median(),
             "I_failure": r[(r["failure"] > 0) & (r["min"] > 30)]["I"].median(),
             "I_max_failure_p99": i[load & t.between(f["start"][2], f["end"][2])].quantile(.99),
             "I_normal_p99": i[load & (t < f["start"][0])].quantile(.99)}
    pd.Series(stats).round(3).to_csv(RES / "compressor_stats.csv", header=False)
    day = pd.DataFrame({"day": t.dt.date, "load": load}).groupby("day")["load"].agg(["mean", "size"])
    day[day["size"] > 2000].round(4).to_csv(RES / "compressor_daily.csv")
    print(out.round(1).to_string(), "\n", stats, "\n", a.to_string())


if __name__ == "__main__":
    main()
