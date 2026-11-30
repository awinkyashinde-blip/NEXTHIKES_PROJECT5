import re
from pathlib import Path

import numpy as np
import pandas as pd

ROUTER = re.compile(r"B528|E5\d{3}|E3\d{3}|router|mifi|cpe", re.I)


def _device(name):
    return "Router/hotspot" if ROUTER.search(str(name)) else "Phone/other"


def export(ns, out_dir="dashboard/data"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, user_df, eng, exp = ns["df"], ns["user_df"], ns["eng"], ns["exp"]
    save = lambda name, frame: frame.to_csv(out / f"{name}.csv", index=False)

    t10 = ns["top10_handsets"]
    save("handsets", pd.DataFrame({
        "Handset": t10.index, "Sessions": t10.values,
        "Type": ["Unknown" if h == "Unknown" else _device(h).replace("Phone/other", "Phone") for h in t10.index]}))

    t3 = ns["top3_manu"]
    save("manufacturers", pd.DataFrame({"Manufacturer": t3.index, "Sessions": t3.values}))
    rows = []
    for m in t3.index:
        v = df.loc[df["Handset Manufacturer"] == m, "Handset Type"].value_counts().head(5)
        rows += [(m, h, int(c)) for h, c in v.items()]
    save("top5", pd.DataFrame(rows, columns=["Manufacturer", "Handset", "Sessions"]))

    at = ns["app_totals"].sort_values(ascending=False)
    top, rest = at.head(3), at.iloc[3:].sum()
    save("apps", pd.DataFrame({"Application": list(top.index) + ["All other apps"],
                               "GB": list(top.values / 1e9) + [rest / 1e9]}))

    biv = ns["biv"]
    save("correlations", pd.DataFrame({"Application": biv["Application"], "Pearson": biv["Pearson r"],
                                       "Spearman": biv["Spearman rho"]}))

    s = user_df["xDR Sessions"].clip(upper=6).astype(int).value_counts().sort_index()
    save("sessions_hist", pd.DataFrame({"Sessions": [str(i) if i < 6 else "6+" for i in s.index], "Users": s.values}))

    dt = ns["decile_tbl"].reset_index()
    save("deciles", pd.DataFrame({"Decile": dt["Duration Decile"].astype(str), "Users": dt["users"],
                                  "TB": dt["total_data"] / 1e12}))

    g = eng.groupby("Engagement Level").agg(
        Users=("MSISDN/Number", "count"), Avg_sessions=("Sessions Frequency", "mean"),
        Avg_duration_min=("Session Duration (ms)", lambda x: x.mean() / 60000),
        Avg_traffic_GB=("Total Traffic (Bytes)", lambda x: x.mean() / 1e9),
        Traffic_GB_total=("Total Traffic (Bytes)", lambda x: x.sum() / 1e9))
    order = ["Low engagement", "Medium engagement", "High engagement"]
    save("eng_clusters", g.reindex(order).reset_index().rename(columns={"Engagement Level": "Cluster"}))

    sil = ns["sil"]
    save("silhouette", pd.DataFrame({"k": list(sil.keys()), "silhouette": list(sil.values())}).dropna())
    save("elbow", pd.DataFrame({"k": list(range(1, len(ns["inertias"]) + 1)), "inertia": ns["inertias"]}))

    tp = exp["Avg Throughput"]
    save("exp_percentiles", pd.DataFrame({"Percentile": ["25th", "Median", "75th", "Maximum"],
                                          "Throughput_kbps": [tp.quantile(.25), tp.median(), tp.quantile(.75), tp.max()]}))

    xg = exp.groupby("Experience Level").agg(
        Users=("MSISDN/Number", "count"), Avg_TCP_M=("Avg TCP Retransmission", lambda x: x.mean() / 1e6),
        Avg_RTT_ms=("Avg RTT", "mean"), Avg_throughput_kbps=("Avg Throughput", "mean"))
    xo = ["Good experience", "Average experience", "Poor experience"]
    save("exp_clusters", xg.reindex(xo).reset_index().rename(columns={"Experience Level": "Cluster"}))

    rel = ns["reliable"]
    hi, lo = rel.nlargest(10, "avg_throughput"), rel.nsmallest(10, "avg_throughput")
    save("handset_tp", pd.DataFrame(
        [("Highest", h, v, _device(h)) for h, v in hi["avg_throughput"].items()]
        + [("Lowest", h, v, _device(h)) for h, v in lo["avg_throughput"].items()],
        columns=["Group", "Handset", "kbps", "Device"]))
    save("handset_tcp", pd.DataFrame(
        [("Highest", h, v / 1e6) for h, v in rel.nlargest(10, "avg_tcp")["avg_tcp"].items()]
        + [("Lowest", h, v / 1e6) for h, v in rel.nsmallest(10, "avg_tcp")["avg_tcp"].items()],
        columns=["Group", "Handset", "TCP_M"]))

    save("feature_imp", pd.DataFrame({"Feature": ns["reg_feats"],
                                      "Importance_pct": ns["gb"].feature_importances_ * 100}))

    ct = ns["cluster_tbl"].reset_index()
    save("sat_clusters", pd.DataFrame({
        "Group": ct["Satisfaction Group"], "Users": ct["users"], "Avg_satisfaction": ct["avg_satisfaction"],
        "Avg_experience": ct["avg_experience"], "Avg_engagement": ct["avg_engagement"]}))
    print("Wrote", len(list(out.glob('*.csv'))), "files to", out.resolve())
