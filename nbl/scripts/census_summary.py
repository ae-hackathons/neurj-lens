"""One table per census folder: per layer and pool, the median share of the layer's pole writes explained by the
pool (nonnegative pursuit, k atoms), the same for random directions, and the % of poles above the random 99th
percentile (band +1) and below the 1st (band -1). Plus the query measure's 'strongly aligned' %.

    python scripts/census_summary.py out/census/identity [--pools tok_id,nb_id,hd_id,nbh_id]
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--pools", default="tok_id,nb_id,hd_id,nbh_id")
    a = ap.parse_args()
    pools = a.pools.split(",")
    rows = []
    for meta_path in sorted(Path(a.folder).glob("L*.json")):
        meta = json.loads(meta_path.read_text())
        t = pd.read_parquet(meta_path.with_suffix(".parquet"))
        r = {"layer": meta["layer"], "poles": len(t)}
        for p in pools:
            if f"share_{p}" not in t:
                continue
            r[f"{p} med"] = t[f"share_{p}"].median()
            r[f"{p} rnd"] = meta["pools"][p]["random_median"]
            r[f"{p} hi%"] = 100 * (t[f"band_{p}"] == 1).mean()
            r[f"{p} lo%"] = 100 * (t[f"band_{p}"] == -1).mean()
        for q in ("q_id", "q_fit"):
            if f"{q}_strong" in t:
                r[f"{q} strong%"] = 100 * t[f"{q}_strong"].mean()
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("layer")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}" if x < 1 else f"{x:.1f}"))


if __name__ == "__main__":
    main()
