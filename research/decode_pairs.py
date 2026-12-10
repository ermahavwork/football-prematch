"""Пары кодов «хозяева ↔ гости» для лент 1 и 3: близость профиля по минутам и среднего числа за матч."""
import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

D, W = "/w/data", "/w/work"
con = duckdb.connect(); con.execute("SET threads=14; SET memory_limit='14GB'")
for f in (1, 3):
    c = pd.read_parquet(f"{W}/feed{f}_counts.parquet")
    nm = c.match_id.nunique()
    side = c[c.side != "none"].groupby(["event", "side"]).n.sum().unstack(fill_value=0)
    share = side.home / side.sum(axis=1)
    H, A = share[share > 0.98].index, share[share < 0.02].index
    prof = con.execute(f"""SELECT event, least(cast(split_part(minute, ':', 1) AS INT) // 10, 9) b, count(*) n
        FROM '{D}/feed{f}_events.parquet' WHERE minute IS NOT NULL AND regexp_matches(minute, '^[0-9]+:') GROUP BY ALL""").df()
    prof = prof.pivot_table(index="event", columns="b", values="n", fill_value=0)
    prof = prof.div(prof.sum(axis=1), axis=0)
    mean = c.groupby("event").n.sum() / nm
    cost = np.zeros((len(H), len(A)))
    for i, h in enumerate(H):
        for j, a in enumerate(A):
            cost[i, j] = np.abs(prof.loc[h] - prof.loc[a]).sum() + abs(np.log((mean[h] + 1e-3) / (mean[a] + 1e-3) / 1.15))
    r, k = linear_sum_assignment(cost)
    pairs = pd.DataFrame({"home": H[r], "away": A[k], "cost": cost[r, k].round(3),
                          "mean_h": mean[H[r]].round(2).values, "mean_a": mean[A[k]].round(2).values}).sort_values("cost")
    pairs.to_csv(f"{W}/feed{f}_pairs.csv", index=False)
    print(f"== feed{f}: пар {len(pairs)}, cost<0.3: {(pairs.cost < 0.3).sum()}")
    print(pairs[pairs.home.isin(["event155", "event114", "event45", "event22"])].to_string(index=False))
    print(pairs.head(25).to_string(index=False))
