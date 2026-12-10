"""Ленты 1 и 3: совпадает ли сумма за матч без стороны и не перевёрнута ли сторона."""
import pandas as pd

D, W = "/w/data", "/w/work"
op = pd.read_parquet(f"{D}/open_matches.parquet")
op = op[~op.extra_time].set_index("match_id")
for f, codes in ((1, ["event155", "event39", "event21", "event79", "event114", "event52", "event64"]),
                 (3, ["event45", "event21", "event79", "event119", "event22", "event125", "event86", "event37"])):
    c = pd.read_parquet(f"{W}/feed{f}_counts.parquet")
    c = c[c.match_id.isin(op.index) & c.event.isin(codes)]
    print(f"== feed{f} стороны по кодам:\n", c.groupby(["event", "side"]).n.sum().unstack(fill_value=0).to_string())
    tot = c.groupby(["match_id", "event"]).n.sum().unstack(fill_value=0)
    g = op.loc[tot.index]
    for ev in codes:
        if ev not in tot:
            continue
        for name, y in (("голы", g.home_goals_90 + g.away_goals_90), ("угловые", g.home_corners_90 + g.away_corners_90)):
            ok = y.notna()
            print(f"  {ev} сумма vs {name}: точно {(tot.loc[ok, ev] == y[ok]).mean():.3f}, corr {tot.loc[ok, ev].corr(y[ok]):.3f}")
