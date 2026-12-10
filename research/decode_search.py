"""Перебор: какой код (или сумма двух кодов) точнее всего даёт голы и угловые каждой стороны.
Счёт ведём по строкам со стороной и по всем строкам — без стороны часть строк может быть дублями."""
import itertools
import pandas as pd

D, W = "/w/data", "/w/work"
op = pd.read_parquet(f"{D}/open_matches.parquet")
op = op[~op.extra_time].set_index("match_id")
Y = ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]
for f in (1, 3):
    c = pd.read_parquet(f"{W}/feed{f}_counts.parquet")
    c = c[c.match_id.isin(op.index)]
    ms = c.match_id.unique()
    for mode, cc in (("со стороной", c[c.side != "none"]), ("все строки", c)):
        t = cc.groupby(["match_id", "event"]).n.sum().unstack(fill_value=0).reindex(ms, fill_value=0)
        t = t.loc[:, (t > 0).mean() > 0.2]
        g = op.loc[ms]
        print(f"== feed{f} {mode}")
        for y in Y:
            ok = g[y].notna()
            yy, tt = g.loc[ok, y], t[ok]
            single = {ev: (tt[ev] == yy).mean() for ev in tt}
            top = sorted(single, key=single.get, reverse=True)[:12]
            pairs = {(a, b): ((tt[a] + tt[b]) == yy).mean() for a, b in itertools.combinations(top, 2)}
            best1 = max(single, key=single.get); best2 = max(pairs, key=pairs.get)
            print(f"  {y}: один {best1} {single[best1]:.3f} | пара {best2} {pairs[best2]:.3f}")
