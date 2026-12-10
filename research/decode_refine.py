"""Уточнение лент 2 и 3: фильтр периодов (лента 3), строки без стороны (лента 2), причины расхождений."""
import duckdb
import pandas as pd

D, W = "/w/data", "/w/work"
op = pd.read_parquet(f"{D}/open_matches.parquet")
op = op[~op.extra_time].set_index("match_id")
con = duckdb.connect(); con.execute("SET threads=14; SET memory_limit='14GB'")
f3 = con.execute(f"""SELECT match_id, event, count(*) n FROM '{D}/feed3_events.parquet'
    WHERE event IN ('event45','event79','event22','event37') AND coalesce(period,'') IN ('first_half','second_half','')
    GROUP BY ALL""").df().pivot_table(index="match_id", columns="event", values="n", fill_value=0)
g = op.loc[op.index.intersection(f3.index)]; f3 = f3.reindex(g.index, fill_value=0)
for ev, y in (("event45", "home_goals_90"), ("event79", "away_goals_90"), ("event22", "home_corners_90"), ("event37", "away_corners_90")):
    ok = g[y].notna(); d = f3.loc[ok, ev] - g.loc[ok, y]
    print(f"feed3 {ev}→{y}: точно {(d == 0).mean():.3f}, больше {(d > 0).mean():.3f}, меньше {(d < 0).mean():.3f}")
# дубли: одинаковые (match_id, event, minute, side) — повтор одного события?
dup = con.execute(f"""SELECT event, count(*) n, count(DISTINCT (match_id, minute, seq)) u FROM '{D}/feed3_events.parquet'
    WHERE event IN ('event45','event22') GROUP BY event""").df(); print(dup)
f2 = con.execute(f"""SELECT match_id, event, coalesce(side,'none') side, count(*) n FROM '{D}/feed2_events.parquet'
    WHERE event IN ('event40','event2','event46','event33') GROUP BY ALL""").df()
print(f2.groupby(["event", "side"]).n.sum().unstack(fill_value=0))
p = f2[f2.side != "none"].pivot_table(index="match_id", columns=["event", "side"], values="n", aggfunc="sum", fill_value=0)
g = op.loc[op.index.intersection(p.index)]; p = p.reindex(g.index, fill_value=0)
for ev, (yh, ya) in (("event40", ("home_goals_90", "away_goals_90")), ("event46", ("home_corners_90", "away_corners_90")),
                     ("event33", ("home_corners_90", "away_corners_90"))):
    for s, y in (("home", yh), ("away", ya)):
        ok = g[y].notna(); d = p.loc[ok, (ev, s)] - g.loc[ok, y]
        print(f"feed2 {ev}/{s}→{y}: точно {(d == 0).mean():.3f}, больше {(d > 0).mean():.3f}, меньше {(d < 0).mean():.3f}")
