"""Какие коды событий совпадают с голами и угловыми: доля точных совпадений счётчика и корреляция."""
import pandas as pd

D, W = "/w/data", "/w/work"
op = pd.read_parquet(f"{D}/open_matches.parquet")
op = op[~op.extra_time].set_index("match_id")
T = {"голы": ("home_goals_90", "away_goals_90"), "угловые": ("home_corners_90", "away_corners_90"),
     "удары": ("shots_h", "shots_a"), "в створ": ("sot_h", "sot_a"), "фолы": ("foul_h", "foul_a"),
     "жёлтые": ("yc_h", "yc_a"), "офсайды": ("offs_h", "offs_a")}
for f in (1, 2, 3):
    c = pd.read_parquet(f"{W}/feed{f}_counts.parquet")
    c = c[c.side.isin(["home", "away"]) & c.match_id.isin(op.index)]
    p = c.groupby(["match_id", "event", "side"]).n.sum().unstack("side", fill_value=0)
    ms = c.match_id.unique()
    print(f"===== feed{f}: матчей с open {len(ms)}")
    ev_share = c.groupby("event").match_id.nunique() / len(ms)
    for name, (yh, ya) in T.items():
        rows = []
        for ev in ev_share[ev_share > 0.3].index:
            x = p.xs(ev, level="event").reindex(ms, fill_value=0)
            y = op.loc[ms, [yh, ya]].dropna()
            x = x.loc[y.index]
            if len(y) < 500:
                continue
            exact = ((x.home == y[yh]) & (x.away == y[ya])).mean()
            corr = pd.concat([x.home, x.away]).corr(pd.concat([y[yh], y[ya]]))
            rows.append((ev, round(exact, 3), round(corr, 3), round(x.home.mean(), 2), round(y[yh].mean(), 2), len(y)))
        r = pd.DataFrame(rows, columns=["event", "exact", "corr", "mean_x", "mean_y", "n"]).sort_values("corr", ascending=False)
        print(f"-- {name}\n{r.head(4).to_string(index=False)}")
