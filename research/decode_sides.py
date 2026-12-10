"""Сколько кодов односторонние (сторона зашита в код) и сколько общих, по каждой ленте."""
import pandas as pd

W = "/w/work"
for f in (1, 2, 3):
    c = pd.read_parquet(f"{W}/feed{f}_counts.parquet")
    s = c[c.side != "none"].groupby(["event", "side"]).n.sum().unstack(fill_value=0)
    s["home_share"] = s.get("home", 0) / s.sum(axis=1)
    per = c.groupby("event").agg(matches=("match_id", "nunique"), rows=("n", "sum"))
    s = s.join(per, how="right").fillna({"home_share": -1})
    one = s[(s.home_share > 0.98) | ((s.home_share < 0.02) & (s.home_share >= 0))]
    both = s[(s.home_share >= 0.02) & (s.home_share <= 0.98)]
    none = s[s.home_share < 0]
    print(f"feed{f}: односторонних {len(one)}, общих {len(both)}, без стороны {len(none)}; "
          f"доля матчей у кодов >30%: {(per.matches / c.match_id.nunique() > 0.3).sum()}")
