"""Варианты data/spring/ для проверки устойчивости ноутбука. Основные данные — ссылки на исходные файлы.

python research/spring_variants.py <данные с весной> <папка назначения> <вариант>
  noresults — у весны нет результатов: в open_matches голы, угловые и статистика пустые, в core_matches колонок нет;
  nofeeds   — ленты весны: feed1 нет, в feed2 нет строк, feed3 только у половины матчей и каждая строка дважды;
  newteams  — каждая десятая команда весны и самая частая лига весны заменены новыми, в истории их нет;
  drift     — обратный порядок колонок, лишняя колонка, id строками (open) и дробными (core), время с часовым
              поясом, match_id ленты 2 строкой.
python research/spring_variants.py <данные без весны> <папка назначения> size <начало> <конец>
  size      — весна из матчей окна [начало, конец) со сдвигом на 01.03.2026 и новыми match_id: проверка времени
              прогона на весне нужного размера.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SRC, DST, KIND = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
IDS = ["match_id", "league_id", "home_team_id", "away_team_id"]
NEW = 10**10                    # сдвиг id: таких в данных нет
(DST / "spring").mkdir(parents=True, exist_ok=True)
for p in SRC.glob("*.parquet"):
    (DST / p.name).unlink(missing_ok=True)
    (DST / p.name).symlink_to(p.resolve())
con = duckdb.connect()

if KIND == "size":
    start, end = sys.argv[4:6]
    win = f"kickoff_utc >= '{start}' AND kickoff_utc < '{end}'"
    shift = f"(TIMESTAMP '2026-03-01' - TIMESTAMP '{start}')"
    for name in ("open_matches", "core_matches"):
        con.execute(f"""COPY (SELECT * REPLACE (match_id + {NEW} AS match_id, kickoff_utc + {shift} AS kickoff_utc)
                              FROM '{SRC}/{name}.parquet' WHERE {win}) TO '{DST}/spring/{name}.parquet'""")
    for f in (1, 2, 3):
        con.execute(f"""COPY (SELECT * REPLACE (match_id + {NEW} AS match_id) FROM '{SRC}/feed{f}_events.parquet'
                              WHERE match_id IN (SELECT match_id FROM '{SRC}/open_matches.parquet' WHERE {win}))
                        TO '{DST}/spring/feed{f}_events.parquet'""")
else:
    o = pd.read_parquet(SRC / "spring/open_matches.parquet")
    c = pd.read_parquet(SRC / "spring/core_matches.parquet")
    feeds = {f: f"'{SRC}/spring/feed{f}_events.parquet'" for f in (1, 2, 3)}
    queries = {f: f"SELECT * FROM {src}" for f, src in feeds.items()}
    if KIND == "noresults":
        o[[x for x in o.columns if x.endswith(("_90", "_h", "_a"))]] = np.nan
        c = c.drop(columns=[x for x in c.columns if x.endswith("_90")])
    elif KIND == "nofeeds":
        del queries[1]
        queries[2] += " LIMIT 0"
        queries[3] = f"SELECT * FROM {feeds[3]} WHERE match_id % 2 = 0"
        queries[3] = f"{queries[3]} UNION ALL {queries[3]}"
    elif KIND == "newteams":
        teams = pd.unique(o[["home_team_id", "away_team_id"]].to_numpy().ravel())
        league = c.league_id.mode()[0]
        for d in (o, c):
            for side in ("home_team_id", "away_team_id"):
                d.loc[d[side].isin(teams[::10]), side] += NEW
            d.loc[d.league_id == league, "league_id"] += NEW
    elif KIND == "drift":
        o = o[o.columns[::-1]].assign(source="x").astype(dict.fromkeys(IDS, str))
        o["kickoff_utc"] = o.kickoff_utc.dt.tz_localize("UTC").dt.tz_convert("Europe/Moscow")
        c = c[c.columns[::-1]].astype(dict.fromkeys(IDS, float))
        queries[2] = f"SELECT * EXCLUDE (match_id), CAST(match_id AS VARCHAR) AS match_id FROM {feeds[2]}"
    else:
        sys.exit(f"неизвестный вариант {KIND}")
    o.to_parquet(DST / "spring/open_matches.parquet", index=False)
    c.to_parquet(DST / "spring/core_matches.parquet", index=False)
    for f, q in queries.items():
        con.execute(f"COPY ({q}) TO '{DST}/spring/feed{f}_events.parquet'")
