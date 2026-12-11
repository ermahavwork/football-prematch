"""Ленты событий трёх провайдеров → счётчики событий матча по сторонам.

Коды расшифрованы сверкой с известными голами и угловыми (`notebooks`, раздел «Расшифровка лент»):
- лента 1: сторона зашита в код; в части матчей каждое событие продублировано строкой без стороны,
  поэтому событие считается один раз по (матч, код, время события);
- лента 2: коды общие для сторон, сторона в колонке `side`;
- лента 3: сторона в коде у большинства кодов, у нескольких в колонке; есть периоды овертайма и пенальти —
  они в счётчики основного времени не идут.
Остальные пары кодов не названы по смыслу, это признаки интенсивности игры (атаки, передачи, удары и т. п.).
"""
from pathlib import Path

import duckdb
import pandas as pd

GOALS = {1: ("event155", "event21"), 2: "event40", 3: ("event45", "event79")}
CORNERS = {1: ("event114", "event64"), 2: "event33", 3: ("event22", "event37")}
# пары «код хозяев, код гостей», собраны по профилю минут и среднему за матч (покрытие матчей > 30%)
PAIRS = {
    1: [("event48", "event25"), ("event123", "event70"), ("event27", "event13"), ("event52", "event1"),
        ("event75", "event100"), ("event14", "event142"), ("event92", "event135"), ("event28", "event132"),
        ("event39", "event152"), ("event173", "event54"), ("event116", "event124"), ("event158", "event96"),
        ("event17", "event43"), ("event122", "event12"), ("event4", "event53"), ("event119", "event163"),
        ("event60", "event168"), ("event23", "event112"), ("event77", "event129"), ("event72", "event167"),
        ("event57", "event120"), ("event89", "event176"), ("event71", "event36"), ("event10", "event170"),
        ("event111", "event107"), ("event94", "event150"), ("event16", "event164")],
    3: [("event103", "event137"), ("event25", "event140"), ("event120", "event38"), ("event125", "event132"),
        ("event86", "event92"), ("event66", "event75"), ("event143", "event65"), ("event153", "event48"),
        ("event115", "event97"), ("event31", "event118"), ("event24", "event88"), ("event59", "event146"),
        ("event62", "event11"), ("event142", "event54"), ("event122", "event16"), ("event109", "event44"),
        ("event17", "event107"), ("event72", "event10"), ("event21", "event77"), ("event12", "event4"),
        ("event108", "event58"), ("event105", "event119")],
}
SHARED = {2: ["event13", "event14", "event15", "event17", "event2", "event23", "event24", "event29", "event41",
              "event44", "event46", "event48", "event49", "event51", "event52", "event54", "event6", "event64",
              "event67", "event68", "event7"],
          3: ["event36", "event39", "event46", "event52", "event8"]}
for _f, _codes in ((1, GOALS[1] + CORNERS[1]), (3, GOALS[3] + CORNERS[3])):
    PAIRS[_f] = [GOALS[_f], CORNERS[_f]] + PAIRS[_f]
COLUMNS = ["match_id", "stat", "home", "away"]


def _code_table(feed: int) -> pd.DataFrame:
    """event → (stat, side); side None — сторона из колонки ленты."""
    rows = []
    for h, a in PAIRS.get(feed, []):
        stat = "goals" if (h, a) == GOALS[feed] else "corners" if (h, a) == CORNERS[feed] else f"f{feed}_{h}"
        rows += [(h, stat, "home"), (a, stat, "away")]
    shared = SHARED.get(feed, []) + ([GOALS[2], CORNERS[2]] if feed == 2 else [])
    for code in shared:
        stat = "goals" if code == GOALS.get(2) and feed == 2 else "corners" if code == CORNERS.get(2) and feed == 2 \
            else f"f{feed}_{code}"
        rows.append((code, stat, None))
    return pd.DataFrame(rows, columns=["event", "stat", "fixed_side"])


def feed_stats(path: Path, feed: int, threads: int = 8) -> pd.DataFrame:
    """Счётчики событий по матчу: match_id, stat, home, away. Матч есть в таблице, если в ленте у него есть события."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.register("codes", _code_table(feed))
    src = f"(SELECT * REPLACE (CAST(match_id AS BIGINT) AS match_id) FROM read_parquet('{path}'))"
    if feed == 1:       # дубль без стороны отличается только side: одно событие — один (матч, код, время)
        rows = f"(SELECT match_id, event, NULL AS side, NULL AS period FROM {src} GROUP BY match_id, event, event_time)"
    else:               # точный дубль строки — одно событие
        rows = f"(SELECT DISTINCT * FROM {src})"
    q = f"""
        WITH ev AS (
            SELECT e.match_id, c.stat, coalesce(c.fixed_side, e.side) AS side
            FROM {rows} e JOIN codes c USING (event)
            WHERE coalesce(e.period, '') NOT IN ('extra_time_first_half', 'extra_time_second_half', 'penalties')
        ), covered AS (SELECT DISTINCT match_id FROM {src})
        SELECT m.match_id, s.stat,
               count(CASE WHEN ev.side = 'home' THEN 1 END) AS home,
               count(CASE WHEN ev.side = 'away' THEN 1 END) AS away
        FROM covered m CROSS JOIN (SELECT DISTINCT stat FROM codes) s
        LEFT JOIN ev ON ev.match_id = m.match_id AND ev.stat = s.stat
        GROUP BY m.match_id, s.stat"""
    return con.execute(q).df()[COLUMNS]


def load_all(data_dir: str, threads: int = 8) -> dict[int, pd.DataFrame]:
    """Счётчики трёх лент из основных данных и из data/spring (если есть)."""
    out = {}
    for f in (1, 2, 3):
        parts = [feed_stats(Path(d) / f"feed{f}_events.parquet", f, threads) for d in (data_dir, f"{data_dir}/spring")]
        out[f] = pd.concat([p for p in parts if not p.empty] or [parts[0]]).drop_duplicates(["match_id", "stat"],
                                                                                             keep="last")
    return out
