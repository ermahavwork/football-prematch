"""Эмуляция приёмки: всё до SPLIT — основные данные, SPLIT..END — data/spring/ в том же формате.
Ноутбук прогоняется на этой копии целиком (PREMATCH_DATA, PREMATCH_TRAIN_END), прогноз сверяется с фактом."""
import sys
from pathlib import Path

import duckdb

SRC, DST = Path("/w/data"), Path("/w/work/emul/data")
SPLIT, END = sys.argv[1] if len(sys.argv) > 1 else "2025-12-01", sys.argv[2] if len(sys.argv) > 2 else "2026-03-01"

con = duckdb.connect()
con.execute("SET threads=14; SET memory_limit='14GB'")
(DST / "spring").mkdir(parents=True, exist_ok=True)
for name in ("open_matches", "core_matches"):
    for where, out in ((f"kickoff_utc < '{SPLIT}'", DST), (f"kickoff_utc >= '{SPLIT}' AND kickoff_utc < '{END}'", DST / "spring")):
        con.execute(f"COPY (SELECT * FROM '{SRC}/{name}.parquet' WHERE {where}) TO '{out}/{name}.parquet'")
con.execute(f"CREATE TABLE ids AS SELECT match_id, kickoff_utc FROM '{SRC}/open_matches.parquet'")
for f in (1, 2, 3):
    for where, out in ((f"i.kickoff_utc < '{SPLIT}'", DST), (f"i.kickoff_utc >= '{SPLIT}' AND i.kickoff_utc < '{END}'", DST / "spring")):
        con.execute(f"""COPY (SELECT e.* FROM '{SRC}/feed{f}_events.parquet' e JOIN ids i USING (match_id) WHERE {where})
                        TO '{out}/feed{f}_events.parquet'""")
for p in sorted(DST.rglob("*.parquet")):
    print(p.relative_to(DST), con.execute(f"SELECT count(*) FROM '{p}'").fetchone()[0])
