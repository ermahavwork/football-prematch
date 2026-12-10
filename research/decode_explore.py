"""Разведка: счётчики событий лент по матчу и стороне, сопоставление кодов с известными голами и угловыми."""
import duckdb
import pandas as pd

D, W = "/w/data", "/w/work"
con = duckdb.connect()
con.execute("SET threads=14; SET memory_limit='14GB'; SET temp_directory='/w/work/tmp'")
for f in (1, 2, 3):
    con.execute(f"""COPY (SELECT match_id, event, coalesce(side,'none') side, period, count(*) n
                    FROM '{D}/feed{f}_events.parquet' GROUP BY ALL) TO '{W}/feed{f}_counts.parquet'""")
    c = pd.read_parquet(f"{W}/feed{f}_counts.parquet")
    print(f"feed{f}: матчей {c.match_id.nunique()}, кодов {c.event.nunique()}, периоды {c.period.value_counts(dropna=False).head(8).to_dict()}", flush=True)
