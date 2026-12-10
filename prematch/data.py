"""Матчи: история и целевые, пропуски угловых — из лент событий."""
import pandas as pd

FEED_ORDER = (1, 3, 2)          # по точности расшифровки угловых: 97,5%, 94%, 80% точных совпадений с фактом


def fill_from_feeds(matches: pd.DataFrame, feed_stats: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Угловые за 90 минут, которых нет в открытом источнике: из лент по порядку точности.
    Матч с овертаймом не заполняем: лента считает и угловые овертайма."""
    m = matches.copy()
    for f in FEED_ORDER:
        s = feed_stats.get(f)
        if s is None or s.empty:
            continue
        c = s[(s.stat == "corners") & (s.home + s.away > 0)].set_index("match_id")   # ноль у обеих — не записаны
        need = m.home_corners_90.isna() & ~m.extra_time.fillna(False).astype(bool) & m.match_id.isin(c.index)
        ids = m.loc[need, "match_id"]
        m.loc[need, "home_corners_90"] = c.loc[ids, "home"].to_numpy(dtype=float)
        m.loc[need, "away_corners_90"] = c.loc[ids, "away"].to_numpy(dtype=float)
    m["corners_from_feed"] = matches.home_corners_90.isna() & m.home_corners_90.notna()
    return m


def load_matches(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """История (open_matches основного набора и весны) и целевые матчи (core основного набора и весны)."""
    parts_open, parts_core = [], []
    for d in (data_dir, f"{data_dir}/spring"):
        try:
            parts_open.append(pd.read_parquet(f"{d}/open_matches.parquet"))
            parts_core.append(pd.read_parquet(f"{d}/core_matches.parquet"))
        except FileNotFoundError:
            continue
    hist = pd.concat(parts_open).drop_duplicates("match_id", keep="last")
    core = pd.concat(parts_core).drop_duplicates("match_id", keep="last")
    # целевой матч без строки в истории всё равно получает признаки и прогноз
    hist = pd.concat([hist, core[~core.match_id.isin(hist.match_id)]]).sort_values("kickoff_utc", kind="stable")
    hist["extra_time"] = hist["extra_time"].fillna(False).astype(bool)
    return hist.reset_index(drop=True), core.reset_index(drop=True)

