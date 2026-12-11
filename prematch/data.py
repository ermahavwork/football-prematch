"""Матчи: история и целевые, пропуски угловых — из лент событий."""
from pathlib import Path

import pandas as pd

IDS = ["match_id", "league_id", "home_team_id", "away_team_id"]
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


def _load(data_dir: str, name: str) -> pd.DataFrame:
    """Основной набор и весна без дублей; id — целые, время начала — UTC без зоны."""
    parts = []
    for path in (Path(data_dir) / f"{name}.parquet", Path(data_dir) / "spring" / f"{name}.parquet"):
        if path.exists():
            m = pd.read_parquet(path)
            m[IDS] = m[IDS].astype("int64")
            m["kickoff_utc"] = pd.to_datetime(m.kickoff_utc, utc=True).dt.tz_localize(None)
            parts.append(m)
    return pd.concat(parts).drop_duplicates("match_id", keep="last")


def load_matches(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """История (open_matches основного набора и весны) и целевые матчи (core основного набора и весны)."""
    hist, core = _load(data_dir, "open_matches"), _load(data_dir, "core_matches")
    # целевой матч без строки в истории всё равно получает признаки и прогноз
    hist = pd.concat([hist, core[~core.match_id.isin(hist.match_id)]]).sort_values("kickoff_utc", kind="stable")
    hist["extra_time"] = hist["extra_time"].fillna(False).astype(bool)
    return hist.reset_index(drop=True), core.reset_index(drop=True)
