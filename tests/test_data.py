import numpy as np
import pandas as pd

from prematch import data


def _m(mid, corners=np.nan, et=False):
    return {"match_id": mid, "kickoff_utc": pd.Timestamp("2025-01-01"), "home_corners_90": corners,
            "away_corners_90": corners, "extra_time": et}


def test_corners_come_from_open_first_then_feeds_by_accuracy():
    m = pd.DataFrame([_m(1, 4.0), _m(2), _m(3), _m(4, et=True)])
    fs = {1: pd.DataFrame({"match_id": [1, 2, 4], "stat": "corners", "home": [9, 5, 7], "away": [9, 6, 7]}),
          3: pd.DataFrame({"match_id": [2, 3], "stat": "corners", "home": [8, 3], "away": [8, 2]})}
    out = data.fill_from_feeds(m, fs).set_index("match_id")
    assert out.loc[1, "home_corners_90"] == 4.0          # открытый источник важнее ленты
    assert out.loc[2, "home_corners_90"] == 5           # лента 1 точнее ленты 3
    assert out.loc[3, ["home_corners_90", "away_corners_90"]].tolist() == [3, 2]
    assert np.isnan(out.loc[4, "home_corners_90"])      # в ленте матча с овертаймом угловые овертайма


def test_feed_with_no_corners_at_all_did_not_record_them():
    """Лента 2 и 3: ноль угловых у обеих сторон — тип события не записан (по факту в таких матчах их ~9)."""
    m = pd.DataFrame([_m(5)])
    fs = {3: pd.DataFrame({"match_id": [5], "stat": "corners", "home": [0], "away": [0]})}
    assert np.isnan(data.fill_from_feeds(m, fs).loc[0, "home_corners_90"])


def test_target_match_missing_from_history_still_gets_a_row(tmp_path):
    """Прогноз нужен по строке на каждый целевой матч весны, даже если его нет в весенней истории."""
    base = {"kickoff_utc": pd.Timestamp("2026-03-02"), "league_id": 1, "home_team_id": 1, "away_team_id": 2,
            "home_goals_90": 1.0, "away_goals_90": 0.0, "home_corners_90": 3.0, "away_corners_90": 4.0}
    (tmp_path / "spring").mkdir()
    pd.DataFrame([{**base, "match_id": 1, "extra_time": False}]).to_parquet(tmp_path / "open_matches.parquet")
    pd.DataFrame([{**base, "match_id": 1}]).to_parquet(tmp_path / "core_matches.parquet")
    pd.DataFrame([{**base, "match_id": 2, "extra_time": False}]).to_parquet(tmp_path / "spring/open_matches.parquet")
    pd.DataFrame([{**base, "match_id": 3}]).to_parquet(tmp_path / "spring/core_matches.parquet")
    hist, core = data.load_matches(str(tmp_path))
    assert set(hist.match_id) == {1, 2, 3} and set(core.match_id) == {1, 3}
    assert hist.set_index("match_id").loc[3, "extra_time"] == False  # noqa: E712


def test_spring_with_format_drift_and_no_results_still_loads(tmp_path):
    """Весна без результатов, с другими типами и порядком колонок и дублем строки."""
    base = {"kickoff_utc": pd.Timestamp("2026-02-20 15:00"), "league_id": 1, "home_team_id": 1, "away_team_id": 2,
            "home_goals_90": 1.0, "away_goals_90": 0.0, "home_corners_90": 3.0, "away_corners_90": 4.0}
    (tmp_path / "spring").mkdir()
    pd.DataFrame([{**base, "match_id": 1, "extra_time": False}]).to_parquet(tmp_path / "open_matches.parquet")
    pd.DataFrame([{**base, "match_id": 1}]).to_parquet(tmp_path / "core_matches.parquet")
    spring = pd.DataFrame([{"away_team_id": "2", "home_team_id": "1", "league_id": "1", "match_id": "2",
                            "kickoff_utc": pd.Timestamp("2026-03-02 18:00", tz="Europe/Moscow"), "extra": "x"}])
    spring.to_parquet(tmp_path / "spring/open_matches.parquet")
    spring_core = pd.concat([spring, spring]).drop(columns=["extra"]).astype(
        {"match_id": float, "league_id": float, "home_team_id": float, "away_team_id": float})
    spring_core.to_parquet(tmp_path / "spring/core_matches.parquet")
    hist, core = data.load_matches(str(tmp_path))
    assert hist.match_id.tolist() == [1, 2] and core.match_id.tolist() == [1, 2]
    assert hist.kickoff_utc.tolist() == [pd.Timestamp("2026-02-20 15:00"), pd.Timestamp("2026-03-02 15:00")]
    assert (hist[["league_id", "home_team_id", "away_team_id"]].dtypes == "int64").all()
    assert hist.home_goals_90.isna().tolist() == [False, True]


def test_spring_core_without_spring_open_still_gets_a_row(tmp_path):
    base = {"kickoff_utc": pd.Timestamp("2026-03-02"), "league_id": 1, "home_team_id": 1, "away_team_id": 2}
    (tmp_path / "spring").mkdir()
    pd.DataFrame([{**base, "match_id": 1, "extra_time": False}]).to_parquet(tmp_path / "open_matches.parquet")
    pd.DataFrame([{**base, "match_id": 1}]).to_parquet(tmp_path / "core_matches.parquet")
    pd.DataFrame([{**base, "match_id": 3}]).to_parquet(tmp_path / "spring/core_matches.parquet")
    hist, core = data.load_matches(str(tmp_path))
    assert set(hist.match_id) == {1, 3} and set(core.match_id) == {1, 3}
