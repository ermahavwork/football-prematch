import pandas as pd
import pytest

from prematch import feeds

T0 = pd.Timestamp("2025-01-01 15:00", tz="UTC")


def _write(tmp_path, feed, rows):
    df = pd.DataFrame(rows, columns=["match_id", "event", "side", "period", "event_time"])
    df["minute"] = "10:00"
    path = tmp_path / f"feed{feed}_events.parquet"
    df.to_parquet(path, row_group_size=2)       # несколько групп строк: события матча разрезаны между ними
    return path


def _get(stats, match, stat):
    return stats.set_index(["match_id", "stat"]).loc[(match, stat), ["home", "away"]].tolist()


def test_feed1_duplicate_rows_without_side_count_once(tmp_path):
    """В части матчей лента 1 пишет каждое событие дважды: со стороной и без неё."""
    t = T0
    path = _write(tmp_path, 1, [(1, "event155", "home", None, t), (1, "event155", None, None, t),
                                (1, "event21", None, None, t + pd.Timedelta("5min")),
                                (1, "event114", "home", None, t), (1, "event114", "home", None, t + pd.Timedelta("1min"))])
    s = feeds.feed_stats(path, 1)
    assert _get(s, 1, "goals") == [1, 1]
    assert _get(s, 1, "corners") == [2, 0]


def test_feed3_extra_time_and_penalties_are_not_counted(tmp_path):
    path = _write(tmp_path, 3, [(7, "event45", "home", "second_half", T0),
                                (7, "event45", "home", "extra_time_first_half", T0),
                                (7, "event79", "away", "penalties", T0),
                                (7, "event22", "home", "first_half", T0)])
    s = feeds.feed_stats(path, 3)
    assert _get(s, 7, "goals") == [1, 0]
    assert _get(s, 7, "corners") == [1, 0]


def test_feed2_side_comes_from_the_side_column(tmp_path):
    path = _write(tmp_path, 2, [(3, "event40", "away", None, T0), (3, "event33", "home", None, T0),
                                (3, "event33", "home", None, T0 + pd.Timedelta("1min"))])
    s = feeds.feed_stats(path, 2)
    assert _get(s, 3, "goals") == [0, 1]
    assert _get(s, 3, "corners") == [2, 0]


def test_stats_absent_in_a_covered_match_are_zero_not_missing(tmp_path):
    path = _write(tmp_path, 2, [(3, "event40", "away", None, T0)])
    assert _get(feeds.feed_stats(path, 2), 3, "corners") == [0, 0]


def test_missing_feed_file_gives_empty_table(tmp_path):
    s = feeds.feed_stats(tmp_path / "nope.parquet", 2)
    assert s.empty and list(s.columns) == ["match_id", "stat", "home", "away"]


@pytest.mark.parametrize("feed", [1, 3])
def test_every_paired_code_has_one_side(feed):
    codes = [c for pair in feeds.PAIRS[feed] for c in pair]
    assert len(codes) == len(set(codes))


def test_feeds_are_read_from_main_and_spring_folders(tmp_path):
    (tmp_path / "spring").mkdir()
    _write(tmp_path, 2, [(1, "event40", "home", None, T0)])
    _write(tmp_path / "spring", 2, [(2, "event40", "away", None, T0)])
    s = feeds.load_all(str(tmp_path), threads=2)
    assert set(s[2].match_id) == {1, 2} and s[1].empty and s[3].empty


@pytest.mark.parametrize("feed", [2, 3])
def test_exact_duplicate_rows_count_once(tmp_path, feed):
    goal = feeds.GOALS[feed] if feed == 2 else feeds.GOALS[feed][0]
    path = _write(tmp_path, feed, [(4, goal, "home", "first_half", T0)] * 2)
    assert _get(feeds.feed_stats(path, feed), 4, "goals") == [1, 0]


def test_feed_file_with_no_rows_gives_empty_table(tmp_path):
    s = feeds.feed_stats(_write(tmp_path, 2, []), 2)
    assert s.empty and list(s.columns) == ["match_id", "stat", "home", "away"]


def test_spring_feed_with_string_match_ids_joins_main(tmp_path):
    (tmp_path / "spring").mkdir()
    _write(tmp_path, 2, [(1, "event40", "home", None, T0)])
    _write(tmp_path / "spring", 2, [("2", "event40", "away", None, T0)])
    s = feeds.load_all(str(tmp_path), threads=2)
    assert set(s[2].match_id) == {1, 2} and s[2].match_id.dtype == "int64"
