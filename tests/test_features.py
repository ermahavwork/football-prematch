import numpy as np
import pandas as pd
import pytest

from prematch import features, model

TEAMS = [10, 11, 12, 13]


def _matches(n=40, seed=0, same_time_pairs=False):
    rng = np.random.default_rng(seed)
    rows, t = [], pd.Timestamp("2024-01-01 15:00")
    for i in range(n):
        h, a = rng.choice(TEAMS, 2, replace=False)
        if same_time_pairs and i % 2:
            h, a = [x for x in TEAMS if x not in (rows[-1]["home_team_id"], rows[-1]["away_team_id"])]
        else:
            t += pd.Timedelta("3D")
        rows.append({"match_id": i, "kickoff_utc": t, "league_id": 1, "league_type": "league", "season_id": 1.0,
                     "round": 1.0, "home_team_id": h, "away_team_id": a, "extra_time": False,
                     "home_goals_90": float(rng.poisson(1.4)), "away_goals_90": float(rng.poisson(1.1)),
                     "home_corners_90": float(rng.poisson(5)), "away_corners_90": float(rng.poisson(4.4))})
    return pd.DataFrame(rows)


def _changed(m, k, **values):
    m = m.copy()
    for col, v in values.items():
        m.loc[m.match_id == k, col] = v
    return m


@pytest.mark.parametrize("k", [5, 20, 39])
def test_features_of_a_match_do_not_see_its_own_or_later_results(k):
    m = _matches()
    a = features.build(m, {})
    b = features.build(_changed(m, k, home_goals_90=9.0, away_corners_90=20.0), {})
    cols = [c for c in a.columns if c not in features.TARGETS]
    early = a.match_id <= k
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])
    if k < 39:
        assert not a.loc[~early, cols].equals(b.loc[~early, cols])


def test_matches_at_the_same_kickoff_do_not_see_each_other():
    m = _matches(same_time_pairs=True)
    a = features.build(m, {})
    b = features.build(_changed(m, 2, home_goals_90=9.0, home_corners_90=20.0), {})
    cols = [c for c in a.columns if c not in features.TARGETS]
    assert m.loc[2, "kickoff_utc"] == m.loc[3, "kickoff_utc"]
    pd.testing.assert_frame_equal(a.loc[a.match_id <= 3, cols], b.loc[b.match_id <= 3, cols])


def test_rating_rises_for_a_team_that_scores_more_than_expected():
    m = _matches(n=200, seed=1)
    m.loc[m.home_team_id == 10, "home_goals_90"] += 3
    m.loc[m.away_team_id == 10, "away_goals_90"] += 3
    f = features.build(m, {}).set_index("match_id")
    late = m[(m.match_id > 150) & (m.home_team_id == 10)].match_id
    others = m[(m.match_id > 150) & (m.home_team_id != 10)].match_id
    assert f.loc[late, "r_goals_h"].mean() > f.loc[others, "r_goals_h"].mean() + 1


def test_first_match_of_a_team_has_no_history_features():
    f = features.build(_matches(), {}).set_index("match_id")
    assert np.isnan(f.loc[0, "h_goals_for_ew3"]) and f.loc[0, "h_n_prev"] == 0


def _feed(m, counts):
    """Лента с одним счётчиком f9_x: counts[i] событий у каждой стороны в матче i."""
    return {9: pd.DataFrame({"match_id": m.match_id, "stat": "f9_x", "home": counts, "away": counts})}


def test_later_feed_data_does_not_change_earlier_features():
    """Частое ли событие (ноль — «не записано»), решается только по матчам до текущего."""
    m = _matches()
    counts = (np.arange(40) % 4 == 1).astype("int64")
    later = counts.copy()
    later[30:] = 20
    a = features.build(m, _feed(m, counts))
    b = features.build(m, _feed(m, later))
    cols = [c for c in a.columns if c not in features.TARGETS]
    early = a.match_id <= 30
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])


def test_zero_of_a_frequent_feed_event_counts_as_not_recorded():
    m = _matches()
    counts = np.full(40, 5)
    counts[10] = 0
    a = features.build(m, _feed(m, counts))
    fs = _feed(m, counts)
    fs[9] = fs[9][fs[9].match_id != 10]
    b = features.build(m, fs)
    pd.testing.assert_frame_equal(a, b)


def test_matches_without_results_get_features_and_ratings():
    """Весна без результатов: строки у всех матчей, признаки по сыгранным раньше."""
    m = _matches()
    late = m.match_id >= 30
    m.loc[late, features.TARGETS] = np.nan
    f = features.build(m, {})
    assert len(f) == 40 and np.isfinite(f.loc[f.match_id >= 30, ["r_goals_h", "r_corners_a"]]).all().all()
    pd.testing.assert_frame_equal(f[f.match_id <= 30].drop(columns=features.TARGETS),
                                  features.build(_matches(), {})[lambda x: x.match_id <= 30]
                                  .drop(columns=features.TARGETS))


def test_new_teams_and_league_get_finite_positive_predictions():
    m = _matches(n=200, seed=2)
    new = m.match_id >= 190
    m.loc[new, ["home_team_id", "away_team_id", "league_id"]] = [900, 901, 2]
    m.loc[new, "league_type"] = "cup"
    f = features.build(m, {})
    pred = model.predict(model.fit(f[~new.to_numpy()], {"min_data_in_leaf": 5}, rounds=20), f[new.to_numpy()])
    assert len(pred) == 10 and np.isfinite(pred.to_numpy()).all() and (pred.to_numpy() > 0).all()
