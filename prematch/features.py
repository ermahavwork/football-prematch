"""Признаки матча только из того, что было известно до его начала.

- скользящие средние команды с затуханием (по матчам) для голов, угловых, статистики открытых источников и лент;
- онлайн-рейтинги атаки и защиты (пуассоновские, как Elo для счёта): прогноз матча берётся до обновления,
  матчи с одним временем начала обновляют рейтинги пачкой, после того как прогноз получили все;
- средние лиги, отдых, число сыгранных матчей, тип турнира.
"""
import numpy as np
import pandas as pd

TARGETS = ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]
OPEN_STATS = ["xg", "shots", "sot", "sbox", "poss", "bigc", "tbox", "f3e", "acrs", "offs", "foul", "yc"]
HALFLIVES = {"core": (3, 10, 30), "other": (10,)}
# prior — стартовый уровень на команду за матч (общеизвестный порядок величин), дальше уровень учится онлайн
# шаги подобраны по отклонению одних рейтингов на весне 2025 и дек–фев (tune_ratings.py); медленные — вдвое меньше:
# быстрые ловят форму, медленные держат уровень команды
RATING = {"goals": {"eta": 0.03, "eta_league": 0.002, "prior": 1.3},
          "corners": {"eta": 0.03, "eta_league": 0.005, "prior": 4.7},
          "goals_slow": {"eta": 0.015, "eta_league": 0.002, "prior": 1.3},
          "corners_slow": {"eta": 0.015, "eta_league": 0.005, "prior": 4.7}}


def _feed_wide(feed_stats: dict[int, pd.DataFrame], kickoff: pd.Series) -> pd.DataFrame:
    """Счётчики лент шириной: <stat>_h, <stat>_a. Голы и угловые лент идут в цели через data.fill_from_feeds.
    Ноль у обеих сторон у частого события — событие лента в матче не записала. Частое — в среднем больше одного
    за матч по матчам ленты, начавшимся раньше этого (kickoff: время начала по match_id)."""
    parts = []
    for s in feed_stats.values():
        if s is None or s.empty:
            continue
        s = s[~s.stat.isin(["goals", "corners"])].astype({"home": "float32", "away": "float32"})
        n, t = s.home + s.away, s.match_id.map(kickoff).rename("t")
        g = n.groupby([s.stat, t]).agg(["sum", "count"])
        before = g.groupby(level="stat").cumsum() - g
        common = (before["sum"] / before["count"] > 1).reindex(pd.MultiIndex.from_arrays([s.stat, t]),
                                                               fill_value=False).to_numpy(bool)
        s.loc[(n == 0).to_numpy() & common, ["home", "away"]] = np.nan
        w = s.pivot(index="match_id", columns="stat", values=["home", "away"])
        w.columns = [f"{st}_{'h' if side == 'home' else 'a'}" for side, st in w.columns]
        parts.append(w)
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


def _team_rows(m: pd.DataFrame, stats: list[str]) -> pd.DataFrame:
    """По строке на команду в матче: <stat>_for, <stat>_against."""
    rows = []
    for side, other in (("h", "a"), ("a", "h")):
        cols = {"match_id": m.match_id.to_numpy(), "kickoff_utc": m.kickoff_utc.to_numpy(),
                "team": m[f"{'home' if side == 'h' else 'away'}_team_id"].to_numpy(), "is_home": side == "h"}
        for s in stats:
            cols[f"{s}_for"] = m[f"{s}_{side}"].to_numpy(dtype="float32")
            cols[f"{s}_against"] = m[f"{s}_{other}"].to_numpy(dtype="float32")
        rows.append(pd.DataFrame(cols))
    t = pd.concat(rows, ignore_index=True)
    return t.sort_values(["kickoff_utc", "match_id", "is_home"], kind="stable").reset_index(drop=True)


def _ew_before(t: pd.DataFrame, cols: list[str], halflife: int) -> pd.DataFrame:
    """Среднее с затуханием по прошлым матчам команды (текущий матч не входит)."""
    ew = t.groupby("team", sort=False)[cols].ewm(halflife=halflife, ignore_na=True).mean()
    ew = ew.reset_index(level=0, drop=True).sort_index()
    return ew.groupby(t.team, sort=False).shift(1).astype("float32")


def online_ratings(m: pd.DataFrame, stat: str, eta: float, eta_league: float,
                   prior: float) -> tuple[np.ndarray, np.ndarray]:
    """Ожидания по рейтингам до матча: log λ_h = μ + лига + дом + атака_h − защита_a, log λ_a = μ + лига + атака_a − защита_h.
    Обновление — шаг натурального градиента пуассоновского правдоподобия: (y / λ − 1)."""
    h = pd.factorize(pd.concat([m.home_team_id, m.away_team_id]))[0]
    n = len(m)
    hi, ai = h[:n], h[n:]
    li = pd.factorize(m.league_id)[0]
    yh = m[f"home_{stat}_90"].to_numpy(float)
    ya = m[f"away_{stat}_90"].to_numpy(float)
    t = m.kickoff_utc.to_numpy()
    att, dfn = np.zeros(h.max() + 1), np.zeros(h.max() + 1)
    lg, hadv = np.zeros(li.max() + 1), np.full(li.max() + 1, 0.15)
    mu = np.log(prior)
    out_h, out_a = np.empty(n), np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and t[j] == t[i]:
            j += 1
        base = mu + lg[li[i:j]]
        out_h[i:j] = base + hadv[li[i:j]] + att[hi[i:j]] - dfn[ai[i:j]]
        out_a[i:j] = base + att[ai[i:j]] - dfn[hi[i:j]]
        for k in range(i, j):
            if np.isnan(yh[k]) or np.isnan(ya[k]):
                continue
            rh = min(yh[k] / np.exp(out_h[k]) - 1, 3.0)
            ra = min(ya[k] / np.exp(out_a[k]) - 1, 3.0)
            att[hi[k]] += eta * rh
            dfn[ai[k]] -= eta * rh
            att[ai[k]] += eta * ra
            dfn[hi[k]] -= eta * ra
            lg[li[k]] += eta_league * (rh + ra) / 2
            hadv[li[k]] += eta_league * (rh - ra) / 2
            mu += eta_league / 10 * (rh + ra) / 2
        i = j
    return np.exp(out_h), np.exp(out_a)


def build(matches: pd.DataFrame, feed_stats: dict[int, pd.DataFrame], rating: dict | None = None) -> pd.DataFrame:
    """Признаки по каждому матчу истории (строка на матч, в порядке начала)."""
    m = matches.sort_values(["kickoff_utc", "match_id"], kind="stable").reset_index(drop=True)
    m = m.rename(columns={"home_goals_90": "goals_h", "away_goals_90": "goals_a",
                          "home_corners_90": "corners_h", "away_corners_90": "corners_a"})
    fw = _feed_wide(feed_stats, m.set_index("match_id").kickoff_utc)
    if not fw.empty:
        m = m.join(fw, on="match_id")
    other = [s for s in OPEN_STATS if f"{s}_h" in m] + sorted({c[:-2] for c in fw.columns})
    t = _team_rows(m, ["goals", "corners"] + other)
    g = t.groupby("team", sort=False)
    feats = pd.DataFrame({"match_id": t.match_id, "is_home": t.is_home,
                          "n_prev": g.cumcount().astype("float32"),
                          "rest_days": (g.kickoff_utc.diff().dt.total_seconds() / 86400).astype("float32")})
    for kind, stats in (("core", ["goals", "corners"]), ("other", other)):
        cols = [f"{s}_{x}" for s in stats for x in ("for", "against")]
        for hl in HALFLIVES[kind]:
            feats = pd.concat([feats, _ew_before(t, cols, hl).add_suffix(f"_ew{hl}")], axis=1)
    side = {True: "h_", False: "a_"}
    out = m[["match_id", "kickoff_utc", "league_id", "league_type", "round",
             "home_team_id", "away_team_id"]].copy()
    for is_home, pre in side.items():
        f = feats[feats.is_home == is_home].drop(columns="is_home").set_index("match_id").add_prefix(pre)
        out = out.join(f, on="match_id")
    ordered = matches.sort_values(["kickoff_utc", "match_id"], kind="stable")
    for name, p in (rating or RATING).items():
        out[f"r_{name}_h"], out[f"r_{name}_a"] = online_ratings(ordered, name.removesuffix("_slow"), **p)
    for stat in ("goals", "corners"):
        tot = (m[f"{stat}_h"] + m[f"{stat}_a"]).astype("float32")
        diff = (m[f"{stat}_h"] - m[f"{stat}_a"]).astype("float32")
        gl = pd.DataFrame({"tot": tot, "diff": diff}).groupby(m.league_id, sort=False)
        for name, col in (("tot", "tot"), ("homeadv", "diff")):
            ew = gl[col].transform(lambda s: s.ewm(halflife=200, ignore_na=True).mean().shift())
            # матчи лиги с одним временем начала: значение до всей пачки (у первого в пачке)
            ew = ew.groupby([m.league_id, m.kickoff_utc], sort=False).transform("first")
            out[f"lg_{stat}_{name}"] = ew.astype("float32")
    out["month"] = out.kickoff_utc.dt.month.astype("float32")
    out["league_type"] = out.league_type.astype("category")
    for c in TARGETS:
        out[c] = matches.set_index("match_id").loc[out.match_id, c].to_numpy()
    return out
