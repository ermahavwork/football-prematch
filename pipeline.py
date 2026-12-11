# %% [markdown]
# # Прогноз голов и угловых до начала матча
#
# Ноутбук выполняется сверху вниз без правок и в последней ячейке пишет `predictions_spring.parquet`.
# Код решения — пакет `prematch` (ячейки `%%writefile` ниже), тесты к нему лежат в репозитории (`tests/`).
#
# **Подход.** Ленты событий расшифрованы сверкой с известными голами и угловыми; из них восстановлены угловые там,
# где их нет в открытом источнике, и взяты счётчики остальных событий как признаки интенсивности игры. По каждой
# команде считаются средние с затуханием за прошлые матчи и онлайн-рейтинги атаки и защиты (пуассоновские, прогноз
# матча до обновления). Четыре модели LightGBM с пуассоновской целью обучаются на всех матчах истории до 28.02.2026
# (на всей истории точнее, чем на одних целевых: проверено на весне 2025); на
# весне признаки обновляются по сыгранным матчам, модель не переобучается. Коэффициенты букмекеров не используются.
#
# Параметры окружения нужны только для эмуляции приёмки: `PREMATCH_DATA` (папка данных, по умолчанию `data`),
# `PREMATCH_TRAIN_END` (граница обучения, по умолчанию `2026-03-01`), `PREMATCH_VALIDATE=0` — пропустить проверку,
# `PREMATCH_THREADS` — число потоков, если контейнеру выделено меньше ядер, чем видно в системе.

# %%
import os
import time

import numpy as np
import pandas as pd
from IPython.display import display

DATA = os.environ.get("PREMATCH_DATA", "data")
TRAIN_END = os.environ.get("PREMATCH_TRAIN_END", "2026-03-01")
VALIDATE = os.environ.get("PREMATCH_VALIDATE", "1") == "1"
THREADS = int(os.environ.get("PREMATCH_THREADS", os.cpu_count() or 8))
pd.set_option("display.width", 200)
T0 = time.time()

# %% [package]

# %%
from prematch import data, features, feeds, model

model.PARAMS["num_threads"] = THREADS
hist, core = data.load_matches(DATA)
fs = feeds.load_all(DATA, threads=THREADS)
print(f"история {len(hist):,}, целевых {len(core):,}; ленты: " +
      ", ".join(f"{f}: {s.match_id.nunique():,} матчей" for f, s in fs.items()), f"; {time.time() - T0:.0f} с")

# %% [markdown]
# ## Расшифровка лент
#
# Доля матчей, где счётчик ленты точно совпал с голами и угловыми открытого источника (матчи без овертайма).
# Лента 1 после удаления дублей (в части матчей каждое событие записано дважды: со стороной и без) совпадает в 99%,
# лента 3 — без периодов овертайма и пенальти. Ноль угловых у обеих сторон в лентах 2 и 3 означает, что лента
# этот тип события в матче не записала (по факту в таких матчах в среднем 9 угловых) — такие нули не используются.

# %%
known = hist[~hist.extra_time].set_index("match_id")
rows = []
for f, s in fs.items():
    for stat in ("goals", "corners"):
        x = s[(s.stat == stat) & (s.home + s.away > 0 if stat == "corners" else True)].set_index("match_id")
        y = known.reindex(x.index)[[f"home_{stat}_90", f"away_{stat}_90"]].dropna()
        x = x.loc[y.index]
        rows.append({"лента": f, "событие": stat, "матчей": len(y),
                     "точно хозяева": (x.home == y.iloc[:, 0]).mean(), "точно гости": (x.away == y.iloc[:, 1]).mean()})
display(pd.DataFrame(rows).round(3))
missing = hist.home_corners_90.isna().mean()
hist = data.fill_from_feeds(hist, fs)
print(f"угловых нет в открытом источнике: {missing:.1%}, после лент: {hist.home_corners_90.isna().mean():.1%}")

# %% [markdown]
# ## Признаки
#
# Только то, что было известно до начала матча; тесты `tests/test_features.py` проверяют, что признаки матча не
# меняются при подмене его собственного результата, результатов и лент позже, и что матчи с одним временем начала
# не видят друг друга.

# %%
F = features.build(hist, fs)
F_core = F[F.match_id.isin(core.match_id)]
print(f"признаков {len(model.feature_names(F))}, матчей {len(F):,}; {time.time() - T0:.0f} с")

# %% [markdown]
# ## Проверка на прошлом
#
# Два окна: весна 2025 (тот же отрезок сезона, что у проверки) и декабрь 2025 – февраль 2026. Модель обучена на
# матчах до начала окна, внутри окна признаки обновляются по сыгранным матчам, модель не переобучается. Метрики — на
# целевых матчах окна по голам и угловым из `core_matches`, как у проверяющих. Для сравнения: константа (среднее
# обучения), бейзлайн из ноутбука задания (прошлый матч команды → пуассоновская регрессия, код задания без изменений)
# и ожидания одних онлайн-рейтингов.

# %%
from sklearn.linear_model import PoissonRegressor

Y, XG, XC = features.TARGETS, ["h_gf", "h_ga", "a_gf", "a_ga"], ["h_cf", "h_ca", "a_cf", "a_ca"]
X = {"home_goals_90": XG, "away_goals_90": XG, "home_corners_90": XC, "away_corners_90": XC}


def task_features(m):              # бейзлайн задания, код из take_home.ipynb
    m = m.sort_values("kickoff_utc").reset_index(drop=True)
    t = pd.concat([
        m[["match_id", "kickoff_utc"]].assign(team=m.home_team_id, gf=m.home_goals_90, ga=m.away_goals_90,
                                              cf=m.home_corners_90, ca=m.away_corners_90),
        m[["match_id", "kickoff_utc"]].assign(team=m.away_team_id, gf=m.away_goals_90, ga=m.home_goals_90,
                                              cf=m.away_corners_90, ca=m.home_corners_90),
    ]).sort_values("kickoff_utc", kind="stable")
    prev = t.groupby("team")[["gf", "ga", "cf", "ca"]].shift(1)
    prev[["match_id", "team"]] = t[["match_id", "team"]]
    prev = prev.set_index(["match_id", "team"])
    h = prev.reindex(list(zip(m.match_id, m.home_team_id))).add_prefix("h_").reset_index(drop=True)
    a = prev.reindex(list(zip(m.match_id, m.away_team_id))).add_prefix("a_").reset_index(drop=True)
    return pd.concat([m, h, a], axis=1)


def task_baseline(M, start, test_ids):
    d0 = M[M.kickoff_utc < start]
    out = {}
    for y in Y:
        dd = d0.dropna(subset=[y])
        fill = dd[X[y]].mean()
        reg = PoissonRegressor(alpha=1e-4, max_iter=300).fit(dd[X[y]].fillna(fill), dd[y])
        test = M[M.match_id.isin(test_ids)]
        out[y] = pd.Series(reg.predict(test[X[y]].fillna(fill)), index=test.match_id)
    return pd.DataFrame(out)


def rating_pred(f):
    return pd.DataFrame({"home_goals_90": f.r_goals_h.to_numpy(), "away_goals_90": f.r_goals_a.to_numpy(),
                         "home_corners_90": f.r_corners_h.to_numpy(), "away_corners_90": f.r_corners_a.to_numpy()},
                        index=f.match_id)


if VALIDATE:
    M_task = task_features(data.load_matches(DATA)[0])     # история без восстановленных угловых, как в задании
    res = []
    for name, (start, end) in {"весна 2025": ("2025-03-01", "2025-06-01"),
                               "дек 2025 – фев 2026": ("2025-12-01", "2026-03-01")}.items():
        if start >= TRAIN_END:
            continue
        train = F[F.kickoff_utc < start]
        test = F_core[(F_core.kickoff_utc >= start) & (F_core.kickoff_utc < end)]
        truth = core[core.match_id.isin(test.match_id)]          # факт из core_matches, как у проверяющих
        const = pd.DataFrame({y: train.loc[train.match_id.isin(core.match_id), y].mean() for y in Y},
                             index=test.match_id)
        for label, p in (("константа", const), ("бейзлайн задания", task_baseline(M_task, start, test.match_id)),
                         ("онлайн-рейтинги", rating_pred(test)),
                         ("LightGBM", model.predict(model.fit(train), test))):
            res.append({"окно": name, "модель": label, **model.metrics(truth, p)})
        print(f"{name}: {time.time() - T0:.0f} с")
    display(pd.DataFrame(res).set_index(["окно", "модель"]).round(4).T)

# %% [markdown]
# ## Обучение на всей истории до 28.02.2026 и прогноз весны

# %%
final = model.fit(F[F.kickoff_utc < TRAIN_END])
SPRING = f"{DATA}/spring/core_matches.parquet"
assert os.path.exists(SPRING), f"нет {SPRING}: весенние данные кладутся в {DATA}/spring/ в том же формате"
spring_ids = set(pd.read_parquet(SPRING).match_id.astype("int64"))
pred = model.predict(final, F[F.match_id.isin(spring_ids)])
out = pred.rename(columns=lambda c: c.replace("_90", "")).reset_index()
assert list(out.columns) == ["match_id", "home_goals", "away_goals", "home_corners", "away_corners"]
assert out.match_id.is_unique and set(out.match_id) == spring_ids, "прогноз не по строке на каждый матч весны"
assert np.isfinite(out.iloc[:, 1:].to_numpy()).all() and (out.iloc[:, 1:] >= 0).all().all()
out.to_parquet("predictions_spring.parquet", index=False)
print(out.shape, f"всего {time.time() - T0:.0f} с")
