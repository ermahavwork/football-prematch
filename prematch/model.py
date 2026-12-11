"""Пуассоновский бустинг на четыре цели и метрики проверки."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

from .features import TARGETS

DROP = {"match_id", "kickoff_utc", "home_team_id", "away_team_id", "league_id", *TARGETS}
PARAMS = {"objective": "poisson", "learning_rate": 0.015, "num_leaves": 31, "min_data_in_leaf": 200,
          "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
          "verbose": -1, "num_threads": 14, "seed": 7, "deterministic": True, "force_col_wise": True}
ROUNDS = 1500


def feature_names(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c not in DROP]


def fit(train: pd.DataFrame, params: dict | None = None, rounds: int = ROUNDS) -> dict:
    cols = feature_names(train)
    models = {}
    for y in TARGETS:
        d = train[train[y].notna()]
        models[y] = lgb.train({**PARAMS, **(params or {})}, lgb.Dataset(d[cols], d[y]), rounds)
    return models


def predict(models: dict, f: pd.DataFrame) -> pd.DataFrame:
    cols = feature_names(f)
    return pd.DataFrame({y: m.predict(f[cols]) for y, m in models.items()}, index=f.match_id)


def metrics(true: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """Метрики проверяющих: MAE суммы голов и суммы угловых, MAE и пуассоновское отклонение по каждой цели."""
    true, pred = true.set_index("match_id")[TARGETS], pred.loc[true.match_id]
    out = {}
    for name, (h, a) in {"goals_sum": TARGETS[:2], "corners_sum": TARGETS[2:]}.items():
        ok = true[h].notna() & true[a].notna()
        out[f"MAE_{name}"] = mean_absolute_error(true.loc[ok, h] + true.loc[ok, a], pred.loc[ok, h] + pred.loc[ok, a])
    for y in TARGETS:
        ok = true[y].notna()
        out[f"MAE_{y}"] = mean_absolute_error(true.loc[ok, y], pred.loc[ok, y])
        out[f"dev_{y}"] = mean_poisson_deviance(true.loc[ok, y], np.clip(pred.loc[ok, y], 1e-3, None))
    return out
