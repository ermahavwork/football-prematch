"""Сверка predictions_spring.parquet эмуляции с фактом: формат файла и метрики проверяющих."""
import sys

import pandas as pd

from prematch import model
from prematch.features import TARGETS

pred = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "/w/work/emul_run/predictions_spring.parquet")
truth = pd.read_parquet(sys.argv[2] if len(sys.argv) > 2 else "/w/work/emul/data/spring/core_matches.parquet")
assert list(pred.columns) == ["match_id", "home_goals", "away_goals", "home_corners", "away_corners"], pred.columns
assert pred.match_id.is_unique and set(pred.match_id) == set(truth.match_id), "не по строке на каждый матч весны"
assert pred.notna().all().all() and (pred.iloc[:, 1:] > 0).all().all()
p = pred.set_index("match_id").rename(columns=lambda c: c + "_90")[TARGETS]
print("формат верен, матчей", len(pred))
print(pd.Series(model.metrics(truth, p)).round(4).to_string())
print("среднее прогноза / факта:")
print(pd.DataFrame({"прогноз": p.mean(), "факт": truth[TARGETS].mean()}).round(3).to_string())
