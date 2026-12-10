"""Проверка на двух окнах: модель обучена до начала окна, признаки внутри окна обновляются по сыгранным матчам."""
import json
import sys
import time
from pathlib import Path

import pandas as pd

from prematch import data, features, feeds, model

DATA, CACHE = "/w/data", "/w/work"
FOLDS = {"весна 2025": ("2025-03-01", "2025-06-01"), "дек 2025 – фев 2026": ("2025-12-01", "2026-03-01")}


def load(cached: bool = True):
    t = time.time()
    if cached and Path(f"{CACHE}/features.parquet").exists():
        F = pd.read_parquet(f"{CACHE}/features.parquet")
        F["league_type"] = F.league_type.astype("category")
        return F, pd.read_parquet(f"{DATA}/core_matches.parquet")
    hist, core = data.load_matches(DATA)
    fs = {f: pd.read_parquet(f"{CACHE}/feed{f}_stats.parquet") if cached
          else feeds.feed_stats(f"{DATA}/feed{f}_events.parquet", f, threads=14) for f in (1, 2, 3)}
    hist = data.fill_from_feeds(hist, fs)
    F = features.build(hist, fs)
    F.to_parquet(f"{CACHE}/features.parquet")
    print(f"признаки: {F.shape}, {time.time() - t:.0f} с", flush=True)
    return F, core


def run(F, core, variants: dict, folds=FOLDS) -> pd.DataFrame:
    """variants: имя → {"params": ..., "drop": [префиксы признаков], "train_all": обучать на всей истории}."""
    rows = []
    is_core = F.match_id.isin(core.match_id)
    for fold, (start, end) in folds.items():
        test = F[is_core & (F.kickoff_utc >= start) & (F.kickoff_utc < end)]
        train = F[is_core & (F.kickoff_utc < start)]
        const = pd.DataFrame({y: train[y].mean() for y in features.TARGETS}, index=test.match_id)
        rat = pd.DataFrame({"home_goals_90": test.r_goals_h.to_numpy(), "away_goals_90": test.r_goals_a.to_numpy(),
                            "home_corners_90": test.r_corners_h.to_numpy(), "away_corners_90": test.r_corners_a.to_numpy()},
                           index=test.match_id)
        preds = {"константа": const, "только рейтинги": rat}
        for name, v in variants.items():
            t = time.time()
            cols = [c for c in F.columns if not any(c.startswith(d) for d in v.get("drop", []))]
            tr = F[(F.kickoff_utc < start)] if v.get("train_all") else train
            preds[name] = model.predict(model.fit(tr[cols], v.get("params"), v.get("rounds", model.ROUNDS)), test[cols])
            print(f"{fold} {name}: {time.time() - t:.0f} с", flush=True)
        for name, p in preds.items():
            rows.append({"окно": fold, "модель": name, "матчей": len(test), **model.metrics(test, p)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    F, core = load()
    variants = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"бустинг": {}}
    folds = {k: v for k, v in FOLDS.items() if len(sys.argv) < 3 or k.startswith(sys.argv[2])}
    r = run(F, core, variants, folds)
    pd.set_option("display.width", 250)
    print(r.round(4).to_string(index=False))
