"""Подбор шага онлайн-рейтингов по ожиданиям одних рейтингов на двух окнах (обучение не нужно)."""
import itertools

import pandas as pd

from prematch import data, features, model

hist, core = data.load_matches("/w/data")
fs = {f: pd.read_parquet(f"/w/work/feed{f}_stats.parquet") for f in (1, 2, 3)}
hist = data.fill_from_feeds(hist, fs).sort_values(["kickoff_utc", "match_id"], kind="stable")
FOLDS = {"весна 2025": ("2025-03-01", "2025-06-01"), "дек–фев": ("2025-12-01", "2026-03-01")}
rows = []
for stat, grid in (("goals", itertools.product([0.02, 0.03, 0.04, 0.06, 0.08], [0.002, 0.005, 0.01])),
                   ("corners", itertools.product([0.015, 0.02, 0.03, 0.045, 0.06], [0.002, 0.005, 0.01]))):
    for eta, eta_l in grid:
        h, a = features.online_ratings(hist, stat, eta, eta_l, features.RATING[stat]["prior"])
        p = pd.DataFrame({f"home_{stat}_90": h, f"away_{stat}_90": a}, index=hist.match_id)
        for fold, (s, e) in FOLDS.items():
            t = hist[hist.match_id.isin(core.match_id) & (hist.kickoff_utc >= s) & (hist.kickoff_utc < e)]
            ok = t[f"home_{stat}_90"].notna()
            t, pp = t[ok], p.loc[t[ok].match_id]
            tot = (t[f"home_{stat}_90"] + t[f"away_{stat}_90"]).to_numpy() - (pp.iloc[:, 0] + pp.iloc[:, 1]).to_numpy()
            dev = sum(model.mean_poisson_deviance(t[c], pp[c]) for c in pp.columns) / 2
            rows.append({"stat": stat, "eta": eta, "eta_league": eta_l, "окно": fold, "MAE_sum": abs(tot).mean(), "dev": dev})
r = pd.DataFrame(rows).pivot_table(index=["stat", "eta", "eta_league"], columns="окно", values=["MAE_sum", "dev"])
r["dev_mean"] = r["dev"].mean(axis=1)
for stat in ("goals", "corners"):
    print(r.loc[stat].sort_values("dev_mean").head(6).round(4).to_string())
