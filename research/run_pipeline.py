"""pipeline.py как скрипт (для замеров времени по шагам): ячейки подряд, пакет берётся из репозитория."""
import re
import sys
from pathlib import Path

src = Path(__file__).resolve().parents[1].joinpath("pipeline.py").read_text(encoding="utf-8")
code = [b for h, b in (c.partition("\n")[::2] for c in re.split(r"^# %%", src, flags=re.M)[1:])
        if "[markdown]" not in h and "[package]" not in h]
ns = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x, flush=True)}
for i, block in enumerate(code):
    print(f"--- ячейка {i}", flush=True)
    exec(compile(block.replace("from IPython.display import display\n", ""), f"cell{i}", "exec"), ns)
sys.stdout.flush()
