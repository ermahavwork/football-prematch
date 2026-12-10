"""Собирает самодостаточный solution.ipynb из pipeline.py (ячейки размечены «# %%» и «# %% [markdown]»):
код пакета prematch попадает в ноутбук ячейками %%writefile, поэтому ноутбук можно сдать одним файлом."""
import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).parent


def cells(text: str) -> list:
    out = []
    for chunk in re.split(r"^# %%", text, flags=re.M)[1:]:
        head, _, body = chunk.partition("\n")
        if "[markdown]" in head:
            out.append(nbf.v4.new_markdown_cell(re.sub(r"^# ?", "", body.strip(), flags=re.M)))
        elif "[package]" in head:
            out.append(nbf.v4.new_code_cell("import os\nos.makedirs('prematch', exist_ok=True)\n"
                                            "open('prematch/__init__.py', 'w').close()"))
            for mod in ("feeds", "data", "features", "model"):
                src = (ROOT / "prematch" / f"{mod}.py").read_text(encoding="utf-8")
                out.append(nbf.v4.new_code_cell(f"%%writefile prematch/{mod}.py\n{src.rstrip()}"))
        elif body.strip():
            out.append(nbf.v4.new_code_cell(body.strip()))
    return out


if __name__ == "__main__":
    nb = nbf.v4.new_notebook(cells=cells((ROOT / "pipeline.py").read_text(encoding="utf-8")),
                             metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"}})
    nbf.write(nb, ROOT / "solution.ipynb")
    print("solution.ipynb:", len(nb.cells), "ячеек")
