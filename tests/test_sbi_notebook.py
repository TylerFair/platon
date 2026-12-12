"""Execute notebook cells in order without depending on Jupyter."""
import json
from pathlib import Path

import pytest

pytest.importorskip("equinox")
pytest.importorskip("optax")


def execute(name, tmp_path, monkeypatch, seed=31):
    path = Path(__file__).resolve().parents[1]/"examples"/(name+".ipynb")
    monkeypatch.chdir(tmp_path)
    scope = {}
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"]).replace("seed=31", f"seed={seed}")
            exec(compile(source, str(path), "exec"), scope)
    assert scope["result"] is not None
    return scope


def test_single(tmp_path, monkeypatch):
    scope = execute("sbi_single_planet", tmp_path, monkeypatch)
    assert scope["result"].sampled_fit_info.fit_param_names == ["T"]
