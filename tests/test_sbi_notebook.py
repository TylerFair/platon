"""Execute notebook cells in order without depending on Jupyter."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("equinox")
pytest.importorskip("optax")
from platon.sbi.target import Target  # noqa: E402


def execute(name, tmp_path, monkeypatch, seed=31):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.use("Agg")
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    path = Path(__file__).resolve().parents[1]/"examples"/(name+".ipynb")
    monkeypatch.chdir(tmp_path)
    scope = {}
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"]).replace("seed=31", f"seed={seed}")
            exec(compile(source, str(path), "exec"), scope)
    assert scope["result"] is not None
    return scope


def pulls(samples, truth):
    lo, med, hi = np.percentile(samples, [16, 50, 84], axis=0)
    return (truth - med) / ((hi - lo) / 2)


def test_single(tmp_path, monkeypatch):
    """The tutorial passes its final check and recovers the injected spectrum."""
    scope = execute("sbi_single_planet", tmp_path, monkeypatch)
    result, fit = scope["result"], scope["fit"]
    assert result.sampled_fit_info.fit_param_names == [
        "Rp", "T", "logZ", "CO_ratio", "log_cloudtop_P", "log_scatt_factor"]
    assert fit.fit_param_names[6:] == ["G395H", "excess"]
    final = scope["report"]["attempts"][-1]
    assert final["stage"] == "final" and final["passed"]
    # The data were made with the retrieval's own forward model.
    target = Target(scope["r"], scope["args"][:6], fit)
    # Zero offset; the excess only widens the errors (a prior bound is out of range).
    truth = np.array([scope["truth"][n] for n in fit.fit_param_names[:6]] + [0., 1e-9])
    model = target.scalar(truth, ret_best_fit=True)[0]
    np.testing.assert_allclose(model, scope["true_depths"], rtol=1e-10)
    # Atmosphere, offset and excess are recovered within 3 sigma.
    assert np.all(np.abs(pulls(result.equal_samples, scope["true_values"])) < 3)
