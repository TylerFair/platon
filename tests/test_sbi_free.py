import numpy as np
import pytest

pytest.importorskip("equinox")
from .test_sbi_notebook import execute
from platon.constants import R_sun, M_jup, R_jup
from platon.sbi.target import Target

NAMES = ["sector1.T_top", "sector1.T_bottom", "sector2.T_top", "sector2.T_bottom",
         "log_H2O", "log_CO2"]


def test_free(tmp_path, monkeypatch):
    first, second = [execute("sbi_free_two_point", tmp_path, monkeypatch, seed)
                     for seed in (31, 54)]
    assert first["report"]["seed"] != second["report"]["seed"]
    # Two independent fits of the same spectrum
    assert abs(first["result"].final_logz - second["result"].final_logz) < .5

    scope = first
    fit, calc, limbs = scope["fit"], scope["calc"], scope["limbs"]
    assert fit.gases == ["H2O", "CO2", "H2-He"] and not fit._get("add_H_minus_absorption")
    assert fit.fit_param_names == NAMES
    assert limbs.cold.profile.profile_type == "two_point"
    target = Target(scope["r"], scope["args"][:6], fit)

    # The retrieval reproduces the simulated spectrum at the true parameters.
    truth = np.array([900., 1000., 1300., 1400., -3., -5.])
    model = target.scalar(truth, ret_best_fit=True)[0]
    np.testing.assert_allclose(model, scope["true_depths"], rtol=1e-10)
    # Both shared gases change the spectrum (CO2 only in the 4.1-5 um bin).
    for i, gas in enumerate(["H2O", "CO2"]):
        vmrs = list(scope["vmrs"])
        vmrs[i] = 1e-8
        vmrs[-1] = 1 - sum(vmrs[:-1])
        depths = calc.compute_depths(limbs, R_sun, M_jup, R_jup, logZ=None, CO_ratio=None,
                                     gases=scope["gases"], vmrs=vmrs,
                                     add_H_minus_absorption=False)[1]
        assert np.abs(depths - scope["true_depths"]).max() > 3e-5, gas  # CO2: 86 ppm

    for scope in (first, second):
        result = scope["result"]
        np.testing.assert_array_equal(scope["depths"], first["depths"])
        used = result.weights > 0
        assert np.all(10**result.samples[used, 4] + 10**result.samples[used, 5] < 1)
        # Mapped scores equal scalar rescoring of the same rows.
        rows = np.flatnonzero(used)[:3]
        np.testing.assert_array_equal([target.scalar(result.samples[i]) for i in rows],
                                      result.logl[rows])
