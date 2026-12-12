import numpy as np
import pytest

pytest.importorskip("equinox")
from .test_sbi_notebook import execute, pulls
from platon.sbi.target import Target

NAMES = ["Rp", "sector1.T_top", "sector1.T_bottom", "sector2.T_top", "sector2.T_bottom",
         "log_H2O", "log_CO2", "log_CO", "log_CH4"]


def test_free(tmp_path, monkeypatch):
    first, second = [execute("sbi_free_two_point", tmp_path, monkeypatch, seed)
                     for seed in (31, 54)]
    assert first["report"]["seed"] != second["report"]["seed"]
    # Two independent fits of the same spectrum
    assert abs(first["result"].final_logz - second["result"].final_logz) < .3

    scope = first
    fit, calc, limbs = scope["fit"], scope["calc"], scope["limbs"]
    Rs, Mp, Rp = scope["Rs"], scope["Mp"], scope["Rp"]
    assert fit.gases == ["H2O", "CO2", "CO", "CH4", "H2-He"]
    assert not fit._get("add_H_minus_absorption")
    assert fit.fit_param_names == NAMES
    assert limbs.cold.profile.profile_type == "two_point"
    target = Target(scope["r"], scope["args"][:6], fit)

    # The retrieval reproduces the simulated spectrum at the true parameters.
    truth = np.array([Rp, 800., 1000., 1200., 1400., -3., -5., -3.5, -7.])
    model = target.scalar(truth, ret_best_fit=True)[0]
    np.testing.assert_allclose(model, scope["true_depths"], rtol=1e-10)
    # Every shared gas enters the model: removing H2O, CO2 or CO, or raising
    # the undetected CH4 to 1e-4, changes the spectrum by more than 100 ppm.
    for i, (gas, value) in enumerate([("H2O", 1e-10), ("CO2", 1e-10), ("CO", 1e-10),
                                      ("CH4", 1e-4)]):
        vmrs = list(scope["vmrs"])
        vmrs[i] = value
        vmrs[-1] = 1 - sum(vmrs[:-1])
        depths = calc.compute_depths(limbs, Rs, Mp, Rp, logZ=None, CO_ratio=None,
                                     gases=scope["gases"], vmrs=vmrs,
                                     add_H_minus_absorption=False)[1]
        assert np.abs(depths - scope["true_depths"]).max() > 1e-4, gas

    for scope in (first, second):
        result = scope["result"]
        assert scope["report"]["attempts"][-1]["passed"]
        np.testing.assert_array_equal(scope["depths"], first["depths"])
        used = result.weights > 0
        assert np.all(np.sum(10**result.samples[used, 5:], axis=1) < 1)
        # Mapped scores equal scalar rescoring of the same rows.
        rows = np.flatnonzero(used)[:3]
        np.testing.assert_array_equal([target.scalar(result.samples[i]) for i in rows],
                                      result.logl[rows])
        # Recovered within 3 sigma, CH4 only as an upper limit.
        samples = scope["samples"]  # Rp in Jupiter radii, as true_values
        assert np.all(np.abs(pulls(samples[:, :8], scope["true_values"][:8])) < 3)
        assert np.percentile(samples[:, 8], 95) < -4
