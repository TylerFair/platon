import numpy as np
import pytest

pytest.importorskip("equinox")
pytest.importorskip("optax")

from platon.combined_retriever import CombinedRetriever
from platon.constants import R_sun, M_jup, R_jup
from platon.sbi.target import Target
from platon.sbi.training import simulate, train, load
from platon.sbi.proposal import freeze


def test_simulator(monkeypatch):
    class Constant:
        def __init__(self, **kwargs):
            pass

        def change_wavelength_bins(self, *args):
            pass

        def compute_depths(self, profile, **kwargs):
            return None, np.full(2, profile.temperatures[0]*1e-5), None

    r = CombinedRetriever()
    monkeypatch.setattr("platon.combined_retriever.TransitDepthCalculator", Constant)
    monkeypatch.setattr(r, "_validate_params", lambda *args: None)
    fit = r.get_default_fit_info(R_sun, M_jup, R_jup, T=1200.,
                                 transit_offsets={"bias": (0, 2)},
                                 transit_error_excesses={"scatter": (1, 2)})
    fit.add_uniform_fit_param("bias", -.001, .001)
    fit.add_uniform_fit_param("T", 800, 1600)
    fit.add_uniform_fit_param("scatter", 0., .002)
    data = (np.ones((2, 2)), np.array([.008, .02]), np.full(2, .0001), None, None, None)
    t = Target(r, data, fit, marginalize_nuisance=True)
    u, f = simulate(t, np.random.default_rng(17), 4096)
    assert t.names == ("bias", "T")  # bias spans two noise groups
    assert u.shape == (4096, 2)
    residual = (f - t.physical(u)[:, 1:]*1e-5)*1000
    np.testing.assert_allclose(np.cov(residual.T), [[1/3+.01, 1/3], [1/3, 5/3+.01]], atol=.08)


def test_final_update(tmp_path):
    rng = np.random.default_rng(8)
    u = rng.random((512, 2))
    features = u + rng.normal(size=u.shape)*.05
    path = tmp_path/"last.eqx"
    arch = dict(cdim=8, ewidth=16, edepth=1, layers=2, K=4, width=16)
    model, loss = train(u, features, rng, steps=37, batch=32, architecture=arch, checkpoint=path)
    obs = np.array([.25, .75])
    a = freeze(model, obs, np.random.default_rng(14), 256)
    b = freeze(load(path), obs, np.random.default_rng(14), 256)
    q = a.log_prob(u)
    assert np.isfinite(loss) and np.std(q) > .01
    np.testing.assert_array_equal(q, b.log_prob(u))
    draws, logq, _ = a.draw(rng, 256)
    live = np.isfinite(logq)
    np.testing.assert_allclose(a.log_prob(draws[live]), logq[live], atol=1e-6)
