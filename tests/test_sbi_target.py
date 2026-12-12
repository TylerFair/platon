import numpy as np
import pytest

from platon.combined_retriever import CombinedRetriever
from platon.constants import M_jup, R_jup, R_sun
from platon.sbi.target import Target


def test_reduced_target(monkeypatch):
    class Transit:
        def __init__(self, **kwargs):
            pass

        def change_wavelength_bins(self, *args):
            pass

        def compute_depths(self, profile, **kwargs):
            return None, np.array([profile.temperatures[0]*1e-5]), None

    monkeypatch.setattr("platon.combined_retriever.TransitDepthCalculator", Transit)
    r = CombinedRetriever()
    monkeypatch.setattr(r, "_validate_params", lambda *a: None)
    fit = r.get_default_fit_info(R_sun, M_jup, R_jup, T=1200.,
                                 transit_offsets={"bias": (0, 1)})
    fit.add_uniform_fit_param("bias", -.001, .001)
    fit.add_uniform_fit_param("T", 800, 1600)
    data = (np.array([[1., 2.]]), np.array([.012]), np.array([.001]), None, None, None)
    target = Target(r, data, fit, marginalize_nuisance=True)
    u = np.array([[.1], [.5], [.8]])
    assert target.names == ("T",)
    np.testing.assert_array_equal(target.physical(u).ravel(), [880., 1200., 1440.])
    expected = target(u)
    assert np.isfinite(expected).all()
    with pytest.raises(ValueError):
        target([[.1, .3]])


@pytest.mark.parametrize("dim", [1, 3])
def test_flow(dim):
    pytest.importorskip("equinox")
    import jax
    import jax.numpy as jnp
    from platon.sbi.flow import NPE, nsf
    key = jax.random.PRNGKey(3)
    model = NPE(key, 2, dim, np.zeros(2), np.ones(2), cdim=4, ewidth=8,
                edepth=1, layers=2, K=4, width=8)
    f = jnp.ones((5, 2))
    u, logq = nsf.batch_sample(model.flow, key, len(f), model.context(f)[0])
    np.testing.assert_allclose(logq, model.log_prob(u, f), atol=1e-5)
    np.testing.assert_allclose(logq, 0., atol=1e-5)


def test_batch_target():
    r = CombinedRetriever()
    fit = r.get_default_fit_info(R_sun, M_jup, R_jup, T=1100.,
                                 transit_offsets={"bias": (0, 1)})
    fit.add_uniform_fit_param("T", 900, 1300)
    fit.add_uniform_fit_param("bias", -.001, .001)
    data = (np.array([[1., 1.2]])*1e-6, np.array([.012]), np.array([.001]), None, None, None)
    t = Target(r, data, fit, marginalize_nuisance=True, batch_size=2)
    cube = np.array([[.3], [.4], [.6]])
    scores = t(cube)
    assert t.batch.counts == {"mapped": 3}
    np.testing.assert_array_equal(scores, [t.scalar(x) for x in t.physical(cube)])


def test_prior_measure(monkeypatch):
    # Uniform T on [1,3], Gaussian Rp. Half the prior has invalid T.
    # exp(-z^2/2) integrates to 1/sqrt(2) against the standard normal.
    r = CombinedRetriever()
    fit = r.get_default_fit_info(R_sun, M_jup, R_jup, T=2.)
    fit.add_uniform_fit_param("T", 1, 3)
    fit.add_gaussian_fit_param("Rp", R_jup*.1)

    def likelihood(x):
        z = (x[1]/R_jup - 1)*10
        return -.5*z*z if x[0] > 2 else -np.inf

    monkeypatch.setattr(r, "_make_ln_like", lambda *a: likelihood)
    target = Target(r, (None,)*6, fit)
    u = (np.arange(1000)+.5)/1000
    grid = np.array(np.meshgrid([.25, .75], u)).reshape(2, -1).T
    assert np.exp(target(grid)).mean() == pytest.approx(.5/np.sqrt(2), abs=1e-6)
