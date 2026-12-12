from types import SimpleNamespace

import numpy as np
import pytest

from platon.sbi import Budget, Criteria, DiagnosticsError
from platon.sbi.driver import _fallback


def test_hard_limit():
    calls = []
    target = SimpleNamespace(dim=2, fit=SimpleNamespace(_from_unit_interval_array=np.asarray),
                             scalar=lambda x: calls.append(x) or -x.sum())
    report = {}
    with pytest.raises(DiagnosticsError) as err:
        _fallback(target, report, 43, 17)
    assert err.value.is_diagnostics is report
    assert len(calls) == report["fallback"]["calls"] == 43
    assert (np.array(calls).min() >= 0 and np.array(calls).max() <= 1)


def test_no_warm_start(monkeypatch):
    class Sampler:
        def __init__(self, prior, likelihood, **kwargs):
            assert prior is np.asarray and likelihood is np.sum
            assert not kwargs["resume"] and kwargs["seed"] == 8
            assert kwargs["n_live"] == 5000 and kwargs["n_networks"] == 16
            self.n_like, self.log_z, self.n_eff = 100, 0., 10

        def run(self, **kwargs):
            assert kwargs["n_like_max"] == 2000
            return True

        def posterior(self):
            return np.ones((2, 2)), np.zeros(2), np.zeros(2)

    monkeypatch.setattr("nautilus.Sampler", Sampler)
    target = SimpleNamespace(dim=2, fit=SimpleNamespace(_from_unit_interval_array=np.asarray),
                             scalar=np.sum)
    result = _fallback(target, {}, 2000, 8)
    np.testing.assert_array_equal(result["weights"], [.5, .5])


def example():
    from platon.combined_retriever import CombinedRetriever
    from platon.constants import R_sun, M_jup, R_jup

    retriever = CombinedRetriever()
    fit = retriever.get_default_fit_info(R_sun, M_jup, R_jup, T=1200.,
                                         transit_offsets={"bias": (0, 3)})
    fit.add_uniform_fit_param("T", 1050, 1350)
    fit.add_uniform_fit_param("bias", -.0002, .0002)
    bins = np.array([[.9, 1.1], [1.1, 1.3], [1.3, 1.5]])*1e-6
    return retriever, (bins, np.array([.011, .011, .0113]), np.full(3, .0005),
                       None, None, None, fit)


def test_pilot_failure(monkeypatch):
    pytest.importorskip("equinox")
    from platon.sbi import training
    from platon.sbi.flow import NPE
    import jax
    import platon.sbi.driver as driver
    r, args = example()
    stages, rows, held = [], [], []

    def simulate(target, rng, n, proposal):
        stages.append(proposal)
        return np.ones((n, 2))*.5, np.ones((n, 3))

    def train(u, f, rng, model, **kwargs):
        assert (model is None) == (len(stages) == 1)
        assert kwargs["patience"] == 20 and len(kwargs["held_out"]) == len(u)
        rows.append(len(u))
        held.append(kwargs["held_out"])
        return NPE(jax.random.PRNGKey(7), 3, 2, np.zeros(3), np.ones(3),
                   layers=2, width=8, K=4, cdim=4, ewidth=8, edepth=1), 0.

    monkeypatch.setattr(training, "simulate", simulate)
    monkeypatch.setattr(training, "train", train)
    monkeypatch.setattr(driver.Target, "__call__", lambda t, u: u[:, 0])
    monkeypatch.setattr(r, "_make_ln_like", lambda *a: np.sum)
    budget = Budget(simulations=20, pilot_draws=64, draws=128, rounds=2)
    with pytest.raises(DiagnosticsError) as err:
        r.run_sbi(*args, budget=budget)
    report = err.value.is_diagnostics
    assert stages[0] is None and stages[1] is not None
    assert rows == [20, 40]  # fine-tuning keeps the prior simulations
    # Two of each round's 20 simulations validate only, in every round.
    assert [h.sum() for h in held] == [2, 4]
    np.testing.assert_array_equal(held[1][:20], held[0])
    pilot, final = report["pilot_criteria"], report["criteria"]
    assert pilot.min_ess == 500 and final.min_ess == 1000
    assert pilot.logz_tol == pytest.approx(final.logz_tol*2**.5)
    assert pilot.mass_tol == pytest.approx(final.mass_tol*2**.5)
    assert pilot.cdf_tol == pytest.approx(final.cdf_tol*2**.5)
    assert report["simulation_trials"] == 40
    assert report["fallback"] is None
    assert [s["stage"] for s in report["attempts"]] == ["pilot", "pilot", "final"]
    streams = [s for a in report["attempts"] for s in a["streams"]]
    assert len({s["diagnostics"]["seed"] for s in streams}) == 6
    assert [len(s["logw"]) for s in streams] == [64]*4+[128]*2


@pytest.mark.parametrize("batch", [None, 8])
def test_native(tmp_path, monkeypatch, batch):
    pytest.importorskip("equinox")
    from platon.plotter import Plotter
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    r, args = example()
    budget = Budget(simulations=48, steps=10, rounds=1, pilot_draws=128, draws=512,
                    posterior_samples=64)
    result = r.run_sbi(*args, budget=budget, batch_size=batch, marginalize_nuisance=True,
                       criteria=Criteria(min_ess=60, cdf_tol=.2), seed=31,
                       num_final_samples=4, regions={"hot": lambda x: x[:, 0] > 1200},
                       architecture=dict(cdim=8, ewidth=16, edepth=1, layers=2, K=4, width=16))
    assert result.retrieval_type == "sbi" and result.success
    assert result.equal_samples.shape == (64, 2) and result.samples.shape == (1024, 1)
    final = result.is_diagnostics["attempts"][-1]
    assert final["passed"] and final["stage"] == "final"
    report = result.is_diagnostics
    if batch:
        assert report["batch_counts"]["mapped"] == 1280
        assert report["simulation_counts"] == {"mapped": 48}
    seconds = report["seconds"]
    assert set(seconds) == {"simulate", "train", "importance", "total"}
    assert all(t > 0 for t in seconds.values())
    assert seconds["total"] >= seconds["simulate"] + seconds["train"] + seconds["importance"]
    assert final["seconds"]["importance"] <= seconds["importance"]
    Plotter.plot_retrieval_corner(result)
    Plotter.plot_retrieval_transit_spectrum(result)
    Plotter.plot_retrieval_TP_profiles(result, plot_samples=True)
    plt.close("all")


def test_opt_in_exhaustion(monkeypatch):
    """A genuine second training round and an explicitly exhausted fallback."""
    pytest.importorskip("equinox")
    from platon.sbi import training
    r, args = example()
    monkeypatch.setattr(r, "_make_ln_like", lambda *a: lambda x: -np.sum(x/1200))
    seen = []

    def simulate(target, rng, n, proposal):
        seen.append(proposal)
        u = rng.random((n, 2)) if proposal is None else proposal.draw(rng, n)[0]
        return u, rng.normal(.011, .0005, (n, 3))

    monkeypatch.setattr(training, "simulate", simulate)
    with pytest.raises(DiagnosticsError) as err:
        r.run_sbi(*args, fallback_calls=40, seed=7,
                  budget=Budget(simulations=32, steps=3, pilot_draws=64, draws=64, rounds=2),
                  architecture=dict(cdim=8, ewidth=16, edepth=1, layers=2, K=4, width=16))
    report = err.value.is_diagnostics
    assert seen[0] is None and seen[1] is not None
    assert report["fallback"]["calls"] == 40
    assert report["is_calls"] == 384
    assert all(not a["passed"] for a in report["attempts"])
    assert all(len(s["diagnostics"]["regional_mass"]) == 2
               for s in report["attempts"][-1]["streams"])


def test_fallback_result(tmp_path, monkeypatch):
    """Failed diagnostics with a funded fallback return the Nautilus result."""
    pytest.importorskip("equinox")
    monkeypatch.chdir(tmp_path)
    r, args = example()
    fit = args[-1]
    priors = []

    class Sampler:
        def __init__(self, prior, likelihood, **kwargs):
            priors.append(prior)
            self.prior, self.likelihood = prior, likelihood
            self.n_like, self.n_eff = 0, 64

        def run(self, n_like_max, **kwargs):
            u = np.random.default_rng(3).random((64, 2))
            self.points = np.array([self.prior(x) for x in u])
            self.logl = np.array([self.likelihood(x) for x in self.points])
            self.n_like, self.log_z = len(u), np.log(np.mean(np.exp(self.logl)))
            return True

        def posterior(self):
            return self.points, self.logl - np.log(len(self.logl)), self.logl

    monkeypatch.setattr("nautilus.Sampler", Sampler)
    result = r.run_sbi(*args, fallback_calls=500, seed=5, num_final_samples=2,
                       criteria=Criteria(min_ess=1e9),
                       budget=Budget(simulations=32, steps=3, rounds=1, pilot_draws=64,
                                     draws=64, posterior_samples=16),
                       architecture=dict(cdim=8, ewidth=16, edepth=1, layers=2, K=4, width=16))
    report = result.is_diagnostics
    assert result.retrieval_type == "nautilus" and result.success
    assert priors[0].__self__ is fit and priors[0].__name__ == "_from_unit_interval_array"
    assert report["fallback"]["calls"] == 64 and report["fallback"]["limit"] == 500
    assert [a["stage"] for a in report["attempts"]] == ["pilot", "final"]
    assert not any(a["passed"] for a in report["attempts"])
    assert result.final_logz == pytest.approx(np.log(np.mean(np.exp(result.logl))))
