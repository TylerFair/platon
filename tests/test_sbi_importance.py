import numpy as np
import pytest

from platon.sbi.importance import Criteria, estimate


class Uniform:
    def draw(self, rng, n):
        return rng.random((n, 1)), np.zeros(n), np.ones(n, bool)


class Toy:
    def physical(self, u):
        return u

    def __call__(self, u):
        return np.log(2*u[:, 0])


def test_known_integral_and_missed_mode():
    class Missed(Toy):
        def __call__(self, u):
            # Unit extra integral, narrower than the observed draw spacing.
            return np.log(2*u[:, 0]+1e9*(u[:, 0] < 1e-9))

    for t in [Toy(), Missed()]:
        out = estimate(t, Uniform(), n=8192, seed=7, regions={"left": lambda x: x[:, 0] < .5})
        a, b = out["streams"]
        assert a["diagnostics"]["seed"] != b["diagnostics"]["seed"]
        assert not np.array_equal(a["cube"], b["cube"])
        assert out["passed"]
        assert np.exp(out["pooled"]["logz"]) == pytest.approx(1., abs=.02)
        for s in (a, b):
            assert s["diagnostics"]["regional_mass"]["left"] == pytest.approx(.25, abs=.02)
            assert s["diagnostics"]["max_weight"] == max(s["weights"])
        # Both diagnostics pass even though Missed has Z=2 and left mass .625.


def test_disagreement_and_zero_trials():
    out = estimate(Toy(), Uniform(), n=4096, seed=1,
                   regions={"lower": lambda x: x[:, 0] < .5}, criteria=Criteria(mass_tol=0))
    assert all(s["diagnostics"]["passed"] for s in out["streams"])
    assert not out["passed"] and out["pooled"] is None

    class Empty(Uniform):
        def draw(self, rng, n):
            return rng.random((n, 1)), np.full(n, np.inf), np.zeros(n, bool)

    out = estimate(Toy(), Empty(), n=64, seed=1)
    assert out["pooled"] is None
    for s in out["streams"]:
        assert s["diagnostics"]["ess"] == 0 and np.isneginf(s["logw"]).all()


def test_frozen_density():
    pytest.importorskip("equinox")
    import jax
    from platon.sbi.flow import NPE
    from platon.sbi.proposal import FrozenProposal
    model = NPE(jax.random.PRNGKey(2), 1, 1, [0.], [1.], cdim=4, ewidth=8,
                edepth=1, layers=2, K=4, width=8)
    hist = np.array([[.1, .9]])
    p = FrozenProposal(model, [0.], [.1], [[1.]], hist, tail_infl=4., batch=256)
    hist[:] = 0.
    u, q, _ = p.draw(np.random.default_rng(17), 2048)
    live = np.isfinite(q)
    assert not live.all()
    np.testing.assert_allclose(p.log_prob(u[live]), q[live], atol=1e-6)
    # Midpoint integration plus the known mass of rejected Gaussian trials.
    from scipy.special import ndtr
    # Integrate in probit coordinates to resolve the inflated tails.
    y = (np.arange(16384)+.5)*12/16384-6
    grid = ndtr(y[:, None])
    jac = np.exp(-.5*y*y)/np.sqrt(2*np.pi)
    atom = .9*sum(w*(ndtr(-6.1/s)+ndtr(-5.9/s)) for w, s in [(.8, 1.), (.2, 4.)])
    assert (np.exp(p.log_prob(grid))*jac).mean()*12+atom == pytest.approx(1., abs=1e-7)


def test_numerical_failure_keeps_all_streams():
    class Broken(Uniform):
        calls = 0

        def draw(self, rng, n):
            self.calls += 1
            if self.calls == 2:
                raise FloatingPointError("bad draw")
            return super().draw(rng, n)

    report = estimate(Toy(), Broken(), seed=7, n=512, replicates=3)
    assert not report["passed"] and report["pooled"] is None
    first, bad, last = report["streams"]
    assert len(first["logw"]) == len(last["logw"]) == 512
    assert bad["diagnostics"]["error"] == "bad draw"
