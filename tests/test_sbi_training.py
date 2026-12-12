import numpy as np
import pytest

pytest.importorskip("equinox")
pytest.importorskip("optax")

from platon.combined_retriever import CombinedRetriever
from platon.constants import R_sun, M_jup, R_jup
from platon.sbi.target import Target
from platon.sbi.training import _validation_loss, holdout, simulate, train, load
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


ARCH = dict(cdim=8, ewidth=16, edepth=1, layers=2, K=4, width=16)


def test_final_update(tmp_path):
    """The checkpoint holds the best-validation model and the final update."""
    rng = np.random.default_rng(8)
    u = rng.random((64, 2))
    features = u + rng.normal(size=u.shape)*.05
    path = tmp_path/"last.eqx"
    # Few rows, many passes and a large learning rate: the last update overfits.
    model, info = train(u, features, rng, steps=400, batch=32, lr=.01, architecture=ARCH,
                        checkpoint=path, patience=400)
    assert info["steps"] == 400 and not info["stopped_early"]
    assert 0 < info["best_step"] < 400 and info["n_validation"] == 6
    steps, losses = np.array(info["history"]).T
    assert losses[-1] > info["validation_loss"] == losses.min()
    obs = np.array([.25, .75])
    a = freeze(model, obs, np.random.default_rng(14), 256)
    b = freeze(load(path), obs, np.random.default_rng(14), 256)
    last = freeze(load(path, "last"), obs, np.random.default_rng(14), 256)
    q = a.log_prob(u)
    assert np.isfinite(info["train_loss"]) and np.std(q) > .01
    np.testing.assert_array_equal(q, b.log_prob(u))
    assert np.abs(last.log_prob(u) - q).max() > 1e-3
    draws, logq, _ = a.draw(rng, 256)
    live = np.isfinite(logq)
    np.testing.assert_allclose(a.log_prob(draws[live]), logq[live], atol=1e-6)


def test_early_stopping():
    """Uninformative features: stop after `patience` passes without improvement."""
    rng = np.random.default_rng(3)
    u = rng.random((300, 2))
    features = rng.normal(size=(300, 3))
    held = holdout(rng, 300)
    assert held.sum() == 30
    model, info = train(u, features, rng, steps=100000, batch=30, architecture=ARCH,
                        held_out=held, patience=5)
    every = 9  # 270 training rows, 30 per update
    assert info["stopped_early"] and info["steps"] == info["best_step"] + 5*every
    assert info["steps"] % every == 0 and (info["n_train"], info["n_validation"]) == (270, 30)
    assert info["validation_loss"] == pytest.approx(
        _validation_loss(model, u[held], features[held]), rel=1e-6)


def test_fine_tune_never_worse():
    """A destructive fine-tune returns the starting model unchanged."""
    rng = np.random.default_rng(5)
    u = rng.random((256, 2))
    features = u + rng.normal(size=u.shape)*.05
    held = holdout(rng, 256)
    model, first = train(u, features, rng, steps=200, batch=32, architecture=ARCH, held_out=held)
    again, info = train(u, features, rng, steps=50, batch=32, lr=10., model=model,
                        held_out=held, patience=3)
    assert info["best_step"] == 0 and again is model
    assert info["validation_loss"] == pytest.approx(first["validation_loss"], rel=1e-6)


def test_validation_chunks():
    rng = np.random.default_rng(2)
    u, features = rng.random((23, 2)), rng.normal(size=(23, 3))
    model, _ = train(u, features, rng, steps=60, batch=8, lr=.01, architecture=ARCH,
                     validation_fraction=0)
    direct = -float(np.mean(model.log_prob(u.astype(np.float32), features.astype(np.float32))))
    assert _validation_loss(model, u, features, chunk=7) == pytest.approx(direct, abs=1e-5)
    assert _validation_loss(model, u, features) == pytest.approx(direct, abs=1e-5)
    assert abs(direct) > 1e-3
    with pytest.raises(ValueError):
        train(u, features, rng, steps=3, held_out=np.ones(23, bool))


@pytest.mark.parametrize("proposal", [False, True])
def test_mapped_simulation(proposal):
    """batch_size maps the forward calls and leaves every simulation unchanged."""
    from .test_sbi_driver import example
    r, args = example()
    data, fit = args[:6], args[6]
    scalar = Target(r, data, fit, marginalize_nuisance=True)
    mapped = Target(r, data, fit, marginalize_nuisance=True, batch_size=8)
    q = None
    if proposal:  # includes rejected probit trials, which never reach the simulator
        rng = np.random.default_rng(1)
        u, f = simulate(scalar, rng, 64)
        model, _ = train(u, f, rng, steps=20, batch=16, architecture=ARCH)
        q = freeze(model, f[0], rng, 256)
    a = simulate(scalar, np.random.default_rng(4), 37, q)
    b = simulate(mapped, np.random.default_rng(4), 37, q)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert mapped.simulator.counts == {"mapped": len(b[0])}
    assert mapped.batch.counts == {}
