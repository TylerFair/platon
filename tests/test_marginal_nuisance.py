"""Small likelihood checks independent of opacity tables and sampler noise."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm, truncnorm

from platon import _nuisance as nuisance

from platon.combined_retriever import CombinedRetriever


class Depths:
    def __init__(self, values):
        self.values = np.asarray(values, float)

    def compute_depths(self, *args, **kwargs):
        return None, self.values.copy(), None


def make_fit(**kwargs):
    return CombinedRetriever.get_default_fit_info(1, 1, 1, T=1200, **kwargs)


def test_explicit_blocks():
    fit = make_fit(transit_offsets={"a": (0, 2)}, eclipse_offsets={"a": (1, 2)},
                   transit_error_excesses={"s": (1, 3), "b": (3, 4)},
                   eclipse_error_excesses={"s": (0, 1)}, error_excess=.5)
    for name in ["a", "s", "b"]:
        fit.add_uniform_fit_param(name, 0, 5)
    args = ([1, 2, 3], Depths([1, 2, 3, 4]), Depths([-2, 1]), fit,
            np.ones(4), np.arange(1., 5), np.ones(2), np.ones(2))
    variance = np.array([1, 4+4, 9+4, 16+9, 1+4, 1]) + .5**2
    expected = norm.logpdf([1, 2, 2, 3, -3, 1], scale=np.sqrt(variance))
    retriever = CombinedRetriever()
    np.testing.assert_allclose(retriever._ln_like(*args, lnlike_per_point=True), expected)
    assert retriever._ln_like(*args) == pytest.approx(expected.sum())


@pytest.mark.parametrize("ranges", [
    {"s": (0, 3), "b": (2, 4)}, {"s": (-1, 1)}, {"s": (1, 1)},
    {"s": (0, 1.5)}, {"T": (0, 1)}, {"a": (0, 1)}])
def test_invalid_ranges(ranges):
    with pytest.raises(ValueError):
        make_fit(transit_error_excesses=ranges, eclipse_offsets={"a": (0, 1)})


@pytest.mark.parametrize("key", ["transit_offsets", "transit_error_excesses"])
def test_range_past_end(key):
    fit = make_fit(**{key: {"s": (0, 2)}})
    with pytest.raises(ValueError, match="s"):
        CombinedRetriever()._ln_like([], Depths([0]), None, fit, np.zeros(1),
                                     np.ones(1), None, None)


@pytest.mark.parametrize("shared", [True, False])
def test_one_prior_per_offset(shared):
    other = "a" if shared else "b"
    fit = make_fit(transit_offsets={"a": (0, 1)}, eclipse_offsets={other: (0, 1)})
    names = {"a", other}
    for name in names:
        fit.add_gaussian_fit_param(name, 10.)
    blocks = {"transit": (np.array([3.]), np.ones(1)),
              "eclipse": (np.array([-3.]), np.ones(1))}
    params = fit._interpret_param_array(np.zeros(len(names)))
    group = nuisance.group_rows(blocks, params, names)[None]
    covariance = np.eye(2) + 100 * (np.ones((2, 2)) if shared else np.eye(2))
    expected = multivariate_normal.logpdf([3., -3.], cov=covariance)
    assert nuisance.group_loglike(group, fit.all_params) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("bounds", [(-2., 2.), (-4., 4.), (9., 11.), (-11., -9.)])
def test_uniform_offset(bounds):
    fit = make_fit(transit_offsets={"a": (0, 2)})
    fit.add_uniform_fit_param("a", *bounds)
    residual = np.array([.25, -.3])
    errors = np.array([.8, 1.1])
    integral = quad(lambda x: norm.pdf(residual+x, scale=errors).prod(),
                    *bounds, epsabs=0, epsrel=1e-10)[0]
    result, _, _ = nuisance.offset_integral(residual, errors**2, fit.all_params["a"])
    assert result == pytest.approx(np.log(integral/(bounds[1]-bounds[0])), abs=1e-11)


@pytest.mark.parametrize("shift", [-.7, .15, 1.2])
def test_joint_integral(shift):
    fit = make_fit(transit_offsets={"a": (0, 2)})
    fit.add_uniform_fit_param("a", -.4, .9)
    fit.add_uniform_fit_param("error_excess", .01, 2.)
    r = np.array([shift, -.2, .4])
    errors = np.array([.08, .3, .5])

    def explicit(s):
        sigma = np.hypot(errors, s)
        def likelihood(a):
            z = (r + [a, a, 0]) / sigma
            return np.exp(-.5*z.dot(z)) / ((2*np.pi)**1.5 * sigma.prod())
        return quad(likelihood, -.4, .9, epsabs=1e-12)[0] / 1.3

    expected = np.log(quad(explicit, .01, 2., epsabs=1e-12)[0] / 1.99)
    reduced = nuisance.reduce_fit_info(fit)
    params = reduced._interpret_param_array([])
    result, groups = nuisance.marginal_loglike({"transit": (r, errors**2)}, params, reduced)
    assert result == pytest.approx(expected, abs=1e-9)
    finer = nuisance.integrate_excess(groups["error_excess"][0], fit.all_params,
                                       "error_excess", panel_width=.25)[0]
    assert finer == pytest.approx(result, abs=1e-10)


def test_narrow_excess_near_zero():
    fit = make_fit()
    fit.add_uniform_fit_param("error_excess", 0, 100.)
    # For two identical zero residuals the integral is an arctangent.
    sigma = 1.e-7
    group = {None: (np.zeros(2), np.full(2, sigma**2))}
    value, _ = nuisance.integrate_excess(group, fit.all_params, "error_excess")
    assert value == pytest.approx(np.log(np.arctan(100/sigma)/(200*np.pi*sigma)), abs=1e-10)


def test_coupled_excesses_keep_offset_and_global_sampled():
    fit = make_fit(transit_offsets={"a": (0, 3)}, eclipse_offsets={"a": (0, 1)},
                   transit_error_excesses={"s": (0, 2)}, eclipse_error_excesses={"b": (0, 1)})
    for name in ("a", "s", "b", "error_excess"):
        fit.add_uniform_fit_param(name, 0, 1)
    reduced = nuisance.reduce_fit_info(fit)
    assert reduced.fit_param_names == ["a", "error_excess"]
    assert reduced.marginal_excesses == {"s", "b"}
    assert fit.fit_param_names == ["a", "s", "b", "error_excess"]


def test_shared_range_excess_and_independent_group():
    fit = make_fit(transit_error_excesses={"s": (0, 1), "b": (1, 2)},
                   eclipse_error_excesses={"s": (0, 1)})
    for name in ("s", "b"):
        fit.add_uniform_fit_param(name, 0, 2.)
    reduced = nuisance.reduce_fit_info(fit)
    blocks = {"transit": (np.array([3., 1.]), np.ones(2)),
              "eclipse": (np.array([-4.]), np.ones(1))}
    result, _ = nuisance.marginal_loglike(blocks, reduced._interpret_param_array([]), reduced)
    def average(residual):
        return quad(lambda s: norm.pdf(residual, scale=np.hypot(1., s)).prod(), 0, 2)[0]/2
    assert result == pytest.approx(np.log(average([3., -4.]) * average([1.])), abs=1e-10)


def test_scalar_shared_offset_against_fork_reproducer():
    fit = make_fit(transit_offsets={"a": (0, 1)}, eclipse_offsets={"a": (0, 1)})
    fit.add_gaussian_fit_param("a", 10.)
    reduced = nuisance.reduce_fit_info(fit)
    args = ([], Depths([3]), Depths([-3]), reduced, np.zeros(1), np.ones(1),
            np.zeros(1), np.ones(1))
    retriever = CombinedRetriever()
    assert retriever._ln_like(*args) == pytest.approx(-13.489529520438882, abs=1e-12)
    with pytest.raises(ValueError, match="joint"):
        retriever._ln_like(*args, lnlike_per_point=True)


def test_continuous_conditional_excess():
    fit = make_fit()
    fit.add_uniform_fit_param("error_excess", 0., 2.)
    reduced = nuisance.reduce_fit_info(fit)
    _, groups = nuisance.marginal_loglike(
        {"transit": (np.zeros(2), np.ones(2))}, {}, reduced)
    group, panels = groups["error_excess"]
    u = (np.arange(100) + .5)/100
    draws = nuisance._excess_quantiles(group, fit.all_params, "error_excess", panels, u)
    np.testing.assert_allclose(draws, np.tan(u*np.arctan(2)), atol=1e-9, rtol=0)


def test_evidence_and_reconstruction(monkeypatch, tmp_path):
    """Integrate the atmospheric prior by a deterministic sampler stand-in."""
    from types import SimpleNamespace
    from platon import combined_retriever as cr

    class Calculator:
        def __init__(self, **kwargs):
            pass

        def change_wavelength_bins(self, *args):
            pass

        def _validate_params(self, *args):
            pass

        def compute_depths(self, profile, **kwargs):
            model = np.array([profile.temperatures[0] - 1200.])
            return None, model, {"unbinned_depths": model.copy()}

    class Sampler:
        def __init__(self, likelihood, transform, ndim, **kwargs):
            assert ndim == 1
            x, w = np.polynomial.legendre.leggauss(40)
            rows = np.array([transform([u]) for u in (x+1)/2])
            scores = np.array([likelihood(row) for row in rows])
            logwt = scores + np.log(w/2)
            self.results = SimpleNamespace(asdict=lambda: dict(
                samples=rows, logl=scores, logwt=logwt, logz=[np.logaddexp.reduce(logwt)]))

        def run_nested(self, **kwargs):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cr, "TransitDepthCalculator", Calculator)
    monkeypatch.setattr(cr, "NestedSampler", Sampler)
    fit = make_fit(transit_offsets={"a": (0, 1)})
    fit.add_gaussian_fit_param("a", 2.)
    fit.add_uniform_fit_param("T", 1197., 1203.)
    retriever = CombinedRetriever()
    result = retriever.run_dynesty([[1., 2.]], np.array([1.]), np.ones(1),
                                   None, None, None, fit, marginalize_nuisance=True,
                                   num_final_samples=3)
    # Marginal observation given T is N(T-1200, 1 + 2**2).
    truncated = truncnorm(-4/np.sqrt(5), 2/np.sqrt(5), loc=1, scale=np.sqrt(5))
    z = (norm.cdf(2/np.sqrt(5)) - norm.cdf(-4/np.sqrt(5)))/6
    assert result.final_logz == pytest.approx(np.log(z), abs=1e-11)
    assert result.weights @ (result.samples[:, 0]-1200) == pytest.approx(truncated.mean())
    assert result.sampled_fit_info.fit_param_names == ["T"]
    assert result.fit_info is fit and fit.fit_param_names == ["a", "T"]
    assert result.equal_samples.shape == (40, 2)
    assert result.best_fit_params.shape == (2,)
    assert result.best_fit_params[0] == pytest.approx(.8*(1201-result.best_fit_params[1]))
    assert result.pointwise_lnlikes is result.loo_total is None
    assert len(result.random_transit_depths) == 3

    data = (np.array([[1., 2.]]), np.array([1.]), np.ones(1), None, None, None)
    score = retriever._make_ln_like(data, result.sampled_fit_info, True, (), None, None)
    state = np.random.get_state()
    try:
        np.random.seed(42)
        draws = nuisance.reconstruct(np.full((5000, 1), 1200.), result.sampled_fit_info, score)
    finally:
        np.random.set_state(state)
    assert draws[:, 0].mean() == pytest.approx(.8, abs=.04)
    assert draws[:, 0].var() == pytest.approx(.8, abs=.04)


def test_unbounded_and_gaussian_excesses_remain_sampled():
    fit = make_fit(transit_error_excesses={"s": (0, 2)})
    fit.add_uniform_fit_param("error_excess", 0, np.inf, 0, 1)
    fit.add_gaussian_fit_param("s", 1)
    assert nuisance.reduce_fit_info(fit) is fit


def test_conditional_uniform_draws_with_shared_offset():
    fit = make_fit(transit_offsets={"a": (0, 1)}, eclipse_offsets={"a": (0, 1)})
    fit.add_uniform_fit_param("a", -.8, 1.2)
    fit.add_uniform_fit_param("error_excess", 0, 3)
    reduced = nuisance.reduce_fit_info(fit)
    args = ([], Depths([3]), Depths([-3]), reduced, np.zeros(1), np.ones(1),
            np.zeros(1), np.ones(1))
    groups = CombinedRetriever()._ln_like(*args, return_conditionals=True)
    medians = nuisance.conditional_draws(reduced, groups, 1, median=True)
    s = medians["error_excess"][0]
    assert 0 < s < 3
    std = np.sqrt((1+s*s)/2)
    expected = truncnorm.median(-.8/std, 1.2/std, scale=std)
    assert medians["a"][0] == pytest.approx(expected)


def test_default_float32_reduction_matches_upstream():
    values = np.linspace(.009, .012, 100, dtype=np.float32)
    data = np.full_like(values, .01)
    errors = np.full_like(values, .0001)
    fit = make_fit(error_excess=.00003)
    calculator = Depths(values)
    calculator.values = values
    variance = errors**2 + .00003**2
    pointwise = -.5 * ((values-data)**2 / variance + np.log(2*np.pi*variance))
    actual = CombinedRetriever()._ln_like([], calculator, None, fit, data, errors, None, None)
    assert actual == np.append(np.array([]), pointwise).sum()


def test_gaussian_offset_nonzero_mean():
    fit = make_fit(transit_offsets={"a": (0, 3)})
    fit.all_params["a"].best_guess = .6
    fit.add_gaussian_fit_param("a", .2)
    residual = np.array([-.3, -.7, .1])
    variance = np.array([.25, .05, .12])
    score, mean, std = nuisance.offset_integral(residual, variance, fit.all_params["a"])
    reference = multivariate_normal.logpdf(-residual, mean=np.full(3, .6),
                                          cov=np.diag(variance) + .2**2)
    assert score == pytest.approx(reference, abs=1e-12)
    posterior_var = 1/(np.sum(1/variance) + 25)
    assert std**2 == pytest.approx(posterior_var)
    assert mean == pytest.approx(posterior_var*(15 - np.sum(residual/variance)))
