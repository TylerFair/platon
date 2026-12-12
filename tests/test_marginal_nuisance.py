"""Small likelihood checks independent of opacity tables and sampler noise."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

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
