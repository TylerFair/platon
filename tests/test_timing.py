import numpy as np
import pytest

from platon.combined_retriever import CombinedRetriever
from platon.constants import M_jup, R_jup, R_sun
from platon.terminator import TerminatorSector, TwoSectorTerminator, label_by_temperature
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator


def timing_fit(**options):
    model = TwoSectorTerminator(TerminatorSector(Profile.isothermal(900)),
                                TerminatorSector(Profile.isothermal(1400)))
    defaults = dict(transit_terminator=model, T_star=5000, time_shifts=np.zeros(3),
                    time_shift_errors=np.ones(3), time_shift_coefficients=[2800, 2900, 3000])
    defaults.update(options)
    return CombinedRetriever.get_default_fit_info(R_sun, M_jup, R_jup, **defaults)


def test_require_calibration():
    for key, value in [("time_shift_coefficients", None), ("time_shift_errors", [1, 0, 1]),
                       ("time_shifts", [1, 2]), ("transit_terminator", None)]:
        with pytest.raises(ValueError):
            timing_fit(**{key: value})
    fit = timing_fit()
    fit.add_uniform_fit_param("sector1.fraction", 0, 1)
    with pytest.raises(ValueError, match="fixed"):
        CombinedRetriever()._ln_like([.5], None, None, fit, np.zeros(3), np.ones(3), None, None)


def test_geometric_shifts():
    calc = TransitDepthCalculator(include_opacities=["H2O"], downsample=100)
    bins = np.array([[.7, .9], [1.1, 1.3], [1.3, 1.6]]) * 1e-6
    calc.change_wavelength_bins(bins, [lambda x: (x/1e-6)**2]*3)
    retriever = CombinedRetriever()
    visits = {"v1": (0, 1), "v2": (1, 3)}
    for options in [{}, dict(T_het=4000, het_cov_frac=.2),
                    dict(T_het=4000, het_cov_frac=.2, T_het2=5600, het2_cov_frac=.1),
                    dict(transit_visits=visits)]:
        fit = timing_fit(**options)
        if "transit_visits" in options:
            for key, t in zip(visits, [4000, 4300]):
                fit.all_params[key+".T_het"].best_guess = t
                fit.all_params[key+".het_cov_frac"].best_guess = .2
        for name in ("sector1.T", "sector2.T"):
            fit.add_uniform_fit_param(name, 500, 2000)
        def evaluate(row):
            return retriever._ln_like(row, calc, None, fit, np.zeros(3), np.ones(3),
                                      None, None, ret_best_fit=True)
        depths, info, _, _, scores = evaluate([900, 1400])
        if not options:
            reference = depths
            shifts = fit._get("time_shift_coefficients") * (
                np.sqrt(info["hot_depths"]) - np.sqrt(info["cold_depths"]))
        else:
            assert np.all(depths > reference)
        np.testing.assert_allclose(info["time_shifts"], shifts, rtol=2e-4)
        np.testing.assert_allclose(scores[3:], -.5*(np.log(2*np.pi)+info["time_shifts"]**2))
        np.testing.assert_allclose(evaluate([1400, 900])[1]["time_shifts"], -shifts, rtol=2e-4)
        np.testing.assert_array_equal(evaluate([1000, 1000])[1]["time_shifts"], 0.)
        assert label_by_temperature(fit, [[1400, 900]])[0] == fit.fit_param_names
        score = retriever._ln_like([900, 1400], calc, None, fit, np.zeros(3),
                                   np.ones(3), None, None)
        np.testing.assert_allclose(score, scores.sum(), rtol=1e-4)


def test_joint_timing_integral():
    from scipy.integrate import quad
    from scipy.stats import multivariate_normal, norm
    from platon import _nuisance as nuisance

    basis = np.array([.2, .9, 1.3])
    fit = timing_fit(time_shift_offsets={"a": (0, 3)}, time_shift_slopes={"m": (0, 3)},
                     time_shift_slope_basis=basis, time_shift_error_excesses={"s": (0, 3)})
    fit.all_params["m"].best_guess = .4
    fit.add_gaussian_fit_param("m", 1.5)
    fit.add_uniform_fit_param("a", -2, 3)
    fit.add_uniform_fit_param("s", .2, 2.)
    fit.add_uniform_fit_param("error_excess", 0, 1.)
    reduced = nuisance.reduce_fit_info(fit)
    assert reduced.fit_param_names == []
    residual = np.array([-.7, .9, .2])
    var = np.array([.1, .6, .3])
    blocks = {"time_shift": (residual, var), "transit": (np.array([1.]), np.ones(1))}
    result, groups = nuisance.marginal_loglike(blocks, reduced._interpret_param_array([]), reduced)

    def integrated(s):
        cov = np.diag(var+s*s) + 1.5**2*np.outer(basis, basis)
        dist = multivariate_normal(.4*basis, cov)
        return quad(lambda a: dist.pdf(-residual-a), -2, 3)[0]/5

    expected = quad(integrated, .2, 2)[0]/1.8 * quad(
        lambda x: norm.pdf(1, scale=np.hypot(1, x)), 0, 1)[0]
    assert result == pytest.approx(np.log(expected), abs=1e-9)
    med = nuisance.conditional_draws(reduced, groups, 1, median=True)
    weights = 1/(var + med["s"]**2)
    mu = (.4/1.5**2 - weights @ (basis*(residual+med["a"]))) / (
        1/1.5**2 + weights @ basis**2)
    assert med["m"][0] == pytest.approx(mu)


def test_timing_ranges_and_reporting():
    from platon import _nuisance as nuisance
    from platon.terminator import report_time_shift_offsets
    fit = timing_fit(time_shift_offsets={"a": (0, 1), "b": (1, 3)},
                     transit_offsets={"depth": (0, 1)}, time_shift_slopes={"m": (0, 3)},
                     time_shift_slope_basis=[-1., 0., 1.], error_excess=100.)
    for name in ("a", "b", "m"):
        fit.add_gaussian_fit_param(name, 1)
    assert nuisance.reduce_fit_info(fit).fit_param_names == ["m"]
    raw = np.array([[2., 5., 1.]])
    r, v = nuisance.residual_block("time_shift", np.zeros(3), np.zeros(3),
                                   np.ones(3), fit._interpret_param_array(raw[0]))
    np.testing.assert_array_equal(r, [1, 5, 6])
    np.testing.assert_array_equal(v, 1)
    names, rows = report_time_shift_offsets(fit, fit.fit_param_names, raw)
    assert names == ["a_rel", "t0_grey", "m"]
    np.testing.assert_array_equal(rows[:, 0]+rows[:, 1], raw[:, 0])
    with pytest.raises(ValueError):
        timing_fit(time_shift_offsets={"a": (0, 2)}, transit_offsets={"a": (0, 1)})
    with pytest.raises(ValueError):
        timing_fit(time_shift_slopes={"m": (0, 3)})
