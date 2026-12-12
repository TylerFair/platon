"""Upstream scalar retrieval contract, independent of sampler or batching."""
import numpy as np
from scipy.stats import norm

from platon.combined_retriever import CombinedRetriever, _eq_gases
from platon.constants import R_sun, R_jup, M_jup
from platon.terminator import TerminatorSector, TwoSectorTerminator
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator


def test_scalar_reference():
    calc = TransitDepthCalculator(include_opacities=["H2O", "CS2"], downsample=100)
    calc.change_wavelength_bins(np.array([[1.1, 1.3], [1.3, 1.6]]) * 1e-6)
    retriever = CombinedRetriever()
    data = np.array([0.010, 0.011])
    errors = np.array([1e-4, 2e-4])
    profile = Profile.isothermal(1200.)
    limbs = TwoSectorTerminator(TerminatorSector(profile),
                                TerminatorSector(Profile.isothermal(1500.)), 0.4)
    free_limbs = TwoSectorTerminator(TerminatorSector(Profile.two_point(800., 950.)),
                                      TerminatorSector(Profile.two_point(1200., 1500.)))
    cases = [
        ({}, profile, {}),
        (dict(transit_profile_type="two_point", T_top_transit=900.,
              T_bottom_transit=1400.), Profile.two_point(900., 1400.), {}),
        (dict(transit_profile_type="two_point", T_top=900., T_bottom=1400.,
              fit_vmr=True, logZ=None, CO_ratio=None), Profile.two_point(900., 1400.),
         dict(logZ=None, CO_ratio=None, gases=["H2O", "H2-He"], vmrs=[.001, .999])),
        (dict(transit_terminator=limbs), limbs, {}),
        (dict(transit_terminator=free_limbs, fit_vmr=True, logZ=None, CO_ratio=None),
         free_limbs, dict(logZ=None, CO_ratio=None, gases=["H2O", "H2-He"],
                          vmrs=[.001, .999])),
        (dict(log_CS2=-5.), profile, dict(gases=["CS2"], vmrs=[1e-5])),
        (dict(fit_vmr=True, logZ=None, CO_ratio=None), profile,
         dict(logZ=None, CO_ratio=None, gases=["H2O", "H2-He"], vmrs=[.001, .999])),
        (dict(n=1.6, log_k=-2, log_number_density=8, log_part_size=-7), profile,
         dict(ri=1.6-.01j, number_density=1e8, part_size=1e-7)),
    ]
    for options, model, kwargs in cases:
        fit = retriever.get_default_fit_info(R_sun, M_jup, R_jup, T=1200., **options)
        row = []
        if options.get("fit_vmr"):
            fit.add_gases_vmr(["H2O", "H2-He"], 1e-8, .1)
            row = [-3.]
        depths = calc.compute_depths(
            model, R_sun, M_jup, R_jup, add_H_minus_absorption=True, **kwargs)[1]
        expected = norm.logpdf(data, depths, errors)
        assert np.isfinite(expected).all()
        args = (row, calc, None, fit, data, errors, None, None)
        gases = _eq_gases(fit)
        np.testing.assert_allclose(retriever._ln_like(
            *args, eq_gases=gases, lnlike_per_point=True), expected, rtol=1e-6)
        np.testing.assert_allclose(retriever._ln_like(*args, eq_gases=gases),
                                   expected.sum(), rtol=1e-6)

    invalid = retriever.get_default_fit_info(R_sun, -M_jup, R_jup, T=1200.)
    assert retriever._ln_like([], calc, None, invalid, data, errors, None, None) == -np.inf


def test_integrated_offset_on_real_spectrum():
    from platon import _nuisance
    from scipy.stats import multivariate_normal

    calc = TransitDepthCalculator(include_opacities=["H2O"], downsample=100)
    calc.change_wavelength_bins(np.array([[1.1, 1.3], [1.3, 1.6]]) * 1e-6)
    retriever = CombinedRetriever()
    fit = retriever.get_default_fit_info(
        R_sun, M_jup, R_jup, T=1200., transit_offsets={"a": (0, 2)})
    fit.add_uniform_fit_param("T", 900., 1500.)
    fit.add_gaussian_fit_param("a", 2e-4)
    data = np.array([.010, .011])
    errors = np.array([1e-4, 2e-4])
    reduced = _nuisance.reduce_fit_info(fit)
    for t in (1050., 1200., 1400.):
        model = calc.compute_depths(Profile.isothermal(t), R_sun, M_jup, R_jup)[1]
        expected = multivariate_normal.logpdf(data, mean=model, cov=np.diag(errors**2)+4e-8)
        actual = retriever._ln_like([t], calc, None, reduced, data, errors, None, None)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-9)


def test_retrieval_h_minus_switch():
    calc = TransitDepthCalculator(include_opacities=["H2O"], downsample=100)
    calc.change_wavelength_bins(np.array([[.65, .9], [1.3, 1.6]]) * 1e-6)
    retriever = CombinedRetriever()
    models = []
    for enabled in [True, False]:
        fit = retriever.get_default_fit_info(R_sun, M_jup, R_jup, T=2800.,
                                             add_H_minus_absorption=enabled)
        expected = calc.compute_depths(Profile.isothermal(2800.), R_sun, M_jup, R_jup,
                                       add_H_minus_absorption=enabled)[1]
        scores = retriever._ln_like([], calc, None, fit, np.zeros(2), np.ones(2),
                                    None, None, lnlike_per_point=True)
        np.testing.assert_allclose(scores, norm.logpdf(expected), rtol=1e-12)
        models.append(expected)
    assert not np.array_equal(*models)
