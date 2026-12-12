"""Exercise the dispatched path, including fallback accounting."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from platon import _nuisance, combined_retriever as cr
from platon.constants import R_sun, M_jup, R_jup
from platon.terminator import TerminatorSector, TwoSectorTerminator
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator

BINS = np.array([[.7, .9], [1.1, 1.3], [1.3, 1.6]]) * 1e-6
DATA = np.full(3, .01)
ERRORS = np.full(3, 1e-4)


def calculator():
    calc = TransitDepthCalculator(include_opacities=["H2O", "SO2"], downsample=100)
    calc.change_wavelength_bins(BINS)
    return calc


def compare(calc, fit, rows, fallback=0):
    retriever = cr.CombinedRetriever()
    args = (calc, None, fit, DATA, ERRORS, None, None)
    batch = retriever._batched_ln_like(*args, batch_size=3)
    gases = cr._eq_gases(fit)
    scores = batch(rows)
    expected = [retriever._ln_like(row, *args, eq_gases=gases) for row in np.asarray(rows)]
    np.testing.assert_array_equal(scores, expected)
    assert np.isfinite(scores).any()
    assert batch.n_fallback == fallback
    assert sum(batch.counts.values()) == len(rows)
    assert batch.counts["mapped"] or fallback == len(rows)
    return batch


def test_timing_tls_and_mask():
    calc = calculator()
    model = TwoSectorTerminator(TerminatorSector(Profile.isothermal(900.)),
                                TerminatorSector(Profile.isothermal(1400.)))
    for options in [{}, dict(T_het2=5600, het2_cov_frac=.1),
                    dict(transit_visits={"v": (0, 2)})]:
        fit = cr.CombinedRetriever.get_default_fit_info(
            R_sun, M_jup, R_jup, transit_terminator=model, T_star=5000.,
            T_het=4000., het_cov_frac=.1, time_shifts=np.zeros(3),
            time_shift_errors=np.ones(3), time_shift_coefficients=[3000, 2900, 3100],
            time_shift_offsets={"a": (0, 3)}, time_shift_slopes={"m": (0, 3)},
            time_shift_slope_basis=[1, 2, 3], time_shift_error_excesses={"s": (0, 3)},
            **options)
        if "transit_visits" in options:
            fit.all_params["v.T_het"].best_guess = 4200.
        fit.add_uniform_fit_param("sector1.T", 300., 3000.)
        fit.add_uniform_fit_param("T_star", 4500., 5500.)
        fit.add_gaussian_fit_param("m", 2.)
        fit.add_uniform_fit_param("a", -100., 100.)
        fit.add_uniform_fit_param("s", 0., 60.)
        rows = [[900., 4800.], [1500., 5100.], [1400., 5000.], [200., 5000.]]
        fallback = len(rows) if "transit_visits" in options else 0
        batch = compare(calc, _nuisance.reduce_fit_info(fit), rows, fallback)
        if not fallback:
            assert batch.counts == {"mapped": 3, "rejected": 1}
        compare(calc, fit, [r+[.2, 1., 3.] for r in rows], fallback)


def test_cloud_free_vmrs_and_endpoint_fallback():
    calc = calculator()
    fit = cr.CombinedRetriever.get_default_fit_info(
        R_sun, M_jup, R_jup, T=1100, fit_vmr=True, logZ=None, CO_ratio=None,
        add_H_minus_absorption=False)
    fit.add_gases_vmr(["H2O", "SO2", "H2-He"], 1e-8, 1.)
    fit.add_uniform_fit_param("cloud_fraction", -.1, 1.1)
    batch = compare(calc, fit, [[-3., -5., .4], [-.1, -.1, .2], [-2., -6., 0.],
                                [-3., -5., 1.], [-4., -4., .7]])
    assert batch.counts["rejected"] == 1
    model = TwoSectorTerminator(TerminatorSector(Profile.isothermal(900.)),
                                TerminatorSector(Profile.isothermal(1400.)))
    fit = cr.CombinedRetriever.get_default_fit_info(
        R_sun, M_jup, R_jup, transit_terminator=model)
    fit.add_gaussian_fit_param("sector1.fraction", .2)
    batch = compare(calc, fit, [[0.], [.5], [1.], [1.2]], fallback=2)
    assert batch.counts["scalar_endpoint"] == 2
    assert batch(np.empty((0, 1))).shape == (0,)
    with pytest.raises(ValueError):
        batch(np.zeros((1, 2)))


def test_nautilus_vectorized_callbacks(monkeypatch, tmp_path):
    # Exercise actual retrieval callbacks and packaging without stochastic stopping.
    calc = calculator()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cr, "TransitDepthCalculator", lambda **kwargs: calc)
    monkeypatch.setattr(cr.multiprocessing, "get_context", Mock())
    monkeypatch.setattr(cr, "psisloo", lambda _: (0., None, None))

    class Sampler:
        def __init__(self, prior, likelihood, **options):
            assert options["vectorized"] and options["n_batch"] == 3
            self.x = prior(np.array([[.2, .5], [.4, .2], [.8, .6]]))
            self.scores = likelihood(self.x)
            assert np.isfinite(self.scores).all()
            self.log_z, self.n_eff = 1., 3

        def run(self, **options):
            return True

        def posterior(self):
            return self.x, np.zeros(3), self.scores

    monkeypatch.setitem(sys.modules, "nautilus", SimpleNamespace(Sampler=Sampler))
    fit = cr.CombinedRetriever.get_default_fit_info(R_sun, M_jup, R_jup, T=1200.)
    fit.add_uniform_fit_param("T", 800, 1600)
    fit.add_uniform_fit_param("log_SO2", -10, -3)
    result = cr.CombinedRetriever().run_nautilus(
        BINS, DATA, ERRORS, None, None, None, fit, batch_size=3, num_final_samples=2)
    assert result.batch_counts == {"mapped": 3}
    assert result.n_scalar_fallback == 0


def test_real_nautilus_scalar_dispatch():
    """Nautilus calls vectorized transforms even for an unsupported data kind."""
    from nautilus import Sampler

    fit = cr.CombinedRetriever.get_default_fit_info(R_sun, M_jup, R_jup, T=1200.)
    fit.add_uniform_fit_param("T", 800., 1600.)
    fit.add_gaussian_fit_param("Rp", .01*R_jup)

    class Eclipse:
        def compute_depths(self, profile, **kwargs):
            return BINS.mean(axis=1), DATA + profile.temperatures[0]*1e-8, None

    retriever = cr.CombinedRetriever()
    args = (None, Eclipse(), fit, None, None, DATA, ERRORS)
    batch = retriever._batched_ln_like(*args, batch_size=3)
    sampler = Sampler(fit._from_unit_interval_batch, batch, n_dim=2, vectorized=True)
    points = np.random.default_rng(3).random((5, 2))
    scores, _ = sampler.evaluate_likelihood(points)
    expected = [retriever._ln_like(fit._from_unit_interval_array(u), *args) for u in points]
    np.testing.assert_array_equal(scores, expected)
    assert batch.counts == {"scalar_non_transit": 5} and batch.n_fallback == 5
