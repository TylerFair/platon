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
