"""Deep layers outside the temperature grid: rejected by default, clip_v1 opt-in."""
import numpy as np
import pytest
from scipy.stats import norm

from platon.combined_retriever import CombinedRetriever
from platon.constants import AU, R_sun, R_jup, M_jup
from platon.errors import AtmosphereError
from platon.TP_profile import Profile
from platon.terminator import TerminatorSector, TwoSectorTerminator
from platon.transit_depth_calculator import TransitDepthCalculator, clip_deep_temperatures_v1
from .test_pilot_replay import PilotV1Calculator

BINS = np.array([[1.1, 1.3], [1.3, 1.6]]) * 1e-6
# Above 4000 K only below 187 bar for this Guillot profile
GUILLOT = dict(T_star=5500., a=.05*AU, beta=1., log_k_th=-2.5, log_gamma=-.75, T_int=630.)


def calculator(cls=TransitDepthCalculator, **kwargs):
    calc = cls(include_opacities=["H2O"], downsample=100, **kwargs)
    calc.change_wavelength_bins(BINS)
    return calc


def guillot(beta=GUILLOT["beta"]):
    g = GUILLOT
    return Profile.guillot(g["T_star"], R_sun, g["a"], M_jup, R_jup, beta,
                           g["log_k_th"], g["log_gamma"], g["T_int"])


def depths(calc, profile, **kwargs):
    try:
        return calc.compute_depths(profile, R_sun, M_jup, R_jup, **kwargs)[1]
    except AtmosphereError:
        return None


def test_names():
    with pytest.raises(ValueError):
        TransitDepthCalculator(deep_temperatures="clip")
    with pytest.raises(ValueError):
        CombinedRetriever.get_default_fit_info(R_sun, M_jup, R_jup, T=1000.,
                                               deep_temperatures="clip")
    fit = CombinedRetriever.get_default_fit_info(R_sun, M_jup, R_jup, T=1000.)
    assert fit.all_params["deep_temperatures"].best_guess == "reject"


def test_rule():
    """Matches the frozen pilot treatment, which protects the quench node."""
    native, clip, pilot = (calculator(), calculator(deep_temperatures="clip_v1"),
                           calculator(PilotV1Calculator))
    assert native.deep_temperatures == "reject"
    profile = guillot()
    p, t = profile.pressures, profile.temperatures
    hot = t > native.atm.max_temperature
    assert hot.any() and p[hot].min() > 1e6
    shallow = Profile(p, np.where(p > 1e5, 5000., t))  # hot from 1 bar
    limbs = TwoSectorTerminator(TerminatorSector(guillot(.8)), TerminatorSector(profile))
    first = np.flatnonzero(hot)[0]
    # A quench pressure just above the first hot layer protects that layer.
    cases = [(profile, 1e-99, True), (profile, 1e4, True), (profile, p[first-2], True),
             (profile, p[first-1], False), (profile, 3e7, False), (shallow, 1e-99, False),
             (limbs, 1e-99, True)]
    for model, quench, finite in cases:
        expected = depths(pilot, model, P_quench=quench)
        actual = depths(clip, model, P_quench=quench)
        assert (actual is not None) == finite
        assert depths(native, model, P_quench=quench) is None
        if finite:
            np.testing.assert_array_equal(actual, expected)
        else:
            assert expected is None
    # The deepest layer below the quench pressure keeps its temperature.
    out = clip_deep_temperatures_v1(profile, 3e7, 300., 4000.).temperatures
    i = np.searchsorted(p, 3e7, side="right")
    assert out[i] == t[i] > 4000 and np.all(out[i+1:] == 4000.) and np.all(out[:i] == t[:i])
    np.testing.assert_array_equal(clip_deep_temperatures_v1(shallow, 1e-99, 300., 4000.)
                                  .temperatures[p <= 1e6], shallow.temperatures[p <= 1e6])
    # Nonfinite profiles stay unchanged so that they are still rejected.
    bad = np.where(p > 1e7, np.nan, t)
    np.testing.assert_array_equal(clip_deep_temperatures_v1(Profile(p, bad), 1e-99, 300., 4000.)
                                  .temperatures, bad)


def test_retrieval(monkeypatch):
    data, errors = np.array([.0105, .0106]), np.array([1e-4, 1e-4])
    retriever = CombinedRetriever()
    scores = {}
    for name in ("reject", "clip_v1"):
        fit = retriever.get_default_fit_info(R_sun, M_jup, R_jup, transit_profile_type="guillot",
                                             deep_temperatures=name, **GUILLOT)
        calc = calculator(deep_temperatures=name)
        args = ([], calc, None, fit, data, errors, None, None)
        scores[name] = retriever._ln_like(*args, lnlike_per_point=True)
    assert np.all(scores["reject"] == -np.inf)
    expected = depths(calculator(PilotV1Calculator), guillot(), T_star=GUILLOT["T_star"],
                      P_quench=1e-99)
    np.testing.assert_allclose(scores["clip_v1"], norm.logpdf(data, expected, errors),
                               rtol=1e-12)

    # The FitInfo selects the calculator treatment. Eclipse depths are excluded.
    seen = []

    class Recorder:
        def __init__(self, **kwargs):
            seen.append(kwargs["deep_temperatures"])

        def change_wavelength_bins(self, *args):
            pass

    monkeypatch.setattr("platon.combined_retriever.TransitDepthCalculator", Recorder)
    monkeypatch.setattr(retriever, "_validate_params", lambda *args: None)
    for name in ("reject", "clip_v1"):
        fit = retriever.get_default_fit_info(R_sun, M_jup, R_jup, T=1000.,
                                             deep_temperatures=name)
        retriever._make_ln_like((BINS, data, errors, None, None, None), fit, True, (),
                                None, None)
    assert seen == ["reject", "clip_v1"]
    with pytest.raises(ValueError, match="transit depths only"):
        retriever._make_ln_like((BINS, data, errors, BINS, data, errors), fit, True, (),
                                None, None)
