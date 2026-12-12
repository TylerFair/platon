"""Opt-in integration checks with the frozen pilot exports.

Set PLATON_PILOT to the archive's out_box directory. No target data or
network checkpoints are distributed. Use only the pinned configuration
pickles. The exported noise arrays are float32, unlike raw observations.
"""
import hashlib
import os
from pathlib import Path
import pickle

import numpy as np
import pytest

from platon import _nuisance
from platon.combined_retriever import CombinedRetriever, _eq_gases
from platon.terminator import TerminatorSector, TwoSectorTerminator
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator

# Highest-weight pilot log L = lw + lmix (no mass remap or truncation).
# r0 for WASP-39/94 and A2 for HAT-P-18. Allow CPU/GPU rounding, exported
# error precision and the independent excess integration rule.
REFERENCE = {("WASP-39", "p2"): 2426.563085319419,
             ("WASP-94", "p2"): 1190.6065417254176,
             ("HAT-P-18", "p2"): 1090.8287126215446,
             ("HAT-P-18", "F1"): 1100.8133632432773}
GASES = ["CH4", "CO2", "CO", "H2O", "H2S", "HCN", "K", "Na", "NH3", "SO2"]
# T_star, a/R_star, log g, [Fe/H], quench, SHA256 of exported observations
CASES = {
    ("WASP-39", "p2"): (5509, 11.389, 4.22, .04, True,
                        "dc578f6f80edf05ba6c2f4dc571e469e3f5eb68d38e287ec6e62db59476ae128"),
    ("WASP-94", "p2"): (6217, 7.2468, 4.27, .37, False,
                        "a95ffa6c638bf50ff499bdc105c68f478d458578d153e6571454ff0a291f4385"),
    ("HAT-P-18", "p2"): (4710, 16.5433, 4.17, .06, True,
                         "164e8ff531044a02cc46c900e6cf904cb52ad3d399729eade02b5d4d0229bb4e"),
    ("HAT-P-18", "F1"): (4710, 16.5433, 4.17, .06, False,
                         "d97d584d2acf3e5b9d434130716a1f610697551832108dd618e8197c0b74de40"),
}


class PilotV1Calculator(TransitDepthCalculator):
    """Archive-only compatibility. Native PLATON rejects the full column."""

    def compute_depths(self, t_p_profile, *args, **kwargs):
        # TwoSectorTerminator recurses into compute_depths once per limb.
        if isinstance(t_p_profile, Profile):
            p = t_p_profile.pressures
            t = t_p_profile.temperatures.copy()
            quench = kwargs["P_quench"]
            deep = p > max(1e6, quench)
            # Protect both sides of the quench interpolation.
            i = np.searchsorted(p, quench, side="right")
            if i < len(p):
                deep[i] = False
            if np.all(np.isfinite(t) & (t > 0)):
                t[deep] = np.clip(t[deep], self.atm.min_temperature, self.atm.max_temperature)
            t_p_profile = Profile(p, t)
        return super().compute_depths(t_p_profile, *args, **kwargs)


def _ranges(index, prefix):
    result = {}
    for i in np.unique(index[index >= 0]):
        rows = np.flatnonzero(index == i)
        assert rows[-1]-rows[0]+1 == len(rows)
        result[f"{prefix}_{i}"] = (int(rows[0]), int(rows[-1]+1))
    return result


def pilot_fit(root, planet, family):
    star, a_rs, logg, feh, quench, digest = CASES[planet, family]
    free = family == "F1"
    config = root / ("popcfg_free" if free else "popcfg") / (planet+".pkl")
    raw = config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unrecognized pilot fixture {config}")
    cfg = pickle.loads(raw)
    sys = cfg["system"]
    rs, mp, rp = sys["Rs"], sys["mu_Mp"], sys["Rp_wl"]
    assert bool(sys["quench"]) == quench
    if free:
        profiles = [Profile.two_point(700., 800.), Profile.two_point(900., 1000.)]
        chemistry = dict(logZ=None, CO_ratio=None, fit_vmr=True)
    else:
        profiles = [Profile.guillot(star, rs, a_rs*rs, mp, rp, beta, -2.5, -.75, 100.)
                    for beta in (.8, 1.)]
        chemistry = dict(logZ=1., CO_ratio=.5, log_SO2=-6., log_P_quench=5. if quench else -99.)
    model = TwoSectorTerminator(*(TerminatorSector(p, 1e5) for p in profiles))
    ranges, priors = {}, {}
    for kind, spec in cfg["spec"].items():
        for key, field in [("o", "offsets"), ("g", "error_excesses")]:
            names = _ranges(spec[key+"idx"], kind+"_"+field)
            ranges[kind+"_"+field] = names
            limit = .001 if kind == "transit" else (100. if key == "o" else 60.)
            priors.update({name: (-limit if key == "o" else 0, limit) for name in names})
    fit = CombinedRetriever.get_default_fit_info(
        rs, mp, rp, T_star=star, transit_terminator=model, stellar_grid="newera",
        logg_star=logg, feh_star=feh, add_H_minus_absorption=not free,
        time_shifts=cfg["obs"]["time_shift"], time_shift_coefficients=cfg["coeff"],
        time_shift_errors=cfg["spec"]["time_shift"]["err"], **chemistry, **ranges)
    limits = dict(T_top=(300, 3000), T_bottom=(300, 3000), log_gamma=(-2, .5),
                  beta=(300/sys["T_eq"], 3000/sys["T_eq"]), log_scatt_factor=(-4, 8),
                  scatt_slope=(-2, 15), log_cloudtop_P=(-1, 8), log_k_th=(-3, -.5),
                  T_int=(30, 630), logZ=(-1, 3), CO_ratio=(.1, 2), log_P_quench=(-3, 7),
                  Rp=(.7*rp, 1.15*rp), log_SO2=(-12, -1))
    for name in cfg["names"]:
        if free and name == "log_CH4":
            fit.add_gases_vmr(GASES + ["H2-He"], 1e-12, .1)
        if name in fit.fit_param_names:
            continue
        if name == "Mp":
            fit.add_gaussian_fit_param(name, sys["sig_Mp"])
        else:
            fit.add_uniform_fit_param(name, *limits[name.split(".")[-1]])
    for name, bounds in priors.items():
        fit.add_uniform_fit_param(name, *bounds)
    reduced = _nuisance.reduce_fit_info(fit)
    assert reduced.fit_param_names == cfg["names"]
    return cfg, reduced


@pytest.mark.parametrize("planet,family", CASES)
def test_pilot(planet, family):
    if "PLATON_PILOT" not in os.environ:
        pytest.skip("Requires pilot archive")
    root = Path(os.environ["PLATON_PILOT"])
    cfg, fit = pilot_fit(root, planet, family)
    with np.load(root/"fit"/family/planet/"samples.npz") as posterior:
        assert list(posterior["names"]) == fit.fit_param_names
        x = posterior["x"]
        best = x[np.argmax(posterior["lw"])]
    calc = TransitDepthCalculator(include_opacities=GASES, **fit._stellar_grid_options())
    calc.change_wavelength_bins(cfg["bins"])
    args = (calc, None, fit, cfg["obs"]["transit"], cfg["spec"]["transit"]["err"].astype(float),
            None, None)
    retriever = CombinedRetriever()
    score = retriever._ln_like(best, *args, eq_gases=_eq_gases(fit))
    print(planet, family, "highest weight logL", score, flush=True)
    if family == "p2":
        # All three maximum-weight rows leave the grid below 10 bar.
        assert score == -np.inf
        params = fit._interpret_param_array(best)
        for limb in params["transit_terminator"].sectors_from_params(params):
            hot = limb.profile.temperatures > calc.atm.max_temperature
            assert hot.any() and np.all(limb.profile.pressures[hot] > 1e6)
        legacy = PilotV1Calculator(include_opacities=GASES, **fit._stellar_grid_options())
        legacy.change_wavelength_bins(cfg["bins"])
        score = retriever._ln_like(best, legacy, *args[1:], eq_gases=_eq_gases(fit))
        print(planet, "pilot_v1 logL", score, flush=True)
    assert score == pytest.approx(REFERENCE[planet, family], abs=.005)
