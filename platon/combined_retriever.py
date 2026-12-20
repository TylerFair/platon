import copy
import functools

import numpy as np
import scipy.special
import scipy.stats
import emcee
from dynesty import NestedSampler
import dynesty.utils

from .psis import psisloo
from .transit_depth_calculator import TransitDepthCalculator, DEFAULT_TRANSIT
from .eclipse_depth_calculator import EclipseDepthCalculator
from ._atmosphere_solver import DEFAULT_OPACITIES
from .fit_info import FitInfo

from .constants import M_jup, R_jup, R_earth, M_earth, R_sun
from ._params import _UniformParam, _GaussianParam
from .errors import AtmosphereError
from ._output_writer import write_param_estimates_file
from .TP_profile import Profile
from .terminator import TwoSectorTerminator, label_by_temperature, report_time_shift_offsets
from .retrieval_result import RetrievalResult


# Stellar heterogeneity parameters, which can differ between transit visits
_HET_PARAMS = ("T_het", "het_cov_frac", "T_het2", "het2_cov_frac")


def _include_opacities(fit_info):
    '''The calculators' default opacities, plus those of any other gas being
    fit (e.g. CS2), so that free retrievals can use every gas PLATON has
    cross sections for'''
    default = list(DEFAULT_OPACITIES)
    extra = [g for g in getattr(fit_info, "gases", [])
             if g not in default and g not in ["H2", "He", "H2-He", "N2", "O2"]]
    return default + extra

# Nodes spanning the prior range of an integrated-out error_excess.  The
# integrand is first evaluated at every EXCESS_REFINE-th node; only the cells
# of that coarse grid within EXCESS_MARGIN nats of its maximum (and their
# neighbours) are filled in to the full grid, since the rest of the integral
# is below exp(-EXCESS_MARGIN) of it.
N_EXCESS_NODES = 2049
EXCESS_REFINE = 32
EXCESS_MARGIN = 40.0
assert (N_EXCESS_NODES - 1) % EXCESS_REFINE == 0
# err**2 + s**2 at those nodes and half the sum of its log, which depend only
# on the data errors and the prior: kept for a few error arrays
_EXCESS_VARIANCES = {}
# Steepest allowed haze slope (cross section ~ wavelength**-scatt_slope), as a
# fitted upper limit or a fixed value
MAX_SCATT_SLOPE = 15


class CombinedRetriever:
    # Transit forward-model numerics, passed to TransitDepthCalculator (see
    # its transit_quadrature, num_layers and min_pressure); set on the class
    # or an instance before running a retrieval.  DEFAULT CHANGE 2026-12-19:
    # second order, 125 layers from 1e-7 Pa; the previous transit is
    # transit_depth_calculator.LEGACY_TRANSIT (first_order, None, None)
    transit_quadrature = DEFAULT_TRANSIT["transit_quadrature"]
    num_layers = DEFAULT_TRANSIT["num_layers"]
    min_pressure = DEFAULT_TRANSIT["min_pressure"]

    def pretty_print(self, fit_info):
        if not hasattr(self, "last_ln_like"):
            return

        # The prior is only evaluated here, not on every likelihood call
        ln_prob = fit_info._ln_prior(self.last_params) + self.last_ln_like
        line = "ln_prob={:.2e}\t".format(ln_prob)
        units = {"Rs": (R_sun, "R_sun"), "Mp": (M_jup, "M_jup"),
                 "Rp": (R_jup, "R_jup")}
        ppm_names = self._offset_names(fit_info) | {"error_excess"}

        for name, value in zip(fit_info.fit_param_names, self.last_params):
            unit = ""
            if name in units:
                divisor, unit = units[name]
                value /= divisor

            if name == "T" or name.endswith(".T"):
                format_str = "{:4.0f}"
                unit = "K"
            elif abs(value) < 1e4: format_str = "{:.2f}"
            else: format_str = "{:.2e}"

            if name in ppm_names:
                unit = "ppm"
                value *= 1e6

            line += ("{}=" + format_str + " " + unit + "\t").format(name, value)

        return line

    def _validate_params(self, fit_info, calculator):
        # This assumes that the valid parameter space is rectangular, so that
        # the bounds for each parameter can be treated separately. Unfortunately
        # there is no good way to validate Gaussian parameters, which have
        # infinite range.
        fit_info = copy.deepcopy(fit_info)
        terminator_param = fit_info.all_params.get("transit_terminator")
        terminator = None if terminator_param is None else \
            terminator_param.best_guess

        response = fit_info._get("time_shift_fraction_response") \
            if "time_shift_fraction_response" in fit_info.all_params else None
        if fit_info._get("time_shifts") is not None and response is None and (terminator is None or
                "sector1.fraction" in fit_info.fit_param_names or fit_info._get("sector1.fraction") != 0.5):
            raise ValueError("time_shifts require a transit_terminator with sector1.fraction fixed at 0.5, "
                             "or a time_shift_fraction_response")
        if response is not None:
            grid = np.asarray(response[0], float)
            if terminator is None or fit_info._get("time_shifts") is None or np.any(np.diff(grid) <= 0):
                raise ValueError("time_shift_fraction_response needs time_shifts, a transit_terminator "
                                 "and an increasing grid of fractions")
            param = fit_info.all_params["sector1.fraction"]
            low, high = (param.low_lim, param.high_lim) if "sector1.fraction" in fit_info.fit_param_names \
                else (param.best_guess, param.best_guess)
            if not grid[0] <= low <= high <= grid[-1]:
                raise ValueError("sector1.fraction must stay within the time_shift_fraction_response grid")

        if terminator is not None:
            cloud_fraction = fit_info.all_params["cloud_fraction"].best_guess
            if cloud_fraction != 1 or \
               "cloud_fraction" in fit_info.fit_param_names:
                raise ValueError(
                    "cloud_fraction must be fixed at 1 for a "
                    "TwoSectorTerminator")

        if fit_info.all_params["n"].best_guess is None:
            # Not using Mie scattering
            if fit_info.all_params["log_number_density"].best_guess != -np.inf:
                raise ValueError("log number density must be -inf if not using Mie scattering")
        else:
            if fit_info.all_params["log_scatt_factor"].best_guess != 0:
                raise ValueError("log scattering factor must be 0 if using Mie scattering")

        slopes = fit_info._get("time_shift_slopes") if "time_shift_slopes" in fit_info.all_params else None
        if slopes:
            basis = fit_info._get("time_shift_slope_basis")
            shifts = fit_info._get("time_shifts")
            if basis is None or shifts is None or np.shape(basis) != np.shape(shifts):
                raise ValueError("time_shift_slopes need time_shifts and a time_shift_slope_basis "
                                 "with one value per time shift")

        for name, param in fit_info.all_params.items():
            if name.split(".")[-1] != "scatt_slope":
                continue
            fitted = name in fit_info.fit_param_names and isinstance(param, _UniformParam)
            upper = param.high_lim if fitted else param.best_guess
            if upper > MAX_SCATT_SLOPE:
                raise ValueError("{} {} {} exceeds the maximum haze slope {}".format(
                    name, "upper limit" if fitted else "value", upper, MAX_SCATT_SLOPE))

        uniform_params = [(name, fit_info.all_params[name])
                          for name in fit_info.fit_param_names
                          if isinstance(fit_info.all_params[name], _UniformParam)]

        for name, param in uniform_params:
            if param.best_guess < param.low_lim \
               or param.best_guess > param.high_lim:
                raise ValueError(
                    "Value {} for {} not between low and high limits {}-{}".format(
                        param.best_guess, name, param.low_lim, param.high_lim))
            if param.low_lim >= param.high_lim:
                raise ValueError(
                    "low_lim for {} is higher than high_lim".format(name))

        if terminator is None:
            for name, param in uniform_params:
                for lim in [param.low_lim, param.high_lim]:
                    param.best_guess = lim
                    calculator._validate_params(
                        fit_info._get("T"),
                        fit_info._get("logZ"),
                        fit_info._get("CO_ratio"),
                        10**fit_info._get("log_cloudtop_P"))
            return

        best = [fit_info.all_params[name].best_guess
                for name in fit_info.fit_param_names]
        params = fit_info._interpret_param_array(best)
        sectors = terminator.sectors_from_params(params)
        P_quench = 10**params["log_P_quench"]
        for sector in sectors:
            calculator._validate_params(
                sector.profile.temperatures, params["logZ"],
                params["CO_ratio"], sector.cloudtop_pressure,
                sector.profile.pressures, P_quench)
        for name, param in uniform_params:
            if name not in (
                    "logZ", "CO_ratio", "sector1.log_cloudtop_P",
                    "sector2.log_cloudtop_P"):
                continue
            for limit in (param.low_lim, param.high_lim):
                for label, sector in zip(("sector1", "sector2"), sectors):
                    logZ = limit if name == "logZ" else params["logZ"]
                    ratio = limit if name == "CO_ratio" else \
                        params["CO_ratio"]
                    cloudtop = 10**limit if \
                        name == f"{label}.log_cloudtop_P" else \
                        sector.cloudtop_pressure
                    calculator._validate_params(
                        sector.profile.temperatures, logZ, ratio, cloudtop,
                        sector.profile.pressures, P_quench)

    @staticmethod
    def _offset_names(fit_info):
        """Names of the per-instrument offset parameters in fit_info."""
        names = set()
        for key in ("transit_offsets", "eclipse_offsets"):
            param = fit_info.all_params.get(key)
            if param is not None and param.best_guess is not None:
                names.update(param.best_guess.keys())
        return names

    @staticmethod
    def _excess_squared(params_dict, kind, n_points):
        """What adds to each squared error of the kind's data: error_excess
        squared (depths only), plus each excess in params_dict[kind +
        "_error_excesses"] squared over its index range."""
        squared = np.full(n_points, 0.0 if kind == "time_shift" else params_dict["error_excess"]**2,
                          dtype=float)
        for name, (start, end) in (params_dict.get(kind + "_error_excesses") or {}).items():
            squared[start:end] += params_dict[name]**2
        return squared

    @staticmethod
    def _apply_slopes(shifts, params_dict):
        """Adds each slope in params_dict["time_shift_slopes"], times its
        range of time_shift_slope_basis, to the model time shifts, in place."""
        for name, (start, end) in (params_dict.get("time_shift_slopes") or {}).items():
            shifts[start:end] += params_dict[name] * params_dict["time_shift_slope_basis"][start:end]

    @staticmethod
    def _apply_offsets(depths, params_dict, kind):
        """Adds each named offset in params_dict[kind + "_offsets"] (kind is
        "transit", "eclipse" or "time_shift") to its index range of the model,
        in place."""
        offsets = params_dict.get(kind + "_offsets")
        if offsets is not None:
            for name, (start, end) in offsets.items():
                depths[start:end] += params_dict[name]

    @staticmethod
    def _marginalize(fit_info):
        """Returns a copy of fit_info that does not sample the fitted offsets
        or the fitted error excesses (error_excess and the per-range ones)
        with uniform priors; _ln_like integrates them out over their priors
        instead (see _nuisance_ln_like), so the evidence and the posterior of
        every other parameter are unchanged.  Returns fit_info itself if there
        is nothing to integrate out."""
        offsets, excesses = set(), {"error_excess"}
        for kind in ("transit", "eclipse", "time_shift"):
            for names, key in ((offsets, kind + "_offsets"), (excesses, kind + "_error_excesses")):
                param = fit_info.all_params.get(key)
                if param is not None and param.best_guess is not None:
                    names.update(param.best_guess)
        param = fit_info.all_params.get("time_shift_slopes")
        slopes = set(param.best_guess) if param is not None and param.best_guess is not None else set()
        for name in slopes & set(fit_info.fit_param_names):
            if not isinstance(fit_info.all_params[name], _GaussianParam):
                raise ValueError("Fit time-shift slope {} with a Gaussian prior: a flat prior "
                                 "absorbs the limb-asymmetry signal".format(name))
        marginal = [name for name in fit_info.fit_param_names
                    if name in offsets or name in slopes or (name in excesses and isinstance(
                        fit_info.all_params[name], _UniformParam) and
                        np.isfinite(fit_info.all_params[name].high_lim))]
        depth_excesses = set()
        for kind in ("transit", "eclipse"):
            param = fit_info.all_params.get(kind + "_error_excesses")
            if param is not None and param.best_guess is not None:
                depth_excesses.update(param.best_guess)
        if "error_excess" in marginal and depth_excesses & set(marginal):
            raise ValueError("Fit either error_excess or per-range depth error excesses, not both")
        if not marginal:
            return fit_info
        reduced = copy.deepcopy(fit_info)
        reduced.fit_param_names = [name for name in fit_info.fit_param_names
                                   if name not in marginal]
        reduced.marginal_params = marginal
        return reduced

    @staticmethod
    def _log_ndtr_diff(high, low):
        """log(Phi(high) - Phi(low)) for high > low, accurate in both tails."""
        flip = low > 0
        high, low = np.where(flip, -low, high), np.where(flip, -high, low)
        log_high = scipy.special.log_ndtr(high)
        return log_high + np.log(-np.expm1(scipy.special.log_ndtr(low) - log_high))

    @staticmethod
    def _nuisance_ln_like(fit_info, params_dict, blocks):
        """Gaussian log likelihood with fit_info.marginal_params integrated out
        over their priors.  blocks maps each data kind to (model - data,
        errors), computed with those offsets and error excesses at 0.

        The model is linear in each offset, so its integral is closed form.
        error_excess, s, adds in quadrature to every transit and eclipse depth
        error, sqrt(err**2 + s**2); with s uniform it is integrated over
        N_EXCESS_NODES values of s, taking the log of the integrand as linear
        between them (_ln_cells).  A per-range excess (kind +
        "_error_excesses") does the same for the depths in its range only.
        The depths sharing an integrated excess form a group, and the
        remaining data (time shifts, or everything) one more; given the
        excesses the groups are independent, and each offset must lie in one.
        A time-shift slope (time_shift_slopes, a Gaussian prior on the
        coefficient of time_shift_slope_basis over its range) is integrated in
        closed form too, jointly with the offset of the same range if there is
        one: the slope first, leaving a Gaussian in the offset.  Returns the log
        likelihood and, per group, (excess name or None, s nodes, log
        integrand at the nodes, [(offset name or None, model - data, errors,
        slope or None)] over each offset's or slope's data, slope = (name,
        basis, prior std))."""
        marginal = fit_info.marginal_params
        # Each member is (kind, residuals, errors, [(offset, start, end, slope)])
        # for a contiguous run of one kind's data, its offsets and slopes indexed
        # within the run (offset None for a slope with no offset of its own range)
        members = {None: []}
        for kind, (residuals, errors) in blocks.items():
            ranges = []
            if kind != "time_shift" and "error_excess" in marginal:
                ranges.append(("error_excess", 0, len(residuals)))
            ranges += sorted((
                (name, start, end) for name, (start, end) in
                (params_dict.get(kind + "_error_excesses") or {}).items()
                if name in marginal), key=lambda r: r[1])
            runs, position = [], 0
            for name, start, end in ranges:
                if start > position:
                    runs.append((None, position, start))
                runs.append((name, start, end))
                position = end
            if position < len(residuals) or not runs:
                runs.append((None, position, len(residuals)))
            offsets = [(offset, start, end) for offset, (start, end) in
                       (params_dict.get(kind + "_offsets") or {}).items() if offset in marginal]
            slopes = {}
            for slope, (start, end) in (params_dict.get(kind + "_slopes") or {}).items():
                if slope in marginal:
                    if any(a < end and b > start and (a, b) != (start, end) for _, a, b in offsets):
                        raise ValueError("Slope {} must cover exactly its offset's range, or no "
                                         "offset's".format(slope))
                    slopes[start, end] = (slope, params_dict[kind + "_slope_basis"][start:end],
                                          fit_info.all_params[slope].std)
            offsets += [(None, a, b) for a, b in slopes if (a, b) not in {(a, b) for _, a, b in offsets}]
            for name, start, end in runs:
                inside = []
                for offset, a, b in offsets:
                    if start <= a and b <= end:
                        inside.append((offset, a - start, b - start, slopes.get((a, b))))
                    elif a < end and b > start:
                        raise ValueError(
                            "Offset {} spans data with different error excesses, "
                            "so it cannot be integrated out".format(offset or slopes[a, b][0]))
                members.setdefault(name, []).append(
                    (kind, residuals[start:end], errors[start:end], inside))

        ln_like, groups = 0, []
        for name, group in members.items():
            if not group:
                continue
            if name is None:
                s = np.zeros(1)
            else:
                prior = fit_info.all_params[name]
                full = np.linspace(prior.low_lim, prior.high_lim, N_EXCESS_NODES)
                coarse = np.arange(0, N_EXCESS_NODES, EXCESS_REFINE)
                ln_f, _ = CombinedRetriever._excess_group_terms(
                    fit_info, group, full, coarse, coarse=True)
                keep = np.maximum(ln_f[:-1], ln_f[1:]) >= np.max(ln_f) - EXCESS_MARGIN
                keep = keep | np.r_[keep[1:], False] | np.r_[False, keep[:-1]]
                index = np.unique(np.concatenate([coarse] + [
                    np.arange(c * EXCESS_REFINE, (c + 1) * EXCESS_REFINE + 1)
                    for c in np.flatnonzero(keep)]))
                terms, group_offsets = CombinedRetriever._excess_group_terms(
                    fit_info, group, full, index)
                # Cell widths in units of the full grid's spacing: log(1) = 0 where refined
                ln_like += scipy.special.logsumexp(CombinedRetriever._ln_cells(terms)
                                                   + np.log(np.diff(index))) \
                    - np.log(N_EXCESS_NODES - 1)
                groups.append((name, full[index], terms, group_offsets))
                continue
            if name is None:
                # Sequential sums, in this order, as the batched likelihood
                # reproduces them bit for bit
                chi2, ln_errors, counts = np.zeros(3)
                for kind, residuals, errors, _ in group:
                    first = np.zeros(len(residuals), int)
                    chi2 += np.bincount(first, (residuals / errors)**2, 1)[0]
                    ln_errors += np.bincount(first, np.log(errors), 1)[0]
                    counts += len(residuals)
                terms = np.full(1, -0.5 * chi2 - ln_errors - 0.5 * counts * np.log(2 * np.pi))
            group_offsets = []
            for kind, residuals, errors, inside in group:
                for offset, start, end, slope in inside:
                    r, e = residuals[start:end], errors[start:end]
                    if len(r) == 0:
                        raise ValueError("Offset {} covers no data".format(offset))
                    W, R = CombinedRetriever._offset_sums(r, e, s)
                    if slope is not None:
                        Sx, Sxx, Rx = CombinedRetriever._slope_sums(r, e, *slope[1:])
                        terms = terms + 0.5 * Rx**2 / Sxx - np.log(slope[2] * np.sqrt(Sxx))
                        if offset is None:
                            group_offsets.append((None, r, e, slope))
                            continue
                        W, R = W - Sx**2 / Sxx, R - Rx * Sx / Sxx
                    prior = fit_info.all_params[offset]
                    mean, std = R / W, 1 / np.sqrt(W)
                    terms = terms + 0.5 * R * mean + np.log(np.sqrt(2 * np.pi) * std)
                    if isinstance(prior, _GaussianParam):
                        terms += scipy.stats.norm.logpdf(
                            mean, prior.best_guess, np.hypot(std, prior.std))
                    else:
                        terms += CombinedRetriever._log_ndtr_diff(
                            (prior.high_lim - mean) / std, (prior.low_lim - mean) / std) \
                            - np.log(prior.high_lim - prior.low_lim)
                    group_offsets.append((offset, r, e, slope))
            ln_like += terms[0]
            groups.append((name, s, terms, group_offsets))
        return ln_like, groups

    @staticmethod
    def _excess_group_terms(fit_info, group, full, index, coarse=False):
        """Log integrand of an error-excess group (members as in
        _nuisance_ln_like) at the nodes full[index] (sorted indices into the
        full node grid; coarse: index is every EXCESS_REFINE-th node), with its
        integrated offsets' closed-form terms, and [(offset, model - data,
        errors)]."""
        terms = np.zeros(len(index))
        rows = []
        for kind, residuals, errors, _ in group:
            entry = CombinedRetriever._excess_cache(errors, full)
            inverse = entry["coarse"] if coarse else entry["inverse"][index]
            rows.append(dict(entry, rows=inverse))
            terms += -0.5 * (inverse @ residuals**2) \
                - entry["half_ln"][index] - 0.5 * len(residuals) * np.log(2 * np.pi)
        group_offsets = []
        for (kind, residuals, errors, inside), entry in zip(group, rows):
            for offset, start, end, slope in inside:
                r, e = residuals[start:end], errors[start:end]
                if len(r) == 0:
                    raise ValueError("Offset {} covers no data".format(offset))
                if (start, end) not in entry["sums"]:
                    entry["sums"][start, end] = entry["inverse"][:, start:end].sum(axis=1)
                W = entry["sums"][start, end][index]
                R = -(entry["rows"][:, start:end] @ r)
                if slope is not None:   # the slope first, at every node
                    inverse = entry["rows"][:, start:end]
                    basis, prior_std = slope[1:]
                    Sx, Sxx, Rx = inverse @ basis, inverse @ basis**2 + prior_std**-2, -(inverse @ (basis * r))
                    terms = terms + 0.5 * Rx**2 / Sxx - np.log(prior_std * np.sqrt(Sxx))
                    if offset is None:
                        group_offsets.append((None, r, e, slope))
                        continue
                    W, R = W - Sx**2 / Sxx, R - Rx * Sx / Sxx
                prior = fit_info.all_params[offset]
                mean, std = R / W, 1 / np.sqrt(W)
                terms = terms + 0.5 * R * mean + np.log(np.sqrt(2 * np.pi) * std)
                if isinstance(prior, _GaussianParam):
                    terms += scipy.stats.norm.logpdf(
                        mean, prior.best_guess, np.hypot(std, prior.std))
                else:
                    terms += CombinedRetriever._log_ndtr_diff(
                        (prior.high_lim - mean) / std, (prior.low_lim - mean) / std) \
                        - np.log(prior.high_lim - prior.low_lim)
                group_offsets.append((offset, r, e, slope))
        return terms, group_offsets

    @staticmethod
    def _nuisance_ln_like_rows(fit_info, params_dicts, blocks_rows):
        """_nuisance_ln_like's log likelihood for each of many rows of one fit.
        Each row refines its own error-excess nodes, so rows are integrated one
        at a time, exactly as _nuisance_ln_like integrates them."""
        return np.array([CombinedRetriever._nuisance_ln_like(fit_info, p, b)[0]
                         for p, b in zip(params_dicts, blocks_rows)])

    @staticmethod
    def _excess_cache(errors, full):
        """What the error-excess integrand needs at the full node grid, which
        depends only on the data errors and the prior, computed once per error
        array: 1/(errors**2 + s**2) as a C-contiguous (nodes x data) array and
        its coarse rows, half the sum of log(errors**2 + s**2) over the data,
        and each offset's per-node weight sum (filled in on first use)."""
        key = (np.asarray(errors).tobytes(), full[0], full[-1], len(full))
        entry = _EXCESS_VARIANCES.get(key)
        if entry is None:
            if len(_EXCESS_VARIANCES) >= 16:
                _EXCESS_VARIANCES.pop(next(iter(_EXCESS_VARIANCES)))
            variance = errors[None, :]**2 + full[:, None]**2
            inverse = np.ascontiguousarray(1 / variance)
            entry = _EXCESS_VARIANCES[key] = dict(
                inverse=inverse, coarse=np.ascontiguousarray(inverse[::EXCESS_REFINE]),
                half_ln=0.5 * np.sum(np.log(variance), axis=1), sums={})
        return entry

    @staticmethod
    def _slope_sums(residuals, errors, basis, prior_std, s=None):
        """For a slope x on basis over a range with an offset o: the
        likelihood's sum of x terms, the slope's precision (with its zero-mean
        Gaussian prior's) and its linear coefficient, from
        sum ((model - data) + o + x * basis)**2 / var, var = errors**2 (+ s**2
        for each value of an error excess s)."""
        if s is None or np.all(s == 0):
            weights = errors**-2
            return (np.sum(weights * basis), np.sum(weights * basis**2) + prior_std**-2,
                    -np.sum(weights * basis * residuals))
        weights = 1 / (errors[None, :]**2 + np.asarray(s)[:, None]**2)
        return weights @ basis, weights @ basis**2 + prior_std**-2, -(weights @ (basis * residuals))

    @staticmethod
    def _offset_sums(residuals, errors, s):
        """W = sum 1/var and R = sum (data - model)/var over an offset's data,
        with var = errors**2 + s**2, for each value of the error excess s."""
        if np.all(s == 0):
            weights = errors**-2
            return np.full(len(s), weights.sum()), np.full(len(s), -(weights * residuals).sum())
        weights = 1 / (errors[None, :]**2 + np.asarray(s)[:, None]**2)
        return weights.sum(axis=1), -(weights * residuals[None, :]).sum(axis=1)

    @staticmethod
    def _ln_cells(ln_f):
        """ln of the integral of f over each cell between equally spaced
        nodes, in units of the spacing, with ln f linear in each cell.  This is
        exact where f rises exponentially, e.g. toward a prior edge."""
        d = np.diff(ln_f, axis=-1)   # along the nodes (the last axis)
        a = np.abs(d)
        small = a < 1e-8
        a = np.where(small, 1, a)
        return ln_f[..., :-1] + np.where(
            small, d / 2, np.maximum(d, 0) + np.log(-np.expm1(-a)) - np.log(a))

    @staticmethod
    def _draw_nuisance(fit_info, groups, size, mode=False):
        """size draws of each integrated-out parameter from its posterior given
        the other parameters, as a dict of arrays; with mode, its conditional
        mode instead (the most probable error_excess node, then the offsets'
        mode given it).  groups is from _nuisance_ln_like."""
        values = {}
        for name, x, ln_f, offsets in groups:
            if name is None:
                excess = np.zeros(size)
            elif mode:
                excess = np.full(size, x[np.argmax(ln_f)])
            else:
                # a cell, then a point in it from the log-linear density
                # cells of the (partly refined) node grid, weighted by their widths
                ln_cells = CombinedRetriever._ln_cells(ln_f) + np.log(np.diff(x))
                p = np.exp(ln_cells - ln_cells.max())
                cell = np.random.choice(len(p), size, p=p / p.sum())
                slope, u = np.diff(ln_f)[cell], np.random.random(size)
                with np.errstate(all="ignore"):
                    t = np.where(np.abs(slope) < 1e-8, u, np.where(
                        slope > 0, 1 + np.log(u + (1 - u) * np.exp(-slope)) / slope,
                        np.log1p(u * np.expm1(slope)) / slope))
                excess = x[cell] + t * (x[cell + 1] - x[cell])
            if name is not None:  # inside the open prior interval
                excess = values[name] = np.clip(
                    excess, np.nextafter(x[0], x[-1]), np.nextafter(x[-1], x[0]))
            for offset, r, e, tilt in offsets:
                W, R = CombinedRetriever._offset_sums(r, e, excess)
                if tilt is not None:
                    Sx, Sxx, Rx = CombinedRetriever._slope_sums(r, e, *tilt[1:], excess)
                    W, R = W - Sx**2 / Sxx, R - Rx * Sx / Sxx
                if offset is not None:
                    prior = fit_info.all_params[offset]
                    mean, std = R / W, 1 / np.sqrt(W)
                    if isinstance(prior, _GaussianParam):
                        var = 1 / (std**-2 + prior.std**-2)
                        mean = var * (mean / std**2 + prior.best_guess / prior.std**2)
                        values[offset] = mean if mode else \
                            np.random.normal(mean, np.sqrt(var), size)
                    elif mode:  # inside the open prior interval
                        values[offset] = np.clip(
                            mean, np.nextafter(prior.low_lim, prior.high_lim),
                            np.nextafter(prior.high_lim, prior.low_lim))
                    else:
                        values[offset] = scipy.stats.truncnorm.rvs(
                            (prior.low_lim - mean) / std, (prior.high_lim - mean) / std,
                            loc=mean, scale=std, size=size)
                if tilt is not None:   # given the offset, a Gaussian
                    level = values[offset] if offset is not None else 0
                    mean = (Rx - level * Sx) / Sxx
                    values[tilt[0]] = mean if mode else np.random.normal(mean, Sxx**-0.5, size)
        return values

    def _batched_ln_like(self, transit_calc, eclipse_calc, fit_info,
                         transit_depths, transit_errors, eclipse_depths,
                         eclipse_errors, zero_opacities=(), batch_size=256):
        """The batched likelihood for (batch, n_parameters) rows, or None.

        Where the model supports it (transit retrievals with a two-sector or
        a 1-D terminator and Guillot, isothermal or Madhusudhan & Seager
        parametric profiles), it returns exactly what _ln_like returns for
        each row, evaluating many rows per device call; otherwise samplers use
        _ln_like.
        """
        from ._batched_likelihood import BatchedLikelihood
        try:
            return BatchedLikelihood(
                self, transit_calc, eclipse_calc, fit_info,
                transit_depths, transit_errors, eclipse_depths, eclipse_errors,
                zero_opacities=zero_opacities, batch_size=batch_size)
        except (ValueError, AtmosphereError):
            return None

    def _with_nuisance(self, rows, fit_info, full_fit_info, ln_like, mode=False):
        """Rows of fit_info's parameters as rows of full_fit_info's, each
        integrated-out parameter drawn from its posterior given the rest of
        its row (or, with mode, set to its conditional mode).  Each distinct
        row costs one model evaluation of ln_like (from _make_ln_like)."""
        rows = np.array(rows, float, ndmin=2)
        if fit_info is full_fit_info:
            return rows
        unique, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        order = np.argsort(inverse, kind="stable")
        result = np.empty((len(rows), len(full_fit_info.fit_param_names)))
        for row, where in zip(unique, np.split(
                order, np.cumsum(np.bincount(inverse))[:-1])):
            if not np.isfinite(ln_like(row, fit_info=fit_info)):
                raise ValueError("Posterior sample {} has zero likelihood".format(row))
            values = {name: np.full(len(where), value)
                      for name, value in zip(fit_info.fit_param_names, row)}
            values.update(self._draw_nuisance(
                fit_info, self.last_nuisance, len(where), mode))
            result[where] = np.array(
                [values[name] for name in full_fit_info.fit_param_names]).T
        return result

    def _best_with_nuisance(self, best, fit_info, full_fit_info, ln_like):
        """The best-fit row of fit_info's parameters as a row of
        full_fit_info's, with its integrated-out parameters at their
        conditional mode, and that row's ln probability."""
        best = self._with_nuisance(best, fit_info, full_fit_info, ln_like,
                                   mode=True)[0]
        return best, full_fit_info._ln_prior(best) + ln_like(best, fit_info=full_fit_info)

    @staticmethod
    def _visit_hets(params, n_points):
        """T_het, het_cov_frac, T_het2, het2_cov_frac, as arrays with one value per point
        if any visit in transit_visits has its own value."""
        hets = {name: params[name] for name in _HET_PARAMS}
        visits = params.get("transit_visits") or {}
        for name in hets:
            own = [(r, params[v + "." + name]) for v, r in visits.items()
                   if params[v + "." + name] is not None]
            if own:
                shared = hets[name] if hets[name] is not None else \
                    params["T_star"] if name.startswith("T") else 0
                hets[name] = np.full(n_points, shared, float)
                for (start, end), value in own:
                    hets[name][start:end] = value
        return hets

    @staticmethod
    def _het_factors(atm, T_star, hets):
        """Per-bin eps = S_phot / S_mix (AtmosphereSolver.binned_het_factors) of
        _visit_hets' heterogeneities, or None without any (or without T_star)."""
        pairs = [(T_star if hets[T] is None else hets[T], hets[f])
                 for T, f in (("T_het", "het_cov_frac"), ("T_het2", "het2_cov_frac"))
                 if hets[f] is not None and np.any(np.asarray(hets[f]) != 0)]
        if T_star is None or not pairs:
            return None
        temps = atm.raw["stellar_temps"]   # prepare_forward_inputs' stellar_in_grid
        return atm.binned_het_factors(T_star, pairs, temps[0] <= np.float32(T_star) <= temps[-1])

    @staticmethod
    def convert_clr_to_vmr(clrs):
        clr_bkg = -np.sum(clrs)
        clrs_with_bkg = np.append(clrs, clr_bkg)
        geometric_mean = 1 / np.sum(np.exp(clrs_with_bkg))
        vmrs_with_bkg = np.exp(clrs_with_bkg + np.log(geometric_mean))
        assert(np.around(np.sum(vmrs_with_bkg), decimals=5) == 1)
        return vmrs_with_bkg

    @staticmethod
    def _gaussian_ln_like(residuals, errors):
        """Log likelihood of each residual, given its error (including any
        error excesses, added in quadrature)."""
        return -0.5 * (residuals**2 / errors**2 + np.log(2 * np.pi * errors**2))

    @staticmethod
    def _check_profile(profile):
        """Raises AtmosphereError if any temperature of a Profile or
        TwoSectorTerminator is NaN."""
        if np.any(np.isnan(CombinedRetriever._profile_to_array(profile)[1:])):
            raise AtmosphereError("Invalid T/P profile")

    def _ln_like(self, params, transit_calc, eclipse_calc, fit_info, measured_transit_depths,
                 measured_transit_errors, measured_eclipse_depths,
                 measured_eclipse_errors, ret_best_fit=False,
                 lnlike_per_point=False,
                 zero_opacities=[]):
        '''Returns -inf if params are invalid.  Otherwise, returns the total
        log likelihood; or the log likelihood of every data point if
        lnlike_per_point; or (transit depths, transit info dict, eclipse
        depths, eclipse info dict, pointwise log likelihoods) if
        ret_best_fit.'''
        if not fit_info._within_limits(params):
            return -np.inf

        params_dict = fit_info._interpret_param_array(params)
        # Integrated-out parameters are evaluated at 0; their residual blocks
        # are integrated over their priors below
        marginal = getattr(fit_info, "marginal_params", ())
        for name in marginal:
            params_dict[name] = 0
        blocks = {}
        logZ = params_dict["logZ"]
        CO_ratio = params_dict["CO_ratio"]
        cloud_fraction = params_dict.get("cloud_fraction", 1)
        transit_terminator = params_dict.get("transit_terminator")

        if not 0 <= cloud_fraction <= 1:
            return -np.inf
        if transit_terminator is not None:
            if cloud_fraction != 1 or any(not 0 <= params_dict[name] <= 1 for name in
                    ("sector1.fraction", "sector1.cloud_fraction", "sector2.cloud_fraction")):
                return -np.inf
        if params_dict["Rs"] <= 0 or params_dict["Mp"] <= 0:
            return -np.inf

        gases = None
        vmrs = None
        if params_dict["fit_vmr"] or params_dict["fit_clr"]:
            # Free VMRs either replace equilibrium chemistry or, with logZ and
            # CO_ratio also set, are added on top of it
            on_eq = logZ is not None and CO_ratio is not None and params_dict["fit_vmr"]
            assert on_eq or (logZ is None and CO_ratio is None)
            gases = fit_info.gases
            per_sector = f'sector1.log_{gases[0]}' in params_dict or f'sector1.clr_{gases[0]}' in params_dict
            if per_sector and measured_eclipse_depths is not None:
                raise ValueError("Per-sector free abundances apply to transit depths only")
            for prefix in ("sector1.", "sector2.") if per_sector else ("",):
                if on_eq:
                    vmrs = [10.**params_dict[f'{prefix}log_{gas}'] for gas in gases]
                elif params_dict["fit_vmr"]:
                    vmrs = [10.**params_dict[f'{prefix}log_{gas}'] for gas in gases[:-1]]
                    vmrs.append(1 - np.sum(vmrs))
                    if vmrs[-1] < 0: return -np.inf
                else:
                    clrs = [params_dict[f'{prefix}clr_{gas}'] for gas in gases[:-1]]
                    vmrs = self.convert_clr_to_vmr(clrs)
                    if np.min(vmrs) < fit_info.clr_low_lim: return -np.inf
                if prefix:
                    params_dict[prefix + "vmrs"] = vmrs

        if params_dict.get("n") is not None and "log_k" in params_dict:
            ri = params_dict["n"] - 1j * 10**params_dict["log_k"]
        else:
            ri = None

        # Arguments shared by the transit and eclipse depth calculators
        depth_kwargs = dict(
            star_radius=params_dict["Rs"], planet_mass=params_dict["Mp"],
            planet_radius=params_dict["Rp"], T_star=params_dict["T_star"],
            logZ=logZ, CO_ratio=CO_ratio,
            CH4_mult=10.**params_dict["log_CH4_mult"],
            gases=gases, vmrs=vmrs,
            scattering_factor=10.0**params_dict["log_scatt_factor"],
            scattering_slope=params_dict["scatt_slope"],
            cloudtop_pressure=10.0**params_dict["log_cloudtop_P"],
            frac_scale_height=params_dict["frac_scale_height"],
            number_density=10.0**params_dict["log_number_density"],
            part_size=10.**params_dict["log_part_size"], ri=ri,
            P_quench=10.**params_dict["log_P_quench"],
            full_output=ret_best_fit, zero_opacities=zero_opacities)

        ln_likelihood = np.array([])
        transit_depths = transit_info = eclipse_depths = eclipse_info = None

        try:
            if measured_transit_depths is not None:
                if transit_terminator is None:
                    transit_profile_type = params_dict.get(
                        "transit_profile_type", "isothermal")
                    if transit_profile_type == "isothermal" and \
                       params_dict.get("T_transit") is None and params_dict["T"] is None:
                        raise ValueError(
                            "Must fit for T if using transit depths")
                    transit_profile = Profile.from_params_dict(
                        transit_profile_type, params_dict, suffix="_transit")
                else:
                    transit_profile = transit_terminator.from_params(
                        params_dict)
                self._check_profile(transit_profile)

                hets = self._visit_hets(params_dict, len(measured_transit_depths))
                _, transit_depths, transit_info = transit_calc.compute_depths(
                    transit_profile, cloud_fraction=cloud_fraction, **hets, **depth_kwargs)
                self._apply_offsets(transit_depths, params_dict, "transit")
                residuals = transit_depths - measured_transit_depths
                errors = np.sqrt(measured_transit_errors**2 + self._excess_squared(
                    params_dict, "transit", len(residuals)))
                blocks["transit"] = residuals, errors
                ln_likelihood = np.append(ln_likelihood, self._gaussian_ln_like(residuals, errors))

                if params_dict.get("time_shifts") is not None:
                    # sector1 leads (morning), sector2 trails (evening)
                    leading, trailing = transit_info["cold_depths"], transit_info["hot_depths"]
                    if not transit_profile.cold_leads:
                        leading, trailing = trailing, leading
                    # Unocculted heterogeneities scale the whole light curve, and with it a
                    # fit's sensitivity to the limb asymmetry, so the shift follows the
                    # uncorrected limb depths D / eps (binned exactly, binned_het_factors)
                    eps = self._het_factors(transit_calc.atm, params_dict["T_star"], hets)
                    if eps is not None:
                        leading, trailing = leading / eps, trailing / eps
                    shifts = params_dict["time_shift_coefficients"] * (np.sqrt(trailing) - np.sqrt(leading))
                    response = params_dict.get("time_shift_fraction_response")
                    if response is not None:   # sector1, the leading limb, covers this fraction
                        shifts = shifts * np.interp(params_dict["sector1.fraction"], *response)
                    self._apply_offsets(shifts, params_dict, "time_shift")
                    self._apply_slopes(shifts, params_dict)
                    residuals = shifts - params_dict["time_shifts"]
                    errors = params_dict["time_shift_errors"]
                    if params_dict.get("time_shift_error_excesses"):
                        errors = np.sqrt(errors**2 + self._excess_squared(params_dict, "time_shift", len(errors)))
                    blocks["time_shift"] = residuals, errors
                    ln_likelihood = np.append(ln_likelihood, self._gaussian_ln_like(residuals, errors))
                    if ret_best_fit:
                        transit_info["time_shifts"] = shifts

            if measured_eclipse_depths is not None:
                if params_dict["profile_type"] == "isothermal" and params_dict["T"] is None:
                    raise ValueError(
                        "Must fit for T when profile_type is isothermal")
                eclipse_profile = Profile.from_params_dict(
                    params_dict["profile_type"], params_dict)
                self._check_profile(eclipse_profile)

                _, eclipse_depths, eclipse_info = eclipse_calc.compute_depths(
                    eclipse_profile, T_het=params_dict["T_het"],
                    het_cov_frac=params_dict["het_cov_frac"], **depth_kwargs)
                self._apply_offsets(eclipse_depths, params_dict, "eclipse")
                residuals = eclipse_depths - measured_eclipse_depths
                errors = np.sqrt(measured_eclipse_errors**2 + self._excess_squared(
                    params_dict, "eclipse", len(residuals)))
                blocks["eclipse"] = residuals, errors
                ln_likelihood = np.append(ln_likelihood, self._gaussian_ln_like(residuals, errors))

        except AtmosphereError:
            return -np.inf

        if marginal:
            ln_likelihood, self.last_nuisance = self._nuisance_ln_like(
                fit_info, params_dict, blocks)
            ln_likelihood = np.atleast_1d(ln_likelihood)

        self.last_params = params
        self.last_ln_like = ln_likelihood.sum()

        if ret_best_fit:
            # Attach the full (untruncated) T/P profiles so that downstream
            # code (RetrievalResult.random_TP_profiles, Plotter) has them
            if transit_info is not None:
                transit_info["full_TP_profile"] = \
                    self._profile_to_array(transit_profile)
            if eclipse_info is not None:
                eclipse_info["full_TP_profile"] = \
                    self._profile_to_array(eclipse_profile)
            return transit_depths, transit_info, eclipse_depths, eclipse_info, ln_likelihood

        if lnlike_per_point:
            return ln_likelihood

        return self.last_ln_like

    @staticmethod
    def _profile_to_array(profile):
        """Converts a Profile to a (2, N) array [P, T], or a TwoSectorTerminator
        to a (3, N) array [P, T_cold, T_hot].  Pressures are in Pa,
        temperatures in K."""
        if isinstance(profile, TwoSectorTerminator):
            cold = profile.cold.profile
            hot = profile.hot.profile
            return np.array([
                np.asarray(cold.pressures, dtype=np.float64),
                np.asarray(cold.temperatures, dtype=np.float64),
                np.asarray(hot.temperatures, dtype=np.float64)])
        return np.array([
            np.asarray(profile.pressures, dtype=np.float64),
            np.asarray(profile.temperatures, dtype=np.float64)])

    def _make_ln_like(self, data, fit_info, include_condensation,
                      zero_opacities, transit_throughputs, eclipse_throughputs,
                      sampled_fit_info=None):
        '''Creates the depth calculators for data, which is (transit_bins,
        transit_depths, transit_errors, eclipse_bins, eclipse_depths,
        eclipse_errors), and returns ln_like(params, **kwargs), which calls
        _ln_like on that data.'''
        transit_bins, transit_depths, transit_errors, \
            eclipse_bins, eclipse_depths, eclipse_errors = data
        transit_calc = None
        eclipse_calc = None
        include_opacities = _include_opacities(fit_info)
        if transit_bins is not None:
            transit_calc = TransitDepthCalculator(
                include_condensation=include_condensation,
                include_opacities=include_opacities,
                transit_quadrature=self.transit_quadrature,
                num_layers=self.num_layers, min_pressure=self.min_pressure,
                **fit_info._stellar_grid_options())
            transit_calc.change_wavelength_bins(transit_bins,
                                                transit_throughputs)
            self._validate_params(fit_info, transit_calc)
        if eclipse_bins is not None:
            eclipse_calc = EclipseDepthCalculator(
                include_condensation=include_condensation,
                include_opacities=include_opacities)
            eclipse_calc.change_wavelength_bins(eclipse_bins,
                                                eclipse_throughputs)

        # sampled_fit_info (fit_info with parameters integrated out, if given)
        # is what ln_like evaluates by default
        def ln_like(params, fit_info=sampled_fit_info or fit_info, **kwargs):
            return self._ln_like(
                params, transit_calc, eclipse_calc, fit_info,
                transit_depths, transit_errors, eclipse_depths, eclipse_errors,
                zero_opacities=zero_opacities, **kwargs)
        ln_like.calculators = transit_calc, eclipse_calc
        return ln_like

    def _verbose_ln_like(self, ln_like, fit_info):
        '''Wraps ln_like so that it prints the evaluated parameters on about
        1 in 100 calls'''
        def wrapped(params):
            result = ln_like(params)
            if np.random.randint(100) == 0:
                print("\nEvaluated params: {}".format(self.pretty_print(fit_info)))
            return result
        return wrapped

    @staticmethod
    def _ln_probs(fit_info, samples, ln_likes):
        '''Log posterior probability (up to a constant) of each sample'''
        return ln_likes + np.array([fit_info._ln_prior(p) for p in samples])

    def _make_result(self, ln_like, fit_info, data, retrieval_type,
                     sampler_result, samples, ln_probs, equal_samples,
                     num_final_samples, full_fit_info=None):
        '''Writes the parameter estimates to a file, then packages the
        sampler's output, the best fit (the sample with the highest ln_prob),
        and the spectra of num_final_samples posterior samples into a
        RetrievalResult.  equal_samples, the equally weighted posterior
        samples, are shuffled in place and stored in the RetrievalResult.
        If fit_info has integrated-out parameters (full_fit_info is the
        fit before _marginalize), the equal samples get them drawn from their
        posterior, the best fit their conditional mode, and the result is in
        terms of full_fit_info.'''
        best_params_arr = samples[np.argmax(ln_probs)]
        best_ln_prob = np.max(ln_probs)
        np.random.shuffle(equal_samples)
        if full_fit_info is not None and full_fit_info is not fit_info:
            equal_samples = self._with_nuisance(equal_samples, fit_info, full_fit_info, ln_like)
            best_params_arr, best_ln_prob = self._best_with_nuisance(
                best_params_arr, fit_info, full_fit_info, ln_like)
            ln_like = functools.partial(ln_like, fit_info=full_fit_info)
            fit_info = full_fit_info

        # Two-sector parameters are reported as cold/hot by temperature
        labels, labelled = label_by_temperature(
            fit_info, np.vstack([equal_samples, best_params_arr]))
        divisors, new_labels = self._get_divisors_labels(
            np.median(labelled[:-1], axis=0), labels)
        # Time-shift offsets are reported as a grey level and relative offsets
        report_labels, reported = report_time_shift_offsets(
            fit_info, new_labels, labelled / divisors)
        write_param_estimates_file(
            reported[:-1], reported[-1], best_ln_prob, report_labels)

        best_fit_transit_depths, best_fit_transit_info, best_fit_eclipse_depths, \
            best_fit_eclipse_info, _ = ln_like(best_params_arr, ret_best_fit=True)
        retrieval_result = RetrievalResult(
            sampler_result, retrieval_type, best_params_arr, *data,
            best_fit_transit_depths, best_fit_transit_info,
            best_fit_eclipse_depths, best_fit_eclipse_info,
            fit_info, divisors, new_labels)
        retrieval_result.equal_samples = equal_samples
        self._add_random_samples(
            retrieval_result, ln_like, equal_samples[:num_final_samples])
        return retrieval_result

    @staticmethod
    def _add_random_samples(retrieval_result, ln_like, samples):
        """Stores the spectra, T/P profiles, and pointwise log likelihoods of
        the given posterior samples in the random_* lists of
        retrieval_result, then calculates the LOO-CV scores.

        Transit T/P profiles are (2, N) arrays [P, T], or (3, N) arrays
        [P, T_cold, T_hot] for 1.5-D terminator retrievals."""
        retrieval_result.random_transit_depths = []
        retrieval_result.random_eclipse_depths = []
        retrieval_result.random_transit_TP_profiles = []
        retrieval_result.random_eclipse_TP_profiles = []
        # random_TP_profiles holds the dayside (eclipse) profiles when
        # eclipse data are fit, and the terminator (transit) profiles
        # otherwise.  It is kept for backwards compatibility.
        retrieval_result.random_TP_profiles = []
        retrieval_result.pointwise_lnlikes = []

        for params in samples:
            ret = ln_like(params, ret_best_fit=True)
            if np.isscalar(ret):
                # Invalid parameters
                continue
            _, transit_info, _, eclipse_info, pointwise_lnlike = ret
            if transit_info is not None:
                retrieval_result.random_transit_depths.append(
                    transit_info["unbinned_depths"])
                retrieval_result.random_transit_TP_profiles.append(
                    transit_info["full_TP_profile"])
            if eclipse_info is not None:
                retrieval_result.random_eclipse_depths.append(
                    eclipse_info["unbinned_eclipse_depths"])
                retrieval_result.random_eclipse_TP_profiles.append(
                    eclipse_info["full_TP_profile"])
            TP_info = eclipse_info if eclipse_info is not None else transit_info
            if TP_info is not None:
                retrieval_result.random_TP_profiles.append(
                    TP_info["full_TP_profile"])
            retrieval_result.pointwise_lnlikes.append(pointwise_lnlike)

        retrieval_result.loo_total, retrieval_result.loos, \
            retrieval_result.loo_ks = psisloo(
                np.array(retrieval_result.pointwise_lnlikes))

    def run_emcee(self, transit_bins, transit_depths, transit_errors,
                  eclipse_bins, eclipse_depths, eclipse_errors,
                  fit_info, nwalkers=50,
                  nsteps=1000, include_condensation=True,
                  num_final_samples=100, zero_opacities=[],
                  transit_throughputs=None, eclipse_throughputs=None,
                  marginalize_nuisance=True):
        '''Runs affine-invariant MCMC to retrieve atmospheric parameters.

        Parameters
        ----------
        transit_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        transit_depths : array_like, length N
            Measured transit depths for the specified wavelength bins
        transit_errors : array_like, length N
            Errors on the aforementioned transit depths
        eclipse_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        eclipse_depths : array_like, length N
            Measured eclipse depths for the specified wavelength bins
        eclipse_errors : array_like, length N
            Errors on the aforementioned eclipse depths
        fit_info : :class:`.FitInfo` object
            Tells the method what parameters to
            freely vary, and in what range those parameters can vary. Also
            sets default values for the fixed parameters.
        nwalkers : int, optional
            Number of walkers to use
        nsteps : int, optional
            Number of steps that the walkers should walk for
        include_condensation : bool, optional
            When determining atmospheric abundances, whether to include
            condensation.
        zero_opacities : list of strings
            List of molecules to zero opacities for
        transit_throughputs, eclipse_throughputs : list, optional
            Throughput of each transit/eclipse bin (e.g. a photometric
            filter's response curve); see
            :func:`~platon.transit_depth_calculator.TransitDepthCalculator.change_wavelength_bins`
        marginalize_nuisance : bool, optional
            Integrate the fitted offsets, and error_excess if fitted with a
            uniform prior, out of the likelihood instead of sampling them
            (see the "Offsets and error excess" section of the docs).
            The returned samples include them, drawn from their posterior.

        Returns
        -------
        result : RetrievalResult object
        '''
        full_fit_info = fit_info
        if marginalize_nuisance:
            fit_info = self._marginalize(fit_info)
        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, full_fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs, fit_info)

        sampler = emcee.EnsembleSampler(
            nwalkers, fit_info._get_num_fit_params(),
            lambda params: ln_like(params) + fit_info._ln_prior(params))
        initial_positions = fit_info._generate_rand_param_arrays(nwalkers)
        for i, _ in enumerate(sampler.sample(
                initial_positions, iterations=nsteps)):
            if (i + 1) % 10 == 0:
                print("Step {}: {}".format(i + 1, self.pretty_print(fit_info)))

        sampler_result = {
            "acceptance_fraction": sampler.acceptance_fraction,
            "chain": sampler.chain,
            "flatchain": sampler.flatchain,
            "lnprobability": sampler.lnprobability,
            "flatlnprobability": sampler.flatlnprobability}
        # Copied because _make_result shuffles it in place
        equal_samples = np.copy(sampler.flatchain)
        return self._make_result(
            ln_like, fit_info, data, "emcee", sampler_result,
            sampler.flatchain, sampler.flatlnprobability, equal_samples,
            num_final_samples, full_fit_info)

    @staticmethod
    def _get_divisors_labels(medians, labels):
        divisors = np.ones(len(labels))
        new_labels = list(labels)

        for i, l in enumerate(labels):
            if l == "Rs":
                divisors[i] = R_sun
                new_labels[i] = "R_star/R_sun"
            if l == "Rp":
                if medians[i] > 0.5 * R_jup:
                    divisors[i] = R_jup
                    new_labels[i] = "R_p/R_j"
                else:
                    divisors[i] = R_earth
                    new_labels[i] = "R_p/R_e"
            if l == "Mp":
                if medians[i] > 0.1 * M_jup:
                    divisors[i] = M_jup
                    new_labels[i] = "M_p/M_j"
                else:
                    divisors[i] = M_earth
                    new_labels[i] = "M_p/M_e"

        return divisors, new_labels

    def run_dynesty(self, transit_bins, transit_depths, transit_errors,
                      eclipse_bins, eclipse_depths, eclipse_errors,
                      fit_info,
                      include_condensation=True,
                      maxiter=None, maxcall=None, nlive=250,
                      num_final_samples=100, zero_opacities=[],
                      transit_throughputs=None, eclipse_throughputs=None,
                      marginalize_nuisance=True, **dynesty_kwargs):
        '''Runs nested sampling to retrieve atmospheric parameters.

        Parameters
        ----------
        transit_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        transit_depths : array_like, length N
            Measured transit depths for the specified wavelength bins
        transit_errors : array_like, length N
            Errors on the aforementioned transit depths
        eclipse_bins : array_like, shape (N,2)
            Wavelength bins, where wavelength_bins[i][0] is the start
            wavelength and wavelength_bins[i][1] is the end wavelength for
            bin i.
        eclipse_depths : array_like, length N
            Measured eclipse depths for the specified wavelength bins
        eclipse_errors : array_like, length N
            Errors on the aforementioned eclipse depths
        fit_info : :class:`.FitInfo` object
            Tells us what parameters to
            freely vary, and in what range those parameters can vary. Also
            sets default values for the fixed parameters.
        include_condensation : bool, optional
            When determining atmospheric abundances, whether to include
            condensation.
        nlive : int
            Number of live points to use for nested sampling
        zero_opacities : list of strings
            List of molecules to zero opacities for
        transit_throughputs, eclipse_throughputs : list, optional
            Throughput of each transit/eclipse bin (e.g. a photometric
            filter's response curve); see
            :func:`~platon.transit_depth_calculator.TransitDepthCalculator.change_wavelength_bins`
        marginalize_nuisance : bool, optional
            Integrate the fitted offsets, and error_excess if fitted with a
            uniform prior, out of the likelihood instead of sampling them
            (see the "Offsets and error excess" section of the docs).
            The returned samples include them, drawn from their posterior.
        **dynesty_kwargs : keyword arguments to pass to dynesty's NestedSampler

        Returns
        -------
        result : RetrievalResult object
        '''
        full_fit_info = fit_info
        if marginalize_nuisance:
            fit_info = self._marginalize(fit_info)
        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, full_fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs, fit_info)

        sampler = NestedSampler(
            self._verbose_ln_like(ln_like, fit_info),
            fit_info._from_unit_interval_array, fit_info._get_num_fit_params(),
            bound='multi', nlive=nlive, **dynesty_kwargs)
        sampler.run_nested(maxiter=maxiter, maxcall=maxcall)

        result = sampler.results.asdict()
        result["logp"] = self._ln_probs(fit_info, result["samples"], result["logl"])
        result["weights"] = scipy.special.softmax(result["logwt"])
        equal_samples = dynesty.utils.resample_equal(
            result["samples"], result["weights"])
        return self._make_result(
            ln_like, fit_info, data, "dynesty", result,
            result["samples"], result["logp"], equal_samples, num_final_samples,
            full_fit_info)

    def run_multinest(self, transit_bins, transit_depths, transit_errors,
                      eclipse_bins, eclipse_depths, eclipse_errors,
                      fit_info,
                      include_condensation=True,
                      maxiter=None, maxcall=None, nlive=250,
                      num_final_samples=100, zero_opacities=[],
                      multinest_kwargs={},
                      transit_throughputs=None, eclipse_throughputs=None,
                      marginalize_nuisance=True):
        """multinest_kwargs are forwarded to pymultinest.solve/run (e.g.
        sampling_efficiency, const_efficiency_mode, evidence_tolerance,
        multimodal, outputfiles_basename). maxiter sets MultiNest's max_iter
        (0 means unlimited). maxcall is unsupported and must be None.
        marginalize_nuisance is as for run_dynesty.
        """
        if maxcall is not None:
            raise ValueError(
                "MultiNest does not support maxcall; use maxiter instead")
        if maxiter is not None:
            if not isinstance(maxiter, (int, np.integer)) or maxiter < 0:
                raise ValueError("maxiter must be a non-negative integer")
            if "max_iter" in multinest_kwargs and \
               multinest_kwargs["max_iter"] != maxiter:
                raise ValueError("maxiter conflicts with multinest_kwargs['max_iter']")
        import pymultinest

        full_fit_info = fit_info
        if marginalize_nuisance:
            fit_info = self._marginalize(fit_info)
        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, full_fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs, fit_info)

        num_dim = fit_info._get_num_fit_params()
        solve_kwargs = dict(
            verbose=True, resume=False, n_live_points=nlive,
            outputfiles_basename="multinest_" + str(np.random.randint(1000)))
        solve_kwargs.update(multinest_kwargs)
        if maxiter is not None:
            solve_kwargs["max_iter"] = int(maxiter)
        result = pymultinest.solve(
            LogLikelihood=self._verbose_ln_like(ln_like, fit_info),
            Prior=fit_info._from_unit_interval_array,
            n_dims=num_dim, **solve_kwargs)

        analyzer = pymultinest.Analyzer(
            outputfiles_basename=solve_kwargs["outputfiles_basename"],
            n_params=num_dim)
        # Columns are weight, -2 * ln_like, then the parameters
        weighted_samples = analyzer.get_data()
        result["logz"] = np.atleast_1d(result["logZ"])
        result["samples"] = weighted_samples[:, 2:]
        result["logl"] = -0.5 * weighted_samples[:, 1]
        result["logp"] = self._ln_probs(fit_info, result["samples"], result["logl"])
        equal_samples = analyzer.get_equal_weighted_posterior()[:, :-1]
        return self._make_result(
            ln_like, fit_info, data, "pymultinest", result,
            result["samples"], result["logp"], equal_samples, num_final_samples,
            full_fit_info)

    def run_nautilus(self, transit_bins, transit_depths, transit_errors,
                     eclipse_bins, eclipse_depths, eclipse_errors,
                     fit_info, include_condensation=True,
                     n_live=5000, n_eff=10000, n_networks=16,
                     discard_exploration=True, verbose=True,
                     num_final_samples=100, zero_opacities=(),
                     transit_throughputs=None, eclipse_throughputs=None,
                     marginalize_nuisance=True, streaming_statistics=True,
                     **nautilus_kwargs):
        """Run optional Nautilus nested sampling.

        Install support with ``pip install "platon[nautilus]"`` or
        ``pip install nautilus-sampler``. Extra keyword arguments are passed
        directly to :class:`nautilus.Sampler`.  marginalize_nuisance is as
        for run_dynesty; when it applies, the returned equal-weight samples
        are n_eff random rows of the resampled posterior, each with its
        integrated-out parameters drawn from their posterior.  Transit
        retrievals the batched likelihood supports evaluate each batch of
        points at once (vectorized), with exactly the scalar likelihood's
        values, 256 points per batch unless n_batch is given.

        Streaming shell statistics avoid rescanning all earlier likelihoods
        after each sampling batch. Full reductions periodically refresh the
        sums and check the final stopping decision. Floating-point allocation
        ties may differ; set streaming_statistics=False to use the original
        summation order throughout. Bounds, priors and likelihoods are unchanged.

        The defaults follow the Nautilus documentation and PLATON tests:
        n_eff=10000 (a log-evidence error of about 0.01) and
        discard_exploration=True for unbiased estimates; 16 networks, since
        more networks need fewer likelihood calls; and 5,000 live points,
        since with 1,000 a two-solution HAT-P-18 b retrieval missed the
        narrower, higher-likelihood solution that 5,000 found.
        """
        try:
            from nautilus import Sampler
        except ImportError as error:
            raise ImportError(
                'run_nautilus requires the optional "nautilus-sampler" '
                'package. Install it with pip install "platon[nautilus]" '
                'or pip install nautilus-sampler.') from error

        full_fit_info = fit_info
        if marginalize_nuisance:
            fit_info = self._marginalize(fit_info)
        data = (transit_bins, transit_depths, transit_errors,
                eclipse_bins, eclipse_depths, eclipse_errors)
        ln_like = self._make_ln_like(
            data, full_fit_info, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs, fit_info)

        # Where it applies, evaluate Nautilus's batches of points at once;
        # the likelihood values, and so the run, are unchanged
        transform_prior = fit_info._from_unit_interval_array
        nautilus_ln_like = ln_like
        if transit_throughputs is None and eclipse_throughputs is None:
            batched = self._batched_ln_like(
                *ln_like.calculators, fit_info, transit_depths, transit_errors,
                eclipse_depths, eclipse_errors, zero_opacities)
            if batched is not None:
                transform_prior = fit_info._from_unit_interval_batch
                nautilus_ln_like = batched
                nautilus_kwargs["vectorized"] = True
                nautilus_kwargs.setdefault("n_batch", 256)

        sampler = Sampler(
            transform_prior, nautilus_ln_like,
            n_dim=fit_info._get_num_fit_params(),
            n_live=n_live, n_networks=n_networks, **nautilus_kwargs)
        statistics = None
        if streaming_statistics:
            from ._nautilus_performance import install_streaming_shell_statistics
            statistics = install_streaming_shell_statistics(sampler)
        try:
            success = sampler.run(
                n_eff=n_eff, discard_exploration=discard_exploration,
                verbose=verbose)
        finally:
            if statistics is not None:
                statistics.close()

        samples, log_weights, logl = map(np.asarray, sampler.posterior())
        result = {
            "samples": samples,
            "weights": scipy.special.softmax(log_weights),
            "logw": log_weights,
            "logl": logl,
            "logp": self._ln_probs(fit_info, samples, logl),
            "logz": np.atleast_1d(sampler.log_z),
            "n_eff": sampler.n_eff,
            "success": success,
        }
        equal_samples = dynesty.utils.resample_equal(samples, result["weights"])
        if fit_info is not full_fit_info:
            # Each row's integrated-out parameters cost a model evaluation
            np.random.shuffle(equal_samples)
            equal_samples = equal_samples[:int(n_eff)]
        return self._make_result(
            ln_like, fit_info, data, "nautilus", result,
            samples, result["logp"], equal_samples, num_final_samples,
            full_fit_info)

    @staticmethod
    def get_default_fit_info(Rs, Mp, Rp, T=None, logZ=0, CO_ratio=0.53, log_CH4_mult=0,
                             free_retrieval=False,
                             log_cloudtop_P=np.inf, cloud_fraction=1,
                             log_scatt_factor=0,
                             scatt_slope=4, error_excess=0, T_star=None,
                             T_het=None, het_cov_frac=None, T_het2=None, het2_cov_frac=None,
                             frac_scale_height=1,
                             log_number_density=-np.inf, log_part_size=-6,
                             n=None, log_k=-np.inf,
                             log_P_quench=-99,
                             transit_offsets=None, eclipse_offsets=None,
                             transit_error_excesses=None, eclipse_error_excesses=None,
                             fit_vmr=False, fit_clr=False,
                             profile_type = 'isothermal',
                             transit_profile_type = 'isothermal',
                             transit_terminator=None,
                             stellar_grid=None, logg_star=4.5, feh_star=0.,
                             transit_visits=None,
                             time_shifts=None, time_shift_errors=None,
                             time_shift_offsets=None, time_shift_coefficients=None,
                             time_shift_fraction_response=None,
                             time_shift_slopes=None, time_shift_slope_basis=None,
                             time_shift_error_excesses=None,
                             **profile_kwargs):
        '''Get a :class:`.FitInfo` object filled with best guess values.  A few
        parameters are required, but others can be set to default values if you
        do not want to specify them.  All parameters are in SI.  For 
        information on the parameters not described below, see the documentation
        for :func:`~platon.transit_depth_calculator.TransitDepthCalculator.compute_depths` and :func:`~platon.eclipse_depth_calculator.EclipseDepthCalculator.compute_depths`

        Parameters
        ----------
        cloud_fraction : float
            Fraction of the terminator covered by clouds, between 0 and 1.
            Only affects transit depths; see
            :func:`~platon.transit_depth_calculator.TransitDepthCalculator.compute_depths`
        n : float
            Real component of the refractive index of haze particles. Set to
            None to disable Mie scattering
        log_k : float
            log10 of the imaginary component of the refractive index of haze
            particles.  Set to -np.inf for k=0
        error_excess : float
            Extra error, in units of transit/eclipse depth, added in
            quadrature to every measured error: the likelihood uses
            sqrt(error**2 + error_excess**2).  Fit for it (e.g. with a
            uniform prior from 0 to 1e-4) to account for underestimated
            errors or scatter the model cannot explain; with a uniform prior
            the retrievers integrate it out of the likelihood.  Errors are
            only ever inflated this way, in quadrature, never by a factor.
        transit_offsets : dict, optional
            Per-instrument offsets for transit data, as a dict mapping each
            offset parameter name to the (start, end) indices of the data it
            applies to, e.g. {"offset_niriss": (0, 1010),
            "offset_nrs1": (1010, 2397)}.  Each name becomes a parameter
            with a default value of 0, which can be fit for like any other
            (e.g. fit_info.add_uniform_fit_param("offset_niriss", -2e-4, 2e-4)).
            A positive offset means the observed depths are decreased
            before comparing to the model.  Each range must satisfy
            0 <= start < end, and ranges may not overlap.  Leave one
            instrument without an offset to serve as the reference.
        eclipse_offsets : dict, optional
            Same as above, but for eclipse depths.  A name may appear in
            both transit_offsets and eclipse_offsets to share one offset.
        transit_error_excesses, eclipse_error_excesses : dict, optional
            Per-instrument error excesses, in the same form as the offsets,
            e.g. {"excess_niriss": (0, 1010), "excess_nrs": (1010, 2397)}:
            each adds in quadrature to the errors of its range, on top of
            error_excess.  Each name becomes a parameter with a default value
            of 0; fit one with a uniform prior and the retrievers integrate it
            out like error_excess.  Fit either error_excess or these, not
            both, and keep each integrated offset within one range (or none).
        time_shift_error_excesses : dict, optional
            The same for the time shifts (in seconds): e.g. one per visit, each
            added in quadrature to the time-shift errors of its range and, with
            a uniform prior, integrated out together with that range's
            time-shift offset and slope.  error_excess never applies to them.
        time_shifts, time_shift_errors : array, optional
            Fitted mid-transit times minus a reference time, and their errors,
            in seconds, one per transit point from the same bins and light-curve
            fits as the depths.  Require transit_terminator with sector1.fraction
            fixed at 0.5 and time_shift_coefficients; sector1 is leading
            (morning), sector2 trailing (evening).
        time_shift_offsets : dict, optional
            Like transit_offsets, in seconds, added to model shifts.  Each is
            the true mid-transit time minus the reference time for its range;
            fit it unless the reference is the true mid-transit time.

            The retrievers integrate every fitted offset, and error_excess if
            fitted with a uniform prior, out of the likelihood rather than
            sampling it (see their marginalize_nuisance argument).
        time_shift_slopes, time_shift_slope_basis : dict and array, optional
            Per-visit chromatic slopes in the time shifts, e.g. from spot
            crossings too weak to detect in the light curves: each name maps to
            the (start, end) range of one visit, and adds name *
            time_shift_slope_basis (one value per transit point, e.g. ln of the
            wavelength minus its weighted mean over the visit) to the model
            shifts there.  Each name becomes a parameter with a default value of
            0; fit one only with a zero-mean Gaussian prior sized to what an
            undetected spot can do (a flat prior absorbs the limb-asymmetry
            signal), and the retrievers integrate it out in closed form, jointly
            with the time-shift offset of the same range.
        time_shift_coefficients : array, optional
            Required with time_shifts: the shift per unit trailing-minus-leading
            radius, in s per stellar radius, one per transit point, from the
            light-curve fits that measured the shifts (e.g. their linear
            response to a small limb asymmetry).  The model shift is the
            coefficient times the trailing minus the leading limb radius.
        time_shift_fraction_response : (array, array), optional
            The time shifts' dependence on the leading limb's fraction of the
            circumference: a grid of fractions and g = k(f) / k(1/2) on it
            (e.g. from an analytic forward model of the light-curve fits).
            With it, sector1.fraction may differ from 0.5 or be fitted, and the
            model shifts are multiplied by g interpolated at sector1.fraction;
            the depths are combined by fraction as always.
        profile_type : string
            "isothermal", "parametric" (Madhusudhan & Seager 2009),
            "radiative_solution" (Line et al 2013), or "guillot" (Guillot
            2010) T/P profile parameterizations.  This profile applies to the dayside, and is
            used for eclipse depths.
        transit_profile_type : string
            Same options as profile_type.  This profile applies to the
            terminator, and is used for transit depths.  Its parameters are
            the profile_kwargs suffixed with "_transit" (e.g. T0_transit,
            T3_transit); any parameter without a "_transit" version falls
            back to the unsuffixed (dayside) value.  For "isothermal", the
            temperature is T_transit, falling back to T.
        T_het, het_cov_frac, T_het2, het2_cov_frac : float, optional
            Temperatures and covering fractions of up to two unocculted
            stellar heterogeneities (see TransitDepthCalculator).  Eclipse
            depths use only the first.
        stellar_grid, logg_star, feh_star : optional
            Stellar spectra file and the (fixed) stellar log g and [Fe/H] it
            is interpolated to; see TransitDepthCalculator.
        transit_visits : dict, optional
            Visit names mapped to the (start, end) indices of their transit
            data, e.g. {"visit1": (0, 120), "visit2": (120, 176)}.  Each
            visit gets parameters such as "visit1.het_cov_frac" (also T_het, T_het2,
            het2_cov_frac), which default to None, meaning the shared value; fit
            them to let the heterogeneities differ between visits.
        transit_terminator : TwoSectorTerminator, optional
            A cold and hot terminator template for a 1.5-D transit retrieval.
            Its named sector values are added to the returned FitInfo.  For
            Guillot sectors, the shared T_star, Rs, a, Mp, Rp, log_k_th, and
            T_int are taken from the template; any of these also passed here
            must agree with it.
        profile_kwargs : kwargs
            T/P profile arguments.  For "isothermal": T_day.  For "parametric":
            T0, P1, alpha1, alpha2, P3, T3.  For "radiative_solution":
            T_star, Rs, a, Mp, Rp, beta, log_k_th, log_gamma, log_gamma2,
            alpha, and T_int (optional).  We recommend that T_star, Rs, a, and
            Mp be fixed, and that T_int be omitted (which sets it to 100 K).
            For "guillot": the same as "radiative_solution", without
            log_gamma2 and alpha.
            

        Returns
        -------
        fit_info : :class:`.FitInfo` object
            This object is used to indicate which parameters to fit for, which
            to fix, and what values all parameters should take.'''
        all_variables = locals().copy()
        del all_variables["profile_kwargs"]
        all_variables.update(profile_kwargs)
        if transit_terminator is not None:
            if not isinstance(transit_terminator, TwoSectorTerminator):
                raise TypeError(
                    "transit_terminator must be a TwoSectorTerminator")
            for name, value in \
                    transit_terminator.retrieval_defaults().items():
                current = all_variables.get(name)
                if name != "transit_terminator" and current is not None \
                   and not np.isclose(current, value):
                    raise ValueError(
                        "{}={} conflicts with the transit_terminator's "
                        "{}={}".format(name, current, name, value))
                all_variables[name] = value

        if time_shifts is not None and (time_shift_coefficients is None or
                np.shape(time_shift_coefficients) != np.shape(time_shifts)):
            raise ValueError("time_shifts require time_shift_coefficients, one per time shift, "
                             "from the light-curve fits that measured them")

        range_names = {}
        for kind, what, ranges in (
                ("transit", "offsets", transit_offsets),
                ("eclipse", "offsets", eclipse_offsets),
                ("time_shift", "offsets", time_shift_offsets),
                ("transit", "error excesses", transit_error_excesses),
                ("eclipse", "error excesses", eclipse_error_excesses),
                ("time_shift", "slopes", time_shift_slopes),
                ("time_shift", "error excesses", time_shift_error_excesses)):
            if ranges is None:
                continue
            for name, index_range in ranges.items():
                if name in all_variables and range_names.get(name) != what:
                    raise ValueError(
                        "Name {} in {} {} conflicts with an existing "
                        "parameter".format(name, kind, what))
                if len(index_range) != 2 or \
                   not 0 <= index_range[0] < index_range[1]:
                    raise ValueError(
                        "Range for {} must be (start, end) with "
                        "0 <= start < end".format(name))
                all_variables[name] = 0
                range_names[name] = what

            sorted_ranges = sorted(ranges.items(), key=lambda kv: kv[1][0])
            for (name1, range1), (name2, range2) in zip(
                    sorted_ranges, sorted_ranges[1:]):
                if range1[1] > range2[0]:
                    raise ValueError(
                        "{} {} {} {} and {} {} overlap".format(
                            kind, what, name1, tuple(range1), name2, tuple(range2)))
        
        for visit in transit_visits or {}:
            for name in _HET_PARAMS:
                all_variables["{}.{}".format(visit, name)] = None

        fit_info = FitInfo(all_variables)
        return fit_info
