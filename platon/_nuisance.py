"""Independent Gaussian depth errors and per-dataset nuisance parameters."""
import copy

import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.stats import truncnorm

from ._params import _GaussianParam, _UniformParam


def register_ranges(params):
    """Allow a name across datasets only for the same type of nuisance."""
    registered = {}
    for kind in ("transit", "eclipse"):
        for field in ("offsets", "error_excesses"):
            ranges = params[kind + "_" + field] or {}
            for name, bounds in ranges.items():
                if name in params and registered.get(name) != field:
                    raise ValueError(f"{name} conflicts with an existing parameter")
                if (np.shape(bounds) != (2,) or
                        not all(isinstance(i, (int, np.integer)) for i in bounds)
                        or not 0 <= bounds[0] < bounds[1]):
                    raise ValueError(f"Range for {name} must have integer 0 <= start < end")
                params[name] = 0
                registered[name] = field
            ordered = sorted(ranges.values(), key=lambda pair: pair[0])
            if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
                raise ValueError(f"{kind} {field} overlap")


def residual_block(kind, model, data, errors, params):
    """Apply offsets to model in place and return residuals and variances."""
    variance = np.asarray(errors)**2 + params["error_excess"]**2
    for field in ("offsets", "error_excesses"):
        for name, (start, end) in (params.get(kind + "_" + field) or {}).items():
            if end > len(data):
                raise ValueError(f"Range for {name} exceeds {kind} data length")
            if field == "offsets":
                model[start:end] += params[name]
            else:
                variance[start:end] += params[name]**2
    return model - data, variance


def pointwise(residual, variance):
    return -0.5 * (residual**2 / variance + np.log(2 * np.pi * variance))


def _log_mass(low, high):
    """Log standard normal probability in [low, high], including far tails."""
    # In the right tail use survival probabilities to avoid subtracting two 1s.
    a = np.where(low > 0, -high, low)
    b = np.where(low > 0, -low, high)
    log_b = log_ndtr(b)
    return log_b + np.log(-np.expm1(log_ndtr(a) - log_b))


def offset_integral(residual, variance, prior):
    """Log marginal and conditional normal parameters for a single offset.

    The last axis is data. Earlier axes can index trial variances. For a
    uniform prior the conditional normal is truncated to the prior interval.
    """
    precision = 1 / variance
    var = 1 / precision.sum(axis=-1)
    mean = -var * (precision * residual).sum(axis=-1)
    # Centre first to avoid subtracting two large chi-squares.
    centered = residual + np.expand_dims(mean, -1)
    log_l = pointwise(centered, variance).sum(axis=-1) + .5 * np.log(2*np.pi*var)
    if isinstance(prior, _GaussianParam):
        total = var + prior.std**2
        log_l += pointwise(mean - prior.best_guess, total)
        mean = (prior.std**2 * mean + var * prior.best_guess) / total
        var = var * prior.std**2 / total
    elif isinstance(prior, _UniformParam):
        low, high = prior.low_lim, prior.high_lim
        if not np.isfinite(high - low) or high <= low:
            raise ValueError("Offset integration requires finite ordered bounds")
        log_l += _log_mass((low - mean)/np.sqrt(var),
                           (high - mean)/np.sqrt(var)) - np.log(high - low)
    else:
        raise TypeError("Expected a Gaussian or uniform offset prior")
    return log_l, mean, np.sqrt(var)


def group_rows(blocks, params, offsets, excesses=()):
    """Pool rows by excess and offset identity, including across data kinds.

    A None key denotes rows without that type of integrated nuisance.
    Each integrated offset must belong to just one excess group.
    """
    groups = {}
    owners = {}
    for kind, (residual, variance) in blocks.items():
        residual = np.asarray(residual, float)
        variance = np.asarray(variance, float)
        labels = []
        for field, names in (("error_excesses", excesses), ("offsets", offsets)):
            global_noise = kind != "time_shift" and "error_excess" in names
            default = "error_excess" if field == "error_excesses" and global_noise else None
            keys = np.full(len(residual), default, dtype=object)
            for name, (start, end) in (params.get(kind + "_" + field) or {}).items():
                if name in names:
                    keys[start:end] = name
            labels.append(keys)
        # Split at range boundaries, then concatenate disjoint pieces sharing
        # the same nuisance. Completing the square per piece repeats the prior.
        changes = (labels[0][1:] != labels[0][:-1]) | (labels[1][1:] != labels[1][:-1])
        edges = np.r_[0, np.flatnonzero(changes) + 1, len(residual)]
        for start, end in zip(edges, edges[1:]):
            if start == end:
                continue
            excess, offset = (keys[start] for keys in labels)
            if offset is not None and owners.setdefault(offset, excess) != excess:
                raise ValueError(f"Offset {offset} couples multiple excess groups")
            group = groups.setdefault(excess, {})
            group.setdefault(offset, []).append((residual[start:end], variance[start:end]))
    return {key: {name: tuple(map(np.concatenate, zip(*parts)))
                  for name, parts in group.items()} for key, group in groups.items()}


def group_loglike(group, priors, excess=0.):
    """Log likelihood conditional on one excess, integrating each offset once."""
    extra = np.expand_dims(np.asarray(excess)**2, -1)
    total = 0.
    for name, (residual, variance) in group.items():
        if name is None:
            total += pointwise(residual, variance + extra).sum(axis=-1)
        else:
            total += offset_integral(residual, variance + extra, priors[name])[0]
    return total


def _owners(params, offset, excesses):
    """Integrated excesses covering an offset. None means fixed variance."""
    owners = set()
    for kind in ("transit", "eclipse"):
        bounds = (params.get(kind + "_offsets") or {}).get(offset)
        if bounds is None:
            continue
        start, end = bounds
        covered = 0
        for name, (a, b) in (params.get(kind + "_error_excesses") or {}).items():
            overlap = min(end, b) - max(start, a)
            if name in excesses and overlap > 0:
                covered += overlap
                owners.add(name)
        if covered < end - start:
            owners.add(None)
    return owners


def reduce_fit_info(fit):
    """Select independent one-dimensional integrals without changing priors.

    If both global and local excesses are fitted, condition on the sampled
    global one. Keep offsets coupling multiple integrals in the sampler too.
    """
    params = {name: prior.best_guess for name, prior in fit.all_params.items()}
    eligible = set(fit.fit_param_names)
    for pair in getattr(fit, "ordered_pairs", []):
        eligible.difference_update(pair)
    offsets, excesses = set(), {"error_excess"}
    for kind in ("transit", "eclipse"):
        offsets.update(params.get(kind + "_offsets") or {})
        excesses.update(params.get(kind + "_error_excesses") or {})
    for name in (offsets | excesses) & eligible:
        prior = fit.all_params[name]
        if isinstance(prior, _UniformParam):
            if not prior.low_lim < prior.high_lim:
                raise ValueError(f"Invalid bounds for {name}")
            if (not np.isfinite(prior.high_lim - prior.low_lim)
                    or (name in excesses and prior.low_lim < 0)):
                eligible.remove(name)
        elif isinstance(prior, _GaussianParam) and name in offsets:
            if not np.isfinite(prior.std) or prior.std <= 0:
                raise ValueError(f"Invalid prior width for {name}")
        else:
            eligible.remove(name)
    excesses &= eligible
    if len(excesses) > 1:
        excesses.discard("error_excess")
    offsets = {name for name in offsets & eligible
               if len(_owners(params, name, excesses)) <= 1}
    if not offsets and not excesses:
        return fit
    reduced = copy.deepcopy(fit)
    reduced.full_fit_info = fit
    reduced.marginal_offsets = offsets
    reduced.marginal_excesses = excesses
    reduced.fit_param_names = [n for n in fit.fit_param_names if n not in offsets | excesses]
    return reduced


# Gauss-Legendre panels in t = log(1 + (s - low)/scale). This resolves the
# small-noise end even when the prior extends many orders beyond the errors.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)


def _panel_logs(group, priors, low, scale, left, right):
    half = (right - left) / 2
    t = left[:, None] + half[:, None] * (1 + _NODES)
    s = low + scale * np.expm1(t)
    log_f = group_loglike(group, priors, s.ravel()).reshape(t.shape)
    return np.log(half * scale) + logsumexp(log_f + t + np.log(_WEIGHTS), axis=1)


def integrate_excess(group, priors, name, panel_width=.5):
    """Return log prior average and panels for conditional sampling.

    Compare each panel to its two halves. Sum absolute panel discrepancies
    relative to the full integral so cancellation cannot mask a missed peak.
    """
    prior = priors[name]
    low, high = prior.low_lim, prior.high_lim
    scale = np.hypot(low, np.sqrt(min(v.min() for _, v in group.values())))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Excess integration requires positive finite errors")
    limit = np.log1p((high - low) / scale)
    edges = np.linspace(0, limit, 1 + int(np.ceil(limit / panel_width)))
    left, right = edges[:-1], edges[1:]
    logs = _panel_logs(group, priors, low, scale, left, right)
    for _ in range(40):
        mid = (left + right) / 2
        a, b = np.r_[left, mid], np.r_[mid, right]
        halves = _panel_logs(group, priors, low, scale, a, b)
        refined = np.logaddexp(*np.split(halves, 2))
        total = logsumexp(refined)
        if not np.isfinite(total):
            return -np.inf, None
        error = np.abs(np.exp(logs - total) - np.exp(refined - total))
        if error.sum() < 1e-9:
            return total - np.log(high - low), (scale, a, b, halves)
        split = error > 1e-9 / len(logs)
        both = np.tile(split, 2)
        left = np.r_[left[~split], a[both]]
        right = np.r_[right[~split], b[both]]
        logs = np.r_[logs[~split], halves[both]]
    raise ArithmeticError(f"Excess quadrature did not converge for {name}")


def marginal_loglike(blocks, params, fit):
    """Log likelihood and conditional data for each independent integral."""
    groups = group_rows(blocks, params, fit.marginal_offsets, fit.marginal_excesses)
    total, conditionals = 0., {}
    for name, group in groups.items():
        if name is None:
            value, panels = group_loglike(group, fit.all_params), None
        else:
            value, panels = integrate_excess(group, fit.all_params, name)
        total += value
        conditionals[name] = group, panels
    return total, conditionals


def _excess_quantiles(group, priors, name, panels, quantiles):
    """Invert the continuous conditional CDF within each selected panel."""
    scale, left, right, logs = panels
    prior = priors[name]
    order = np.argsort(left)
    cdf = np.cumsum(np.exp(logs[order] - logsumexp(logs)))
    cdf /= cdf[-1]
    index = np.searchsorted(cdf, quantiles, side="right")
    before = np.r_[0., cdf[:-1]][index]
    fractions = (quantiles - before) / (cdf[index] - before)
    selected = order[index]
    start, end = left[selected], right[selected]
    # Use the same quadrature rule for the partial panel as for its mass.
    lo, hi = start.copy(), end.copy()
    log_fraction = np.log(np.maximum(fractions, np.finfo(float).tiny))
    for _ in range(32):
        mid = (lo + hi) / 2
        partial = _panel_logs(group, priors, prior.low_lim, scale, start, mid)
        below = partial < logs[selected] + log_fraction
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return prior.low_lim + scale * np.expm1((lo + hi) / 2)


def conditional_draws(fit, conditionals, size, median=False):
    """Draw excesses first, then offsets given those same excesses."""
    def quantiles():
        return np.full(size, .5) if median else np.random.random(size)

    result = {}
    for name, (group, panels) in conditionals.items():
        excess = np.zeros(size)
        if name is not None:
            excess = _excess_quantiles(group, fit.all_params, name, panels, quantiles())
            result[name] = excess
        for offset, (residual, variance) in group.items():
            if offset is None:
                continue
            prior = fit.all_params[offset]
            _, mean, std = offset_integral(residual, variance + excess[:, None]**2, prior)
            if isinstance(prior, _GaussianParam):
                values = mean if median else np.random.normal(mean, std)
            else:
                values = truncnorm.ppf(quantiles(), (prior.low_lim - mean)/std,
                                       (prior.high_lim - mean)/std, loc=mean, scale=std)
                values = np.clip(values, np.nextafter(prior.low_lim, prior.high_lim),
                                 np.nextafter(prior.high_lim, prior.low_lim))
            result[offset] = values
    return result


def reconstruct(rows, fit, ln_like, median=False):
    """Restore full parameter order, sharing forward calls for repeated rows."""
    unique, indices, counts = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(indices.ravel())
    result = np.empty((len(rows), len(fit.full_fit_info.fit_param_names)))
    start = 0
    for row, count in zip(unique, counts):
        groups = ln_like(row, return_conditionals=True)
        if not isinstance(groups, dict):
            raise ValueError("Cannot reconstruct nuisance parameters at an invalid sample")
        # Bound temporary arrays even for a dominant repeated sample.
        for chunk in range(0, count, 64):
            size = min(64, count - chunk)
            values = dict(zip(fit.fit_param_names, row))
            values.update(conditional_draws(fit, groups, size, median))
            for j, name in enumerate(fit.full_fit_info.fit_param_names):
                result[order[start:start+size], j] = values[name]
            start += size
    return result
