"""Independent Gaussian depth errors and per-dataset nuisance parameters."""
import numpy as np
from scipy.special import log_ndtr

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
    variance = np.asarray(errors, float)**2 + params["error_excess"]**2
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
        labels = []
        for field, names in (("error_excesses", excesses), ("offsets", offsets)):
            default = "error_excess" if field == "error_excesses" and "error_excess" in names else None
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
