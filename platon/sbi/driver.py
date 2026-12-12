"""Bounded proposal adaptation followed by one independent evaluation."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.special import softmax

from .importance import Criteria, estimate
from .target import Target


class DiagnosticsError(RuntimeError):
    """A failed retrieval still carries every attempt and its raw weights."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.is_diagnostics = diagnostics


@dataclass(frozen=True)
class Budget:
    simulations: int = 16384
    steps: int = 20000
    rounds: int = 4
    pilot_draws: int = 4096
    draws: int = 32768
    replicates: int = 2
    posterior_samples: int = 2000
    patience: int = 20

    def __post_init__(self):
        if (any(type(x) is not int or x < 1 for x in vars(self).values())
                or min(self.pilot_draws, self.draws) < 32 or self.replicates < 2
                or min(self.simulations, self.posterior_samples) < 2):
            raise ValueError("Invalid SBI budget")


def _fallback(target, report, limit, seed):
    """Independent standard Nautilus run. No checkpoint, pool or flow state.

    Live points, networks and n_eff match the run_nautilus defaults.
    """
    from nautilus import Sampler

    # Nautilus checks its limit between batches. Use a divisor to avoid overrun.
    batch = max(i for i in range(1, 101) if limit % i == 0)
    sampler = Sampler(target.fit._from_unit_interval_array, target.scalar,
                      n_dim=target.dim, n_live=5000, n_networks=16, n_batch=batch,
                      seed=seed, resume=False)
    success = sampler.run(n_eff=5000, n_like_max=limit, discard_exploration=True)
    report["fallback"] = dict(seed=seed, limit=limit, calls=sampler.n_like, success=success)
    if not success:
        raise DiagnosticsError("Independent Nautilus budget exhausted", report)
    samples, lw, logl = map(np.asarray, sampler.posterior())
    return dict(samples=samples, weights=softmax(lw), logw=lw, logl=logl,
                logz=np.atleast_1d(sampler.log_z), n_eff=sampler.n_eff)


def run(retriever, data, fit_info, *, budget=None, criteria=None, seed=0, regions=None,
        architecture=None, checkpoint=None, fallback_calls=None, num_final_samples=100,
        **target_options):
    from .proposal import freeze
    from .training import holdout, observations, simulate, train

    start = perf_counter()
    budget = budget or Budget()
    criteria = criteria or Criteria()
    if num_final_samples < 2:
        raise ValueError("Use at least two final samples")
    target = Target(retriever, data, fit_info, **target_options)
    if fallback_calls is not None and (type(fallback_calls) is not int
                                       or fallback_calls < 1 or target.dim < 2):
        raise ValueError("Nautilus needs a positive call limit and at least two dimensions")
    if regions is None:
        midpoint = target.physical(np.full((1, target.dim), .5))[0]
        regions = {f"{name} > {midpoint[j]:.8g}": lambda x, j=j: x[:, j] > midpoint[j]
                   for j, name in enumerate(target.names)}
    arch = dict(cdim=64, ewidth=256, edepth=2, layers=8, K=10, width=256)
    arch.update(architecture or {})
    # A pilot check predicts the final one. Scale its ESS floor with the draw
    # count and its agreement tolerances with the Monte Carlo error.
    ratio = budget.pilot_draws/budget.draws
    pilot_criteria = replace(criteria, min_ess=criteria.min_ess*ratio,
                             logz_tol=criteria.logz_tol/ratio**.5,
                             mass_tol=criteria.mass_tol/ratio**.5,
                             cdf_tol=criteria.cdf_tol/ratio**.5)
    report = dict(seed=seed, budget=budget, criteria=criteria, pilot_criteria=pilot_criteria,
                  names=target.names, architecture=arch, attempts=[], fallback=None)
    # Allocate final, fallback and resampling streams before observing the pilot.
    pilot, final, independent, posterior = np.random.SeedSequence(seed).spawn(4)
    rng = np.random.default_rng(pilot)
    obs = observations(target)
    model = proposal = None
    result = None
    seconds = dict(simulate=0., train=0., importance=0.)

    def clock(attempt, stage, since):
        now = perf_counter()
        attempt.setdefault("seconds", {})[stage] = now - since
        seconds[stage] += now - since
        return now
    # Fine-tune on every simulation so far. Training only on draws from a
    # narrow proposal would narrow the next proposal further. Each simulation
    # keeps its training or validation role in every round.
    pool_u, pool_f, pool_h = [], [], []
    for i in range(budget.rounds):
        attempt = dict(stage="pilot", round=i+1, trials=budget.simulations)
        report["attempts"].append(attempt)
        t = perf_counter()
        try:
            u, f = simulate(target, rng, budget.simulations, proposal)
            t = clock(attempt, "simulate", t)
            attempt["valid"] = len(u)
            pool_u.append(u)
            pool_f.append(f)
            pool_h.append(holdout(rng, len(u)))
            u, f = np.concatenate(pool_u), np.concatenate(pool_f)
            attempt["training_rows"] = len(u)
            if len(u) < 2:
                attempt.update(passed=False, error="Too few valid simulations")
                continue
            model, attempt["training"] = train(
                u, f, rng, steps=budget.steps, model=model, architecture=arch,
                checkpoint=checkpoint, held_out=np.concatenate(pool_h),
                patience=budget.patience)
            t = clock(attempt, "train", t)
            proposal = freeze(model, obs, rng, budget.pilot_draws)
            attempt.update(estimate(target, proposal, seed=int(rng.integers(2**63)),
                                    n=budget.pilot_draws, replicates=budget.replicates,
                                    regions=regions, criteria=pilot_criteria))
            clock(attempt, "importance", t)
            if attempt["passed"]:
                break
        except FloatingPointError as exc:
            attempt.update(passed=False, error=str(exc))
            proposal = model = None  # restart training, keep valid simulations
    if proposal is not None:
        attempt = dict(stage="final")
        report["attempts"].append(attempt)
        t = perf_counter()
        try:
            attempt.update(estimate(target, proposal, seed=final.generate_state(4),
                                    n=budget.draws, replicates=budget.replicates,
                                    regions=regions, criteria=criteria))
            result = attempt["pooled"]
        except FloatingPointError as exc:
            attempt.update(passed=False, error=str(exc))
        clock(attempt, "importance", t)
    report["seconds"] = dict(seconds, total=perf_counter()-start)
    if target.batch is not None:
        report["batch_counts"] = dict(target.batch.counts)
        report["n_scalar_fallback"] = target.batch.n_fallback
        report["simulation_counts"] = dict(target.simulator.counts)
    report["simulation_trials"] = sum(a.get("trials", 0) for a in report["attempts"])
    report["is_calls"] = sum(stream["diagnostics"].get("evaluated", 0)
                             for item in report["attempts"] for stream in item.get("streams", []))
    kind = "sbi"
    if result is None:
        if fallback_calls is None:
            raise DiagnosticsError("IS diagnostics failed. Inspect is_diagnostics.", report)
        kind = "nautilus"
        t = perf_counter()
        try:
            result = _fallback(target, report, fallback_calls,
                               int(independent.generate_state(1)[0]))
        finally:
            report["seconds"]["fallback"] = perf_counter()-t
    else:
        result = dict(result, logz=np.atleast_1d(result["logz"]),
                      n_eff=1/np.sum(result["weights"]**2))
    rows = result["samples"]
    result.update(success=True, is_diagnostics=report,
                  logp=retriever._ln_probs(target.fit, rows, result["logl"]))
    resample = np.random.default_rng(posterior)
    equal = rows[resample.choice(len(rows), budget.posterior_samples, p=result["weights"])]
    return retriever._make_result(target.scalar, target.fit, data, kind, result, rows,
                                  result["logp"], equal, num_final_samples, rng=resample)
