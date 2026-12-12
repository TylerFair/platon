Single-planet simulation-based inference
=========================================

Install ``platon[sbi]`` and prepare the same bins, depths, uncertainties,
throughputs and FitInfo as for Nautilus. Start with
``examples/sbi_single_planet.ipynb``. The three synthetic bins demonstrate
the interface with a small budget and deliberately relaxed checks.
``examples/sbi_free_two_point.ipynb`` retrieves a synthetic two-limb spectrum
with shared free volume mixing ratios (H\ :sub:`2`-He filler), a two-point
profile per limb and H\ :sup:`-` absorption off.

.. code-block:: python

    from platon.sbi import Budget, Criteria, DiagnosticsError

    try:
        result = retriever.run_sbi(
            bins, depths, errors, None, None, None, fit_info,
            seed=19, budget=Budget(rounds=2, draws=16384),
            criteria=Criteria(), checkpoint="proposal.eqx")
        report = result.is_diagnostics
    except DiagnosticsError as exc:
        report = exc.is_diagnostics

    for attempt in report["attempts"]:
        print(attempt["stage"], attempt["passed"], attempt.get("error"))
        for stream in attempt.get("streams", []):
            print(stream["diagnostics"])
        print(attempt.get("comparisons"))

Budget and target
-----------------

Each pilot round spends at most ``simulations`` forward trials (4096 by
default), trains for ``steps`` updates (1000), then checks two independent
streams of ``pilot_draws`` trials each (2048). Invalid atmospheres consume
simulation trials. A first pass ends adaptation. Otherwise the next round
simulates from the current proposal and fine-tunes the same flow on all
valid simulations so far, so that the prior draws of the first round keep
the proposal from narrowing round by round. The flow is a proposal. Its
unweighted samples need not follow the posterior. A pilot check scales the
final thresholds to its size so that a pilot pass predicts a final pass:
the ESS floor by ``pilot_draws / draws`` and the agreement tolerances by
``sqrt(draws / pilot_draws)`` (``report["pilot_criteria"]``). Only the
final check decides the result.
Each training step uses a batch of 128 simulations. A tenth of each round's
valid simulations is held out for validation and keeps that role in later
rounds. The validation loss is computed before the first update and after
every pass over the training rows. Training stops after ``patience`` passes
(20) without improvement, or after ``steps`` updates, and returns the model
with the lowest validation loss. ``steps`` is therefore a cap, not a setting
to balance against ``simulations``: a flow trained for many passes over a few
hundred simulations becomes overconfident and can be a worse proposal than
the prior, and early stopping prevents that. A fine-tuning round that only
makes the validation loss worse returns the previous flow unchanged.
``attempt["training"]`` records the steps taken, the best step, the
training and validation losses and the validation history.
The optional checkpoint holds the best-validation flow, the final update and
the architecture. Load them with ``platon.sbi.training.load(path)`` and
``load(path, "last")``. It excludes observations, optimizer state, frozen
mixture and diagnostics.

The default of two rounds bounds adaptation. Given a usable proposal,
a separate final check runs once, even if the smaller pilot checks failed.
The final streams each contain exactly ``draws`` trials, including zero
weights. ``replicates`` defaults to two and must be at least two. No final
trial enters training or selection. The same frozen histogram and flow
serve all replicates in a check. The mixture uses 10% independent
histogram draws with positive bin probabilities. The remaining draws
use standard and inflated Gaussian components in probit coordinates of
the flow base. Probit draws outside the fixed box count as zero weights.
Raw log weights equal log likelihood minus log proposal density in
prior-cube coordinates. The prior transform already accounts for the prior.
Keep the report to retain seeds and raw weights from every attempt.
``report["simulation_trials"]`` and ``report["is_calls"]`` count the
simulation trials and scored importance draws across all attempts.

IS diagnostics
--------------

Each stream reports raw Kish ESS, Pareto k, maximum normalized weight,
log evidence, evaluation counts and regional masses. The default regions
compare each coordinate to the physical value at the centre of the prior
cube. Supply a mapping such as ``regions={"hot": lambda x: x[:, 0] > 1200}``
if the first sampled parameter is temperature in kelvin. Each function takes
a matrix in the reduced physical order given by ``report["names"]`` and
returns one boolean per row. Specify regions before examining results.

Defaults require ESS at least 1000 and k at most 0.7 in every stream.
Every pair must agree within 0.15 nat in log evidence, 0.05 in regional
mass and 0.08 in each weighted marginal CDF (maximum absolute difference).
These configurable tolerances are engineering choices. Replicates can all
miss the same narrow mode. Check sensitive results against an independent
retrieval. Do not keep rerunning until diagnostics pass.

Only agreeing final streams yield an SBI posterior. The pooled estimate
uses all raw weights normalized together. Standard corner, spectrum and
temperature plots accept the result. ``samples`` and ``logp`` use the sampled
parameters. With ``marginalize_nuisance=True``, integrated nuisance variables
are drawn from their priors in simulation and reconstructed conditionally
in ``equal_samples``. When integration is active, ``sampled_fit_info`` records
the reduced order and ``best_fit_nuisance`` labels successive conditional
medians at the best marginal sample. These do not give a joint MAP.
The default is no integration. ``batch_size`` opts into mapped transit
forward calls for simulation and scoring (they give the same spectra as the
scalar calls). Reconstruction uses scalar forward calls.
``report["seconds"]`` splits the wall time into simulation, training and
importance sampling (each attempt also has its own ``seconds``), and
``report["batch_counts"]`` and ``report["simulation_counts"]`` count mapped
and scalar rows.

Fallback
--------

Without ``fallback_calls``, a failed final check raises ``DiagnosticsError``.
Setting a positive integer explicitly funds a fresh scalar Nautilus run
with the same target, original prior transform and independent seed. It
never starts from flow draws or the SBI simulations. Live points, networks
and ``n_eff`` match the ``run_nautilus`` defaults (5000, 16, 5000). It
requires at least two sampled dimensions. The budget covers Nautilus
likelihood evaluations, excluding final spectra and reconstruction.
A converged fallback returns a Nautilus result carrying the SBI report.
Exhaustion raises ``DiagnosticsError`` with the failed attempts and call count.
