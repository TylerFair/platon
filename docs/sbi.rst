Single-planet simulation-based inference
=========================================

``run_sbi`` takes the same bins, depths, uncertainties, throughputs and
FitInfo as ``run_nautilus``. It simulates spectra with PLATON, trains a
conditional normalizing flow to propose parameters given the observed
spectrum, and scores independent proposal draws with the exact PLATON
likelihood (importance sampling). The posterior and the evidence therefore
come from the same likelihood as Nautilus; the flow only decides where to
look. Install ``platon[sbi]`` and use a GPU with ``batch_size``.

Two tutorials make their own synthetic JWST spectra with PLATON and need no
external data. ``examples/sbi_single_planet.ipynb`` retrieves a 65-bin
NIRISS SOSS + NIRSpec G395H spectrum of a hot Saturn with six atmospheric
parameters and an integrated instrument offset and error excess.
``examples/sbi_free_two_point.ipynb`` retrieves a 70-bin PRISM-like spectrum
with a two-point temperature profile per limb, free volume mixing ratios
shared by both limbs (H\ :sub:`2`-He filler) and H\ :sup:`-` absorption off.

.. code-block:: python

    from platon.sbi import Budget, Criteria, DiagnosticsError

    try:
        result = retriever.run_sbi(
            bins, depths, errors, None, None, None, fit_info,
            seed=19, budget=Budget(), batch_size=256,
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

Each pilot round spends at most ``simulations`` forward trials (16384 by
default), trains for at most ``steps`` updates (20000), then checks two
independent streams of ``pilot_draws`` trials each (4096). There are at
most ``rounds`` rounds (4), and the final streams have ``draws`` trials each
(32768). Invalid atmospheres consume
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

The round limit bounds adaptation. Given a usable proposal,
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

Budget, flow size and run time
------------------------------

The default flow has 8 coupling layers of 10-bin rational-quadratic splines
with 256-unit networks, conditioned on a 64-dimensional summary of the
spectrum from a 256-unit embedding network; pass ``architecture`` to change
it. Budgets at or below the defaults pass on both tutorials, measured on one
Quadro RTX 6000 with ``batch_size=256``:

=========================  =====  ===========  ==========  =======  =================
Tutorial                   Dim.   Rounds used  ESS         log Z    Wall (s) sim/train/IS
=========================  =====  ===========  ==========  =======  =================
single planet (65 bins)    6+2    3 of 3       2676, 3096  473.65   65 / 281 / 75
free two-limb (70 bins)    9      2 of 4       1821, 1299  533.95   71 / 196 / 178
=========================  =====  ===========  ==========  =======  =================

ESS is per final stream (8192 draws in the single-planet notebook, 32768 in
the free one). The single-planet example uses 8192 final draws and at most
three rounds; the free example uses the defaults. The single-planet example
passed in every GPU run. The free example is marginal: it passed in 4 of 5
GPU runs at these settings and in 1 of 2 with 65536 final draws; the
failures had one stream with ESS 870-902, just under 1000. GPU training is
not bitwise reproducible, so the same seed can pass or fail. Its weights have
Pareto k of 0.4-0.65, so more final draws raise the ESS less than in
proportion. With 4096 simulations per round (the previous default) neither example
passed. First-round flows trained on prior simulations alone gave ESS of a
few per thousand draws; each round of simulations from the current proposal
helped more than more simulations in the first round.

Cold-start benchmark on a JWST planet
-------------------------------------

The target is the HAT-P-18 b two-limb population retrieval (``2d_notls``):
358 NIRISS/NIRSpec transit depths from 0.6 to 5.0 µm and 358 limb timing
offsets, two Guillot limbs with clouds and hazes, equilibrium chemistry
with free SO\ :sub:`2` and quenching, 18 sampled parameters, and one transit
offset, two timing offsets and four error excesses integrated
(``marginalize_nuisance=True``). The opacity list and the ``clip_v1``
deep-temperature rule match the archived Nautilus fiducial; PLATON reproduces
its stored log likelihoods to 2e-4. ``run_sbi`` started from scratch (no
pretrained flow) on one Quadro RTX 6000 with ``batch_size=256``.

==========================  ===========  ==========  =================  ============  ==========  ===========
Run                         Likelihood   Wall (s)    Final ESS          Pareto k      log Z       Result
                            calls        sim/train/  (per stream)
                                         IS
==========================  ===========  ==========  =================  ============  ==========  ===========
Nautilus fiducial           908,800      12,960      10,003 (pooled)    0.59          1066.26     reference
(5000 live points)                       (archived)
SBI, 60k sims x 3 rounds,   135k sims +  1541:       6, 3 of 32768      2.65, 2.69    1063.45,    failed
32768 final draws           90k IS       477/324/                                     1063.91
                                         716
SBI, 50k sims x 4 rounds,   155k sims +  2563:       16, 14 of 65536    2.17, 2.11    1061.46,    failed
65536 final draws           197k IS      535/448/                                     1061.43
                                         1555
==========================  ===========  ==========  =================  ============  ==========  ===========

"Sims" counts valid simulated spectra (invalid prior draws are cheap); "IS"
counts likelihood evaluations in the pilot and final checks. In the second
run the two final streams agree on log Z to 0.03 but both are 4.8 below
Nautilus: replicate agreement alone is not evidence of a correct answer,
which is why ESS and Pareto k must pass too.

**SBI did not pass, and its evidence is wrong by several nats.** The flow
trained on these simulations is not overconfident: compared with the
Nautilus posterior its marginals are 1 to 3 times wider, but shifted by 1 to
2 standard deviations in many parameters at once (both limb temperatures,
metallicity, haze strength, quench pressure), so in 18 dimensions almost no
proposal draw lands in the posterior. More rounds and more simulations
improved the validation loss but not the importance weights. The production
SBI pilot that does pass on this planet starts from a network pretrained on
millions of population simulations and adapts the proposal with importance
weights before freezing it. Until an adaptation of this kind is part of
``run_sbi`` and validated, use Nautilus for full JWST retrievals and treat
``run_sbi`` as validated only at the scale of the tutorials. The diagnostics
did their job: every failed attempt raised ``DiagnosticsError`` rather than
returning a posterior.
