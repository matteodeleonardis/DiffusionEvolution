# pHMM baseline vs OU model — held-out last round

> **The OU numbers below are NOT the ones reported in the paper.** The random
> controls were redrawn for this run, so every OU p-value here comes from a
> different control sample than the published one. See
> "Comparability with the paper's run" at the end before quoting anything.

Reviewer request: compare the OU model against a simpler pHMM trained on the
early rounds, scoring the sequences of the last experimental round with that
round excluded from training.

**Both models are trained on the same rounds and score the same held-out
round.** Confirmed from the run logs: the OU models in `run0_lastout` read
`File 1/5` for DHFR (rounds 1–5, round 15 held out) and `File 1/1` for PSE1
(round 10, round 20 held out), matching the pHMM fits exactly.

The quantity compared is the same in both cases: a one-sided Mann-Whitney U
test of whether held-out experimental sequences score higher than the random
control. For the OU this is the `time 0` row of
`trajectory_reconstruction_pvalue_<control>.txt` (its static marginal
log-likelihood at the final time); for the pHMM it is
`<label>_phmm_trajectory_reconstruction_pvalue_<control>.txt`.

## Summary

| Dataset | Control | pHMM *p* | pHMM AUC | OU best *p* (at *d*) | OU median *p* over *d* | OU *d* with *p*<0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| DHFR (round 15 held out) | uniform | <1e-300 | **0.858** | 5.6e-55 (*d*=125) | 1.00 | 2/13 |
| DHFR | site_mut | <1e-300 | **0.853** | 2.9e-4 (*d*=10) | 1.00 | 1/13 |
| DHFR | profile | 0.979 | 0.494 | **0.043** (*d*=100) | 0.268 | 1/13 |
| PSE1 (round 20 held out) | uniform | <1e-300 | **1.000** | <1e-300 (all *d*) | <1e-300 | 13/13 |
| PSE1 | site_mut | <1e-300 | **1.000** | 1.00 | 1.00 | 0/13 |
| PSE1 | profile | 0.252 | 0.502 | 0.746 (*d*=100) | 0.832 | 0/13 |

*n* = 88,972 (DHFR) / 61,513 (PSE1) experimental sequences vs 10,000 random
per control. AUC is P(experimental scores above random), i.e. the
Mann-Whitney *U* normalised — 0.5 is chance. Reported *p* = 0.0 in the raw
files is numerical underflow of the normal approximation, written here as
<1e-300.

Effect sizes for the pHMM (median log-likelihood per site):

| Dataset | Control | median exp. | median random | Δ |
| --- | --- | --- | --- | --- |
| DHFR | uniform | −0.3564 | −0.5330 | +0.177 |
| DHFR | site_mut | −0.3564 | −0.5240 | +0.168 |
| DHFR | profile | −0.3564 | −0.3554 | −0.001 |
| PSE1 | uniform | −0.4833 | −1.2243 | +0.741 |
| PSE1 | site_mut | −0.4833 | −1.0848 | +0.602 |
| PSE1 | profile | −0.4833 | −0.4839 | +0.001 |

## Reading

**1. The profile control is the pHMM's own null.** AUC 0.494 and 0.502 is
chance to three decimals, and that is the expected result, not a failure: the
profile control is generated from the per-site frequencies of the rounds,
which is exactly what the profile model represents. It is a useful sanity
check that the equivalence argument is behaving as derived — a model that
*does* separate experimental sequences from the profile control is
demonstrating something beyond site-independent conservation.

**2. Against the uniform and site_mut controls the pHMM separates cleanly**,
AUC 0.85 on DHFR and 1.00 on PSE1. Site-independent conservation alone
accounts for a large part of what distinguishes real late-round sequences
from these controls.

**3. On this test the OU model does not outperform the pHMM.** On
PSE1/site_mut the pHMM reaches AUC 1.00 while the OU sits at *p*=1.00 for
every dimension. On DHFR the OU's only large result (uniform, *p*=5.6e-55 at
*d*=125) is two isolated dimensions, *d*=125 and *d*=150, with *p*=1.00 at
every other dimension including the neighbouring 100 and 175 — a pattern that
looks pathological rather than like signal, and worth checking before it is
quoted.

**4. The one place the OU shows something the pHMM structurally cannot** is
the profile control on DHFR: *p*=0.043 at *d*=100 against the pHMM's
chance-level 0.494. That is the meaningful direction — separating real
sequences from their own profile requires correlations the profile model has
no access to — but one dimension out of thirteen at *p*=0.043 does not
survive a multiple-comparison correction.

## Caveat on what this test measures

The `time 0` row is the OU model's **static marginal** likelihood at the final
time. It discards the dynamics entirely, which is what makes it comparable to
a time-independent profile model in the first place. The OU model's
distinctive content lives in the transition-based rows (`time 1`…`5` for DHFR,
`time 10` for PSE1), which use `transition_probability` over sampled ancestors
and which the pHMM cannot compute at all.

So the defensible framing for the rebuttal is not "our model beats the
baseline on held-out scoring" — on the one task where the two are directly
comparable, conservation alone does at least as well. It is that the profile
HMM is confined to that task, while the OU model's claimed contribution is the
dynamical reconstruction the baseline has no counterpart for.

## Comparability with the paper's run

The OU models are the same fitted parameters the paper used (`run0_lastout`,
untouched by this work). What changed is the **random control**: before this
work the controls were drawn from an unseeded RNG, which Julia seeds from
system entropy once per process, so every run of the original code produced a
different control set and therefore different p-values. The paper's numbers
are one such draw; this run is a different, now-reproducible draw (seed 1234,
cached in `data/random_samples/`).

DHFR, `time 0` row, paper (`results_paper/results/dhfr/run0_lastout/`) vs this
run:

| Control | identical | what moved |
| --- | --- | --- |
| uniform | 9/13 | only because they are saturated at exactly 1.0. Every unsaturated value differs: *d*=50 0.999875→0.99998, *d*=125 1.39e-55→5.62e-55, *d*=150 6.63e-28→9.92e-27 |
| site_mut | 10/13 | *d*=10 1.0→2.9e-4, *d*=25 1.0→0.231, *d*=50 1.0→0.475 |
| profile | **0/13** | paper 0.886–0.99998, this run 0.043–0.633 — the whole curve shifted |

PSE1 `uniform` is identical across runs, but only because every value sits at
the 0.0 floor, so it cannot show a difference. PSE1 `profile` and `site_mut`
had no preserved earlier copy to compare against.

**The profile shift is the one that matters.** All 13 dimensions moved
together and in the same direction, because all 13 share a single control
sample — they are not 13 independent tests. In AUC terms the profile result
moved from ≈0.493 to ≈0.503, about three standard errors. So the paper's
"no signal" (*p*≈0.89–0.99998) and this run's "borderline" (*p*≈0.04–0.63)
are two draws from a distribution the analysis never characterises, and
"1/13 dimensions below 0.05" is not a multiple-comparison count.

The fix is to draw several independent control replicates and report the
spread, or report AUC with a confidence interval, rather than a p-value from
one draw. The caching added in `data/random_samples/` makes a given draw
reproducible but does not by itself make the statistic stable.

**Not introduced by this work:** the *d*=125 / *d*=150 outliers in DHFR
uniform are present in the paper's own numbers (1.39e-55 and 6.63e-28),
isolated among *p*=1.0 at every other dimension. The pattern predates this
run, but it still warrants a look before being quoted.

## Known limitation of these numbers

For the OU model only *p*-values are available, not effect sizes: the
trajectory-reconstruction block writes `p_values_traj_zero` but not the
underlying per-sequence log-likelihoods. AUCs for the OU — far more
informative than *p*-values at *n*≈10^5, where everything is either 0 or 1 —
would need a few extra lines dumping `ll_prob_traj_zero_data` and
`ll_prob_traj_zero_random`, mirroring what the pHMM path already writes.
