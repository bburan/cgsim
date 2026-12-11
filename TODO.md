# TODO

## Deferred changes

Changes we have decided to make but are holding until the next rerun, so that
current results stay comparable while analyses are prepared for presentation.

All WIN items below go into one rerun: the level and junction changes alter every WIN
cache key, and the decoder and quiet changes alter every result.

### WIN presentation level: babble at 86 dB SPL, not 80

*Noted 2026-12-09. Status: deferred to the next WIN rerun.*

**Problem.** The data we are replicating used babble at 66 dB HL, which is
86 dB SPL. The model presents babble at 80 dB SPL (`WordsInNoise(level=80.0)`
in `src/cgsim/stimuli/win.py`, and `--level` / `CGSIM_WIN_LEVEL`, default 80, in
`analysis/win_paper.py`). The docstring's claim that 80 dB SPL is "as in
Wilson's protocol" is wrong for our target data.

**Change.**
- Babble at 86 dB SPL, so the words run from a nominal 110 dB SPL (24 dB SNR)
  down to 86 dB SPL (0 dB SNR), on the disc's own SNR scale.
- Quiet word at its 0-dB-SNR level, 86 dB SPL nominal (`quiet_level`
  follows `level`; check it does).
- NH and D/HH at the same SPL, as now.
- Fix the docstrings and the protocol notes, and record the HL-to-SPL
  conversion and its source.

**Knock-on effects to handle in the rerun.**
- Every WIN stimulus, periphery and IC key changes, so all WIN caches and
  results must be rebuilt for NH and D/HH.
- Refit ν to the NH 4.7-dB target at the new level.
- Re-derive the output-stage K, which is 2 × the NH 99th-percentile IC rate
  over WIN stimuli at S 1.4 (currently BE 227.5, BS 216.7 from 80 dB SPL), or
  decide to keep it fixed and say so.
- Check that BEZ2018 is well behaved at word peaks up to about 110 dB SPL
  (clipping, saturation).
- Update the figures and slides that say "babble 80 dB SPL": fig01, fig02, the
  CHAIR figure and the deck.
- The D/HH results at 80 dB SPL are probably the ones most changed by the
  level, because audibility for the Mehraei audiogram improves at 86 dB SPL.

**Not affected.** The 4 kHz AM / FM / tone-in-noise tasks set their own levels.

### WIN babble: silent gap at the list 1 / list 2 junction

*Found 2026-12-09. Status: deferred (revisit after the presentation).*

**Problem.** The babble masker draws every token at random from one pool, list 1
babble followed by list 2 babble (`WinBabble.pool` in
`src/cgsim/stimuli/win.py`), about 281.6 s at 44.1 kHz. The junction is
at 140.8 s. There is no step in the waveform, but the end of list 1 and the
start of list 2 are nearly silent:

- about 30 ms at -55 dB re pool RMS (about 140.78 to 140.81 s);
- then about 100 ms that is 4 to 7 dB below the babble RMS while list 2's babble
  builds up.

A token that crosses the junction therefore has a brief masker gap: an abrupt
offset, near silence, then an onset.

**Affected stimuli.** 9 of the 2,450 babble tokens (70 words x 7 SNRs x 5 tokens).
The gap falls inside the 0.715-s word window (0.25 to 0.965 s) in 5 of them:

| Word | SNR (dB) | Token | Gap at (s re token start) | In word window |
|---|---|---|---|---|
| PAIN | 4 | 0 | 0.374 | yes |
| YOUTH | 20 | 1 | 0.803 | yes |
| LIFE | 16 | 2 | 0.531 | yes |
| SOUR | 8 | 4 | 0.955 | yes |
| DOLL | 0 | 1 | 0.339 | yes |
| RED | 0 | 3 | 0.081 | no (babble lead) |
| HALF | 24 | 2 | 0.139 | no |
| NICE | 8 | 0 | 0.241 | no |
| CALM | 8 | 2 | 0.080 | no |

**Expected impact.** Small. The gap gives the model a brief look at the word
without babble in 5 of 2,450 masked stimuli (0.2%), so those test trials may be
slightly easier. The effect on WIN 50% points should be well below run-to-run
variation, but this has not been measured.

**Checked and clean.**
- Within-list babble: words are removed by subtracting the scaled monitor
  channel, not by splicing, so there are no joins within a list.
- Token edges: 10-ms cos^2 ramps, which fall in the lead and tail outside the
  word window.
- Word onset: 5-ms ramp where the word is cut from the carrier phrase.
- Word offset: the last sample is at most 1.8% of the word's RMS.
- Resampling: each cut carries a 256-sample margin at both ends that is
  trimmed off.

**Fix (pick one).**
1. Remove the near-silent stretch, plus about 0.15 s of the low-level build-up
   on both sides, when building the pool.
2. Draw tokens from each list separately, or exclude start points within one
   token length of the junction.

**Cost of fixing.** The babble token definition changes, so the masker config,
and with it every WIN stimulus and periphery key, changes. The WIN periphery
and IC caches must be rebuilt for NH and D/HH (about a day of compute), and
every WIN result rerun: S x g grid, fine S, ν fits and noise placements.

**Plan.** Fold the fix into the next rerun that changes the stimuli for another
reason. Until then, add one line to the methods noting the gap and that 5 of
2,450 stimuli are affected.

**Not affected.** The 4 kHz AM / FM / tone-in-noise tasks (`gonogo4k.py`) use
psiaudio noise, not WIN babble.

### Drop quiet from the WIN pipeline

*Decided 2026-12-09.* Quiet is not part of WIN (the 50% point uses the 7 SNRs only)
and was dropped from all slides. `win_paper.py` still computes, trains and saves the
quiet classifier; nothing reports it. In the rerun, remove the quiet stimuli,
classifier and `acc[0]` entry (the result format changes, so update `lab_figures.py`
`sk()` and anything else that indexes `acc`). Keep quiet stimuli only where they
illustrate the input (fig04, CHAIR figure, stage figure, explorer), which do not need
classifier results.

### Switch to the Poisson maximum-likelihood decoder

*Proposed 2026-12-09, not yet confirmed by the user.* If adopted, do it in this rerun, which already refits ν, K and the noise
levels, rather than separately (that would mean refitting twice). Code exists
(`--clf=poisson`); see "WIN decoder and template training" under Ideas for the check.

## Ideas (not scheduled)

Possible simplifications or alternatives worth considering. They are not part of
the next rerun unless we decide otherwise.

### Constant output-neuron count across CF

*Noted 2026-12-09.*

The output stage draws Poisson counts from N = ν × (inner hair cells per channel)
neurons (`CGSIM_WIN_N_UNIT=ihc`, Greenwood map). With 50 log-spaced CFs the hair
cell count runs from 29 (125 Hz) to 60 (8 kHz), median 54. It is nearly flat
above about 700 Hz (51-60, 35 of 50 channels within ±15% of the median); only the
lowest CFs get fewer. Because Poisson noise relative to the signal goes as 1/√N,
that is at most a factor of about 1.4 in output noise, and only in the bottom
channels.

Idea: use one N for every channel (`--n-unit channel`, N = ν × 54 to match the
current value at about 1 kHz). That is simpler to explain. It probably changes
WIN results little, but this is untested. It would need a ν refit and a rerun.

### One output neuron per IC unit, with the maximum rate fitted instead of ν

*Noted 2026-12-09. Builds on the constant-N idea above.*

Use one Poisson output neuron per IC unit (per CF × BMF × cell type) and fit the
maximum output rate R_MAX to the NH WIN 50% point (4.7 dB SNR) instead of fitting ν.
Since R_MAX enters only as R_MAX × N, this is a reparameterisation of the current
model, but every number has a physiological reading. It would replace "0.0068
neurons per inner hair cell" (N = 0.2-0.41 per unit, i.e. fractional neurons).

- **Expected value:** about 72 spikes/s (0.36 × 200 at the median channel), within
  the range of sustained IC rates. Check this against the literature before
  presenting it.
- **Source for the maximum rate (to do):** the current R_MAX = 200 spikes/s
  (`analysis/win_paper.py:96`) is an unsourced round number. It has no effect now,
  because only R_MAX × N matters and ν absorbs it, but in this version it becomes
  the fitted parameter. Papers the user has suggest maximum driven IC rates of
  about 150 spikes/s or less; another puts it at about 105 spikes/s. Add the
  citations, and separate BE and BS if the literature does. A fitted value of
  about 72 spikes/s sits below both. If it is well below typical IC maxima, say
  so: the decision stage then gets less than one IC neuron's worth of spikes per
  unit, which supports reading the output noise as lumped central noise.
- **N = 1 alone, with R_MAX at 200, is not enough.** That is about 2.8× the current
  spike count, so NH would score better than the target. NH 50% point: 4.6 dB at
  ν 0.0068, 1.65 dB with no output noise. A free parameter still has to be fitted.
- **Removes the CF dependence** (the `--n-unit channel` option), so it needs a
  refit.
- **K is unchanged.** Lowering R_MAX lowers the ceiling of the tanh curve, not
  where it bends, so g still trades Poisson noise against saturation as now.
- **Wording for slides:** "each IC unit drives one output neuron, maximum rate
  about 70 spikes/s, fitted to the NH 4.7-dB point".

### Physiologically anchored output ceiling (K = R_MAX ≈ 150 spikes/s)

*Noted 2026-12-09. Related to the two entries above.*

**Where saturation comes from now.** The Carney model saturates with sound level
(BEZ2018 AN rates level off and the rectified-linear CN/IC inherit that ceiling:
NH IC p99 ≈ 110 spikes/s), but not with central gain. g multiplies the IC output
after the model (g × IC), and the IC is linear above threshold, so without our
tanh stage every rate grows with g. Putting g inside the model as the IC's A would
not change this. **The result that gain helps only up to about g 1.5-2 comes from
our assumed tanh ceiling and the K rule (2 × NH p99), not from Carney's model.** Say
this plainly when presenting it, and run a K sensitivity check (`--sat-scale`) for
the carney2015 pipeline. As far as we know it hasn't been run.

**Idea.** Anchor the ceiling to the maximum driven rate of IC neurons instead of the
p99 rule:

  λ = R_MAX · tanh(g · IC / R_MAX), with R_MAX ≈ 150 spikes/s (the user's papers:
  about 150 spikes/s or less; about 105 in another; add the citations).

With K = R_MAX the stage has slope exactly 1 at low rates when g = 1 (the IC rate
passes through) and caps at the measured maximum, so neither constant is fitted.
The current stage is only near-identity by coincidence (slope 200/227.5 ≈ 0.88).

**Three-way constraint.** A physiological ceiling, a whole number of output neurons
(N = 1) and the NH 4.7-dB target cannot all hold. With the ceiling fixed, the noise
still has to be fitted, and the neuron count comes out around 0.5 per unit,
fractional again. To keep all three, add another noise source, e.g. noise at the
decision stage, which is itself a modelling claim to justify. This competes with
the "one neuron, fit R_MAX" entry above: that one fits the ceiling (about 72
spikes/s, below the physiological maxima), this one fixes it. Pick one framing.

### WIN decoder and template training

*Noted 2026-12-09. Options added to `analysis/win_paper.py`: `--clf=poisson` (Poisson
maximum likelihood on raw counts) and `--train=quiet|snr24` (templates from quiet or
from 24 dB only, tested at every condition). The defaults are unchanged.*

NH reference check (S 1.4, g 1, ν 0.0068; WIN 50% point):

| Templates | z-scored centroid | Poisson ML |
|---|---|---|
| Pooled SNRs (current) | 4.6 dB | 4.0 dB |
| 24 dB only | 13.0 dB | 12.6 dB |
| Quiet only | 25 dB (floor) | 25 dB (floor) |
| Pooled, ν = ∞ | 1.65 dB | 1.7 dB |

- **Quiet-trained collapse is template mismatch, not z-scoring.** Nearly all trials
  are answered TIME or PASS (61-67 of 70 words at 0%), the words whose broad, strong
  quiet responses absorb the babble's extra spikes best. Both decoders do it.
- **Idea: quiet templates plus a babble background.** With the Poisson decoder use
  λ_k = λ_k(quiet) + λ_babble(SNR), with λ_babble the mean response to babble alone.
  This models a listener who knows the clean words and the background, but has never
  heard these words in this babble. Needs babble-only IC responses (new periphery
  run).
- **Poisson ML as the main decoder.** It is the ideal observer for our output noise
  and has no training-set-dependent z-scoring. It gains 0.6 dB with pooled templates,
  so ν would need refitting. ν would then measure noise only, not noise plus decoder
  inefficiency.

### Fixed versus retrained decoder

*Noted 2026-12-09.*

Every S, g and hearing condition currently trains its own templates, as if the
listener fully re-learned the words after the change. The alternative is a fixed
decoder: train on NH at S 1.4, g 1, then test every other condition with those
templates. For a central-gain story this may matter more than which classifier is
used: a retrained decoder can absorb part of a gain change. Cheap with the current
cache, not implemented. Run both and report which one the conclusions depend on.

### DNN classifier: only as an upper bound

*Noted 2026-12-09, after Vasilkov, Liberman & Maison (2025), PLoS ONE 20(11):e0336299,
"Modeling the impact of cochlear nerve degeneration on speech recognition
performance".*

That paper (Zilany 2014 AN only, 25 NU-6 words in Gaussian noise, dense networks)
found a wide, shallow network "largely insensitive to fiber loss" and a deep, narrow
one that showed aging-like declines. They chose the latter and conclude "decoder
design strongly governs sensitivity to neural loss". It has no template or
ideal-observer comparison, and its training SNRs (11-30 dB) don't overlap the test
SNRs (-30 to +10 dB).

Do not use a DNN as the main WIN decoder:
- a flexible network can learn to undo a gain change (rescaling plus saturation), so
  S and g effects would depend on architecture and training choices;
- 5 babble tokens per word and SNR is far too few (the 20 draws add only Poisson
  noise), so it would overfit the babble cuts;
- ν would absorb training efficiency and lose its meaning as a noise level.

Possible use: an upper bound on the word information in the IC output, reported next
to the main results. That would need many more babble tokens and a train/test split
by token.

### Related: high-SR saturation at high levels

The same paper reports that high-SR fibers lose spectro-temporal fidelity above about
50 dB SPL while low- and medium-SR fibers keep it, and that "90 dB SPL likely pushes
high-SR fibers toward saturation". We keep only high-SR fibers (as Carney et al. 2015)
and plan to move the WIN babble to 86 dB SPL with words up to 110 dB SPL (see
Deferred changes). Cite it when stating the high-SR-only limitation. Consider
whether the 86 dB rerun should also test adding low- and medium-SR input to the CN.

### Chambers et al. (2016): decoder precedent and a bin-size test

*Noted 2026-12-09. Chambers AR, Resnik J, Yuan Y, Whitton JP, Edge AS, Liberman MC,
Polley DB (2016) Central gain restores auditory processing following near-complete
cochlear denervation. Neuron 89:867-879. Classifier details are in their
Supplemental Experimental Procedures (not yet read).*

Their decoder: each single-trial ensemble spike train (20 IC sites, drawn with
replacement over 50 repetitions) is assigned to the stimulus whose responses are at
the smallest Euclidean distance. That is nearest-template on binned PSTHs, with bins
of 1-100 ms. Tasks: sound level, chirp rate, 12 CVC tokens in quiet. The decoder is
built separately for control, 7 days and 30 days after ouabain (retrained per
condition). Confusion matrices split speech errors by vowel, place and VOT.

- **Methods precedent.** Our decoder is the same family. The main difference: we
  z-score each feature, they use raw counts (between our centroid and the Poisson
  decoder). Cite it when defending the classifier.
- **Fixed vs retrained decoder (see entry above).** Their "central gain restores
  processing" is shown with a decoder retrained after the plasticity. This is the
  reason to report fixed and retrained decoders together.
- **Bin-size sweep.** Their key finding: gain restores coarse codes (large bins,
  large ensembles) but not fine timing. Our WIN features use 50-ms bins only. Run
  `--seg` = 0.005, 0.01, 0.02, 0.05, 0.1 across S and g (NH and D/HH) to test whether
  the model reproduces "gain restores rate but not timing codes". Cheap from the
  cache (about 1.5 min per curve). The task differs (70 words in babble vs 12 tokens
  in quiet), so compare the bin-size pattern only, not absolute numbers.
- **Confusions.** Their speech analysis is where confusion matrices pay off (which
  phonetic feature fails). Not implemented for WIN at the user's request; this would
  be the reason to revisit.
