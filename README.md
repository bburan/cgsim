# cgsim

Modular auditory-model framework for predicting psychophysical thresholds
(FM, AM and spectrotemporal-modulation detection; speech in noise later) under
sensorineural hearing loss and central gain (CG).

## Pipeline

```
task (stimulus, token) -> periphery -> deafferentation -> central -> features -> observer -> paradigm -> threshold
                          AN rate per   synapse counts +   CN/IC/...   FeatureSpec   DV per     go/no-go,
                          SR class      Poisson noise      + CG + noise              trial      n-AFC
```

Each stage is swappable by name through `cgsim.registry`:

| Stage | Registry | Built-in names |
|:--|:--|:--|
| Periphery | `PERIPHERY` | `verhulst2018` (working), `connear`, `bruce2018` (planned) |
| Central | `CENTRAL` | `sfie`, `carney_ic`, `dau1997`, `casp`, `chi_ru_shamma` (working; validated with `scripts/validate_central.py`) |
| Observer | `OBSERVER` | `template`, `linear` (working) |
| Task | `TASK` | `fm`, `am`, `stm` (working); speech in noise deferred (`stimuli/speech.py` placeholder, unregistered) |

Experiments are YAML files that name a backend per stage plus the grid of
hearing profiles, synaptogram profiles, CG settings and parameter sweeps (see
`cgsim.config` for the schema).

## Data contract (`cgsim.data`)

- **AN response**: dims `(fiber, cf, time)`, fiber = LSR/MSR/HSR, rate of one
  fibre per class (spikes/s), CF ascending, `attrs['fs']`.
- **Population**: `sum_k n_k(cf) * rate_k` over surviving synapses, dims
  `(cf, time)` or `(trial, cf, time)`.
- **Central output**: `(..., cf, time)` plus labelled backend feature axes.

Synapse counts are applied after the periphery, so one cochlear run serves
every synaptogram profile. AN runs are cached on disk
(`cgsim.periphery.cache`), keyed by backend + config + stimulus hash + hearing
profile; synapse-weighted populations are keyed additionally by the
synaptogram profile. All CFs are stored.

## Listener profiles (`cgsim.profiles`)

- `HearingProfile`: audiogram (dB HL). The Verhulst backend maps it to a pole
  function with `deafferentation_model.poles`.
- `SynaptogramProfile`: synapses per IHC by SR class and CF, built on
  `deafferentation_model.synaptogram` (Verhulst 13/3/3 reference, the
  age-dependent temporal-bone parabola, or explicit theta), with uniform or
  low-SR-first loss.

## Central gain and internal noise (`cgsim.gain`, `cgsim.central.base`)

CG modes: `none`, `fixed` (multiplier per stage), `homeostatic` (restores the
NH mean driven or spontaneous output, per CF or globally, capped). Internal
noise: Poisson AN spike-count noise (`noise.fano`) upstream of all gain, and
optional Gaussian `post_noise` after any central stage, downstream of its
gain. A pure gain on a linear, noiseless stage cannot change an ideal
observer's threshold. CG effects therefore depend on where the noise sits,
and on rectification (`sfie(rectify=True)`).

## Features, observers and paradigms (`cgsim.observer`, `cgsim.psychometrics`)

- **Features** (`features:` in a config; `type` selects the extractor):
  `binned` (default, `FeatureSpec`: CF x time bins), `modspec`
  (`ModulationSpectrumFeatures`: response amplitude at the modulation
  rate(s) per CF; insensitive to modulator phase) and `finestructure`
  (`FineStructureFeatures`: AN phase locking near the carrier, read out as
  binned instantaneous frequency, its SD, or its modulation amplitude at the
  FM rate).
- **Observers**: `template` (DV = projection on mean target - mean
  reference; `normalization` = `diagonal` (default), `shrinkage`
  (Ledoit-Wolf towards the diagonal covariance, solved in trial space for
  many features; recommended for correlated features) or `none`) and `linear` (scikit-learn shrinkage LDA or L2 logistic
  regression with cross-validated hyperparameters; DV = `decision_function`).
  Always test on trials not used for training: training-set d' is inflated
  many-fold with many features. `crossfit_dvs` gives out-of-fold DVs when
  trials are expensive. Keep features few relative to training trials (pool
  CFs/time bins): with 1000 features even 1000 training trials per class
  reach only ~80% of the ideal d' (synthetic test).
- **Psychometric fits** default to the SDT family (d' a power of the
  stimulus amplitude, mapped through each paradigm's link), which recovered
  synthetic thresholds within 0.2 dB (mean error) for every paradigm;
  logistic and Weibull fits are available but biased the 3-AFC threshold by
  up to about 1 dB there.
- **Paradigms**: go/no-go (hit/FA, d' from ROC area, Gaussian fit or rates,
  criterion c; threshold at d' = 1 or at a hit rate with the criterion fixed
  by an FA rate) and n-AFC (max-DV rule; exact expected Pc or sampled
  trials; analytic Pc(d')). `run_detection` fits logistic or Weibull
  psychometric functions by maximum likelihood and returns tidy performance
  and threshold tables, with bootstrap CIs and `above_range`/`below_range`
  flags when performance never crosses the criterion.
- Validation on synthetic data: `scripts/validate_observer.py`.

## Known model limits (measured)

- **Maximum OHC loss in the Verhulst pole model** is about 18.5 dB at
  250 Hz, 25.5 dB at 1 kHz, 31.2 dB at 4 kHz and 32.5 dB at 8 kHz
  (`cgsim.periphery.verhulst2018.max_ohc_loss`). Audiograms beyond this
  saturate the pole (`ohc_shortfall`; a warning is raised and
  `attrs['ohc_shortfall_max_db']` is set).
- **The default SFIE IC** (Tex 0.5 ms, Tin 2 ms) is tuned to roughly
  80-100 Hz modulation and attenuates 4 Hz envelopes. Use a low-BMF IC bank
  or read out the CN for slow-modulation tasks.
- **Run time** (fast cochlea, 1000 CFs, 100 kHz): roughly 60 ms of compute per
  ms of stimulus for the cochlea, plus about 40 ms per ms for the IHC/AN
  stages (Python time loops).
- **Memory**: BM velocity is float64 `(n_samples, 1000)`, about 0.8 GB per
  second of stimulus at 100 kHz.
- **The canonical cochlea** (`implementation='canonical'`) needs the compiled
  `cochlea_utils` library from `src/Verhulstetal2018Model`. It is not built on
  this machine, which has no C compiler.

## Install

For a full setup (conda environment, C++ Build Tools, building dpgram-nn and
the canonical Verhulst library, environment variables, verification), see
`../../SETUP_WORKSTATION.md` and `environment.yml`. The notes below are the
minimal editable install. Without a compiler, Python must match a prebuilt
`dpgram_nn` extension (the old machine had `cp314`).

```
pip install -e src/cgsim            # this package
# local repos (pure Python except dpgram-nn's prebuilt .pyd):
pip install -e src/psiaudio --no-deps
pip install -e src/deafferentation-model --no-deps
# dpgram-nn: needs a C compiler to install; otherwise add src/dpgram-nn/src to a .pth file
```

Age-based synaptograms need `DEAFFERENTATION_BASE_PATH` pointing at the
folder that holds `fits/cadaver/wu_synaptogram_priors_age.nc`.

## Tests

```
pytest -q            # includes one slow cochlear run (~10 s)
pytest -q -m "not slow"
```
