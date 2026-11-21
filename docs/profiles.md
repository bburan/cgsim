# Listener profiles and how each periphery backend realises them

Named profiles live in `configs/profiles.yaml`. Load them with
`cgsim.profiles.load_profile_sets()`, or refer to them from experiment YAML by
name or set:

```yaml
hearing: [NH, flat20, {set: sloping}]        # names, sets and inline dicts can mix
synaptogram: [{set: standard}]
profiles_path: path/to/other_profiles.yaml    # optional; default configs/profiles.yaml
```

The full numeric tables below come from `scripts/tabulate_profiles.py`. Their
generated copy is [profile_tables.md](profile_tables.md).

## Hearing profiles

An audiogram is a threshold shift (dB HL relative to the model's own normal
hearing), interpolated in log frequency and held constant beyond the end
points (`HearingProfile.interp`).

| name | definition |
|:--|:--|
| NH | no loss |
| flat10 / flat20 / flat30 | flat loss, 250 Hz to 16 kHz |
| slope20 / slope30 / slope40 | 0 dB at and below 1 kHz, rising linearly in log frequency to 20/30/40 dB at 8 kHz, constant above |
| hf4k | mild noise-notch shape: 0 dB to 1 kHz, 10 at 2 kHz, 20 at 3 kHz, **30 at 4 kHz**, 20 at 6 kHz, 10 at 8 kHz |
| flat25 / flat35 / slope25 / slope35 | Verhulst-lab profiles behind CoNNear's hearing-impaired cochleae (target losses from `Verhulstetal2018Model/Poles.zip`); the Slope profiles keep rising above 8 kHz |

Sets: `standard` (NH, flat10-30, slope20-40, hf4k), `flat`, `sloping`,
`within_verhulst_limit` (NH, flat10, slope20, slope30, hf4k) and `connear`
(NH, flat25, flat35, slope25, slope35).

### Verhulst 2018: audiogram -> pole function

`deafferentation_model.poles.compute_poles_audiogram` converts the audiogram
into a pole function (1000 cochlear sections). An explicit pole function
overrides it: `params: {verhulst2018: {poles: file.csv}}`. OHC gain in this
model is bounded. The largest pole (0.302) removes at most:

| 250 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz | 6 kHz | 8 kHz |
|--:|--:|--:|--:|--:|--:|--:|
| 18.5 | 22.1 | 25.4 | 28.6 | 31.2 | 32.2 | 32.6 dB |

Losses above this saturate the pole; the extra loss is simply missing. The
table below gives the shortfall between 250 Hz and 8 kHz. Outside that range
the model's maximum loss falls to a few dB at both ends of the cochlea, so
nearly every profile saturates there. The backend warns, and sets
`attrs['ohc_shortfall_max_db']`, only for shortfalls inside 250 Hz to 8 kHz.

| profile | 250 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz | 6 kHz | 8 kHz | saturating CFs (Hz) |
|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| flat10, slope20, slope30, hf4k, slope25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| flat20 | 1.5 | 0 | 0 | 0 | 0 | 0 | 0 | 252-313 |
| flat30 | 11.5 | 7.9 | 4.6 | 1.4 | 0 | 0 | 0 | 252-2694 |
| slope40 | 0 | 0 | 0 | 0 | 0 | 2.3 | 7.4 | 5438-7993 |
| flat25 | 6.5 | 2.9 | 0 | 0 | 0 | 0 | 0 | 252-847 |
| flat35 | 16.5 | 12.9 | 9.6 | 6.4 | 3.8 | 2.8 | 2.4 | 252-7993 |
| slope35 | 0 | 0 | 0 | 0 | 0 | 0 | 2.5 | 7315-7993 |

Profiles that saturate carry `saturates_verhulst: true` in the YAML. A test
(`test_verhulst_saturation_flags_match_shortfall`) keeps the flags consistent
with the model. At the 4 kHz test frequency every `standard` profile is
reproduced exactly; flat30 and slope40 fall short only away from 4 kHz.

Check against the lab's own pole files: for Flat10, Flat25, Slope25 and
Slope35, `compute_poles_audiogram` reproduces the `StartingPoles.dat` files of
`Poles.zip` to within 0.006 (pole units) between 250 Hz and 8 kHz. Above
8 kHz the Slope files differ by up to 0.13, because
`HearingProfile.sloping` holds its loss constant above 8 kHz while the lab's
Slope profiles keep rising.

### CoNNear: audiogram -> cochlea network variant

CoNNear has no continuous OHC-loss parameter. It ships one NH cochlea network
and four hearing-impaired ones, trained on the Verhulst Flat25, Flat35,
Slope25 and Slope35 pole sets; the IHC and AN networks are shared. The
backend chooses the variant whose target audiogram is closest, measured as
the largest absolute difference between 250 Hz and 8 kHz, and fails if no
variant is within `tolerance_db` (default 3 dB). To force a variant, set
`params: {connear: {variant: Slope25}}`.

| profile | variant | mismatch (dB) |
|:--|:--|--:|
| NH | NH | 0 |
| flat25, flat35, slope25, slope35 | same name | 0 |
| `HearingProfile.sloping(25)` | Slope25 | 0.3 |
| flat10, flat20, flat30, slope20, slope30, slope40, hf4k | none (error) | 5-15 |

So CoNNear can run only the `connear` set (and NH). The standard flat and
sloping profiles have no CoNNear equivalent. Because the Verhulst model
saturates for Flat35 (and for Slope35 above 7.3 kHz), those networks learned
the saturated pole functions, not the nominal losses.

### Bruce 2018: audiogram -> COHC / CIHC

The audiogram maps to the OHC and IHC impairment factors with a port of
`fitaudiogram2.m` (BEZ2018a). The port uses the human threshold tables (Shera
tuning) shipped with the model, vendored as
`src/cgsim/periphery/data/bez2018a_thresholds.npz`. For each CF it takes the
nearest table CF (125 Hz to 10 kHz), picks the COHC whose threshold shift is
closest to the requested OHC share, and then picks the CIHC that brings the
total shift closest to the audiogram.

* `ohc_fraction` (backend parameter, or per profile in
  `params: {bruce2018: {ohc_fraction: ...}}`) sets the OHC share. BEZ's own
  default is 2/3. cgsim defaults to **1.0**, treating the audiogram as pure
  OHC loss to match the Verhulst and CoNNear backends. Any remainder goes to
  IHC loss automatically when OHC loss alone cannot reach the target.
* Explicit `params: {bruce2018: {cohc: ..., cihc: ...}}` bypasses the fit.
* The maximum OHC-only shift (COHC = 0) is 7.0 dB at 250 Hz, 19.0 at 500 Hz,
  38.5 at 1 kHz, 49.0 at 2 kHz, 52.5 at 4 kHz and 53.5 at 8 kHz. Above
  1 kHz this is far more than Verhulst allows. At 250-500 Hz it is less, so
  low-frequency loss in BEZ is mostly IHC loss even with
  `ohc_fraction = 1`. Example: flat10 gives COHC/CIHC = 0.00/0.70 at 250 Hz
  and 0.55/1.00 at 4 kHz.

Full COHC/CIHC tables for both OHC fractions are in
[profile_tables.md](profile_tables.md).

## Synaptogram profiles

Synaptograms give surviving synapses per IHC by SR class (LSR/MSR/HSR) and CF
(`SynaptogramProfile`). They are applied after the periphery for the
Verhulst and CoNNear backends (`cgsim.deafferentation.population_rate`), so one
cochlear run serves every synaptogram. Bruce 2018 is a spiking model with
`needs_synaptogram = True`: it simulates the surviving fibres themselves (see
below), so its runs are cached per synaptogram.

| name | definition | LSR/MSR/HSR at 4 kHz (total) |
|:--|:--|:--|
| intact | Verhulst reference, 3/3/13 per IHC at every CF | 3/3/13 (19) |
| uniform25 / 50 / 75 | same fraction lost from every class | 2.25/2.25/9.75 (14.25); 1.5/1.5/6.5 (9.5); 0.75/0.75/3.25 (4.75) |
| lowsr25 | 25% lost, LSR first, then MSR, then HSR | 0/1.25/13 (14.25) |
| lowsr50 | 50% lost, low-SR first | 0/0/9.5 (9.5) |
| hf_graded | uniform loss: 0% at and below 1 kHz, 25% at 2 kHz, 50% at 4 kHz, 60% at and above 8 kHz | 1.5/1.5/6.5 (9.5); 19 at 1 kHz, 7.6 at 8 kHz |
| age25 / age50 / age70 | mean temporal-bone synaptogram at that age (Wu et al. data, parabola fit in `deafferentation_model`), default SR split 12/15/73% | needs priors file |

Note that a low-SR-first loss of 6/19 (31.6%) removes exactly all LSR and MSR
fibres.

**Age-based profiles** need `DEAFFERENTATION_BASE_PATH` pointing at the folder
that contains `fits/cadaver/wu_synaptogram_priors_age.nc`. That file is not on
this machine: the default path, `C:\Users\bburan\projects\OHSU\deafferentation`,
does not exist and the variable is unset. The profiles still load, are listed
in the `age` set, and are validated by name, but computing their synapse
counts raises an error until the variable is set.
`cgsim.profiles.age_synaptograms_available()` reports whether the file can be
found.

### Synaptograms in the Bruce 2018 backend

Synapse counts are rounded to whole fibres. Each class keeps at least one
simulated fibre (`min_fibers`, default 1), so its per-fibre rate stays
defined; the true count, which may be zero, weights it downstream. Fibre
parameters follow `generateANpopulation.m`: spontaneous rate is a normal
draw clipped to a range, LSR 0.1 ± 0.1 in [0.001, 0.2], MSR 4 ± 4 in
[0.2, 18], HSR 70 ± 30 in [18, 180] spikes/s. Absolute and relative
refractory periods co-vary through one uniform draw per fibre. The backend
returns the PSTH summed over each class's fibres divided by their number,
so the output already contains spike-count noise. Experiments using
`bruce2018` should therefore consider setting the downstream Poisson noise
(`noise.fano`) to 0, to avoid counting AN noise twice.
