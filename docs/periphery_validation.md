# Periphery backends: availability and cross-checks at the AN

Generated with `scripts/validate_periphery.py` (normal hearing, one
simulation at a time). Raw numbers are in
[periphery_validation.json](periphery_validation.json) and the figure is
[periphery_validation.png](periphery_validation.png).

## Status

| backend | status on this machine |
|:--|:--|
| `verhulst2018` (fast) | working (reference) |
| `connear` | working. The CoNNear Keras networks run with a NumPy executor (`cgsim.periphery.connear.KerasGraph`), so no TensorFlow is needed. Model files are from HearingTechnology/CoNNear_periphery, commit 2e3cb2a (2023-10-12), in `src/CoNNear_periphery/connear` |
| `bruce2018` | code written but **not runnable here**: needs `brucezilany` (Windows wheels only for CPython 3.10-3.12; building from source needs a C++ compiler). Installing it needs a pip install into a Python 3.12 env, then `CGSIM_BEZ2018_PYTHON=<that python.exe>`. Its audiogram mapping (fitaudiogram2 port) and fibre population are tested; the model itself is not validated |

### CoNNear executor

The executor implements TensorFlow's 'same' padding for strided
convolutions and transposed convolutions. Unit tests check it against direct
loop implementations of those definitions. It has **not** been compared with
an actual TensorFlow run, because TensorFlow could not be installed during
this work. The close agreement with the Verhulst model below (which CoNNear
was trained to emulate) is the evidence that the graph, weights, padding
offsets and output scalings are correct; a padding or ordering error would
not reproduce tuning and rate-level functions this closely.

Run time with the NumPy executor (20-thread CPU): the input is padded to a
multiple of 16384 samples at 20 kHz (at least 0.82 s), so any stimulus up to
about 0.4 s costs the same. A full 201-channel run took 134 s for a 0.1 s
tone, mostly in the IHC and ANF networks (about 0.5 s per channel). Passing
`channels=` to `CoNNear.stages` limits the IHC/ANF networks to selected
CFs (the 10-level rate-level function at one CF took 34 s). Verhulst fast
needs about 7 s per 80 ms stimulus for all 1000 CFs.

## Results (NH)

**Rate-level at the 4 kHz CF** (4 kHz tone, 50 ms; channel CF 3993 Hz
Verhulst, 3973 Hz CoNNear). Mean driven rate (spikes/s), LSR/MSR/HSR:

| dB SPL | Verhulst | CoNNear |
|--:|:--|:--|
| 0 (spont.) | 0.7 / 6.6 / 46.5 | 0.6 / 6.2 / 46.2 |
| 30 | 1.4 / 13.5 / 85.0 | 1.0 / 9.4 / 66.0 |
| 40 | 3.6 / 33.1 / 157.6 | 2.4 / 21.1 / 126.7 |
| 50 | 10.4 / 78.2 / 228.6 | 9.8 / 69.6 / 231.3 |
| 60 | 27.5 / 139.0 / 260.9 | 27.6 / 130.8 / 269.5 |
| 70 | 59.4 / 191.0 / 273.7 | 62.3 / 185.9 / 283.6 |
| 90 | 148.2 / 251.5 / 282.4 | 154.4 / 243.0 / 286.5 |

Spontaneous and saturated rates agree within about 5%. CoNNear's thresholds
are a few dB higher. At 40 dB SPL its rates are lower by 20% (HSR), 36% (MSR)
and 33% (LSR, 3.6 vs 2.4 spikes/s); from 50 dB SPL up they agree within
about 10%.

**Tuning** (iso-level response across CF to a 4 kHz tone):

| level | BM peak CF (Hz) | BM -10 dB bandwidth (oct) | HSR half-max CF range (Hz) |
|:--|:--|:--|:--|
| 40 dB | 4240 vs 4218 | 0.27 vs 0.26 | 3973-4479 vs 4053-4479 |
| 70 dB | 4802 vs 4755 | 1.27 vs 1.17 | 3630-13907 vs 3666-12010 |

(Verhulst vs CoNNear.) Level-dependent broadening and the basal shift of the
peak match. CoNNear's 12 kHz upper CF limit truncates the 70 dB rate pattern.
At 70 dB, CoNNear's excitation pattern has a ripply floor near -25 dB below
3 kHz that the Verhulst model does not show; this appears to be a network
artefact far from the peak.

**4 Hz AM transfer at the 4 kHz CF** (m = 0.5, 0.5 s): modulation gain (dB),
LSR/MSR/HSR:

| level | Verhulst | CoNNear |
|:--|:--|:--|
| 40 dB SPL | -0.4 / -1.1 / -3.7 | +1.0 / +0.1 / -2.1 |
| 70 dB SPL | -2.3 / -7.3 / -8.8 | -0.8 / -6.4 / -8.8 |

Both show the same ordering: LSR keeps the envelope best, and HSR loses it
most at high level through saturation. CoNNear gives 1-1.6 dB more
modulation gain, except for HSR at 70 dB where the two match.

Bruce 2018: not run (see Status).
