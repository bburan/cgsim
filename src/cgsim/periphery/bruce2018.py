'''
Bruce, Erfani & Zilany (2018) auditory-nerve model (BEZ2018a release).

The model is run through ``brucezilany`` (C++/pybind11 port of the BEZ2018a
code, https://github.com/jacobdenobel/brucezilany). PyPI has Windows wheels
for CPython 3.10-3.12 only; cgsim's environment is 3.14 (to match dpgram_nn),
and building from source needs a C++14 compiler. The backend therefore runs
the model either in-process, when ``brucezilany`` imports, or in a separate
interpreter through a subprocess bridge (npz in/out, see
:mod:`cgsim.periphery._bez2018_worker`). Point the bridge at that
interpreter with the ``python`` parameter or ``CGSIM_BEZ2018_PYTHON``.

Unlike the Verhulst model, BEZ2018 is a spiking model: each fibre has its own
spontaneous rate and refractory periods and produces a stochastic spike
train. The backend simulates the surviving synapses of a
:class:`~cgsim.profiles.SynaptogramProfile` (rounded to whole fibres) and
returns, per CF and SR class, the PSTH summed over the simulated fibres
divided by their number, i.e. the AN contract's "rate of one fibre".

Hearing loss
------------
The audiogram is mapped to the OHC and IHC impairment factors COHC and CIHC
with a port of ``fitaudiogram2.m`` from the BEZ2018a distribution, using its
threshold tables (``data/bez2018a_thresholds.npz``). ``ohc_fraction`` sets the
share of the threshold shift assigned to OHC loss: 2/3 is the BEZ default;
cgsim's default of 1.0 treats the audiogram as pure OHC loss, as the Verhulst
and CoNNear backends do.
'''
import os
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

import numpy as np

from ..data import make_an_response
from ..profiles import SynaptogramProfile
from ..registry import PERIPHERY
from .base import PeripheryBackend


SPECIES = {
    'human_shera': 'HUMAN_SHERA',
    'human_glasberg_moore': 'HUMAN_GLASSBERG_MOORE',
    'cat': 'CAT',
}

# Spontaneous-rate distributions of generateANpopulation.m (BEZ2018a):
# normal (mean, sd) clipped to [lower, upper], in LSR, MSR, HSR order.
SPONT_DIST = ((0.1, 0.1, 1e-3, 0.2), (4.0, 4.0, 0.2, 18.0), (70.0, 30.0, 18.0, 180.0))
# Refractory periods (s), drawn from one uniform number per fibre so that
# they co-vary, as in generateANpopulation.m.
TABS_RANGE = (1.5 * 139e-6, 1.5 * 461e-6)
TREL_RANGE = (131e-6, 894e-6)

INSTALL_HINT = (
    "The bruce2018 backend needs the 'brucezilany' package (BEZ2018a model, "
    "C++/pybind11). It is not importable here. PyPI provides Windows wheels "
    "for CPython 3.10-3.12 only (no wheel for this Python; building from source "
    "needs a C++14 compiler). To enable it: create a Python 3.12 environment, "
    "run 'pip install brucezilany numpy' in it, then set the environment "
    "variable CGSIM_BEZ2018_PYTHON to that environment's python executable "
    "(or pass python=... to Bruce2018)."
)


###############################################################################
# Audiogram -> COHC / CIHC (fitaudiogram2.m)
###############################################################################
def load_threshold_table(species='human_shera'):
    '''
    BEZ2018a threshold table for ``species``.

    Returns
    -------
    cf : (37,) array
        CFs (Hz), 125 Hz to 10 kHz.
    cohc : (56,) array
        OHC factors, 1 (normal) to 0.
    cihc : (55,) array
        IHC factors, 1 to 0.0001.
    thr : (37, 55, 56) array
        Absolute threshold (dB SPL) at each CF for each (CIHC, COHC).
    '''
    with resources.files('cgsim.periphery').joinpath('data/bez2018a_thresholds.npz').open('rb') as fh:
        with np.load(fh) as data:
            return tuple(data[f'{species}_{k}'] for k in ('cf', 'cohc', 'cihc', 'thr'))


def fitaudiogram(freqs, db_loss, species='human_shera', ohc_loss=None):
    '''
    COHC and CIHC that reproduce a threshold shift (port of fitaudiogram2.m).

    Parameters
    ----------
    freqs : array
        Frequencies (Hz). Each uses the nearest CF of the threshold table
        (125 Hz to 10 kHz), as in the original.
    db_loss : array
        Total threshold shift (dB) at each frequency.
    species : {'human_shera', 'human_glasberg_moore', 'cat'}
    ohc_loss : array, optional
        Desired shift due to OHC loss alone; defaults to 2/3 of ``db_loss``.

    Returns
    -------
    cohc, cihc : arrays
        Impairment factors (1 = normal).
    ohc_loss : array
        Shift actually attributed to OHC loss (dB).
    total : array
        Shift the chosen (COHC, CIHC) pair produces (dB), from the table.
    '''
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    db_loss = np.broadcast_to(np.asarray(db_loss, dtype=float), freqs.shape)
    desired_ohc = 2 / 3 * db_loss if ohc_loss is None else \
        np.broadcast_to(np.asarray(ohc_loss, dtype=float), freqs.shape)
    cf_t, cohc_t, cihc_t, thr = load_threshold_table(species)
    shift = thr - thr[:, :1, :1]
    cohc = np.empty(freqs.size)
    cihc = np.empty(freqs.size)
    ohc_out = np.empty(freqs.size)
    total = np.empty(freqs.size)
    for m, f in enumerate(freqs):
        n = int(np.argmin(np.abs(cf_t - f)))
        ohc_curve = shift[n, 0, :]
        if desired_ohc[m] > ohc_curve[-1]:
            i_ohc = cohc_t.size - 1
        else:
            i_ohc = int(np.argmin(np.abs(ohc_curve - desired_ohc[m])))
        cohc[m] = cohc_t[i_ohc]
        ohc_out[m] = ohc_curve[i_ohc]
        ihc_curve = shift[n, :, i_ohc]
        if db_loss[m] > ihc_curve[-1]:
            i_ihc = cihc_t.size - 1
            # fitaudiogram2 sets CIHC to exactly 0 here (beyond the table).
            cihc[m] = 0.0
        else:
            i_ihc = int(np.argmin(np.abs(ihc_curve - db_loss[m])))
            cihc[m] = cihc_t[i_ihc]
        total[m] = shift[n, i_ihc, i_ohc]
    return cohc, cihc, ohc_out, total


def max_ohc_loss(species='human_shera'):
    '''
    Largest threshold shift (dB) OHC loss alone (COHC = 0) produces per CF.

    Returns
    -------
    cf, loss : arrays, shape (37,)
    '''
    cf_t, _, _, thr = load_threshold_table(species)
    return cf_t, thr[:, 0, -1] - thr[:, 0, 0]


def impairment_for_hearing(hearing, cf, ohc_fraction=1.0, species='human_shera'):
    '''
    COHC and CIHC at each CF for a :class:`~cgsim.profiles.HearingProfile`.

    ``hearing.params['bruce2018']`` may override with ``cohc``/``cihc``
    (scalars or arrays matching ``cf``) or ``ohc_fraction``.

    Returns
    -------
    dict with arrays ``cohc``, ``cihc``, ``ohc_loss``, ``total``,
    ``shortfall`` (requested minus achieved total shift, dB, >= 0).
    '''
    cf = np.asarray(cf, dtype=float)
    override = hearing.params.get('bruce2018', {}) or {}
    if 'cohc' in override or 'cihc' in override:
        cohc = np.broadcast_to(np.asarray(override.get('cohc', 1.0), dtype=float), cf.shape).copy()
        cihc = np.broadcast_to(np.asarray(override.get('cihc', 1.0), dtype=float), cf.shape).copy()
        nan = np.full(cf.shape, np.nan)
        return {'cohc': cohc, 'cihc': cihc, 'ohc_loss': nan, 'total': nan, 'shortfall': nan}
    ohc_fraction = float(override.get('ohc_fraction', ohc_fraction))
    loss = np.clip(hearing.interp(cf), 0, None)
    if hearing.is_normal:
        ones = np.ones(cf.shape)
        zeros = np.zeros(cf.shape)
        return {'cohc': ones, 'cihc': ones.copy(), 'ohc_loss': zeros, 'total': zeros,
                'shortfall': zeros.copy()}
    cohc, cihc, ohc, total = fitaudiogram(cf, loss, species, ohc_loss=ohc_fraction * loss)
    return {'cohc': cohc, 'cihc': cihc, 'ohc_loss': ohc, 'total': total,
            'shortfall': np.clip(loss - total, 0, None)}


###############################################################################
# Fibre population
###############################################################################
def fiber_counts(synaptogram, cf, min_fibers=1):
    '''
    Whole numbers of fibres to simulate per SR class and CF.

    Synapse counts are rounded to the nearest integer; classes with fewer
    than ``min_fibers`` are raised to ``min_fibers`` so that a per-fibre rate
    is always defined (it is weighted by the true, possibly zero, count
    downstream in :func:`cgsim.deafferentation.population_rate`).

    Returns
    -------
    counts : int array, shape (3, n_cf)
    '''
    n = synaptogram.counts(cf).values
    return np.maximum(np.rint(n).astype(int), int(min_fibers))


def draw_fibers(counts, seed):
    '''
    Fibre parameters for a population with ``counts`` (3, n_cf) fibres.

    Spontaneous rates and refractory periods follow generateANpopulation.m.

    Returns
    -------
    dict of arrays (n_fiber,): ``fiber_cf``, ``fiber_class``, ``spont``,
    ``tabs``, ``trel``, ``fiber_seed``.
    '''
    rng = np.random.default_rng(seed)
    fiber_cf, fiber_class = [], []
    for k in range(3):
        for i in range(counts.shape[1]):
            fiber_cf.extend([i] * counts[k, i])
            fiber_class.extend([k] * counts[k, i])
    fiber_cf = np.asarray(fiber_cf, dtype=int)
    fiber_class = np.asarray(fiber_class, dtype=int)
    n = fiber_cf.size
    mean, sd, lo, hi = (np.array(x)[fiber_class] for x in zip(*SPONT_DIST))
    spont = np.clip(mean + sd * rng.standard_normal(n), lo, hi)
    u = rng.random(n)
    tabs = TABS_RANGE[0] + u * (TABS_RANGE[1] - TABS_RANGE[0])
    trel = TREL_RANGE[0] + u * (TREL_RANGE[1] - TREL_RANGE[0])
    fiber_seed = rng.integers(1, 2 ** 31 - 1, n)
    return {'fiber_cf': fiber_cf, 'fiber_class': fiber_class, 'spont': spont,
            'tabs': tabs, 'trel': trel, 'fiber_seed': fiber_seed}


###############################################################################
# Model execution
###############################################################################
def brucezilany_available():
    '''
    True if ``brucezilany`` can be imported in this interpreter.
    '''
    try:
        import brucezilany  # noqa: F401
        return True
    except ImportError:
        return False


def _worker_path():
    return Path(__file__).with_name('_bez2018_worker.py')


def run_job(job, python=None, timeout=None):
    '''
    Run a BEZ2018 job in-process or through the subprocess bridge.

    Parameters
    ----------
    job : dict of arrays
        See :mod:`cgsim.periphery._bez2018_worker`.
    python : str, optional
        Interpreter that has ``brucezilany``. Defaults to
        ``CGSIM_BEZ2018_PYTHON``; if neither is set, the current interpreter
        is used.
    '''
    python = python or os.environ.get('CGSIM_BEZ2018_PYTHON')
    if python is None:
        if not brucezilany_available():
            raise RuntimeError(INSTALL_HINT)
        from ._bez2018_worker import simulate
        return simulate(job)
    if not Path(python).exists():
        raise RuntimeError(f'BEZ2018 interpreter {python!r} does not exist. ' + INSTALL_HINT)
    with tempfile.TemporaryDirectory(prefix='cgsim_bez_') as tmp:
        job_file = Path(tmp) / 'job.npz'
        result_file = Path(tmp) / 'result.npz'
        np.savez(job_file, **job)
        proc = subprocess.run([python, str(_worker_path()), str(job_file), str(result_file)],
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            msg = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ''
            if 'brucezilany' in proc.stderr and 'ModuleNotFoundError' in proc.stderr:
                raise RuntimeError(f'{python} cannot import brucezilany. ' + INSTALL_HINT)
            raise RuntimeError(f'BEZ2018 worker failed ({proc.returncode}): {msg}\n{proc.stderr[-2000:]}')
        with np.load(result_file) as data:
            return {k: data[k] for k in data.files}


@PERIPHERY.register('bruce2018')
class Bruce2018(PeripheryBackend):
    '''
    Bruce, Erfani & Zilany (2018a) auditory-nerve model.

    Parameters
    ----------
    fs : float
        Model sampling rate (Hz); BEZ2018 supports 100, 200 or 500 kHz.
        Stimuli must be generated at this rate.
    cfs : array, optional
        CFs (Hz). Defaults to ``n_cf`` values log-spaced from ``cf_range``.
    n_cf : int
        Number of CFs when ``cfs`` is not given. Run time scales with
        ``n_cf`` times the number of fibres per CF, so the default is far
        coarser than Verhulst's 1000 sections.
    cf_range : (float, float)
        Lowest and highest CF (Hz).
    species : {'human_shera', 'human_glasberg_moore', 'cat'}
        Cochlear tuning (BEZ ``species`` 2, 3 or 1).
    ohc_fraction : float
        Share of the audiogram assigned to OHC loss (see module docstring).
    fs_out : float
        Output rate (Hz); spikes are summed into bins of ``1 / fs_out``.
    noise : {'RANDOM', 'FIXED_SEED', 'ONES', 'FIXED_MATLAB'}
        Fractional-Gaussian-noise mode of the synapse (brucezilany NoiseType);
        'ONES' turns the noise off.
    output : {'spikes', 'rate'}
        'spikes': rate per fibre from the simulated spike trains (stochastic).
        'rate': BEZ2018's analytic expected discharge rate (meanrate), i.e.
        the expected PSTH, averaged over the simulated fibres of each class
        (their spontaneous rates and refractory periods differ). Spike-count
        noise is then left to the population stage.
    power_law : {'APPROXIMATED', 'ACTUAL'}
        Power-law adaptation implementation.
    min_fibers : int
        Minimum fibres simulated per class and CF (see :func:`fiber_counts`).
    seed : int
        Seed of the fibre population and spike generation. The same seed,
        stimulus and profiles give the same spikes.
    python : str, optional
        Interpreter with ``brucezilany`` for the subprocess bridge
        (default: ``CGSIM_BEZ2018_PYTHON``, else in-process).
    '''
    version = '1'
    needs_synaptogram = True

    def __init__(self, fs=100e3, cfs=None, n_cf=50, cf_range=(125.0, 16000.0),
                 species='human_shera', ohc_fraction=1.0, fs_out=20e3, noise='RANDOM',
                 power_law='APPROXIMATED', min_fibers=1, seed=0, output='spikes', python=None):
        if output not in ('spikes', 'rate'):
            raise ValueError(f"output must be 'spikes' or 'rate', got {output!r}")
        if float(fs) not in (100e3, 200e3, 500e3):
            raise ValueError(f'BEZ2018 needs fs of 100, 200 or 500 kHz, got {fs}')
        if species not in SPECIES:
            raise ValueError(f'Unknown species {species!r}; use one of {sorted(SPECIES)}')
        decimation = float(fs) / float(fs_out)
        if abs(decimation - round(decimation)) > 1e-9:
            raise ValueError('fs must be an integer multiple of fs_out')
        self.input_fs = float(fs)
        self.cfs = None if cfs is None else np.sort(np.asarray(cfs, dtype=float))
        self.n_cf = int(n_cf)
        self.cf_range = tuple(float(c) for c in cf_range)
        self.species = species
        self.ohc_fraction = float(ohc_fraction)
        self.fs_out = float(fs_out)
        self.noise = noise
        self.power_law = power_law
        self.min_fibers = int(min_fibers)
        self.seed = int(seed)
        self.output = output
        self.python = python

    @property
    def cf(self):
        if self.cfs is not None:
            return self.cfs
        return np.geomspace(*self.cf_range, self.n_cf)

    def config(self):
        # ``python`` is excluded: where the model runs does not change the
        # output. ``output`` is listed only when not the default, so that
        # existing 'spikes' cache keys are unchanged.
        cfg = {
            'fs': self.input_fs,
            'cf': [float(c) for c in self.cf],
            'species': self.species,
            'ohc_fraction': self.ohc_fraction,
            'fs_out': self.fs_out,
            'noise': self.noise,
            'power_law': self.power_law,
            'min_fibers': self.min_fibers,
            'seed': self.seed,
        }
        if self.output != 'spikes':
            cfg['output'] = self.output
        return cfg

    def build_job(self, waveform, hearing, synaptogram):
        '''
        Job dict for :func:`run_job` (exposed for inspection and tests).
        '''
        cf = self.cf
        imp = impairment_for_hearing(hearing, cf, self.ohc_fraction, self.species)
        counts = fiber_counts(synaptogram, cf, self.min_fibers)
        job = {
            'waveform': np.asarray(waveform, dtype=float),
            'fs': np.float64(self.input_fs),
            'cf': cf,
            'cohc': imp['cohc'],
            'cihc': imp['cihc'],
            'decimation': np.int64(round(self.input_fs / self.fs_out)),
            'species': np.str_(SPECIES[self.species]),
            'noise': np.str_(self.noise),
            'power_law': np.str_(self.power_law),
            'output': np.str_(self.output),
            **draw_fibers(counts, self.seed),
        }
        return job, imp, counts

    def _run(self, waveform, fs, hearing, synaptogram=None):
        if synaptogram is None:
            synaptogram = SynaptogramProfile()
        job, imp, counts = self.build_job(waveform, hearing, synaptogram)
        result = run_job(job, self.python)
        n = np.maximum(result['n_fibers'], 1)
        rates = result['spikes'] / n[..., np.newaxis]
        if self.output == 'spikes':
            rates = rates * self.fs_out
        attrs = {'hearing': hearing.name, 'synaptogram': synaptogram.name,
                 'species': self.species, 'output': self.output,'n_fibers_total': int(result['n_fibers'].sum())}
        short = imp['shortfall']
        if np.isfinite(short).any():
            attrs['impairment_shortfall_max_db'] = float(np.nanmax(short))
        return make_an_response(rates.astype(np.float32), self.cf, self.fs_out,
                                backend='bruce2018', **attrs)
