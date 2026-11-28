'''
Vowel identification in noise with the Hillenbrand et al. (1995) vowels.

Stimulus format follows Jin & Liu (2014, Front. Neurosci. 8:305): the vowel
nucleus of each /hVd/ token (onset and offset transitions removed) is cut to
a fixed duration (170 ms), RMS-equalized, ramped (10 ms) and centred in a
masker (400 ms). The masker level is fixed (70 dB SPL) and the vowel is set
to ``level + snr_db``. In quiet the vowel is presented at ``level`` in the
same 400-ms frame.

Corpus
------
:class:`HillenbrandCorpus` reads the 1668 wav files (16 kHz) and the
nucleus times in ``timedata.dat`` (start and end of the vowel nucleus and two
judges' steady-state times, ms). Token names are ``<group><talker><vowel>``,
e.g. ``w12ae``: group m (man), w (woman), b (boy), g (girl); 12 vowels
(:data:`VOWELS`). The files spell the "hayed" vowel ``ei``.

Nucleus
-------
The window is centred on the mean of the two steady-state times, moved as
little as needed to stay inside the nucleus (start-end). For the 63 tokens
whose nucleus is shorter than the window, it is centred on the nucleus and
runs into the transitions; :meth:`HillenbrandCorpus.nucleus_info` flags them.

Maskers
-------
A masker is any object with ``config()`` and ``generate(n, fs, rng)``
returning ``n`` samples of unit RMS. :func:`make_masker` builds one from a
dict, e.g. ``{'type': 'ssn'}`` (steady Gaussian noise with the long-term
average spectrum of the corpus nuclei) or ``{'type': 'ssn', 'spectrum':
[[f1, db1], [f2, db2], ...]}`` for another spectrum. ``'spectrum':
'jin_liu_2019'`` is the long-term speech-shaped noise of Jin & Liu (2014) and
Liu & Jin (2019): Gaussian noise shaped by the average spectrum of 12-talker
babble, as plotted (LPC, to 6.1 kHz) in Liu & Jin (2019) Fig. 1. New maskers
register in :data:`MASKERS`. ``{'type': 'win_babble'}`` is the multitalker
babble of the Words-in-Noise test (:mod:`cgsim.stimuli.win`), words removed.
'''
import functools
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .common import level_to_rms

#: Hillenbrand vowel codes, in the order used for class labels.
VOWELS = ('iy', 'ih', 'ei', 'eh', 'ae', 'ah', 'aw', 'oa', 'oo', 'uw', 'uh', 'er')
#: IPA symbols and the /hVd/ words of :data:`VOWELS`.
IPA = dict(zip(VOWELS, ('i', 'ɪ', 'e', 'ɛ', 'æ', 'ɑ', 'ɔ', 'o', 'ʊ', 'u', 'ʌ', 'ɝ')))
WORDS = dict(zip(VOWELS, ('heed', 'hid', 'hayed', 'head', 'had', 'hod', 'hawed', 'hoed', 'hood',
                          "who'd", 'hud', 'heard')))
GROUPS = {'m': 'man', 'w': 'woman', 'b': 'boy', 'g': 'girl'}
CORPUS_FS = 16000

#: LTSS masker of Jin & Liu (2014) / Liu & Jin (2019), traced from Liu & Jin
#: (2019) JSLHR 62:1473, Fig. 1 (LPC spectrum, 16 coefficients, fs 12,207 Hz;
#: dB SPL at a 70-dB SPL overall level; ~0.5 dB reading accuracy). The curve
#: is flat below 250 Hz and ends at the 6.1-kHz Nyquist frequency of the LPC
#: analysis. Also in docs/literature/jin_liu_2019_fig1_LTSS.csv.
JIN_LIU_2019_LTSS = (
    (250, 65.5), (500, 63.6), (750, 60.8), (1000, 58.5), (1250, 56.2), (1500, 54.5),
    (1750, 53.0), (2000, 51.1), (2250, 48.7), (2500, 47.3), (2750, 46.5), (3000, 45.5),
    (3250, 44.8), (3500, 44.6), (3750, 43.6), (4000, 43.1), (4250, 42.7), (4500, 42.1),
    (4750, 41.7), (5000, 41.0), (5250, 40.5), (5500, 39.4), (5750, 38.8), (6000, 38.6),
)
#: Named spectrum tables for :class:`SpeechShapedNoise`.
SPECTRA = {'jin_liu_2019': JIN_LIU_2019_LTSS}


def default_corpus_dir():
    '''
    Corpus directory: ``CGSIM_HILLENBRAND``, else
    ``<CGSIM_ROOT>/src/hillenbrand_et_al_1995/h95-alldata``.
    '''
    path = os.environ.get('CGSIM_HILLENBRAND')
    if path:
        return Path(path)
    root = os.environ.get('CGSIM_ROOT')
    if root is None:
        raise RuntimeError('Set CGSIM_HILLENBRAND (or CGSIM_ROOT) to locate the Hillenbrand corpus')
    return Path(root) / 'src' / 'hillenbrand_et_al_1995' / 'h95-alldata'


def parse_name(name):
    '''
    (group, talker, vowel) of a token name such as ``w12ae``.
    '''
    return name[0], name[:3], name[3:5]


class HillenbrandCorpus:
    '''
    The Hillenbrand et al. (1995) vowel recordings and nucleus times.

    Parameters
    ----------
    root : str or Path, optional
        Directory holding ``timedata.dat`` and the men/women/kids folders.
    '''

    FOLDERS = {'m': 'men', 'w': 'women', 'b': 'kids', 'g': 'kids'}

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else default_corpus_dir()
        self.times = self._read_times()
        self.names = sorted(n for n in self.times if (self._path(n)).exists())

    def _read_times(self):
        out = {}
        with open(self.root / 'timedata.dat') as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 5 and parts[0][0] in GROUPS and parts[0][3:5] in VOWELS:
                    out[parts[0]] = tuple(float(p) for p in parts[1:])
        return out

    def _path(self, name):
        return self.root / self.FOLDERS[name[0]] / f'{name}.wav'

    def talkers(self, groups=None):
        '''
        Sorted talker ids (e.g. ``w12``), optionally of the given groups.
        '''
        groups = set(groups) if groups is not None else set(GROUPS)
        return sorted({n[:3] for n in self.names if n[0] in groups})

    def tokens(self, talkers=None, vowels=VOWELS):
        '''
        Token names of ``talkers`` (default all) and ``vowels`` that exist.
        '''
        talkers = None if talkers is None else set(talkers)
        return [n for n in self.names if (talkers is None or n[:3] in talkers) and n[3:5] in vowels]

    @functools.lru_cache(maxsize=None)
    def waveform(self, name):
        '''
        Recording of token ``name`` (16 kHz, float, mean removed).
        '''
        fs, x = wavfile.read(self._path(name))
        if fs != CORPUS_FS:
            raise ValueError(f'{name}: expected {CORPUS_FS} Hz, got {fs}')
        x = x.astype(float)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x - x.mean()

    def nucleus_window(self, name, duration):
        '''
        (start, end) in s of the ``duration`` window cut from token ``name``.
        '''
        start, end, c1, c2 = (t / 1000 for t in self.times[name])
        centres = [c for c in (c1, c2) if c > 0]
        centre = np.mean(centres) if centres else (start + end) / 2
        if end - start <= duration:
            centre = (start + end) / 2
        else:
            centre = min(max(centre, start + duration / 2), end - duration / 2)
        return centre - duration / 2, centre + duration / 2

    def nucleus_info(self, name, duration):
        '''
        Dict with the window, the nucleus and whether the window fits inside it.
        '''
        start, end, c1, c2 = (t / 1000 for t in self.times[name])
        w0, w1 = self.nucleus_window(name, duration)
        return {'window': (w0, w1), 'nucleus': (start, end), 'steady': (c1, c2),
                'inside': bool(w0 >= start - 1e-9 and w1 <= end + 1e-9)}

    def nucleus(self, name, duration):
        '''
        The ``duration`` window of token ``name`` at 16 kHz (no ramps, not scaled).
        '''
        x = self.waveform(name)
        w0, w1 = self.nucleus_window(name, duration)
        n = int(round(duration * CORPUS_FS))
        i0 = int(round(w0 * CORPUS_FS))
        i0 = min(max(i0, 0), x.size - n)
        return x[i0:i0 + n]


def cos2_ramp(n, n_ramp):
    '''
    Envelope of length ``n`` with cos^2 onset and offset ramps of ``n_ramp`` samples.
    '''
    env = np.ones(n)
    if n_ramp > 0:
        r = np.sin(0.5 * np.pi * (np.arange(n_ramp) + 0.5) / n_ramp) ** 2
        env[:n_ramp] = r
        env[n - n_ramp:] = r[::-1]
    return env


def resample_to(x, fs_in, fs_out):
    '''
    Polyphase resampling from ``fs_in`` to ``fs_out`` (integer ratio after reduction).
    '''
    from fractions import Fraction
    f = Fraction(int(round(fs_out)), int(round(fs_in)))
    return signal.resample_poly(x, f.numerator, f.denominator)


# ----------------------------------------------------------------------------
# Maskers
# ----------------------------------------------------------------------------
MASKERS = {}


def register_masker(name):
    def deco(cls):
        MASKERS[name] = cls
        cls.masker_type = name
        return cls
    return deco


def make_masker(spec, corpus=None):
    '''
    Masker from a dict ``{'type': name, **params}`` (or a name).
    '''
    spec = {'type': spec} if isinstance(spec, str) else dict(spec)
    if spec['type'] == 'win_babble' and 'win_babble' not in MASKERS:
        from . import win  # noqa: F401  (registers the WIN babble)
    cls = MASKERS[spec.pop('type')]
    return cls(corpus=corpus, **spec)


@functools.lru_cache(maxsize=8)
def corpus_ltass(root, duration, groups, nperseg=512):
    '''
    Long-term average spectrum (power per Hz) of the nuclei of ``groups``.

    Each nucleus is RMS-equalized first, so every token weighs the same.
    Returns (freqs, psd) at 16 kHz resolution ``CORPUS_FS / nperseg``.
    '''
    corpus = HillenbrandCorpus(root)
    acc = None
    names = [n for n in corpus.names if n[0] in groups]
    for name in names:
        x = corpus.nucleus(name, duration)
        x = x / np.sqrt(np.mean(x ** 2))
        f, p = signal.welch(x, CORPUS_FS, window='hann', nperseg=nperseg, noverlap=nperseg // 2,
                            detrend=False)
        acc = p if acc is None else acc + p
    return f, acc / len(names)


def smooth_octave(f, psd, fraction=6):
    '''
    Power spectrum smoothed over ``1/fraction``-octave windows.
    '''
    out = np.empty_like(psd)
    half = 2 ** (0.5 / fraction)
    for i, fc in enumerate(f):
        if fc <= 0:
            out[i] = psd[i]
            continue
        m = (f >= fc / half) & (f <= fc * half)
        out[i] = psd[m].mean()
    return out


class Masker:
    '''
    Base class: ``generate(n, fs, rng)`` returns ``n`` samples of unit RMS.
    '''
    masker_type = None

    def config(self):
        raise NotImplementedError

    def generate(self, n, fs, rng):
        raise NotImplementedError


@register_masker('ssn')
class SpeechShapedNoise(Masker):
    '''
    Steady Gaussian noise with a speech-shaped spectrum.

    Parameters
    ----------
    spectrum : 'corpus', a name in :data:`SPECTRA`, or list of [freq_Hz, level_dB]
        'corpus' uses the long-term average spectrum of the corpus nuclei
        of ``groups`` (1/6-octave smoothed). A table (named or a list)
        gives the spectrum level (dB, any reference) at frequencies,
        interpolated in log frequency; below the first point the first
        level is held.
    extrapolate : 'zero' or 'slope'
        Above the last table point: no energy ('zero'), or continue the
        dB-per-Hz slope of the last 1 kHz of the table up to ``fmax``.
    groups : str
        Talker groups for the corpus spectrum, e.g. 'mw' (adults).
    duration : float
        Nucleus duration (s) used for the corpus spectrum.
    fmax : float
        No energy above this frequency (Hz). The corpus has none above 8 kHz.
    '''

    def __init__(self, spectrum='corpus', groups='mw', duration=0.17, fmax=8000.0, extrapolate='zero',
                 corpus=None):
        if extrapolate not in ('zero', 'slope'):
            raise ValueError(f'Unknown extrapolate {extrapolate!r}')
        if isinstance(spectrum, str) and spectrum != 'corpus' and spectrum not in SPECTRA:
            raise ValueError(f'Unknown spectrum {spectrum!r}')
        self.spectrum = spectrum
        self.extrapolate = extrapolate
        self.groups = ''.join(sorted(groups))
        self.duration = float(duration)
        self.fmax = float(fmax)
        self.root = str(corpus.root if corpus is not None else default_corpus_dir())

    def config(self):
        spec = self.spectrum if isinstance(self.spectrum, str) else [list(map(float, p)) for p in self.spectrum]
        cfg = {'type': 'ssn', 'spectrum': spec, 'groups': self.groups, 'duration': self.duration,
               'fmax': self.fmax}
        if self.extrapolate != 'zero':          # keeps keys of earlier configs unchanged
            cfg['extrapolate'] = self.extrapolate
        return cfg

    def magnitude(self, freqs):
        '''
        Amplitude response (arbitrary scale) at ``freqs`` (Hz).
        '''
        freqs = np.asarray(freqs, dtype=float)
        if self.spectrum == 'corpus':
            f, p = corpus_ltass(self.root, self.duration, self.groups)
            p = smooth_octave(f, p)
            amp = np.sqrt(np.interp(freqs, f, p, left=0.0, right=0.0))
        else:
            table = SPECTRA[self.spectrum] if isinstance(self.spectrum, str) else self.spectrum
            pts = np.asarray(table, dtype=float)
            db = np.interp(np.log(np.maximum(freqs, 1.0)), np.log(pts[:, 0]), pts[:, 1])
            above = freqs > pts[-1, 0]
            if self.extrapolate == 'slope':
                ref = np.interp(pts[-1, 0] - 1000.0, pts[:, 0], pts[:, 1])
                db[above] = pts[-1, 1] + (pts[-1, 1] - ref) / 1000.0 * (freqs[above] - pts[-1, 0])
            amp = 10 ** (db / 20)
            if self.extrapolate == 'zero':
                amp[above] = 0.0
        amp[freqs > self.fmax] = 0.0
        amp[freqs <= 0] = 0.0
        return amp

    def generate(self, n, fs, rng):
        x = rng.standard_normal(n)
        spec = np.fft.rfft(x)
        spec *= self.magnitude(np.fft.rfftfreq(n, 1 / fs))
        y = np.fft.irfft(spec, n)
        return y / np.sqrt(np.mean(y ** 2))


# ----------------------------------------------------------------------------
# Task
# ----------------------------------------------------------------------------
class VowelInNoise:
    '''
    12-vowel identification in a masker (Jin & Liu 2014 format).

    Parameters
    ----------
    fs : float
        Output sampling rate (Hz); must match the periphery (BEZ2018: 100 kHz).
    level : float
        Masker level (dB SPL). The vowel is at ``level + snr_db``; in quiet
        (``snr_db=None``) at ``quiet_level`` (default ``level``).
    quiet_level : float, optional
        Vowel level (dB SPL) in quiet.
    duration : float
        Vowel nucleus duration (s).
    masker_duration : float
        Masker duration (s); the vowel is centred in it. Also the length of
        the quiet stimulus.
    ramp : float
        cos^2 ramp (s) of the vowel and of the masker.
    masker : dict or str
        Masker spec for :func:`make_masker`.
    lowpass : float, optional
        Upper frequency limit (Hz) of the stimulus, e.g. 6100 for the
        12.2-kHz rate of Jin & Liu's LPC analysis. The vowel nucleus is
        low-passed (8th-order Butterworth, zero phase, at the corpus rate)
        before its level is set, and the masker gets no energy above it,
        so the vowel and masker levels and the SNR hold within the band.
    seed : int
        Base seed of the masker samples.
    corpus : str or Path, optional
        Corpus directory.
    '''
    name = 'vowel_in_noise'
    version = '1'

    def __init__(self, fs=100e3, level=70.0, quiet_level=None, duration=0.17, masker_duration=0.4,
                 ramp=0.01, masker='ssn', lowpass=None, seed=0, corpus=None):
        self.fs = float(fs)
        self.level = float(level)
        self.quiet_level = float(level if quiet_level is None else quiet_level)
        self.duration = float(duration)
        self.masker_duration = float(masker_duration)
        self.ramp = float(ramp)
        self.lowpass = None if lowpass is None else float(lowpass)
        self.seed = int(seed)
        self.corpus = HillenbrandCorpus(corpus)
        self.masker = make_masker(masker, self.corpus)
        if self.lowpass is not None:
            if not hasattr(self.masker, 'fmax'):
                raise ValueError('lowpass needs a masker with an fmax')
            self.masker.fmax = min(self.masker.fmax, self.lowpass)
        if self.duration > self.masker_duration:
            raise ValueError('duration must not exceed masker_duration')

    def config(self):
        return {'task': self.name, 'version': self.version, 'fs': self.fs, 'level': self.level,
                'quiet_level': self.quiet_level, 'duration': self.duration,
                'masker_duration': self.masker_duration, 'ramp': self.ramp,
                'masker': self.masker.config(), 'lowpass': self.lowpass, 'seed': self.seed}

    @property
    def key(self):
        s = json.dumps(self.config(), sort_keys=True)
        return hashlib.sha1(s.encode()).hexdigest()[:16]

    @property
    def onset(self):
        '''
        Vowel onset (s) within the stimulus.
        '''
        n = int(round(self.masker_duration * self.fs))
        nv = int(round(self.duration * self.fs))
        return ((n - nv) // 2) / self.fs

    def analysis_window(self):
        '''
        (start, end) in s of the vowel within the stimulus.
        '''
        return self.onset, self.onset + self.duration

    def vowel(self, name):
        '''
        Ramped nucleus of token ``name`` at ``fs``, unit RMS.
        '''
        x = self.corpus.nucleus(name, self.duration)
        if self.lowpass is not None:
            x = signal.sosfiltfilt(signal.butter(8, self.lowpass, fs=CORPUS_FS, output='sos'), x)
        x = resample_to(x, CORPUS_FS, self.fs)
        nv = int(round(self.duration * self.fs))
        x = x[:nv]
        x = x * cos2_ramp(nv, int(round(self.ramp * self.fs)))
        return x / np.sqrt(np.mean(x ** 2))

    def masker_rng(self, name, snr_db, token):
        '''
        Generator of the masker for (token name, SNR, masker token).
        '''
        tag = int(hashlib.sha1(f'{name}|{snr_db:g}'.encode()).hexdigest()[:8], 16)
        return np.random.default_rng([self.seed, tag, int(token)])

    def stimulus(self, name, snr_db=None, token=0):
        '''
        Waveform (Pa) of vowel token ``name`` at ``snr_db`` (None = quiet)
        with masker sample ``token``.
        '''
        n = int(round(self.masker_duration * self.fs))
        nv = int(round(self.duration * self.fs))
        i0 = int(round(self.onset * self.fs))
        out = np.zeros(n)
        if snr_db is None:
            out[i0:i0 + nv] = self.vowel(name) * level_to_rms(self.quiet_level)
        else:
            m = self.masker.generate(n, self.fs, self.masker_rng(name, snr_db, token))
            out += m * level_to_rms(self.level) * cos2_ramp(n, int(round(self.ramp * self.fs)))
            out[i0:i0 + nv] += self.vowel(name) * level_to_rms(self.level + float(snr_db))
        return out
