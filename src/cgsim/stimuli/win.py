'''
Words-in-Noise (WIN) test (Wilson 2003; Wilson & Burks 2005; Wilson & McArdle
2007) from the VA "Speech Recognition and Identification Materials, Disc 4.0".

Source
------
Tracks 25-32 of Disc 4.0 (44.1 kHz stereo): List 1 (tracks 25, 27, 29, 31)
and List 2 (26, 28, 30, 32), four randomizations each. Every track has 35
items: the carrier phrase "say the word" and an NU-6 word spoken by a woman,
5 words at each signal-to-babble ratio from 24 to 0 dB in 4-dB steps. The
left channel has the words in continuous multitalker babble; the right
channel has the same words in quiet at a constant level (monitor).

What the extraction found (and relies on)
-----------------------------------------
- The test channel is the monitor word times one gain per word plus babble:
  no lag, no filter difference. Subtracting the scaled monitor word leaves
  babble at the level of the babble between words, with no trace of the
  word's envelope.
- The randomizations reuse the same 35 recordings per list, in a new order
  within each SNR block. Each item carries its own ~4-s babble chunk (from
  ~1 s before the utterance to ~3 s after it), so tracks 25 and 26 hold all
  70 unique items and their babble.
- The booklet's word lists have typos (e.g. TON/TIME, GATE/GET, READ twice),
  so each recording's label is the majority over the four randomizations;
  the votes are kept in the index.

:func:`extract` writes, under ``out``:
  ``index.json``          one entry per unique item (word, list, nominal SNR,
                          gains, label votes, times) and the checks.
  ``words/<WORD>.wav``    monitor utterance (carrier + word), 0.1-s padding.
  ``babble/<WORD>.wav``   the item's babble with the word removed, from 1.0 s
                          before the utterance onset to 2.9 s after it.
  ``babble_list<k>.wav``  continuous babble of track 25 (k=1) / 26 (k=2),
                          words removed (2.0 to 142.8 s of the track).
All files are float32 at 44.1 kHz.

Levels
------
For each item the disc applies gain g to the monitor word so that it sits at
the nominal S/B. ``scale_0db`` = g / 10**(snr/20) / babble RMS (mean over the
four randomizations) is the factor that puts the monitor word at a nominal
0-dB S/B against unit-RMS babble, so the disc's word-to-word levels and its
S/B convention (vu peaks: the RMS S/B over the word is ~3 dB below nominal)
carry over unchanged.
'''
import functools
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .common import level_to_rms
from .speech import Masker, cos2_ramp, make_masker, register_masker, resample_to


def _memo(method):
    '''
    Cache a method's results on the instance (functools.lru_cache on a method
    keeps every instance alive: a fresh unpickled copy per joblib task leaks).
    '''
    @functools.wraps(method)
    def wrapper(self, *args):
        memo = self.__dict__.setdefault('_memo', {})
        key = (method.__name__,) + args
        if key not in memo:
            memo[key] = method(self, *args)
        return memo[key]
    return wrapper


SOURCE_FS = 44100
SNRS = (24, 20, 16, 12, 8, 4, 0)
TRACK_LIST = {25: 1, 27: 1, 29: 1, 31: 1, 26: 2, 28: 2, 30: 2, 32: 2}
REFERENCE_TRACK = {1: 25, 2: 26}

#: Word lists as printed in the Disc 4.0 booklet (pp. 15-18), 5 words per SNR
#: from 24 to 0 dB. Typos included on purpose; labels are voted (see module doc).
BOOKLET = {
    25: 'PAIN YOUTH WHEAT DODGE COOL DITCH RING KICK CHAIR LUCK BASE WIRE RED TON JUDGE '
        'HATE SHACK TOOL VOICE RUSH TURN YOUNG BITE PICK HALF FAR LEARN TALK MODE NOTE '
        'GAZE LIFE GATE READ BATH',
    26: 'FOOD ROAD JUICE LATE HIRE TIRE SUCH SHAWL HAZE GUN LIVE DATE GAS HAVE DOG '
        'GOOD SEARCH PASS WITCH CHIEF SOUR DOLL DEEP SOAP MAKE BEG MESS LONG MOUSE SHEEP '
        'BACK DAB KILL NICE CALM',
    27: 'WHEAT PAIN YOUTH DODGE COOL DITCH KICK LUCK CHAIR RING WIRE TIME RED JUDGE BASE '
        'RUSH VOICE TOOL SHACK HATE BITE PICK YOUNG TURN HALF TALK NOTE MOOD LEARN FAR '
        'BATH GAZE READ READ LIFE',
    28: 'ROAD LATE FOOD JUICE HIRE GUN TIRE HAZE SUCH SHAWL DOG DATE HAVE LIVE GAS '
        'WITCH GOOD SEARCH PASS CHIEF MAKE DOLL SOUR DEEP SOAP BEG MOUSE MESS LONG SHEEP '
        'BACK CALM DAB NICE KILL',
    29: 'COOL DODGE WHEAT PAIN YOUTH LUCK CHAIR RING DITCH KICK JUDGE RED BASE WIRE TIME '
        'HATE VOICE SHACK TOOL RUSH HALF PICK YOUNG BITE TURN NOTE MOOD FAR TALK LEARN '
        'BATH GAZE GET LIFE READ',
    30: 'HIRE FOOD ROAD LATE JUICE HAZE SUCH TIRE SHAWL GUN DATE DOG LIVE HAVE GAS '
        'PASS GOOD WITCH CHIEF SEARCH MAKE SOUR DEEP DOLL SOAP LONG SHEEP BEG MOUSE MESS '
        'BACK NICE CALM DAB KILL',
    31: 'PAIN WHEAT COOL DODGE YOUTH KICK LUCK DITCH CHAIR RING JUDGE TIME BASE RED WIRE '
        'RUSH TOOL VOICE SHACK HATE PICK YOUNG TURN HALF BITE MOOD TALK LEARN FAR NOTE '
        'READ LIFE BATH GET GAZE',
    32: 'FOOD JUICE HIRE LATE ROAD GUN SUCH SHAWL HAZE TIRE DATE GAS DOG HAVE LIVE '
        'CHIEF PASS WITCH GOOD SEARCH DEEP MAKE SOAP DOLL SOUR MOUSE SHEEP MESS BEG LONG '
        'NICE KILL DAB BACK CALM',
}

PAD = 0.1                  # s around each monitor utterance in words/<WORD>.wav
BABBLE_PRE, BABBLE_POST = 1.0, 2.9   # s of item babble before / after the utterance onset
BABBLE_RANGE = (2.0, 142.8)          # s of each track with babble


def default_win_dir():
    '''
    Extracted WIN directory: ``CGSIM_WIN``, else ``<CGSIM_ROOT>/stimuli_download/va_cds/win_extracted``.
    '''
    path = os.environ.get('CGSIM_WIN')
    if path:
        return Path(path)
    root = os.environ.get('CGSIM_ROOT')
    if root is None:
        raise RuntimeError('Set CGSIM_WIN (or CGSIM_ROOT) to locate the extracted WIN materials')
    return Path(root) / 'stimuli_download' / 'va_cds' / 'win_extracted'


# ----------------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------------
def _envelope(x, fs, win=0.01):
    w = max(int(win * fs), 1)
    return np.sqrt(np.convolve(x ** 2, np.ones(w) / w, 'same'))


def utterances(monitor, fs, threshold=0.01, gap=0.25, min_dur=0.1):
    '''
    (onset, offset) samples of each utterance on the monitor channel: 10-ms RMS
    above ``threshold`` x its maximum, gaps shorter than ``gap`` s merged.
    '''
    e = _envelope(monitor, fs)
    idx = np.flatnonzero(e > threshold * e.max())
    parts = np.split(idx, np.flatnonzero(np.diff(idx) > gap * fs) + 1)
    return [(int(p[0]), int(p[-1]) + 1) for p in parts if len(p) > min_dur * fs]


def target_onset(utt, fs, anchor=(0.20, 0.40), peak_after=0.12, search_after=0.20, drop_db=6.0,
                 delay=0.03):
    '''
    Onset (s from the utterance start) of the target word after "say the word".

    Anchor: the deepest 20-ms RMS dip in ``anchor`` (s), between "say" and
    "the" (/ð/ is weak; ~20 dB down in every item). The /d/ closure of "word"
    is the first frame, at least ``search_after`` after the anchor, more than
    ``drop_db`` below the running peak taken from ``peak_after`` after the
    anchor; the target window starts ``delay`` later. Errs late rather than
    early, so no carrier vowel (which differs between items and would
    identify them) enters the window.
    '''
    hop = int(0.01 * fs)
    db = 20 * np.log10(_envelope(utt, fs, 0.02)[::hop] + 1e-12)
    t = np.arange(len(db)) * hop / fs
    m = np.flatnonzero((t >= anchor[0]) & (t <= anchor[1]))
    a = t[m[np.argmin(db[m])]]
    i = int(np.searchsorted(t, a + peak_after))
    peak = np.maximum.accumulate(db[i:])
    k = np.flatnonzero((db[i:] < peak - drop_db) & (t[i:] >= a + search_after))
    if not len(k):
        raise RuntimeError('no closure found after the carrier')
    return float(t[i + k[0]]) + delay


def _load(path):
    fs, x = wavfile.read(path)
    if fs != SOURCE_FS:
        raise ValueError(f'{path}: expected {SOURCE_FS} Hz, got {fs}')
    x = x.astype(float) / (32768.0 if x.dtype == np.int16 else 1.0)
    return x[:, 0], x[:, 1]


def separate(test, monitor, fs):
    '''
    Utterances, per-utterance gains and babble (test channel with every
    utterance's scaled monitor copy removed) of one track.
    '''
    utts = utterances(monitor, fs)
    babble = test.copy()
    gains, checks, envs = [], [], []
    pad = int(0.05 * fs)
    for a, b in utts:
        a0, b0 = a - pad, b + pad
        r = monitor[a0:b0]
        g = float(test[a0:b0] @ r / (r @ r))
        babble[a0:b0] -= g * r
        res = babble[a0:b0]
        gap = test[max(a0 - int(1.0 * fs), 0):a0 - int(0.2 * fs)]
        envs.append((_envelope(res, fs, 0.02), _envelope(r, fs, 0.02)))
        checks.append({'residual_minus_gap_db': float(10 * np.log10(np.mean(res ** 2) / np.mean(gap ** 2)))})
        gains.append(g)
    # Envelope correlation of each residual with its own word, and (null) with the next item's word.
    for k, (er, ew) in enumerate(envs):
        en = envs[(k + 1) % len(envs)][1]
        n = min(len(er), len(en))
        checks[k]['residual_word_envelope_r'] = float(np.corrcoef(er, ew)[0, 1])
        checks[k]['residual_other_word_envelope_r'] = float(np.corrcoef(er[:n], en[:n])[0, 1])
    return utts, np.array(gains), babble, checks


def _match(clips_ref, clips):
    '''
    Index into ``clips_ref`` of each clip in ``clips`` (max normalized cross-correlation).
    '''
    out, rs = [], []
    for c in clips:
        r = [np.abs(signal.correlate(c, u, 'full', method='fft')).max() / np.sqrt((c @ c) * (u @ u))
             for u in clips_ref]
        out.append(int(np.argmax(r)))
        rs.append(float(np.max(r)))
    return out, rs


def extract(src, out):
    '''
    Extract the WIN words and babble from ``src`` (Track_25.wav ... Track_32.wav)
    into ``out``. Returns the index dict (also written to ``out/index.json``).
    '''
    src, out = Path(src), Path(out)
    (out / 'words').mkdir(parents=True, exist_ok=True)
    (out / 'babble').mkdir(parents=True, exist_ok=True)
    fs = SOURCE_FS
    tracks = {}
    for n in sorted(TRACK_LIST):
        L, R = _load(src / f'Track_{n}.wav')
        utts, gains, babble, checks = separate(L, R, fs)
        if len(utts) != 35:
            raise RuntimeError(f'track {n}: found {len(utts)} utterances, expected 35')
        b0, b1 = (int(t * fs) for t in BABBLE_RANGE)
        tracks[n] = {'L': L, 'R': R, 'utts': utts, 'gains': gains, 'babble': babble, 'checks': checks,
                     'babble_rms': float(np.sqrt(np.mean(babble[b0:b1] ** 2)))}
    clip = lambda t, a, b: tracks[t]['R'][a:b]
    items = []
    for lst, ref in REFERENCE_TRACK.items():
        T = tracks[ref]
        ref_clips = [clip(ref, a, b) for a, b in T['utts']]
        votes = [dict() for _ in ref_clips]
        pos = [dict() for _ in ref_clips]
        scales = [dict() for _ in ref_clips]
        match_r = []
        for n in [t for t, l in TRACK_LIST.items() if l == lst]:
            labels = BOOKLET[n].split()
            idx, rs = (list(range(35)), [1.0] * 35) if n == ref else _match(
                ref_clips, [clip(n, a, b) for a, b in tracks[n]['utts']])
            if sorted(idx) != list(range(35)):
                raise RuntimeError(f'track {n}: utterances do not map one-to-one onto track {ref}')
            match_r += rs
            for p, i in enumerate(idx):
                if p // 5 != i // 5:
                    raise RuntimeError(f'track {n} item {p + 1} matched an item of another SNR block')
                votes[i][n] = labels[p]
                pos[i][n] = p + 1
                snr = SNRS[p // 5]
                scales[i][n] = tracks[n]['gains'][p] / 10 ** (snr / 20) / tracks[n]['babble_rms']
        for i, (a, b) in enumerate(T['utts']):
            label, count = Counter(votes[i].values()).most_common(1)[0]
            snr = SNRS[i // 5]
            # monitor utterance with padding
            p0, p1 = a - int(PAD * fs), b + int(PAD * fs)
            utt = T['R'][p0:p1]
            onset, rule = target_onset(T['R'][a:b], fs), 'drop 6 dB'
            if (b - a) / fs - onset < 0.35:
                # glide after /d/ (e.g. "word wire"): the closure dips only ~5-7 dB
                onset, rule = target_onset(T['R'][a:b], fs, drop_db=5.0), 'drop 5 dB (target < 0.35 s at 6 dB)'
            items.append({'word': label, 'list': lst, 'item': i + 1, 'snr': snr, 'votes': votes[i],
                          'vote_count': count, 'positions': pos[i],
                          'gain_db': {t: float(20 * np.log10(tracks[t]['gains'][pos[i][t] - 1])) for t in pos[i]},
                          'scale_0db': float(np.mean(list(scales[i].values()))),
                          'scale_0db_spread_db': float(np.ptp(20 * np.log10(list(scales[i].values())))),
                          'utterance': [PAD, PAD + (b - a) / fs], 'target_onset': PAD + onset,
                          'onset_rule': rule,
                          'babble_word_onset': BABBLE_PRE,
                          'check': T['checks'][i]})
            wavfile.write(out / 'words' / f'{label}.wav', fs, utt.astype(np.float32))
            c0, c1 = a - int(BABBLE_PRE * fs), a + int(BABBLE_POST * fs)
            wavfile.write(out / 'babble' / f'{label}.wav', fs, T['babble'][c0:c1].astype(np.float32))
        b0, b1 = (int(t * fs) for t in BABBLE_RANGE)
        wavfile.write(out / f'babble_list{lst}.wav', fs, T['babble'][b0:b1].astype(np.float32))
    words = [it['word'] for it in items]
    dup = [w for w, c in Counter(words).items() if c > 1]
    if dup:
        raise RuntimeError(f'duplicate labels after voting: {dup}')
    allc = [c for n in tracks for c in tracks[n]['checks']]
    index = {'source': 'VA Speech Recognition and Identification Materials, Disc 4.0, tracks 25-32',
             'fs': fs, 'snrs': list(SNRS), 'pad': PAD, 'babble_pre': BABBLE_PRE, 'babble_post': BABBLE_POST,
             'babble_range': list(BABBLE_RANGE),
             'babble_rms': {n: tracks[n]['babble_rms'] for n in tracks},
             'items': items,
             'checks': {'min_match_r': float(min(match_r)),
                        'residual_minus_gap_db_mean': float(np.mean([c['residual_minus_gap_db'] for c in allc])),
                        'residual_minus_gap_db_sd': float(np.std([c['residual_minus_gap_db'] for c in allc])),
                        'residual_word_envelope_r_median': float(np.median([c['residual_word_envelope_r'] for c in allc])),
                        'residual_word_envelope_r_max': float(np.max([c['residual_word_envelope_r'] for c in allc])),
                        'null_other_word_envelope_r_median': float(np.median([c['residual_other_word_envelope_r'] for c in allc])),
                        'null_other_word_envelope_r_max': float(np.max([c['residual_other_word_envelope_r'] for c in allc])),
                        'target_shorter_than_0.25s': [it['word'] for it in items
                                                      if it['utterance'][1] - it['target_onset'] < 0.25],
                        'label_disagreements': {it['word']: it['votes'] for it in items if it['vote_count'] < 4}}}
    json.dump(index, open(out / 'index.json', 'w'), indent=1)
    return index


# ----------------------------------------------------------------------------
# Corpus
# ----------------------------------------------------------------------------
class WinCorpus:
    '''
    The extracted WIN materials (see :func:`extract`).
    '''

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else default_win_dir()
        self.index = json.load(open(self.root / 'index.json'))
        self.items = {it['word']: it for it in self.index['items']}
        self.words = [it['word'] for it in self.index['items']]    # List 1 then List 2, by SNR block
        self.fs = int(self.index['fs'])

    @property
    def digest(self):
        '''
        Short hash of index.json (changes if the extraction changes).
        '''
        return hashlib.sha1((self.root / 'index.json').read_bytes()).hexdigest()[:12]

    def list_words(self, lst):
        return [w for w in self.words if self.items[w]['list'] == lst]

    @_memo
    def utterance(self, word):
        '''
        Monitor recording of ``word`` (carrier + word, padded), float.
        '''
        fs, x = wavfile.read(self.root / 'words' / f'{word}.wav')
        return x.astype(float)

    @_memo
    def item_babble(self, word):
        fs, x = wavfile.read(self.root / 'babble' / f'{word}.wav')
        return x.astype(float)

    @_memo
    def babble(self, lst):
        '''
        Continuous babble of list ``lst`` (1 or 2), words removed.
        '''
        fs, x = wavfile.read(self.root / f'babble_list{lst}.wav')
        return x.astype(float)


# ----------------------------------------------------------------------------
# Masker
# ----------------------------------------------------------------------------
@register_masker('win_babble')
class WinBabble(Masker):
    '''
    The WIN multitalker babble (words removed), random segments.

    Parameters
    ----------
    lists : sequence of int
        Which lists' babble to draw from (1, 2 or both; the two do not overlap).
    fmax : float
        Low-pass (8th-order Butterworth, zero phase) at this frequency (Hz)
        when below the 22.05-kHz Nyquist frequency of the recording.
    root : path, optional
        Extracted WIN directory (default :func:`default_win_dir`).
    '''

    def __init__(self, lists=(1, 2), fmax=SOURCE_FS / 2, root=None, corpus=None):
        self.lists = tuple(int(k) for k in lists)
        self.fmax = float(fmax)
        self.win = WinCorpus(root)

    def config(self):
        return {'type': 'win_babble', 'lists': list(self.lists), 'fmax': self.fmax, 'source': self.win.digest}

    @functools.cached_property
    def pool(self):
        return np.concatenate([self.win.babble(k) for k in self.lists])

    def generate(self, n, fs, rng):
        src_fs = self.win.fs
        margin = 256
        m = int(np.ceil(n * src_fs / fs)) + 2 * margin
        start = int(rng.integers(0, len(self.pool) - m))
        x = self.pool[start:start + m]
        if self.fmax < src_fs / 2:
            x = signal.sosfiltfilt(signal.butter(8, self.fmax, fs=src_fs, output='sos'), x)
        y = resample_to(x, src_fs, fs)
        k = int(round(margin * fs / src_fs))
        y = y[k:k + n]
        return y / np.sqrt(np.mean(y ** 2))


# ----------------------------------------------------------------------------
# Task
# ----------------------------------------------------------------------------
class WordsInNoise:
    '''
    Identification of the 70 WIN words in babble.

    Each stimulus is babble (``lead`` before the word, ``tail`` after the word
    window, ``ramp`` cos^2 ramps) with the word at a nominal S/B ``snr_db`` on
    the WIN scale (see module doc). Every word sits in a window of the same
    length (the longest word), so all stimuli have the same duration.

    Parameters
    ----------
    fs : float
        Output rate (Hz; BEZ2018: 100 kHz).
    level : float
        Babble level (dB SPL, RMS). Wilson's WIN protocol fixes the babble at
        80 dB SPL and varies the words from 104 to 80 dB SPL.
    quiet_level : float, optional
        Babble-equivalent level for quiet: the word is presented as at 0-dB
        S/B against babble at this level, without the babble (default ``level``).
    carrier : bool
        Include "say the word" (window from the utterance onset) or not
        (window from the target-word onset, 5-ms onset ramp).
    lead, tail, ramp : float
        Babble before the window, after it, and its ramps (s).
    masker : dict or str
        Masker spec (default the WIN babble); any :func:`make_masker` spec.
    lowpass : float, optional
        Upper frequency limit (Hz) of word and masker.
    seed : int
        Base seed of the masker segments.
    root : path, optional
        Extracted WIN directory.
    '''
    name = 'words_in_noise'
    version = '1'

    def __init__(self, fs=100e3, level=80.0, quiet_level=None, carrier=False, lead=0.25, tail=0.05,
                 ramp=0.01, masker=None, lowpass=None, seed=0, root=None):
        self.fs = float(fs)
        self.level = float(level)
        self.quiet_level = float(level if quiet_level is None else quiet_level)
        self.carrier = bool(carrier)
        self.lead, self.tail, self.ramp = float(lead), float(tail), float(ramp)
        self.lowpass = None if lowpass is None else float(lowpass)
        self.seed = int(seed)
        self.corpus = WinCorpus(root)
        masker = {'type': 'win_babble', 'root': str(self.corpus.root)} if masker is None else masker
        self.masker = make_masker(masker)
        if self.lowpass is not None:
            self.masker.fmax = min(self.masker.fmax, self.lowpass)
        self.words = list(self.corpus.words)
        self.window = max(self._span(w)[1] - self._span(w)[0] for w in self.words)

    def _span(self, word):
        it = self.corpus.items[word]
        start = it['utterance'][0] if self.carrier else it['target_onset']
        return start, it['utterance'][1] + 0.02

    def config(self):
        return {'task': self.name, 'version': self.version, 'fs': self.fs, 'level': self.level,
                'quiet_level': self.quiet_level, 'carrier': self.carrier, 'lead': self.lead,
                'tail': self.tail, 'ramp': self.ramp, 'window': self.window,
                'masker': self.masker.config(), 'lowpass': self.lowpass, 'seed': self.seed,
                'source': self.corpus.digest}

    @property
    def key(self):
        return hashlib.sha1(json.dumps(self.config(), sort_keys=True).encode()).hexdigest()[:16]

    @property
    def duration(self):
        return self.lead + self.window + self.tail

    def analysis_window(self):
        '''
        (start, end) in s of the word window within the stimulus.
        '''
        return self.lead, self.lead + self.window

    @_memo
    def word(self, word):
        '''
        ``word`` in its window at ``fs``, scaled to a nominal 0-dB S/B against unit-RMS babble.
        '''
        src = self.corpus.fs
        x = self.corpus.utterance(word)
        a, b = self._span(word)
        x = x[int(round(a * src)):int(round(b * src))].copy()     # the recording is cached
        if self.lowpass is not None:
            x = signal.sosfiltfilt(signal.butter(8, self.lowpass, fs=src, output='sos'), x)
        if not self.carrier:
            # 5-ms onset ramp where the word is cut from the carrier
            r = int(0.005 * src)
            x[:r] *= np.sin(0.5 * np.pi * (np.arange(r) + 0.5) / r) ** 2
        y = resample_to(x, src, self.fs)
        nw = int(round(self.window * self.fs))
        out = np.zeros(nw)
        out[:min(nw, len(y))] = y[:nw]
        return out * self.corpus.items[word]['scale_0db']

    def masker_rng(self, word, snr_db, token):
        tag = int(hashlib.sha1(f'{word}|{snr_db:g}'.encode()).hexdigest()[:8], 16)
        return np.random.default_rng([self.seed, tag, int(token)])

    def stimulus(self, word, snr_db=None, token=0):
        '''
        Waveform (Pa) of ``word`` at nominal S/B ``snr_db`` (None = quiet), masker sample ``token``.
        '''
        n = int(round(self.duration * self.fs))
        i0 = int(round(self.lead * self.fs))
        w = self.word(word)
        out = np.zeros(n)
        if snr_db is None:
            out[i0:i0 + len(w)] = w * level_to_rms(self.quiet_level)
            return out
        m = self.masker.generate(n, self.fs, self.masker_rng(word, snr_db, token))
        out += m * level_to_rms(self.level) * cos2_ramp(n, int(round(self.ramp * self.fs)))
        out[i0:i0 + len(w)] += w * level_to_rms(self.level) * 10 ** (float(snr_db) / 20)
        return out

    def clinical_stimulus(self, word):
        '''
        The disc item: carrier + word over its own babble chunk at its nominal
        S/B, babble at ``level``. Returns (waveform at ``fs``, nominal S/B,
        utterance onset in s).
        '''
        it = self.corpus.items[word]
        src = self.corpus.fs
        bab = self.corpus.item_babble(word)
        utt = self.corpus.utterance(word)
        # babble relative to the RMS of its whole track (the reference of scale_0db)
        ref = REFERENCE_TRACK[it['list']]
        x = bab / self.corpus.index['babble_rms'][str(ref)]
        seg = utt * it['scale_0db'] * 10 ** (it['snr'] / 20)
        k = int(round((it['babble_word_onset'] - it['utterance'][0]) * src))   # utterance clip starts PAD early
        x[k:k + len(seg)] += seg[:len(x) - k]
        return (resample_to(x, src, self.fs) * level_to_rms(self.level), it['snr'],
                it['babble_word_onset'])
