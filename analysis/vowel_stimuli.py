'''
Stage-1 checks of the vowel-in-noise stimuli (cgsim.stimuli.speech) for the
overview page: artifacts/vowel_pipeline/stim/.

For every adult token:
  - nucleus window vs the marked nucleus and steady-state times (timedata.dat),
  - F0 and steady-state F1-F3 (vowdata.dat) for reference,
  - measured vowel level in quiet and at each SNR, and measured masker level
    over the vowel window (masker token 0), against the intended values.
Corpus-wide:
  - corpus long-term spectrum (target) vs the spectrum of generated maskers.
Per token (small files, loaded on demand by the page):
  - the whole /hVd/ waveform envelope with the window, the 170-ms nucleus
    waveform, and its 1/12-octave spectrum with F1-F3 marked;
  - the stimulus waveform at each SNR (decimated envelope).

Usage:  python vowel_stimuli.py
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vowel_paper as vp
import numpy as np
from scipy import signal

from cgsim.stimuli.common import P_REF
from cgsim.stimuli.speech import CORPUS_FS, IPA, VOWELS, WORDS

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'artifacts',
                   'vowel_pipeline', 'stim')


def db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) / P_REF))


def r(x, d=2):
    a = np.round(np.asarray(x, float), d)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel()] if a.ndim else (None if not np.isfinite(a) else float(a))


def vowdata(corpus):
    out = {}
    with open(corpus.root / 'vowdata.dat') as fh:
        for line in fh:
            p = line.split()
            if len(p) == 16 and p[0][:1] in 'mwbg' and p[0][3:5] in VOWELS:
                v = [float(x) for x in p[1:]]
                out[p[0]] = {'dur_ms': v[0], 'f0': v[1], 'F1': v[2], 'F2': v[3], 'F3': v[4]}
    return out


def octave_spectrum(x, fs, frac=12, fmin=100, fmax=8000):
    f, p = signal.welch(x, fs, nperseg=min(len(x), 1024), noverlap=None)
    centres = fmin * 2 ** (np.arange(int(np.log2(fmax / fmin) * frac) + 1) / frac)
    half = 2 ** (0.5 / frac)
    lev = []
    for fc in centres:
        m = (f >= fc / half) & (f < fc * half)
        lev.append(10 * np.log10(p[m].sum() * (f[1] - f[0]) + 1e-30) if m.any() else np.nan)
    lev = np.array(lev)
    return centres, lev - np.nanmax(lev)


def envelope(x, fs, step=0.001):
    n = int(round(step * fs))
    m = x[:x.size // n * n].reshape(-1, n)
    return np.sqrt(np.mean(m ** 2, 1))


def token_job(name, meta):
    t = vp.task()
    c = t.corpus
    info = c.nucleus_info(name, t.duration)
    i0, i1 = (np.array(t.analysis_window()) * t.fs).round().astype(int)
    v = t.vowel(name)
    q = t.stimulus(name)
    check = {'name': name, 'talker': name[:3], 'vowel': name[3:5], 'window': r(info['window'], 4),
             'nucleus': r(info['nucleus'], 4), 'steady': r(info['steady'], 4), 'inside': info['inside'],
             'quiet_db': round(db(q[i0:i1]), 3), **meta.get(name, {})}
    lev = {}
    from cgsim.stimuli.speech import cos2_ramp
    n = int(round(t.masker_duration * t.fs))
    for snr in vp.SNRS:
        s = t.stimulus(name, snr, 0)
        # Regenerate the masker independently of the mixing code; the rest is the vowel.
        m = t.masker.generate(n, t.fs, t.masker_rng(name, snr, 0)) * 10 ** (t.level / 20) * P_REF
        m = m * cos2_ramp(n, int(round(t.ramp * t.fs)))
        lev[str(snr)] = {'vowel_db': round(db((s - m)[i0:i1]), 3), 'masker_db': round(db(m[i0:i1]), 3),
                         'outside_vowel_max': float(np.abs((s - m)[np.r_[0:i0, i1:n]]).max())}
    check['levels'] = lev
    # page detail
    x = c.waveform(name)
    whole_env = envelope(x / np.abs(x).max(), CORPUS_FS)
    nuc = c.nucleus(name, t.duration)
    fc, spec = octave_spectrum(nuc, CORPUS_FS)
    stims = {}
    for snr in [None] + vp.SNRS:
        s = t.stimulus(name, snr, 0)
        stims['quiet' if snr is None else str(snr)] = r(20 * np.log10(envelope(s, t.fs) / P_REF + 1e-9), 1)
    detail = {'check': check, 'whole_env': r(whole_env, 4), 'whole_dur': x.size / CORPUS_FS,
              'nucleus': r(nuc[::2] / np.abs(nuc).max(), 3), 'nucleus_fs': CORPUS_FS / 2,
              'spec_f': r(fc, 1), 'spec_db': r(spec, 1), 'stim_env_db': stims}
    with open(os.path.join(OUT, f'{name}.json'), 'w') as fh:
        json.dump(detail, fh, separators=(',', ':'))
    return check


def masker_check():
    t = vp.task()
    rng = np.random.default_rng(5)
    n = int(t.masker_duration * t.fs)
    acc = None
    for _ in range(40):
        f, p = signal.welch(t.masker.generate(n, t.fs, rng), t.fs, nperseg=2 ** 15)
        acc = p if acc is None else acc + p
    p = acc / 40
    target = t.masker.magnitude(f) ** 2
    band = (f >= 100) & (f <= 8000)
    ref = np.median(10 * np.log10(p[band] / target[band]))
    fc = 100 * 2 ** (np.arange(0, 6.5 * 12 + 1) / 12)
    half = 2 ** (1 / 24)

    def oct(spec):
        return [10 * np.log10(spec[(f >= x / half) & (f < x * half)].mean()) for x in fc]
    gen, tgt = np.array(oct(p)) - ref, np.array(oct(target))
    off = np.nanmax(tgt)
    return {'f': r(fc, 1), 'target_db': r(tgt - off, 2), 'generated_db': r(gen - off, 2)}


def main():
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True)
    meta = vowdata(vp.task().corpus)
    names = vp.adult_tokens()
    checks = Parallel(n_jobs=12, verbose=2, batch_size=8)(delayed(token_job)(n, {n: meta.get(n, {})}) for n in names)
    index = {'vowels': list(VOWELS), 'ipa': [IPA[v] for v in VOWELS], 'words': [WORDS[v] for v in VOWELS],
             'snrs': vp.SNRS, 'task': vp.task().config(), 'checks': checks, 'masker': masker_check()}
    with open(os.path.join(OUT, 'index.json'), 'w') as fh:
        json.dump(index, fh, separators=(',', ':'))
    vq = np.array([c['quiet_db'] for c in checks])
    ve = np.array([[c['levels'][str(s)]['vowel_db'] - (70 + s) for s in vp.SNRS] for c in checks])
    me = np.array([[c['levels'][str(s)]['masker_db'] - 70 for s in vp.SNRS] for c in checks])
    print('tokens', len(checks), 'outside nucleus', sum(not c['inside'] for c in checks))
    print('quiet level error max', np.abs(vq - 70).max(), 'vowel level error max', np.abs(ve).max())
    print('masker level over vowel window: mean', me.mean().round(3), 'SD', me.std().round(3))


if __name__ == '__main__':
    main()
