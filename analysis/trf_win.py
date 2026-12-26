'''
Subcortical temporal response function (speech ABR / MLR-latency TRF) on the WIN IC configuration.

Model front end, IC and output stage as click_mlr_win.py (carney2015; CN/IC at 20 kHz; tanh output
stage at g = 1, applied per IC unit; expected rates, no noise).

Stimuli (each processed as an independent epoch, with 0.1 s of silence appended so responses do
not wrap in the circular deconvolution):
  words   the 70 WIN words in quiet, exactly as win_paper.py presents them (same waveform, so the
          condensation-polarity periphery comes from the WIN cache); one epoch per word.
  babble  the WIN List-1 babble (words removed), cut into consecutive 2-s epochs with 10-ms ramps,
          scaled so the whole track is at the WIN babble level.
  Both polarities; TRFs are computed per polarity and averaged (as in Shan et al. 2024).

Simulated scalp EEG (cgsim.evoked 'unitary_kernels' weights from the click calibration,
click_mlr_win/evoked_config.json; no LLR, no recording noise):
  eeg = w_I * sum_CF AN + w_III * sum_CF CN + w_V * sum(BE 64-Hz units)
        + sum_k w_k * (IC drive * Gaussian unitary response k),   k in {Na, Pa}
  where the IC drive is the sum of all 600 output units. No band-pass on the components.

Regressor: NH auditory-nerve output (sum over CF of the HSR rate) for the same epoch and polarity,
mean removed (the "ANM regressor" of Shan et al. 2024). The same NH regressor is used for the HL
EEG, as in experiments.

TRF: frequency-domain deconvolution over epochs (Maddox & Lee 2018),
  w = IFFT( sum_e conj(X_e) Y_e / sum_e |X_e|^2 ), lags -10 to 60 ms.

Caches: periphery in vowel_paper.PCACHE; per-epoch generator signals in OUT/stage_cache.
Results: OUT/trf.npz (kernels), OUT/trf_peaks.csv.

Usage: python trf_win.py run [n_jobs]
'''
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import click_mlr_win as cm              # noqa: E402  (sets carney2015; central_cfg, output_stage, vp, wp)

vp, wp = cm.vp, cm.wp
OUT = r'D:\OHSU\cg-simulations\results\trf_win'
STAGE_CACHE = os.path.join(OUT, 'stage_cache')
EVOKED_CFG = r'D:\OHSU\cg-simulations\results\click_mlr_win\evoked_config.json'
HEARING = ['NH', 'mehraei_hi']
S_LIST = [1.4, 0.9]                     # reference S and the S that minimises the HL WIN 50% point
POLARITIES = [1, -1]
G = 1.0
FS_C = cm.FS_C
PAD = 0.1                               # s of silence appended to every epoch
#: LibriSpeech only: each epoch is simulated after LIBRI_LEAD s of the audio that precedes it (the end
#: of the previous epoch, as presented, or silence for the first), and that lead-in is discarded. This
#: removes the model's start-up transient and gives each epoch an adapted state, as in continuous listening.
#: The stimulus regressors are unchanged.
LIBRI_LEAD = 1.0
BABBLE_EPOCH, BABBLE_N, RAMP = 2.0, 30, 0.01
LAGS = (-0.010, 0.060)


#: LibriSpeech (dev-clean): male readers, reader by reader, utterances in sorted order; utterances longer than
#: LIBRI_MAX_EPOCH s are split at the quietest 20-ms frame within 1 s of each equal-length cut, so epochs
#: fall at pauses. Each epoch is scaled to the presentation level (RMS).
#: Kinds: 'libri[LEVEL][_MINUTES]', e.g. 'libri65_20' = 65 dB SPL, first 20 min. LEVEL defaults to the WIN
#: level, MINUTES to 20 ('libri' = WIN level, 20 min). The epoch list is fixed and a run uses its first
#: MINUTES (whole utterances), so a longer run reuses every epoch a shorter one already simulated.
#: Stage caches are shared by all kinds with the same level.
LIBRI_ROOT = r'D:\OHSU\cg-simulations\LibriSpeech\dev-clean'
#: male dev-clean readers (about 8 min each). Order is fixed: the first three were simulated first, so
#: append new readers at the end, never reorder (epoch indices name the stage caches).
LIBRI_SPEAKERS = ['1272', '174', '251', '422', '652', '777', '2078', '2086', '2428', '2803', '2902', '3000',
                  '3170', '3752', '5536', '5694', '6241', '6295', '7976', '8297']
LIBRI_MINUTES, LIBRI_MAX_EPOCH = 20.0, 8.0
#: older names, kept so existing result files keep their meaning
LIBRI_ALIASES = {'libri5': 'libri_5', 'libri65': 'libri65_5'}
_libri = {}


def libri_spec(kind):
    '''(level dB SPL or None for the WIN level, minutes) for a LibriSpeech kind, or None.'''
    m = re.fullmatch(r'libri(\d+(?:\.\d+)?)?(?:_(\d+(?:\.\d+)?))?', LIBRI_ALIASES.get(kind, kind))
    if not m:
        return None
    return (float(m[1]) if m[1] else None), (float(m[2]) if m[2] else LIBRI_MINUTES)


def libri_epochs():
    '''[(flac path, start sample, stop sample, utterance number)] at the 16-kHz source rate, all files.'''
    if 'epochs' in _libri:
        return _libri['epochs']
    import glob
    import soundfile
    out = []
    files = [f for spk in LIBRI_SPEAKERS
             for f in sorted(glob.glob(os.path.join(LIBRI_ROOT, spk, '*', '*.flac')))]
    for u, f in enumerate(files):
        x, fs = soundfile.read(f)
        n, m = len(x), int(LIBRI_MAX_EPOCH * fs)
        cuts = [0]
        k = int(np.ceil(n / m))
        if k > 1:
            fr = int(0.02 * fs)
            e = np.sqrt(np.convolve(x ** 2, np.ones(fr) / fr, 'same'))
            for j in range(1, k):
                c = j * n // k
                lo, hi = max(c - fs, cuts[-1] + fs), min(c + fs, n - fs)
                cuts.append(int(lo + np.argmin(e[lo:hi])) if hi > lo else c)
        cuts.append(n)
        for a0, a1 in zip(cuts[:-1], cuts[1:]):
            out.append((os.path.relpath(f, LIBRI_ROOT), int(a0), int(a1), u))
    _libri['epochs'] = out
    return out


def epochs(kind):
    spec = libri_spec(kind)
    if spec:
        ep, total, out = libri_epochs(), 0.0, []
        for i, (_, a, b, u) in enumerate(ep):
            if total >= 60 * spec[1] and u != ep[i - 1][3]:    # stop at an utterance boundary
                break
            out.append(i); total += (b - a) / 16000
        if total < 60 * spec[1] - 1:
            print(f'warning: {kind} asks for {spec[1]:g} min, only {total / 60:.1f} min available', flush=True)
        return out
    t = wp.task()
    return t.words if kind == 'words' else list(range(BABBLE_N))


def waveform(kind, idx, pol):
    '''Stimulus (Pa) at the WIN task's fs, with PAD s of silence appended.'''
    from scipy.signal import resample_poly
    from cgsim.stimuli.common import level_to_rms
    t = wp.task()
    if kind == 'words':
        x = t.stimulus(idx, None, 0)
    elif libri_spec(kind):
        import soundfile
        f, a0, a1, _ = libri_epochs()[idx]
        y, src = soundfile.read(os.path.join(LIBRI_ROOT, f), start=a0, stop=a1)
        y = y - y.mean()
        x = resample_poly(y, int(t.fs), int(src))
        x *= level_to_rms(libri_spec(kind)[0] or wp.LEVEL) / np.sqrt(np.mean(x ** 2))
        r = int(0.005 * t.fs)
        ramp = np.sin(0.5 * np.pi * (np.arange(r) + 0.5) / r) ** 2
        x[:r] *= ramp; x[-r:] *= ramp[::-1]
    else:
        b = t.corpus.babble(1)
        b = b * level_to_rms(wp.LEVEL) / np.sqrt(np.mean(b ** 2))
        src = t.corpus.fs
        n = int(round(BABBLE_EPOCH * src))
        x = resample_poly(b[idx * n:(idx + 1) * n], int(t.fs), int(src))
        r = int(RAMP * t.fs)
        ramp = np.sin(0.5 * np.pi * (np.arange(r) + 0.5) / r) ** 2
        x[:r] *= ramp; x[-r:] *= ramp[::-1]
    return pol * np.concatenate([x, np.zeros(int(round(PAD * t.fs)))])


def lead_waveform(kind, idx, pol):
    '''The LIBRI_LEAD s presented before a LibriSpeech epoch (Pa, WIN task fs).'''
    n = int(round(LIBRI_LEAD * wp.task().fs))
    if idx == 0:
        return np.zeros(n)
    prev = waveform(kind, idx - 1, pol)
    return np.concatenate([np.zeros(max(0, n - len(prev))), prev[-n:]])


def stage_path(kind, idx, pol, h):
    lev = None
    if libri_spec(kind):
        lev = libri_spec(kind)[0]
        kind = f'libri{lev:g}' if lev else 'libri'
    k = cm._key(vp.PERIPHERY, [cm.central_cfg(S) for S in S_LIST], G, wp.SAT_K, wp.R_MAX,
                wp.task().config(), kind, idx, pol, h, PAD, BABBLE_EPOCH, RAMP,
                *([libri_epochs()[idx][:3]] if kind.startswith('libri') else []), *([lev] if lev else []),
                *([('lead', LIBRI_LEAD)] if kind.startswith('libri') else []))
    return os.path.join(STAGE_CACHE, f'{kind}_{idx}_p{pol}_{h}_{k}.npz')


def job(kind, idx, pol, h):
    '''Generator signals for one epoch: AN and CN sums, and per S the BE-64 and IC-drive sums.'''
    path = stage_path(kind, idx, pol, h)
    if os.path.exists(path):
        return path
    from cgsim.central.carney import CarneyIC
    from cgsim.central.common import resample
    from cgsim.periphery.cache import PeripheryCache, run_cached
    t, per = wp.task(), vp.periphery()
    hp, sp = vp.profiles(h)
    w = waveform(kind, idx, pol)
    lead = 0.0
    if libri_spec(kind):
        w, lead = np.concatenate([lead_waveform(kind, idx, pol), w]), LIBRI_LEAD
    cache = PeripheryCache(vp.PCACHE)
    key = per.cache_key(w, t.fs, hp, sp)
    if not cache.has('an', key):
        run_cached(per, w, t.fs, hp, cache, sp, meta={'stimulus': f'trf_{kind}', 'item': idx, 'polarity': pol})
    an = cache.load('an', key).sel(fiber='HSR')
    fs = float(an.attrs['fs'])
    bmf = [float(b) for b in vp.CENTRAL['bmf']]
    i64 = bmf.index(64.0)
    assert vp.CENTRAL['cell_types'][0] == 'BE'
    res = {}
    for S in S_LIST:
        out = CarneyIC(**cm.central_cfg(S))._process(an.values[np.newaxis].astype(np.float32), fs,
                                                      an.cf.values, {}, np.random.default_rng(0))
        if 'I' not in res:
            an20, _ = resample(np.asarray(out['an'][0][0], float), fs, FS_C)
            res['I'] = an20.sum(0)
            res['III'] = np.asarray(out['cn'][0][0], float).sum(0)
        ic = cm.output_stage(np.asarray(out['ic'][0][0], np.float32), G)     # (type, bmf, cf, time)
        res[f'V_S{S:g}'] = ic[0, i64].sum(0)
        res[f'drive_S{S:g}'] = ic.sum((0, 1, 2))
    k0 = int(round(lead * FS_C))            # drop the lead-in
    res = {k: np.asarray(v)[k0:] for k, v in res.items()}
    n = min(len(v) for v in res.values())
    os.makedirs(STAGE_CACHE, exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **{k: np.asarray(v[:n], np.float32) for k, v in res.items()})
    os.replace(tmp, path)
    return path


def eeg(d, S, ev):
    '''Simulated scalp potential (uV) for one epoch from its generator signals.'''
    from scipy import signal
    w = ev['weights']
    n = len(d['I'])
    y = (w['abr']['I'] * d['I'] + w['abr']['III'] * d['III'] + w['abr']['V'] * d[f'V_S{S:g}'])
    drive = d[f'drive_S{S:g}'].astype(float)
    lag = np.arange(n) / FS_C
    for k, p in ev['mlr'].items():
        b = np.exp(-0.5 * ((lag - (p['latency'] - ev['ic_latency'])) / p['width']) ** 2)
        y = y + w['mlr'][k] * signal.fftconvolve(drive, b)[:n] / FS_C
    return y - y.mean()


def trf(X, Y):
    '''Frequency-domain deconvolution over epochs; returns (lags_s, kernel).'''
    Xf, Yf = np.fft.rfft(X, axis=1), np.fft.rfft(Y, axis=1)
    k = np.fft.irfft((np.conj(Xf) * Yf).sum(0) / (np.abs(Xf) ** 2).sum(0), n=X.shape[1])
    i0, i1 = int(round(LAGS[0] * FS_C)), int(round(LAGS[1] * FS_C))
    return np.arange(i0, i1) / FS_C, np.concatenate([k[i0:], k[:i1]])


def peaks(lags, k):
    '''Wave V (max, 4-12 ms) and the MLR-window peak-to-peak (Na min 12-25 ms, Pa max 22-45 ms).'''
    def ext(a, b, f):
        m = (lags >= a) & (lags <= b)
        i = f(k[m]); return float(lags[m][i] * 1e3), float(k[m][i])
    vl, va = ext(0.004, 0.012, np.argmax)
    nl, na = ext(0.012, 0.025, np.argmin)
    pl, pa = ext(0.022, 0.045, np.argmax)
    return {'V_lat_ms': vl, 'V': va, 'Na_lat_ms': nl, 'Na': na, 'Pa_lat_ms': pl, 'Pa': pa, 'NaPa': pa - na}


def run(n_jobs=4):
    import json
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True)
    ev = json.load(open(EVOKED_CFG))
    grid = [(kind, i, p, h) for kind in ('words', 'babble') for i in epochs(kind)
            for p in POLARITIES for h in HEARING]
    t0 = time.time()
    paths = Parallel(n_jobs=n_jobs, verbose=5, batch_size=1)(delayed(job)(*k) for k in grid)
    P = dict(zip(grid, paths))
    print(f'epochs: {len(grid)} in {(time.time() - t0) / 60:.1f} min', flush=True)
    rows, kern = [], {}
    for kind in ('words', 'babble'):
        items = epochs(kind)
        for h in HEARING:
            for S in S_LIST:
                ks = []
                for p in POLARITIES:
                    D = {i: np.load(P[(kind, i, p, h)]) for i in items}
                    R = {i: np.load(P[(kind, i, p, 'NH')]) for i in items}
                    n = min(min(len(D[i]['I']), len(R[i]['I'])) for i in items)
                    X = np.stack([R[i]['I'][:n] - R[i]['I'][:n].mean() for i in items])
                    Y = np.stack([eeg(D[i], S, ev)[:n] for i in items])
                    lags, k = trf(X, Y)
                    ks.append(k)
                k = np.mean(ks, 0)
                kern[f'{kind}|{h}|{S:g}'] = k.astype(np.float32)
                rows.append({'stimulus': kind, 'hearing': h, 'S': S, **peaks(lags, k)})
    np.savez_compressed(os.path.join(OUT, 'trf.npz'), lags=lags, **kern)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'trf_peaks.csv'), index=False)
    pd.set_option('display.width', 200)
    print(df.round(4).to_string(index=False))


def run_libri(n_jobs=4, kind='libri'):
    '''Stage caches for the LibriSpeech epochs (fit with trf_cfts.py).'''
    from joblib import Parallel, delayed
    ep, idx = libri_epochs(), epochs(kind)
    print(f'{kind}: {len(idx)} epochs, {sum(ep[i][2] - ep[i][1] for i in idx) / 16000 / 60:.1f} min', flush=True)
    todo = [i for i in idx if not all(os.path.exists(stage_path(kind, i, p, h)) for p in POLARITIES for h in HEARING)]
    print(f'{len(idx) - len(todo)} already cached, {len(todo)} to simulate', flush=True)
    idx = todo
    grid = [(kind, i, p, h) for i in idx for p in POLARITIES for h in HEARING]
    # longest first, so the last workers are not left with long epochs
    grid.sort(key=lambda k: -(ep[k[1]][2] - ep[k[1]][1]))
    t0 = time.time()
    Parallel(n_jobs=n_jobs, verbose=5, batch_size=1)(delayed(job)(*k) for k in grid)
    print(f'epochs: {len(grid)} in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    {'run': run, 'run_libri': run_libri}[sys.argv[1]](*(int(a) if a.isdigit() else a for a in sys.argv[2:]))
