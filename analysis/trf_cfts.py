'''
Subcortical TRF and STRF of the simulated EEG, with the cftsdata analysis (summarize-trf).

Reads the per-epoch generator signals cached by trf_win.py (WIN words in quiet and WIN babble,
both polarities; NH and HL; S 1.4 and 0.9; g 1) and treats each condition as one continuous
recording: epochs concatenated in order, polarities alternating, as a TRF paradigm would play them.

Analyses, with the settings of cftsdata.summarize_trf.ANALYSES (cftsdata e4d510f):
  rectified    subcortical TRF: half-wave rectified stimulus waveform at 10 kHz, positive and
               negative half waves fit as separate models and averaged (Maddox & Lee 2018);
               EEG and regressors band-passed 30-3000 Hz; lags -10 to 30 ms.
  spectrogram  STRF: Hilbert envelopes of 16 ERB-spaced bands, 100-7500 Hz, low-passed at
               40 Hz, at 100 Hz; EEG and regressors band-passed 1-40 Hz; lags -0.1 to 0.5 s.
Features (compute_features, erb_edges, hilbert_envelope, smoothed_envelope, resample, bandpass)
are copied from cftsdata/trf.py (MIT licence).

Fitting: ridge regression on time-lagged regressors, as mne TimeDelayingRidge (the lagged
covariance built by FFT), ridge parameter alpha x n samples, chosen by 5-fold contiguous
cross-validation over the same grid (1e-6 to 1e2), then refit on all data. Null: 20 circular
shifts of the EEG (10-90 % of its length).

Differences from summarize-trf, needed to compare conditions:
  * Regressors are z-scored as in cftsdata, but the EEG of every condition is divided by the SD
    of the NH, S 1.4 EEG for the same stimulus and analysis (not z-scored per recording), so
    weights keep the amplitude differences between conditions.
  * The model EEG has no recording noise, so the null and the cross-validated r measure only
    what the linear model cannot capture.
  * There is no acoustic delay (lags are re the stimulus at the eardrum).

Results: OUT/cfts/{trf,strf}_<stimulus>.npz and OUT/cfts/summary.csv.

Usage: python trf_cfts.py run
'''
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from scipy import signal                # noqa: E402
import trf_win as tw                    # noqa: E402

OUT = os.path.join(tw.OUT, 'cfts')
ANALYSES = {
    'rectified': {'feature': 'rectified', 'fs': 10000, 'eeg_band': (30, 3000), 'feature_lowpass': None,
                  'tmin': -0.01, 'tmax': 0.03, 'response_window': (0.0, 0.012)},
    'spectrogram': {'feature': 'spectrogram', 'fs': 100, 'eeg_band': (1, 40), 'n_bands': 16,
                    'band_range': (100, 7500), 'feature_lowpass': 40, 'tmin': -0.1, 'tmax': 0.5,
                    'response_window': (0.0, 0.3)},
}
N_FOLDS, ALPHAS, N_NULL = 5, 10.0 ** np.arange(-6, 3), 20
CONDITIONS = [(h, S) for h in tw.HEARING for S in tw.S_LIST]


# --- cftsdata/trf.py (MIT) ---------------------------------------------------------------------
def resample(x, fs_in, fs_out):
    r = Fraction(fs_out / fs_in).limit_denominator(1000)
    return signal.resample_poly(x, r.numerator, r.denominator)


def erb_edges(f_low, f_high, n):
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    return inv(np.linspace(erb(f_low), erb(f_high), n + 1))


def smoothed_envelope(x, fs, settings):
    env = np.abs(signal.hilbert(x))
    lp = settings['feature_lowpass']
    if lp is not None:
        env = signal.sosfiltfilt(signal.butter(4, lp, 'lowpass', fs=fs, output='sos'), env)
    return resample(env, fs, settings['fs'])


def compute_features(waveform, fs, settings):
    kind = settings['feature']
    if kind == 'spectrogram':
        edges = erb_edges(*settings['band_range'], settings['n_bands'])
        out = {}
        for lb, ub in zip(edges[:-1], edges[1:]):
            band = signal.sosfiltfilt(signal.butter(4, (lb, ub), 'bandpass', fs=fs, output='sos'), waveform)
            out[f'{np.sqrt(lb * ub):.0f} Hz'] = smoothed_envelope(band, fs, settings)
        return out
    if kind == 'rectified':
        return {'positive': resample(np.clip(waveform, 0, None), fs, settings['fs']),
                'negative': resample(np.clip(-waveform, 0, None), fs, settings['fs'])}
    raise ValueError(kind)


def bandpass(x, fs, band, order=2):
    lb, ub = band
    if ub is not None and ub >= fs / 2:
        ub = None
    if lb and ub:
        sos = signal.butter(order, (lb, ub), 'bandpass', fs=fs, output='sos')
    elif lb:
        sos = signal.butter(order, lb, 'highpass', fs=fs, output='sos')
    else:
        sos = signal.butter(order, ub, 'lowpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, x)


def zscore(x):
    return (x - x.mean()) / x.std()


# --- time-delaying ridge --------------------------------------------------------------------
def _xcorr(a, b, maxlag):
    '''c[k] = sum_s a[s] b[s + k], k = -maxlag..maxlag (linear, by FFT).'''
    n = len(a) + maxlag
    nf = 1 << int(np.ceil(np.log2(n + len(b))))
    c = np.fft.irfft(np.conj(np.fft.rfft(a, nf)) * np.fft.rfft(b, nf), nf)
    return np.concatenate([c[-maxlag:], c[:maxlag + 1]]) if maxlag else c[:1]


class Stats:
    '''Lagged auto- and cross-covariances of one stretch of data (features X (n, f), EEG y).'''

    def __init__(self, X, y, d0, d1):
        self.n, f = X.shape
        self.d = np.arange(d0, d1 + 1)
        L = len(self.d)
        span = L - 1
        self.C = np.zeros((f * L, f * L))
        for a in range(f):
            for b in range(a, f):
                c = _xcorr(X[:, a], X[:, b], span)          # c[k]: sum x_a(s) x_b(s + k)
                # block (a, b)[i, j] = sum_t x_a(t - d_i) x_b(t - d_j) = c[d_i - d_j]
                k = self.d[:, None] - self.d[None, :]
                blk = c[k + span]
                self.C[a * L:(a + 1) * L, b * L:(b + 1) * L] = blk
                self.C[b * L:(b + 1) * L, a * L:(a + 1) * L] = blk.T
        self.X, self.y = X, y
        self.r = self.xy(y)

    def xy(self, y):
        f, L = self.X.shape[1], len(self.d)
        m = max(abs(self.d[0]), abs(self.d[-1]))
        out = np.empty(f * L)
        for a in range(f):
            c = _xcorr(self.X[:, a], y, m)                  # sum x_a(s) y(s + k)
            out[a * L:(a + 1) * L] = c[self.d + m]          # r[d] = sum_t x_a(t - d) y(t)
        return out


def solve(C, r, alpha_abs):
    return np.linalg.solve(C + alpha_abs * np.eye(len(C)), r)


def predict(X, w, d):
    '''y(t) = sum_a sum_i W[a, i] x_a(t - d_i), d contiguous.'''
    f, L = X.shape[1], len(d)
    W = w.reshape(f, L)
    n, d0 = len(X), int(d[0])
    y = np.zeros(n)
    for a in range(f):
        full = signal.fftconvolve(X[:, a], W[a])          # index j <-> t = j + d0
        lo = max(0, -d0)
        y += full[lo:lo + n] if d0 <= 0 else np.concatenate([np.zeros(d0), full[:n - d0]])
    return y


def fit(X, y, st, alpha=None):
    '''Ridge: (weights (f, L), lags s, alpha, mean held-out r, null weights). Alpha by
    cross-validation unless given.'''
    fs = st['fs']
    d0, d1 = int(round(st['tmin'] * fs)), int(round(st['tmax'] * fs))
    n = len(y) // N_FOLDS
    folds = [Stats(X[k * n:(k + 1) * n], y[k * n:(k + 1) * n], d0, d1) for k in range(N_FOLDS)]
    scores = {}
    for alpha in (ALPHAS if alpha is None else [alpha]):
        rs = []
        for k in range(N_FOLDS):
            tr = [folds[i] for i in range(N_FOLDS) if i != k]
            C = sum(s.C for s in tr); r = sum(s.r for s in tr)
            w = solve(C, r, alpha * sum(s.n for s in tr))
            rs.append(np.corrcoef(predict(folds[k].X, w, folds[k].d), folds[k].y)[0, 1])
        scores[alpha] = float(np.mean(rs))
    best = max(scores, key=scores.get)
    full = Stats(X, y, d0, d1)
    a_abs = best * full.n
    w = solve(full.C, full.r, a_abs)
    rng = np.random.default_rng(0)
    shifts = rng.integers(int(0.1 * len(y)), int(0.9 * len(y)), N_NULL)
    null = np.stack([solve(full.C, full.xy(np.roll(y, s)), a_abs) for s in shifts])
    L = len(full.d)
    return w.reshape(-1, L), full.d / fs, best, scores[best], null.reshape(N_NULL, -1, L)


# --- data -----------------------------------------------------------------------------------
def eeg_parts(d, S, ev):
    """Simulated EEG (uV) of one epoch, split into the AN + CN generators (waves I, III) and the
    IC generators (wave V and the MLR unitary responses), as trf_win.eeg."""
    w = ev['weights']
    n = len(d['I'])
    early = w['abr']['I'] * d['I'] + w['abr']['III'] * d['III']
    ic = w['abr']['V'] * d[f'V_S{S:g}'].astype(float)
    drive = d[f'drive_S{S:g}'].astype(float)
    lag = np.arange(n) / tw.FS_C
    for k, p in ev['mlr'].items():
        b = np.exp(-0.5 * ((lag - (p['latency'] - ev['ic_latency'])) / p['width']) ** 2)
        ic = ic + w['mlr'][k] * signal.fftconvolve(drive, b)[:n] / tw.FS_C
    return {'all': early + ic, 'ic': ic}


def recording(kind, h, S, ev, st):
    """Continuous regressors and EEG parts ({'all', 'ic'}) at the analysis rate, band-passed."""
    fs = st['fs']
    feats, eeg = {}, {'all': [], 'ic': []}
    for i in tw.epochs(kind):
        for p in tw.POLARITIES:
            d = np.load(tw.stage_path(kind, i, p, h))
            parts = {k: resample(v, tw.FS_C, fs) for k, v in eeg_parts(d, S, ev).items()}
            f = compute_features(tw.waveform(kind, i, p), tw.wp.task().fs, st)
            n = min([len(v) for v in parts.values()] + [len(v) for v in f.values()])
            for k in eeg:
                eeg[k].append(parts[k][:n] - parts[k][:n].mean())
            for k, v in f.items():
                feats.setdefault(k, []).append(v[:n])
    eeg = {k: bandpass(np.concatenate(v), fs, st['eeg_band']) for k, v in eeg.items()}
    feats = {k: zscore(bandpass(np.concatenate(v), fs, st['eeg_band'])) for k, v in feats.items()}
    return feats, eeg


def window_rms(w, lags, win):
    m = (lags >= win[0]) & (lags <= win[1])
    return np.sqrt(np.mean(w[..., m] ** 2, axis=-1))


#: Recording noise: Gaussian, band-passed like the EEG, with SD NOISE_K x the SD of the NH, S 1.4
#: EEG (all generators) in the analysis band. The same noise is added to every condition. It sets
#: the ridge (cross-validated on the noisy NH, S 1.4 recording, then used for every condition) and
#: the noisy r and z; the kernels saved are fits to the expected (noise-free) EEG with that ridge.
NOISE_K = {'rectified': 3.0, 'spectrogram': 3.0}


def analyse(name, st, feats, y, alpha=None):
    if name == 'rectified':
        # positive and negative half waves fit separately, then averaged (Maddox & Lee 2018)
        res = [fit(feats[k][:, None], y, st, None if alpha is None else alpha[i])
               for i, k in enumerate(('positive', 'negative'))]
        w = np.mean([r[0][0] for r in res], 0)
        null = np.mean([r[4][:, 0] for r in res], 0)
        lags, alpha, r = res[0][1], [float(x[2]) for x in res], float(np.mean([x[3] for x in res]))
        alpha_used = alpha
        rms, nrms = window_rms(w, lags, st['response_window']), window_rms(null, lags, st['response_window'])
        extra = {}
    else:
        names = list(feats)
        w, lags, alpha, r, null = fit(np.column_stack([feats[k] for k in names]), y, st, alpha)
        alpha_used = alpha
        m = (lags >= st['response_window'][0]) & (lags <= st['response_window'][1])
        rms = np.sqrt(np.mean(w[:, m] ** 2))
        nrms = np.sqrt(np.mean(null[:, :, m] ** 2, axis=(1, 2)))
        r, extra = float(r), {'bands': np.array(names)}
    z = float((rms - nrms.mean()) / nrms.std(ddof=1))
    return w, null, lags, {'alpha': str(alpha_used), 'r': r, 'rms_window': float(rms), 'z_null': z}, extra


def run(only=None, kinds='words,babble'):
    import json
    os.makedirs(OUT, exist_ok=True)
    ev = json.load(open(tw.EVOKED_CFG))
    rows = []
    for kind in kinds.split(','):
        for name, st in ANALYSES.items():
            if only and name != only:
                continue
            data = {c: recording(kind, *c, ev, st) for c in CONDITIONS}
            scale = data[('NH', 1.4)][1]['all'].std()
            n = len(data[('NH', 1.4)][1]['all'])
            rng = np.random.default_rng(1)
            noise = bandpass(rng.standard_normal(n), st['fs'], st['eeg_band'])
            noise *= NOISE_K[name] / noise.std()
            save = {}
            feats0, eeg0 = data[('NH', 1.4)]
            *_, row0, _ = analyse(name, st, feats0, eeg0['all'] / scale + noise)
            alpha = eval(row0['alpha'])     # ridge chosen on the noisy NH, S 1.4 recording
            print(kind, name, 'ridge from noisy NH:', alpha, 'r', round(row0['r'], 3), 'z', round(row0['z_null'], 2),
                  flush=True)
            for (h, S), (feats, eeg) in data.items():
                for comp in ('all', 'ic'):
                    # null: noisy recording; kernel: expected (noise-free) EEG, same ridge for all
                    *_, nrow, _ = analyse(name, st, feats, eeg[comp] / scale + noise, alpha)
                    w, null, lags, row, extra = analyse(name, st, feats, eeg[comp] / scale, alpha)
                    row = {**row, 'r_noisy': nrow['r'], 'z_null_noisy': nrow['z_null']}
                    save.update(extra)
                    save['lags'] = lags
                    save[f'{comp}|{h}|{S:g}'] = w.astype(np.float32)
                    save[f'{comp}|{h}|{S:g}|null'] = null.astype(np.float32)
                    rows.append({'stimulus': kind, 'analysis': name, 'component': comp, 'hearing': h, 'S': S,
                                 'noise_k': NOISE_K[name], **row})
                    print(rows[-1], flush=True)
            np.savez_compressed(os.path.join(OUT, f'{"trf" if name == "rectified" else "strf"}_{kind}.npz'), **save)
    if not only:
        tag = '' if kinds == 'words,babble' else '_' + kinds.replace(',', '_')
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'summary{tag}.csv'), index=False)


def calib(kind='words'):
    """NH, S 1.4 (all generators): cross-validated ridge, r and z re null for several noise levels."""
    import json
    ev = json.load(open(tw.EVOKED_CFG))
    for name, st in ANALYSES.items():
        feats, eeg = recording(kind, 'NH', 1.4, ev, st)
        y0 = eeg['all'] / eeg['all'].std()
        rng = np.random.default_rng(1)
        noise = bandpass(rng.standard_normal(len(y0)), st['fs'], st['eeg_band'])
        noise /= noise.std()
        for k in (0.0, 1.0, 3.0, 10.0, 30.0):
            *_, row, _ = analyse(name, st, feats, y0 + k * noise)
            print(kind, name, 'noise_k', k, row, flush=True)


if __name__ == '__main__':
    {'run': run, 'calib': calib}[sys.argv[1]](*[a or None for a in sys.argv[2:]])
