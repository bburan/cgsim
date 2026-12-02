'''
Stage-1 (stimulus) panels and validity checks for the pipeline page, over the
full Mehraei et al. (2014) stimulus set:
  carrier (modulated-octave centre) 500, 1000, 2000, 4000 Hz
  rate 4, 12, 32 Hz;  density 0.5, 1, 2, 4 c/o;  direction up, down.
The 4-kHz / 4-Hz conditions are exactly the stimuli of the model experiment
(configs/stm_mehraei_paper.yaml); the others change only fc, the flanker
layout (the 353-5657 Hz four-octave carrier is fixed, so the unmodulated
octaves sit below and/or above the modulated one), mod_rate, density and
direction. Token 0, 0 dB depth for the panels.

Checks per condition
  resynth     the cgsim waveform vs an independent synthesis written here
              from the paper's equations, with the same tone phases, ripple
              phase and rove: max |difference| re RMS.
  level       plateau RMS (dB SPL) vs 86 dB + rove + the expected sideband
              power of linear, unnormalised modulation.
  band        modulated-octave minus flanking-octave spectrum level vs
              15 dB + 10 log10(1 + m^2 / 2).
  ripple      fine spectrogram of the modulated octave (band power / band
              mean - 1) regressed on sin/cos of the nominal ripple pattern
              2 pi (w t - s Omega x): amplitude, phase at fc vs the intended
              ripple phase, and the amplitude of the opposite-direction
              pattern (should be at the noise floor of the reference).
  depth       ripple amplitude at 0, -6, -12, -18, -24 dB relative to 0 dB,
              vs the ideal 2m / (1 + m^2/2) ratio; reference = noise floor.
  modspec     2-D modulation spectrum of the fine spectrogram: peak rate,
              density and direction.

Writes artifacts/stm_pipeline/stim/{t_fc..._r..._d..._dir.json, ref_fc....json,
index.json}.
'''
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stm_paper as sp
import p3_inhibition_sweep as p3
import numpy as np
from scipy import signal
from cgsim.experiments import ConditionRunner
from cgsim.stimuli.stm import STMDetection
from cgsim.stimuli.common import level_to_rms

OUT = os.path.join(p3.ROOT, 'artifacts', 'stm_pipeline', 'stim')
FCS = [500, 1000, 2000, 4000]
RATES = [4, 12, 32]
DENS = [0.5, 1, 2, 4]
DIRS = ['up', 'down']
DEPTHS = [0, -6, -12, -18, -24]
TOKEN = 0
HOP = 0.005
WIN_GRID = np.arange(0.006, 0.1201, 0.002)


def choose_window(fc, rate, dens):
    """Hann window length (s) that best preserves the ripple in a power spectrogram: the time kernel
    is w(t)^2 (transfer at the ripple rate), the frequency kernel |W(f)|^2, whose transfer at a
    spectral period P Hz is the window autocorrelation at lag 1/P. P is taken at fc."""
    P = fc * (2 ** (1 / dens) - 1)
    best, arg = -1, None
    for L in WIN_GRID:
        n = int(round(L * 1e4))
        w = np.hanning(n)
        tt = np.arange(n) / 1e4
        ht = abs(np.sum(w ** 2 * np.exp(-2j * np.pi * rate * tt))) / np.sum(w ** 2)
        lag = int(round(1e4 / P))
        hf = np.sum(w[:n - lag] * w[lag:]) / np.sum(w * w) if lag < n else 0.0
        if ht * hf > best:
            best, arg = ht * hf, L
    return float(arg), float(best)
PLATEAU = (0.04, 0.46)


def r1(x, d=1):
    return [round(float(v), d) for v in np.ravel(x)]


def base_kwargs():
    conds = {n: (c, k) for n, c, k in sp.conditions()}
    cond, cache = conds['NH_2_up']
    r = ConditionRunner(cond, cache, log=lambda m: None)
    t = r.task
    kw = {**dict(cond.task.params), 'fs': t.fs, 'level': t.level, 'seed': t.seed}
    ref_wave = r._waveform('target', 0.0, TOKEN)
    return kw, ref_wave


def make_task(kw, fc, rate, dens, direction):
    k = dict(kw)
    lo = int(round(np.log2(fc / 500)))          # octaves of carrier below the modulated one
    k.update(fc=float(fc), flank_width=[float(lo), float(3 - lo)], mod_rate=float(rate),
             ripple_density=float(dens), direction=direction)
    return STMDetection(**k)


def independent(task, m, token, role):
    '''Re-synthesis from Mehraei et al. (2014): equal-amplitude log-spaced tones over four octaves
    (353-5657 Hz), unmodulated octaves 15 dB down, a(x,t) = 1 + m sin(2 pi (w t - s Omega x) + phi)
    in the modulated octave (s = +1 up), 86 dB SPL (+ rove) for the unmodulated complex, cos^2 ramps.'''
    fs, n = task.fs, task.layout.n
    t = np.arange(n) / fs
    tpo = task.tones_per_octave
    lo_oct = -0.5 - np.log2(task.fc / 500)      # carrier's lower edge (500/sqrt(2) Hz), octaves re fc
    nt = int(round(4 * tpo))
    x = lo_oct + (np.arange(nt) + 0.5) / tpo
    inside = np.abs(x) < 0.5
    amp = np.where(inside, 1.0, 10 ** (-15 / 20))
    amp = amp / np.sqrt(np.sum(amp ** 2) / 2)
    phases, rove = task.tone_phases(token, role)
    order = np.argsort(task.components()['x'])
    ph = np.empty_like(phases)
    ph[:] = phases                                # tone_phases follow the generator's component order
    x_gen = task.components()['x']
    assert np.allclose(np.sort(x_gen), x, atol=1e-9), 'tone positions differ'
    ph = phases[order]
    phi = task.ripple_start_phase(token, role)
    s = 1.0 if task.direction == 'up' else -1.0
    y = np.zeros(n)
    for i in range(0, nt, 32):
        sl = slice(i, i + 32)
        env = 1 + m * np.sin(2 * np.pi * (task.mod_rate * t - s * task.ripple_density * x[sl, None]) + phi) \
            if m > 0 else 1.0
        env = np.where(inside[sl, None], env, 1.0)
        y += np.sum(amp[sl, None] * env * np.cos(2 * np.pi * task.fc * 2 ** x[sl, None] * t + ph[sl, None]), 0)
    nr = int(round(task.ramp * fs))
    ramp = np.ones(n)
    ramp[:nr] = np.sin(np.pi / 2 * np.arange(nr) / nr) ** 2
    ramp[n - nr:] = ramp[:nr][::-1]
    return y * level_to_rms(task.level + rove) * ramp


def fine_spec(w, fs, fc, win):
    L = int(round(win * fs))
    hop = int(round(HOP * fs))
    f, t, Z = signal.stft(w, fs, window='hann', nperseg=L, noverlap=L - hop, nfft=2 ** 17,
                          boundary=None, padded=False)
    P = np.abs(Z) ** 2
    edges = fc * 2 ** np.linspace(-0.5, 0.5, 49)
    B = np.stack([P[(f >= a) & (f < b)].sum(0) for a, b in zip(edges[:-1], edges[1:])])
    xc = np.log2(np.sqrt(edges[:-1] * edges[1:]) / fc)
    return xc, t, B


def ripple_fit(xc, t, B, rate, dens, phi_offset=0.0):
    keep = (t >= PLATEAU[0]) & (t <= PLATEAU[1])
    N = B[:, keep] / B[:, keep].mean(1, keepdims=True) - 1
    tt = t[keep]
    out = {}
    for s, name in ((1, 'up'), (-1, 'down')):
        ph = 2 * np.pi * (rate * tt[None, :] - s * dens * xc[:, None])
        X = np.stack([np.sin(ph).ravel(), np.cos(ph).ravel()], 1)
        c, *_ = np.linalg.lstsq(X, N.ravel(), rcond=None)
        out[name] = complex(c[0], c[1])     # c_sin + i c_cos: |.| amplitude, angle = phase of sin(ph + phase)
    return out


def modspec(xc, t, B):
    keep = (t >= PLATEAU[0]) & (t <= PLATEAU[1])
    N = B[:, keep] / B[:, keep].mean(1, keepdims=True) - 1
    N = N * np.hanning(N.shape[0])[:, None] * np.hanning(N.shape[1])[None, :]
    nx, nt = 256, 1024
    F = np.fft.fftshift(np.fft.fft2(N, (nx, nt)))
    dx = xc[1] - xc[0]
    dens = np.fft.fftshift(np.fft.fftfreq(nx, dx))
    rate = np.fft.fftshift(np.fft.fftfreq(nt, HOP))
    # component of exp(i 2 pi (w t - s Omega x)): FFT peak at (density -s Omega, rate +w)
    # keep density <= 0 half and flip: displayed density = Omega >= 0, displayed rate = +w for up
    sel_d = dens <= 0
    A = np.abs(F[sel_d][::-1])          # rows: Omega = -dens, ascending
    Om = -dens[sel_d][::-1]
    # for up (s = +1) the peak is at rate +w; for down at -w... (density -s Omega <= 0 means s = +1)
    # down ripples (s = -1) sit at density +Omega >= 0, i.e. its conjugate at (-Omega, -w): rate -w
    keep_r = np.abs(rate) <= 40
    keep_o = Om <= 8
    A = A[np.ix_(keep_o, keep_r)]
    Om, rate = Om[keep_o], rate[keep_r]
    mask = (Om[:, None] >= 0.25) & np.ones_like(rate[None, :], bool)
    k = np.argmax(np.where(mask, A, 0))
    i, j = np.unravel_index(k, A.shape)
    db = 20 * np.log10(A / A.max() + 1e-12)
    # decimate the display grid
    io = np.arange(0, len(Om), 2)
    jo = np.arange(0, len(rate), 4)
    return {'density': r1(Om[io], 3), 'rate': r1(rate[jo], 2), 'z': [r1(np.maximum(db[a, jo], -30)) for a in io],
            'peak': {'density': round(float(Om[i]), 2), 'rate': round(float(rate[j]), 2),
                     'direction': 'up' if rate[j] > 0 else 'down'}}


def panels(task, w, m, role, win, ref=None):
    fs = task.fs
    out = {}
    # full spectrogram: 20-ms Hann, 5-ms hop, 1/24-octave bands 300-8000 Hz
    f, t, Z = signal.stft(w, fs, nperseg=2000, noverlap=1500, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    edges = 300 * 2 ** np.arange(0, np.log2(8000 / 300) + 1e-9, 1 / 24)
    bands = np.stack([P[(f >= a) & (f < b)].sum(0) for a, b in zip(edges[:-1], edges[1:])])
    sdb = 10 * np.log10(bands + 1e-30)
    sdb -= sdb.max()
    out['spectrogram'] = {'f': r1(np.sqrt(edges[:-1] * edges[1:]), 1), 't': r1(t, 4),
                          'z': [r1(np.maximum(row, -40)) for row in sdb]}
    # long-term spectrum, 1/24 octave, dB re modulated-band mean
    ff, pxx = signal.welch(w[int(0.02 * fs):-int(0.02 * fs)], fs, nperseg=2 ** 15)
    e2 = 250 * 2 ** np.arange(0, np.log2(9000 / 250) + 1e-9, 1 / 24)
    c2 = np.sqrt(e2[:-1] * e2[1:])
    lt = np.array([pxx[(ff >= a) & (ff < b)].sum() for a, b in zip(e2[:-1], e2[1:])])
    inb = (c2 > task.fc / np.sqrt(2)) & (c2 < task.fc * np.sqrt(2))
    lt_db = 10 * np.log10(lt / lt[inb].mean())
    out['spectrum'] = {'f': r1(c2, 1), 'db': r1(np.maximum(lt_db, -60))}
    # expected spectrum (relative): 0 dB in the modulated octave, -15 dB - 10log10(1 + m^2/2) elsewhere in the carrier
    exp = np.where(inb, 0.0, np.where((c2 > 353.6) & (c2 < 5657), -15 - 10 * np.log10(1 + m ** 2 / 2), np.nan))
    out['spectrum']['expected'] = [None if not np.isfinite(v) else round(float(v), 2) for v in exp]
    wb = w[: len(w) // 100 * 100].reshape(-1, 100)
    out['wave'] = {'dt': 0.001, 'lo': r1(wb.min(1), 3), 'hi': r1(wb.max(1), 3)}
    # fine spectrogram of the modulated octave and intended envelope
    xc, tf, B = fine_spec(w, fs, int(task.fc), win)
    bdb = 10 * np.log10(B / B[:, (tf >= PLATEAU[0]) & (tf <= PLATEAU[1])].mean(1, keepdims=True))
    out['fine'] = {'x': r1(xc, 4), 'f': r1(task.fc * 2 ** xc, 1), 't': r1(tf, 4),
                   'z': [r1(np.clip(row, -15, 8)) for row in bdb], 'win_ms': round(win * 1e3, 1)}
    if role == 'target':
        phi = task.ripple_start_phase(TOKEN, role)
        s = task.ripple_sign()
        a = 1 + m * np.sin(2 * np.pi * (task.mod_rate * tf[None, :] - s * task.ripple_density * xc[:, None]) + phi)
        out['intended'] = [r1(np.clip(20 * np.log10(np.maximum(row, 1e-6)), -15, 8)) for row in a]
    out['modspec'] = modspec(xc, tf, B)
    if ref is not None:      # reference analysed with the same window, for the target/reference toggle
        xr, tr, Br = fine_spec(ref, fs, int(task.fc), win)
        rdb = 10 * np.log10(Br / Br[:, (tr >= PLATEAU[0]) & (tr <= PLATEAU[1])].mean(1, keepdims=True))
        out['fine_ref'] = [r1(np.clip(row, -15, 8)) for row in rdb]
        out['modspec_ref'] = modspec(xr, tr, Br)
    return out, (xc, tf, B)


def level_db(w, fs):
    seg = w[int(PLATEAU[0] * fs):int(PLATEAU[1] * fs)]
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) / 20e-6)


def band_diff(w, task):
    ff, pxx = signal.welch(w[int(0.02 * task.fs):-int(0.02 * task.fs)], task.fs, nperseg=2 ** 15)
    fc = task.fc
    tgt = pxx[(ff > fc / np.sqrt(2) * 1.05) & (ff < fc * np.sqrt(2) / 1.05)]
    # equal-amplitude tones: power per octave is constant, so compare power per octave
    def per_oct(lo, hi):
        sel = (ff > lo) & (ff < hi)
        return pxx[sel].sum() / np.log2(hi / lo)
    t_lvl = per_oct(fc / np.sqrt(2) * 1.05, fc * np.sqrt(2) / 1.05)
    others = []
    for k in range(4):
        lo = 353.55339 * 2 ** k
        if abs(lo * np.sqrt(2) - fc) / fc < 0.01:
            continue
        others.append(per_oct(lo * 1.05, lo * 2 / 1.05))
    return 10 * np.log10(t_lvl / np.mean(others))


def resynth_err(task, w, ind):
    nr = int(round(task.ramp * task.fs))
    rms = np.sqrt(np.mean(w ** 2))
    d = np.abs(w - ind)
    return float(d[nr:-nr].max() / rms), float(d.max() / rms)


def target_job(kw, fc, rate, dens, direction):
    task = make_task(kw, fc, rate, dens, direction)
    win, transfer = choose_window(fc, rate, dens)
    m = 1.0
    w = task.target(0.0, TOKEN)
    ref = task.reference(TOKEN)
    ind = independent(task, m, TOKEN, 'target')
    pan, (xc, tf, B) = panels(task, w, m, 'target', win, ref)
    _, rove = task.tone_phases(TOKEN, 'target')
    p_t = 1.0 / (1 + 10 ** (-15 / 10) * 3)          # target-band share of the unmodulated power
    exp_level = task.level + rove + 10 * np.log10(1 + p_t * m ** 2 / 2)
    me = direction
    other = 'down' if me == 'up' else 'up'
    fit = lambda x: ripple_fit(*fine_spec(x, task.fs, fc, win), rate, dens)
    # the same carrier (phases, rove, ripple phase) at m = 0: its projection is carrier fluctuation
    c0 = fit(task.target(-np.inf, TOKEN))
    f0 = ripple_fit(xc, tf, B, rate, dens)
    c1 = f0[me] - c0[me]
    phi = task.ripple_start_phase(TOKEN, 'target')
    dphase = (np.angle(c1) - phi + np.pi) % (2 * np.pi) - np.pi
    depth = []
    for d in DEPTHS:
        md = 10 ** (d / 20)
        c = c1 if d == 0 else fit(task.target(float(d), TOKEN))[me] - c0[me]
        depth.append({'depth': d, 'amp': abs(c),
                      'ideal_rel_db': round(20 * np.log10((2 * md / (1 + md ** 2 / 2)) / (2 / 1.5)), 2)})
    for x in depth:
        x['rel_db'] = round(20 * np.log10(x['amp'] / depth[0]['amp']), 2)
        x['amp'] = round(x['amp'], 4)
    pl, mx = resynth_err(task, w, ind)
    checks = {
        'resynth_plateau_rel': pl, 'resynth_max_rel': mx,
        'level_db': round(float(level_db(w, task.fs)), 2), 'level_expected_db': round(float(exp_level), 2),
        'rove_db': round(rove, 2),
        'band_diff_db': round(float(band_diff(w, task)), 2),
        'band_diff_expected_db': round(15 + 10 * np.log10(1 + m ** 2 / 2), 2),
        'win_ms': round(win * 1e3, 1), 'analysis_transfer': round(transfer, 3),
        'ripple_amp': round(abs(c1), 4), 'ripple_amp_expected': round(2 * m / (1 + m ** 2 / 2) * transfer, 4),
        'ripple_amp_ideal': round(2 * m / (1 + m ** 2 / 2), 4),
        'ripple_amp_other_dir': round(abs(f0[other] - c0[other]), 4), 'carrier_amp': round(abs(c0[me]), 4),
        'ripple_phase_intended': round(phi, 3), 'ripple_phase_measured': round(float(np.angle(c1)), 3),
        'ripple_phase_error_deg': round(float(np.degrees(dphase)), 1),
        'modspec_peak': pan['modspec']['peak'], 'depth': depth,
        'n_tones': int(task.components()['freq'].size),
        'tone_range_hz': [round(float(task.components()['freq'].min()), 1),
                          round(float(task.components()['freq'].max()), 1)],
        'band_edges_hz': {k: (None if v is None else [round(v[0], 1), round(v[1], 1)])
                          for k, v in task.band_edges().items()},
    }
    name = f't_fc{fc}_r{rate}_d{dens:g}_{direction}'
    with open(os.path.join(OUT, name + '.json'), 'w') as fh:
        json.dump({'panels': pan, 'checks': checks}, fh, separators=(',', ':'))
    return name, checks


def ref_job(kw, fc):
    task = make_task(kw, fc, 4, 2, 'up')
    w = task.reference(TOKEN)
    ind = independent(task, 0.0, TOKEN, 'reference')
    pan, _ = panels(task, w, 0.0, 'reference', 0.02)
    _, rove = task.tone_phases(TOKEN, 'reference')
    pl, mx = resynth_err(task, w, ind)
    checks = {'resynth_plateau_rel': pl, 'resynth_max_rel': mx,
              'level_db': round(float(level_db(w, task.fs)), 2), 'level_expected_db': round(task.level + rove, 2),
              'rove_db': round(rove, 2), 'band_diff_db': round(float(band_diff(w, task)), 2),
              'band_diff_expected_db': 15.0}
    for k in ('fine', 'modspec'):
        pan.pop(k, None)
    with open(os.path.join(OUT, f'ref_fc{fc}.json'), 'w') as fh:
        json.dump({'panels': pan, 'checks': checks}, fh, separators=(',', ':'))
    return f'ref_fc{fc}', checks


def main():
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True)
    kw, exp_wave = base_kwargs()
    # the 4-kHz / 4-Hz / 2 c/o / up task built here must reproduce the experiment's stimulus exactly
    w = make_task(kw, 4000, 4, 2, 'up').target(0.0, TOKEN)
    assert np.array_equal(w, exp_wave), 'stage-1 task differs from the experiment task'
    print('experiment stimulus reproduced exactly', flush=True)
    jobs = [delayed(ref_job)(kw, fc) for fc in FCS] + \
           [delayed(target_job)(kw, fc, r, d, di) for fc in FCS for r in RATES for d in DENS for di in DIRS]
    res = Parallel(n_jobs=16, verbose=5)(jobs)
    index = {'fcs': FCS, 'rates': RATES, 'densities': DENS, 'directions': DIRS, 'depths': DEPTHS,
             'checks': dict(res)}
    with open(os.path.join(OUT, 'index.json'), 'w') as fh:
        json.dump(index, fh, separators=(',', ':'))
    for name, c in res:
        pk = c.get('modspec_peak', {})
        print(name, f"resynth {c['resynth_plateau_rel']:.1e}/{c['resynth_max_rel']:.1e} level {c['level_db']}/{c['level_expected_db']} "
                    f"band {c['band_diff_db']}/{c['band_diff_expected_db']}",
              '' if 'ripple_amp' not in c else
              f"win {c['win_ms']} amp {c['ripple_amp']}/{c['ripple_amp_expected']} other {c['ripple_amp_other_dir']} carrier {c['carrier_amp']} "
              f"dphi {c['ripple_phase_error_deg']} peak {pk} depth {[x['rel_db'] for x in c['depth']]}")


if __name__ == '__main__':
    main()
