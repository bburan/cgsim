'''
Numerical validation of the central backends with synthetic inputs.

Measures modulation transfer functions (MTFs) of CarneyIC, Dau1997 and
CASP with sinusoidally amplitude-modulated (SAM) population rates, the
rate x scale tuning of ChiRuShamma with a moving ripple, and how each
backend's output scales with a fixed central gain. No cochlear run is
needed. MATLAB/AMT reference outputs were not available when this was
written, so results are compared with the published design values (BMFs,
filter centre frequencies, ripple parameters), not with AMT.

Usage::

    python scripts/validate_central.py OUTPUT_DIR

Writes ``central_validation.json`` and ``central_validation.png``.
'''
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from cgsim import CENTRAL
from cgsim.central.carney import CarneyIC, linear_bmf
from cgsim.central.sfie import SFIE

FS = 20e3


def sam_population(fms, dur, r0=2000.0, depth=1.0, cfs=(1000.0, 4000.0)):
    t = np.arange(int(dur * FS)) / FS
    x = np.stack([r0 * (1 + (depth if f > 0 else 0) * np.sin(2 * np.pi * f * t)) for f in fms])
    x = np.repeat(x[:, np.newaxis], len(cfs), 1)
    return xr.DataArray(x, dims=('trial', 'cf', 'time'), coords={'cf': list(cfs)},
                        attrs={'fs': FS})


def log_peak(f, y, mode='max'):
    y = np.asarray(y, dtype=float)
    i = int(np.argmax(y) if mode == 'max' else np.argmin(y))
    if i in (0, len(y) - 1):
        return float(f[i])
    a, b, c = y[i - 1:i + 2]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    lf = np.log(f)
    return float(np.exp(lf[i] + d * (lf[i + 1] - lf[i])))


def steady_window(out, f, dur, settle=0.3, skip=10):
    '''
    Last integer number of modulation periods of each trial (time axis last).
    '''
    fs = out.attrs['fs']
    win = np.floor((dur - settle) * f) / f if f > 0 else dur - settle
    n = int(round(win * fs))
    return slice(-n - skip, -skip), n


def carney_mtf(fms, dur=4.3, depth=1.0):
    '''
    Rate MTFs (rectified model) and linear modulation gain (unrectified).
    '''
    res = {}
    fm_all = np.r_[0, fms]
    pop = sam_population(fm_all, dur, depth=depth)
    ic = CarneyIC(fs_out=1000.0)
    out = ic.process(pop)
    rate = []
    for i, f in enumerate(fm_all):
        sl, _ = steady_window(out, f, dur)
        rate.append(out.isel(trial=i).values[..., 0, sl].mean(-1))  # (type, bmf), CF 1 kHz
    rate = np.array(rate)
    res['bmf'] = ic.bmf
    res['tau_ex_ms'] = [t * 1e3 for t in ic.tau_ex]
    res['linear_rule_bmf'] = [linear_bmf(t, ic.ic, ic.cn) for t in ic.tau_ex]
    res['be_rate_peak'] = [log_peak(fms, rate[1:, 0, j]) for j in range(len(ic.bmf))]
    res['bs_rate_min'] = [log_peak(fms, rate[1:, 1, j], 'min') for j in range(len(ic.bmf))]
    res['bs_min_over_unmod'] = [float(rate[1:, 1, j].min() / rate[0, 1, j])
                                for j in range(len(ic.bmf))]
    res['be_rate'] = rate[1:, 0].tolist()
    res['bs_rate'] = rate[1:, 1].tolist()
    res['bs_rate_unmod'] = rate[0, 1].tolist()

    # Linear check: unrectified model, amplitude of the output component at
    # fm divided by that of the input (small depth keeps the AN input positive).
    lin = CarneyIC(rectify=False, cell_types=('BE',), fs_out=1000.0)
    pop = sam_population(fms, dur, depth=0.2)
    out = lin.process(pop)
    fs = out.attrs['fs']
    gain = []
    for i, f in enumerate(fms):
        sl, n = steady_window(out, f, dur)
        y = out.isel(trial=i).values[0, :, 0, sl]  # (bmf, time)
        t = np.arange(y.shape[-1]) / fs
        amp = 2 * np.abs((y * np.exp(-2j * np.pi * f * t)).mean(-1))
        gain.append(amp / (0.2 * 2000.0))
    gain = np.array(gain)
    res['linear_gain_peak'] = [log_peak(fms, gain[:, j]) for j in range(len(lin.bmf))]
    return res


def modfb_mtf(name, fms, dur=2.3, depth=0.5):
    backend = CENTRAL.create(name)
    pop = sam_population(np.r_[0, fms], dur, depth=depth)
    out = backend.process(pop)
    n = int(1.0 * out.attrs['fs'])
    y = out.values[..., -n - 20:-20].astype(float)
    rms = np.sqrt((y ** 2).mean(-1))
    resp = rms[1:] - rms[0]  # (fm, bmf, cf)
    mfc = out['bmf'].values
    peaks = {cf: [log_peak(fms, resp[:, k, c]) if mfc[k] > 0 else None
                  for k in range(len(mfc))]
             for c, cf in enumerate(out['cf'].values)}
    return {'mfc': mfc.tolist(), 'peak_cf1000': peaks[1000.0], 'peak_cf4000': peaks[4000.0],
            'response_cf1000': resp[:, :, 0].tolist(), 'fs_out': out.attrs['fs']}


def ripple_population(rate, scale, direction, dur=1.0, fs=2000.0, n_cf=400, depth=0.5):
    cf = np.geomspace(125, 8000, n_cf)
    t = np.arange(int(dur * fs)) / fs
    x = np.log2(cf / 125)
    sign = -1 if direction == 'up' else 1
    v = 1000 * (1 + depth * np.cos(2 * np.pi * (rate * t[np.newaxis] + sign * scale * x[:, np.newaxis])))
    return xr.DataArray(v, dims=('cf', 'time'), coords={'cf': cf}, attrs={'fs': fs})


def strf_tuning():
    backend = CENTRAL.create('chi_ru_shamma')
    res = {}
    for direction in ('up', 'down'):
        out = backend.process(ripple_population(4.0, 2.0, direction))
        m = out.isel(cf=slice(24, -24), time=slice(50, -50)).mean(['cf', 'time'])
        i, j = np.unravel_index(int(np.argmax(m.values)), m.shape)
        peak_rate, peak_scale = float(m['rate'][i]), float(m['scale'][j])
        res[direction] = {
            'peak_rate': peak_rate, 'peak_scale': peak_scale,
            'peak_value': float(m[i, j]), 'ripple_amplitude': 500.0,
            'mirror_value': float(m.sel(rate=-peak_rate, scale=peak_scale)),
            'map': m.values.tolist(), 'rates': m['rate'].values.tolist(),
            'scales': m['scale'].values.tolist()}
    return res


def gain_scaling():
    '''
    Relative deviation from exact scaling for a fixed gain of 2.5 per
    stage, no post_noise.
    '''
    rng = np.random.default_rng(0)
    x = 1000 + 500 * rng.random((2, 6, 2000))
    pop = xr.DataArray(x, dims=('trial', 'cf', 'time'),
                       coords={'cf': np.geomspace(500, 8000, 6)}, attrs={'fs': FS})
    res = {}
    for name in ('sfie', 'carney_ic', 'dau1997', 'casp', 'chi_ru_shamma'):
        b = CENTRAL.create(name)
        ref = b.process(pop).values.astype(float)
        for stage in b.stages:
            out = b.process(pop, {stage: 2.5}).values.astype(float)
            dev = float(np.abs(out - 2.5 * ref).max() / np.abs(2.5 * ref).max())
            entry = {'max_rel_dev': dev}
            if dev > 1e-3:
                mask = np.abs(ref) > 1e-3 * np.abs(ref).max()
                entry['median_output_ratio'] = float(np.median(out[mask] / ref[mask]))
            res[f'{name}.{stage}'] = entry
    return res


def plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), constrained_layout=True)
    c = results['carney']
    fms = np.array(c['fm'])
    be = np.array(c['be_rate'])
    bs = np.array(c['bs_rate'])
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(c['bmf'])))
    ax = axes[0]
    for j, b in enumerate(c['bmf']):
        ax.plot(fms, be[:, j] / be[:, j].max(), color=colors[j], label=f'{b:g} Hz')
        ax.plot(fms, bs[:, j] / c['bs_rate_unmod'][j], color=colors[j], ls='--', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('Modulation frequency (Hz)')
    ax.set_ylabel('Normalised mean rate')
    ax.set_title('CarneyIC: BE (solid) / BS (dashed)', loc='left', fontsize=9)
    ax.legend(title='Target BMF', fontsize=7, title_fontsize=7, frameon=False)

    for ax, key, title in [(axes[1], 'dau1997', 'Dau1997 modulation filters'),
                           (axes[2], 'casp', 'CASP modulation filters')]:
        d = results[key]
        fm = np.array(d['fm'])
        r = np.array(d['response_cf1000'])
        mfc = d['mfc']
        cols = plt.cm.plasma(np.linspace(0, 0.85, len(mfc)))
        for k, f in enumerate(mfc):
            if f == 0:
                continue
            ax.plot(fm, r[:, k] / r[:, k].max(), color=cols[k], label=f'{f:.0f} Hz')
            ax.axvline(f, color=cols[k], lw=0.5, ls=':')
        ax.set_xscale('log')
        ax.set_xlabel('Modulation frequency (Hz)')
        ax.set_ylabel('Normalised RMS response')
        ax.set_title(title + ' (CF 1 kHz)', loc='left', fontsize=9)
        ax.legend(title='Centre freq.', fontsize=6, title_fontsize=7, frameon=False, ncol=2)

    s = results['strf']['up']
    ax = axes[3]
    order = np.argsort(s['rates'])
    m = np.array(s['map'])[order]
    im = ax.imshow(m, aspect='auto', origin='lower', cmap='viridis')
    ax.set_yticks(range(len(order)), [f'{s["rates"][i]:g}' for i in order])
    ax.set_xticks(range(len(s['scales'])), [f'{v:g}' for v in s['scales']])
    ax.set_ylabel('Rate (Hz; + = upward)')
    ax.set_xlabel('Scale (cyc/oct)')
    ax.set_title('STRF: upward ripple 4 Hz, 2 cyc/oct', loc='left', fontsize=9)
    fig.colorbar(im, ax=ax, label='Mean |response|')
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fms = np.geomspace(1, 128, 43)
    results = {'carney': {'fm': fms.tolist(), **carney_mtf(fms)}}
    fm_mod = np.geomspace(2, 300, 45)
    for name in ('dau1997', 'casp'):
        results[name] = {'fm': fm_mod.tolist(), **modfb_mtf(name, fm_mod)}
    results['strf'] = strf_tuning()
    results['gain'] = gain_scaling()
    (outdir / 'central_validation.json').write_text(json.dumps(results, indent=1))
    plot(results, outdir / 'central_validation.png')
    return results


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
