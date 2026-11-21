'''
Tabulate how each periphery backend realises the named hearing profiles.

Prints Markdown tables (used in docs/profiles.md):

1. Requested audiogram at audiometric frequencies.
2. Verhulst 2018: OHC-loss shortfall (requested minus the most the pole
   function can produce) and whether the profile saturates (> 0.5 dB).
3. Bruce 2018: COHC/CIHC from the fitaudiogram2 port (ohc_fraction 1 and
   2/3) and the residual shortfall.
4. CoNNear: chosen cochlea variant and its audiogram mismatch.
5. Synaptogram profiles: surviving synapses per IHC (LSR/MSR/HSR) at 1, 4
   and 8 kHz.

Usage::

    python tabulate_profiles.py [profiles.yaml]
'''
import sys

import numpy as np

from cgsim.profiles import age_synaptograms_available, load_profile_library, load_profile_sets


FREQS = (250, 500, 1000, 2000, 4000, 6000, 8000)


def _row(cells):
    return '| ' + ' | '.join(str(c) for c in cells) + ' |'


def _table(header, rows):
    lines = [_row(header), _row([':--'] + ['--:'] * (len(header) - 1))]
    lines += [_row(r) for r in rows]
    return '\n'.join(lines)


def main(path=None):
    from cgsim.periphery.verhulst2018 import max_ohc_loss, ohc_shortfall
    from cgsim.periphery import bruce2018, connear

    sets = load_profile_sets(path)
    lib = load_profile_library(path)
    hearing = sets['hearing']['profiles']

    print('### Requested audiograms (dB HL)\n')
    print(_table(['profile'] + [f'{f} Hz' for f in FREQS],
                 [[n] + [f'{v:.1f}' for v in h.interp(np.array(FREQS, float))] for n, h in hearing.items()]))

    cf, lim = max_ohc_loss()
    o = np.argsort(cf)
    print('\n### Verhulst 2018 maximum OHC loss (dB)\n')
    print(_table(['', *[f'{f} Hz' for f in FREQS]],
                 [['max OHC loss'] + [f'{np.interp(np.log(f), np.log(cf[o]), lim[o]):.1f}' for f in FREQS]]))

    print('\n### Verhulst 2018 shortfall (dB not reproduced by OHC loss), 250 Hz - 8 kHz\n')
    rows = []
    for n, h in hearing.items():
        cfs, short = ohc_shortfall(h)
        oo = np.argsort(cfs)
        at = [np.interp(np.log(f), np.log(cfs[oo]), short[oo]) for f in FREQS]
        # Only the audiometric range counts: the pole model's gain is small
        # at the apical and basal ends, so almost any loss saturates there.
        band = (cfs >= 250) & (cfs <= 8000)
        cfs, short = cfs[band], short[band]
        sat = cfs[short > 0.5]
        span = f'{sat.min():.0f}-{sat.max():.0f}' if sat.size else '-'
        flagged = bool(lib['hearing']['profiles'][n].get('saturates_verhulst', False))
        rows.append([n] + [f'{a:.1f}' for a in at] + [f'{short.max():.1f}', span,
                                                       'yes' if short.max() > 0.5 else 'no',
                                                       'yes' if flagged else 'no'])
    print(_table(['profile'] + [f'{f} Hz' for f in FREQS] +
                 ['max', 'CF range > 0.5 dB (Hz)', 'saturates', 'flagged in yaml'], rows))

    bcf, blim = bruce2018.max_ohc_loss('human_shera')
    print('\n### Bruce 2018 (human, Shera tuning) maximum OHC-only shift (dB, COHC = 0)\n')
    print(_table(['', *[f'{f} Hz' for f in FREQS]],
                 [['max OHC shift'] + [f'{blim[np.argmin(np.abs(bcf - f))]:.1f}' for f in FREQS]]))

    for frac in (1.0, 2 / 3):
        print(f'\n### Bruce 2018 COHC / CIHC, ohc_fraction = {frac:.2g}\n')
        rows = []
        for n, h in hearing.items():
            imp = bruce2018.impairment_for_hearing(h, np.array(FREQS, float), ohc_fraction=frac)
            rows.append([n] + [f'{c:.2f}/{i:.2f}' for c, i in zip(imp['cohc'], imp['cihc'])] +
                        [f'{np.nanmax(imp["shortfall"]):.1f}'])
        print(_table(['profile'] + [f'{f} Hz' for f in FREQS] + ['max shortfall'], rows))

    print('\n### CoNNear cochlea variant\n')
    rows = []
    for n, h in hearing.items():
        try:
            v = connear.variant_for_hearing(h)
            err = connear.variant_audiogram_error(h, v)
            rows.append([n, v, f'{err:.1f}'])
        except ValueError:
            errs = {v: connear.variant_audiogram_error(h, v) for v in connear.VARIANTS}
            best = min(errs, key=errs.get)
            rows.append([n, f'none (closest {best})', f'{errs[best]:.1f}'])
    print(_table(['profile', 'variant', 'max mismatch 250-8000 Hz (dB)'], rows))

    print('\n### Synaptogram profiles: synapses per IHC, LSR/MSR/HSR (total)\n')
    rows = []
    syn_lib = lib['synaptogram']['profiles']
    for n, s in sets['synaptogram']['profiles'].items():
        if s.reference == 'age' and not age_synaptograms_available():
            rows.append([n, f'needs {syn_lib[n].get("requires", "DEAFFERENTATION_BASE_PATH")}', '', ''])
            continue
        c = s.counts([1000, 4000, 8000]).values
        rows.append([n] + [f'{c[0, i]:.2f}/{c[1, i]:.2f}/{c[2, i]:.2f} ({c[:, i].sum():.2f})' for i in range(3)])
    print(_table(['profile', '1 kHz', '4 kHz', '8 kHz'], rows))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
