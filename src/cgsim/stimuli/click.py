'''
Click stimuli for evoked-potential simulations.
'''
import numpy as np

from .common import level_to_rms


def click(fs=100e3, level=80.0, duration=0.6, onset=0.05, width=100e-6, polarity='condensation'):
    '''
    Rectangular click.

    Parameters
    ----------
    fs : float
        Sampling rate (Hz).
    level : float
        Peak-equivalent SPL (dB peSPL): the click's peak pressure equals the
        peak of a sinusoid of RMS level ``level`` dB SPL.
    duration : float
        Total duration (s); the response window after the click is
        ``duration - onset``.
    onset : float
        Time (s) of the click onset; the time before it is the baseline.
    width : float
        Click duration (s), default 100 us.
    polarity : {'condensation', 'rarefaction'}
        Sign of the pressure pulse (condensation = positive).

    Returns
    -------
    array, shape (round(duration * fs),)
        Pressure (Pa).
    '''
    if polarity not in ('condensation', 'rarefaction'):
        raise ValueError(f'Unknown polarity {polarity!r}')
    n = int(round(duration * fs))
    i0 = int(round(onset * fs))
    n_click = max(1, int(round(width * fs)))
    if i0 + n_click > n:
        raise ValueError('Click does not fit in the stimulus')
    x = np.zeros(n)
    peak = np.sqrt(2) * level_to_rms(level)
    x[i0:i0 + n_click] = peak if polarity == 'condensation' else -peak
    return x
