'''
Helpers shared by the modulation-detection tasks.

All tasks follow the same temporal layout::

    |<- ramp ->|<------ steady ------>|<- depth ramp ->|<--- modulated --->|<- ramp ->|
    0                                 t0                                           T

``t0 = steady``. The modulated segment is ``[t0, T)``; the onset/offset
ramps are cos^2 ramps (psiaudio) over the whole token. Plateaus, used for
level equalization and verification, exclude the onset/offset ramps and,
for the modulated segment, the depth ramp.
'''
import numpy as np

from psiaudio import stim, util
from psiaudio.calibration import FlatCalibration


#: Reference pressure (Pa) for dB SPL.
P_REF = 20e-6


def pa_calibration():
    '''
    Calibration under which ``level`` is dB SPL and the waveform is in Pa.

    ``FlatCalibration.from_spl(94)`` treats 1 unit as 94 dB SPL, but 1 Pa is
    93.98 dB SPL, which would make every stimulus 0.021 dB too soft. Using
    the exact value keeps the waveform in Pa.
    '''
    return FlatCalibration.from_spl(util.patodb(1.0))


def level_to_rms(level):
    '''
    RMS pressure (Pa) of a stimulus at ``level`` dB SPL.
    '''
    # A flat calibration has the same scaling at every frequency, so the
    # frequency argument is arbitrary.
    return float(pa_calibration().get_sf(1000.0, level))


def rms_to_level(x):
    '''
    Level (dB SPL) of a pressure waveform ``x`` (Pa).
    '''
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) / P_REF))


def depth_db_to_m(value):
    '''
    Convert depth in dB (20 log10 m) to the linear index m; -inf gives 0.
    '''
    value = float(value)
    if np.isneginf(value):
        return 0.0
    return float(10 ** (value / 20))


class SegmentLayout:
    '''
    Sample indices of the steady and modulated segments of a token.

    Parameters
    ----------
    fs : float
        Sampling rate (Hz).
    steady : float
        Duration (s) of the unmodulated segment, including the onset ramp.
    modulated : float
        Duration (s) of the modulated segment, including the depth ramp and
        the offset ramp.
    ramp : float
        Duration (s) of the cos^2 onset and offset ramps.
    depth_ramp : float
        Duration (s) over which the modulation depth rises from 0 to its
        final value at the start of the modulated segment.
    '''

    def __init__(self, fs, steady, modulated, ramp, depth_ramp=0.0):
        self.fs = float(fs)
        self.n_steady = int(round(steady * fs))
        self.n_mod = int(round(modulated * fs))
        self.n = self.n_steady + self.n_mod
        self.n_ramp = int(round(ramp * fs))
        self.n_depth_ramp = int(round(depth_ramp * fs))
        # steady = 0 gives a token modulated throughout (onset ramp inside the
        # modulated segment), as in Mehraei et al. (2014).
        if self.n_steady > 0 and self.n_ramp >= self.n_steady:
            raise ValueError('The onset ramp must be shorter than the steady segment')
        if self.n_depth_ramp + self.n_ramp >= self.n_mod:
            raise ValueError('Depth ramp plus offset ramp must be shorter than the modulated segment')

    @property
    def t(self):
        '''
        Time (s) of every sample from token onset.
        '''
        return np.arange(self.n) / self.fs

    @property
    def t_mod(self):
        '''
        Time (s) relative to modulation onset; negative in the steady segment.
        '''
        return (np.arange(self.n) - self.n_steady) / self.fs

    @property
    def steady_plateau(self):
        return slice(self.n_ramp, self.n_steady)

    @property
    def mod_plateau(self):
        # With no steady segment the onset ramp lies inside the modulated one.
        return slice(max(self.n_steady + self.n_depth_ramp, self.n_ramp), self.n - self.n_ramp)

    def depth_profile(self):
        '''
        Relative modulation depth (0 to 1) of every sample.

        0 in the steady segment, a cos^2 rise over the depth ramp, then 1.
        A gradual rise keeps the envelope continuous at the modulation onset
        for any starting phase of the modulator.
        '''
        d = np.zeros(self.n)
        d[self.n_steady:] = 1.0
        if self.n_depth_ramp > 0:
            rise = stim.cos2ramp(2 * self.n_depth_ramp)[:self.n_depth_ramp]
            d[self.n_steady:self.n_steady + self.n_depth_ramp] = rise
        return d

    def onset_offset_envelope(self):
        '''
        cos^2 onset/offset ramps over the whole token (psiaudio).
        '''
        return stim.cos2envelope(self.fs, self.n / self.fs, self.n_ramp / self.fs,
                                 samples=self.n)

    def equalize(self, x):
        '''
        Scale each segment of ``x`` to unit RMS over its plateau.

        The scale factor changes from the steady value to the modulated value
        along the same cos^2 shape as the depth ramp (or abruptly if there is
        no depth ramp), so the gain itself adds no step at the onset of
        modulation. This removes level cues exactly for every token, which
        the expected-power correction alone cannot do for a random carrier,
        whose realized RMS varies from segment to segment.
        '''
        g_s = 1 / np.sqrt(np.mean(np.square(x[self.steady_plateau])))
        g_m = 1 / np.sqrt(np.mean(np.square(x[self.mod_plateau])))
        gain = g_s + (g_m - g_s) * self.depth_profile()
        return x * gain


def rove_db(rng, rove):
    '''
    Level rove (dB) drawn uniformly from [-rove/2, rove/2].
    '''
    if rove <= 0:
        return 0.0
    return float(rng.uniform(-rove / 2, rove / 2))


def split_rng(rng):
    '''
    Independent generators for the carrier and the level rove.

    Spawning separate streams keeps a token's carrier identical whatever
    the rove setting.
    '''
    carrier_rng, rove_rng = rng.spawn(2)
    return carrier_rng, rove_rng


def band_noise(rng, n, fs, fl, fh):
    '''
    Gaussian noise with a rectangular spectrum from ``fl`` to ``fh`` (Hz).

    Generated in the frequency domain, so the band edges are exact (no
    filter skirts), and scaled to unit RMS.

    Parameters
    ----------
    rng : numpy.random.Generator
    n : int
        Number of samples.
    fs : float
        Sampling rate (Hz).
    fl, fh : float
        Band edges (Hz), ``0 <= fl < fh <= fs / 2``.

    Returns
    -------
    array, shape (n,)
    '''
    if not 0 <= fl < fh <= fs / 2:
        raise ValueError(f'Invalid band {fl}-{fh} Hz for fs={fs}')
    freq = np.fft.rfftfreq(n, 1 / fs)
    band = (freq >= fl) & (freq <= fh)
    spectrum = np.zeros(freq.size, dtype=complex)
    k = int(band.sum())
    spectrum[band] = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    x = np.fft.irfft(spectrum, n)
    return x / np.sqrt(np.mean(np.square(x)))


def octave_edges(fc, octaves):
    '''
    Edges (Hz) of a band ``octaves`` wide, centred on ``fc`` on a log axis.
    '''
    return fc * 2 ** (-octaves / 2), fc * 2 ** (octaves / 2)
