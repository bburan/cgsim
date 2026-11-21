'''
Sinusoidal amplitude-modulation (AM) detection with a narrowband-noise carrier.
'''
import numpy as np

from ..registry import TASK
from .base import DetectionTask
from .common import (SegmentLayout, band_noise, depth_db_to_m, level_to_rms,
                     octave_edges, rove_db, split_rng)


def sam_gain(m, phase):
    '''
    Power-equalized SAM envelope, ``(1 + m sin(phase)) / sqrt(1 + m^2 / 2)``.

    ``m`` may vary over time (e.g., during the depth ramp). Dividing by the
    expected RMS of the modulator removes the overall level increase that
    modulation would otherwise add.
    '''
    m = np.asarray(m, dtype=float)
    return (1 + m * np.sin(phase)) / np.sqrt(1 + m ** 2 / 2)


@TASK.register('am')
class AMDetection(DetectionTask):
    '''
    Detection of slow sinusoidal AM of a band of noise.

    Each token is a band of Gaussian noise (default one octave centred on
    4 kHz) that is unmodulated in the steady segment and sinusoidally
    amplitude modulated in the modulated segment::

        x(t) = c(t) * (1 + m d(t) sin(2 pi fm (t - t0) + mod_phase))
                    / sqrt(1 + (m d(t))^2 / 2)

    where c is the carrier and d(t) rises from 0 to 1 over ``depth_ramp``
    (cos^2) so that the envelope is continuous at the modulation onset. The
    reference is the unmodulated carrier. The adaptive variable is the
    modulation depth in dB, ``20 log10 m``.

    Parameters
    ----------
    fs : float
        Sampling rate (Hz).
    level : float
        Overall level (dB SPL) of each segment, before any level rove.
    seed : int
        Base seed for the noise carrier and level rove.
    fc : float
        Centre frequency (Hz) of the noise band (geometric centre).
    bandwidth : float
        Width of the noise band (octaves).
    mod_rate : float
        Modulation rate fm (Hz).
    mod_phase : float
        Phase (rad) of the sine modulator at the modulation onset. 0 starts
        the envelope at its mean value, rising.
    steady : float
        Duration (s) of the unmodulated segment (includes the onset ramp).
    modulated : float
        Duration (s) of the modulated segment (includes the depth ramp and
        offset ramp).
    ramp : float
        Duration (s) of the cos^2 onset and offset ramps.
    depth_ramp : float
        Duration (s) of the cos^2 rise of the modulation depth at the start
        of the modulated segment. 0 switches the modulation on abruptly.
    level_rove : float
        Width (dB) of a uniform level rove applied per token; 0 = no rove.
    equalize : {'exact', 'expected'}
        How level cues are removed. 'expected' divides by the expected RMS
        of the modulator, sqrt(1 + m^2 / 2), only; the realized RMS of each
        segment then still varies from token to token with the noise
        (about 0.2 dB for 0.5 s of an octave band at 4 kHz). 'exact' also
        scales each segment's plateau to exactly ``level``.
    '''

    version = '1'
    variable = 'depth_db'
    variable_units = 'dB (20 log10 m)'
    increasing_is_easier = True
    independent_reference_tokens = True

    def __init__(self, fs=100e3, level=60.0, seed=0, fc=4000.0, bandwidth=1.0,
                 mod_rate=4.0, mod_phase=0.0, steady=0.5, modulated=0.5, ramp=0.01,
                 depth_ramp=0.02, level_rove=0.0, equalize='exact'):
        super().__init__(fs=fs, level=level, seed=seed)
        self.fc = float(fc)
        self.bandwidth = float(bandwidth)
        self.mod_rate = float(mod_rate)
        self.mod_phase = float(mod_phase)
        self.steady = float(steady)
        self.modulated = float(modulated)
        self.ramp = float(ramp)
        self.depth_ramp = float(depth_ramp)
        self.level_rove = float(level_rove)
        if equalize not in ('exact', 'expected'):
            raise ValueError(f'Unknown equalize option {equalize!r}')
        self.equalize = equalize
        self.layout = SegmentLayout(self.fs, self.steady, self.modulated, self.ramp,
                                    self.depth_ramp)
        self.band = octave_edges(self.fc, self.bandwidth)
        if self.band[1] > self.fs / 2:
            raise ValueError(f'Noise band {self.band} exceeds Nyquist ({self.fs / 2} Hz)')

    def _config(self):
        return {'fc': self.fc, 'bandwidth': self.bandwidth, 'mod_rate': self.mod_rate,
                'mod_phase': self.mod_phase, 'steady': self.steady,
                'modulated': self.modulated, 'ramp': self.ramp,
                'depth_ramp': self.depth_ramp, 'level_rove': self.level_rove,
                'equalize': self.equalize}

    def modulator(self, value):
        '''
        Power-equalized modulator gain of every sample for depth ``value`` (dB).
        '''
        m = depth_db_to_m(value)
        if m > 1:
            raise ValueError(f'Modulation depth {value} dB exceeds 0 dB (m > 1)')
        t_mod = self.layout.t_mod
        phase = 2 * np.pi * self.mod_rate * t_mod + self.mod_phase
        return sam_gain(m * self.layout.depth_profile(), phase)

    def carrier(self, token, role):
        '''
        Unit-RMS noise carrier and level rove (dB) for ``token`` and ``role``.
        '''
        carrier_rng, rove_rng = split_rng(self.rng(token, role))
        c = band_noise(carrier_rng, self.layout.n, self.fs, *self.band)
        return c, rove_db(rove_rng, self.level_rove)

    def _make(self, value, token, role):
        c, rove = self.carrier(token, role)
        x = c * self.modulator(value)
        if self.equalize == 'exact':
            x = self.layout.equalize(x)
        x = x * level_to_rms(self.level + rove)
        return x * self.layout.onset_offset_envelope()

    def reference(self, token):
        return self._make(-np.inf, token, 'reference')

    def target(self, value, token):
        return self._make(value, token, 'target')

    def analysis_window(self):
        return (self.layout.n_steady / self.fs, self.layout.n / self.fs)

    def default_values(self):
        '''
        Modulation depths from -30 to 0 dB in 3 dB steps.
        '''
        return np.arange(-30.0, 0.5, 3.0)

    @property
    def duration(self):
        return self.layout.n / self.fs
