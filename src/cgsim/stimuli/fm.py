'''
Sinusoidal frequency-modulation (FM) detection.
'''
import numpy as np

from ..registry import TASK
from .base import DetectionTask
from .common import SegmentLayout, level_to_rms, rove_db, split_rng


@TASK.register('fm')
class FMDetection(DetectionTask):
    '''
    Detection of slow sinusoidal FM of a pure tone.

    Each token is an unmodulated tone (steady segment) that continues,
    phase-continuously, into a frequency-modulated segment. The instantaneous
    frequency in the modulated segment is::

        f(t) = fc + df * sin(2 pi fm (t - t0) + mod_phase)

    With the default ``mod_phase=0`` the deviation is zero at the
    modulation onset ``t0`` and rises first, so the modulation starts
    without a step in frequency. The phase is the exact integral of f(t),
    so there is no phase discontinuity for any ``mod_phase``. The reference
    is the unmodulated tone. The starting phase of the carrier is random per
    token.

    Parameters
    ----------
    fs : float
        Sampling rate (Hz).
    level : float
        Level of the tone (dB SPL).
    seed : int
        Base seed for the per-token random starting phase and level rove.
    fc : float
        Carrier frequency (Hz).
    mod_rate : float
        Modulation rate fm (Hz).
    mod_phase : float
        Phase (rad) of the frequency modulator at the modulation onset. A
        non-zero value gives a step in instantaneous frequency at onset.
    steady : float
        Duration (s) of the unmodulated segment (includes the onset ramp).
    modulated : float
        Duration (s) of the modulated segment (includes the offset ramp).
    ramp : float
        Duration (s) of the cos^2 onset and offset ramps.
    level_rove : float
        Width (dB) of a uniform level rove applied per token; 0 = no rove.

    Notes
    -----
    The adaptive variable is the peak frequency deviation ``df`` (Hz). Use
    :meth:`percent` to express it as a percentage of the carrier.
    '''

    version = '1'
    variable = 'deviation_hz'
    variable_units = 'Hz'
    increasing_is_easier = True
    # The random starting phase of the reference and target are drawn
    # independently; a tone carrier gives no fine-structure cue anyway.
    independent_reference_tokens = True

    def __init__(self, fs=100e3, level=60.0, seed=0, fc=4000.0, mod_rate=4.0,
                 mod_phase=0.0, steady=0.5, modulated=0.5, ramp=0.01, level_rove=0.0):
        super().__init__(fs=fs, level=level, seed=seed)
        self.fc = float(fc)
        self.mod_rate = float(mod_rate)
        self.mod_phase = float(mod_phase)
        self.steady = float(steady)
        self.modulated = float(modulated)
        self.ramp = float(ramp)
        self.level_rove = float(level_rove)
        if not 0 < self.fc < self.fs / 2:
            raise ValueError(f'Carrier {self.fc} Hz is outside 0-{self.fs / 2} Hz')
        self.layout = SegmentLayout(self.fs, self.steady, self.modulated, self.ramp)

    def _config(self):
        return {'fc': self.fc, 'mod_rate': self.mod_rate, 'mod_phase': self.mod_phase,
                'steady': self.steady, 'modulated': self.modulated, 'ramp': self.ramp,
                'level_rove': self.level_rove}

    def percent(self, value):
        '''
        Peak deviation ``value`` (Hz) as a percentage of the carrier.
        '''
        return 100 * np.asarray(value, dtype=float) / self.fc

    def instantaneous_frequency(self, value):
        '''
        Instantaneous frequency (Hz) of every sample for deviation ``value``.
        '''
        t_mod = self.layout.t_mod
        f = np.full(t_mod.size, self.fc)
        on = t_mod >= 0
        f[on] += value * np.sin(2 * np.pi * self.mod_rate * t_mod[on] + self.mod_phase)
        return f

    def _phase(self, value):
        # Closed-form integral of the instantaneous frequency, which avoids
        # the drift of a cumulative sum and is exactly continuous at t0.
        t, t_mod = self.layout.t, self.layout.t_mod
        phase = 2 * np.pi * self.fc * t
        if value != 0:
            on = t_mod >= 0
            w = 2 * np.pi * self.mod_rate
            phase[on] += (value * 2 * np.pi / w) * \
                (np.cos(self.mod_phase) - np.cos(w * t_mod[on] + self.mod_phase))
        return phase

    def _make(self, value, token, role):
        carrier_rng, rove_rng = split_rng(self.rng(token, role))
        start_phase = carrier_rng.uniform(0, 2 * np.pi)
        level = self.level + rove_db(rove_rng, self.level_rove)
        x = np.sqrt(2) * level_to_rms(level) * np.cos(self._phase(float(value)) + start_phase)
        return x * self.layout.onset_offset_envelope()

    def reference(self, token):
        return self._make(0.0, token, 'reference')

    def target(self, value, token):
        if value < 0:
            raise ValueError('Frequency deviation must be >= 0')
        if value >= self.fc:
            raise ValueError('Frequency deviation must be smaller than the carrier')
        return self._make(value, token, 'target')

    def analysis_window(self):
        return (self.layout.n_steady / self.fs, self.layout.n / self.fs)

    def default_values(self):
        '''
        Peak deviations (Hz) spaced by a factor of sqrt(2) from 1 to 128 Hz
        (0.025% to 3.2% of a 4 kHz carrier).
        '''
        return 2.0 ** np.arange(0, 7.5, 0.5)

    @property
    def duration(self):
        return self.layout.n / self.fs
