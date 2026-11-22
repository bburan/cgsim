'''
Spectrotemporal-modulation (STM, moving ripple) detection.
'''
import numpy as np

from ..registry import TASK
from .am import sam_gain
from .base import DetectionTask
from .common import SegmentLayout, depth_db_to_m, level_to_rms, rove_db, split_rng


def _pair(x):
    '''
    (lower, upper) from a scalar or a two-element sequence.
    '''
    if np.ndim(x) == 0:
        return float(x), float(x)
    lower, upper = x
    return float(lower), float(upper)


@TASK.register('stm')
class STMDetection(DetectionTask):
    '''
    Detection of a moving spectrotemporal ripple on a band of noise.

    The carrier is a dense complex of log-spaced tones with random starting
    phases (``tones_per_octave`` per octave). Tones inside the target band
    (default one octave centred on 4 kHz) are modulated in the modulated
    segment by a moving ripple; tones in the flanking masker bands are never
    modulated. Building the carrier from discrete tones makes the ripple
    exact: the amplitude of the tone at ``x = log2(f / fc)`` octaves is::

        a(x, t) = (1 + m d(t) sin(2 pi (w (t - t0) - s Omega x) + ripple_phase))
                  / sqrt(1 + (m d(t))^2 / 2)

    with ripple density Omega (cycles/octave), rate w (Hz), ``s = +1`` for
    an upward-moving ripple (peaks move to higher frequency over time) and
    ``s = -1`` for downward, and a depth ramp d(t) (cos^2, 0 to 1) at the
    modulation onset. The reference is the unmodulated complex. The adaptive
    variable is the modulation depth in dB, ``20 log10 m``.

    Parameters
    ----------
    fs : float
        Sampling rate (Hz).
    level : float
        Overall level (dB SPL) of the whole complex (target band plus
        flankers) in each segment, before any level rove.
    seed : int
        Base seed for the tone phases and level rove.
    fc : float
        Geometric centre (Hz) of the target band. Also the reference point
        (x = 0) of ``ripple_phase``.
    bandwidth : float
        Width of the target (modulated) band (octaves).
    tones_per_octave : float
        Density of the carrier tones. At least 20 per octave keeps a
        2 cycles/octave ripple well sampled (10 tones per ripple cycle).
    spectrum : {'flat', 'equal'}
        'flat' scales tone amplitudes by sqrt(f) so the long-term spectrum
        level (power per Hz) is constant, like white noise; 'equal' gives
        every tone the same amplitude (equal power per octave, -3 dB/octave
        spectrum level).
    flank_width : float or (float, float)
        Width (octaves) of the lower and upper unmodulated masker bands.
        0 removes a flanker.
    flank_gap : float or (float, float)
        Gap (octaves) between the target band and the lower and upper
        flankers.
    flank_level : float
        Level (dB) of the flanker tones relative to target-band tones at the
        same frequency, i.e., relative spectrum level.
    ripple_density : float
        Ripple density Omega (cycles/octave).
    mod_rate : float
        Ripple rate w (Hz).
    direction : {'up', 'down'}
        Direction in which the ripple moves along the frequency axis.
    ripple_phase : float or 'random'
        Phase (rad) of the ripple at ``fc`` at the modulation onset.
        'random' draws it uniformly from [0, 2 pi) for every token and role
        (from a stream separate from the carrier phases and rove), as in
        Bernstein et al. (2013) and Mehraei et al. (2014), where the spectral
        starting phase is random on every presentation.
    steady : float
        Duration (s) of the unmodulated segment (includes the onset ramp).
        0 gives a token modulated throughout (use ``depth_ramp=0`` and
        ``equalize='none'``), as in Mehraei et al. (2014).
    modulated : float
        Duration (s) of the modulated segment (includes the depth ramp and
        offset ramp).
    ramp : float
        Duration (s) of the cos^2 onset and offset ramps.
    depth_ramp : float
        Duration (s) of the cos^2 rise of the modulation depth.
    level_rove : float
        Width (dB) of a uniform level rove applied per token; 0 = no rove.
    equalize : {'exact', 'expected', 'none'}
        'expected' only divides the target band by sqrt(1 + m^2 / 2);
        'exact' also scales each segment's plateau to exactly ``level``;
        'none' applies neither, so with ``power_normalize=False`` the
        modulation sidebands add power (up to 1.76 dB in the target band at
        m = 1), as in the sideband construction of Mehraei et al. (2014).
        ``level`` then sets the level of the unmodulated complex.
    power_normalize : bool
        Divide the target-band envelope by sqrt(1 + m^2 / 2) (default True).
        False gives the plain linear envelope 1 + m sin(...).
    '''

    version = '1'
    variable = 'depth_db'
    variable_units = 'dB (20 log10 m)'
    increasing_is_easier = True
    independent_reference_tokens = True

    def __init__(self, fs=100e3, level=60.0, seed=0, fc=4000.0, bandwidth=1.0,
                 tones_per_octave=50, spectrum='flat', flank_width=1.0, flank_gap=0.0,
                 flank_level=0.0, ripple_density=2.0, mod_rate=4.0, direction='up',
                 ripple_phase=0.0, steady=0.5, modulated=0.5, ramp=0.01, depth_ramp=0.02,
                 level_rove=0.0, equalize='exact', power_normalize=True):
        super().__init__(fs=fs, level=level, seed=seed)
        self.fc = float(fc)
        self.bandwidth = float(bandwidth)
        self.tones_per_octave = float(tones_per_octave)
        if spectrum not in ('flat', 'equal'):
            raise ValueError(f'Unknown spectrum {spectrum!r}')
        self.spectrum = spectrum
        self.flank_width = _pair(flank_width)
        self.flank_gap = _pair(flank_gap)
        self.flank_level = float(flank_level)
        self.ripple_density = float(ripple_density)
        self.mod_rate = float(mod_rate)
        if direction not in ('up', 'down'):
            raise ValueError(f'Unknown direction {direction!r}')
        self.direction = direction
        if isinstance(ripple_phase, str):
            if ripple_phase != 'random':
                raise ValueError(f'Unknown ripple_phase {ripple_phase!r}')
            self.ripple_phase = 'random'
        else:
            self.ripple_phase = float(ripple_phase)
        self.steady = float(steady)
        self.modulated = float(modulated)
        self.ramp = float(ramp)
        self.depth_ramp = float(depth_ramp)
        self.level_rove = float(level_rove)
        if equalize not in ('exact', 'expected', 'none'):
            raise ValueError(f'Unknown equalize option {equalize!r}')
        self.equalize = equalize
        self.power_normalize = bool(power_normalize)
        if self.equalize == 'exact' and self.steady == 0:
            raise ValueError("equalize='exact' needs a steady segment; use 'none' or 'expected'")
        self.layout = SegmentLayout(self.fs, self.steady, self.modulated, self.ramp,
                                    self.depth_ramp)
        self._components = self._build_components()
        if self._components['freq'].max() >= self.fs / 2:
            raise ValueError('Upper flanker exceeds Nyquist; reduce its width or raise fs')

    def _config(self):
        return {'fc': self.fc, 'bandwidth': self.bandwidth,
                'tones_per_octave': self.tones_per_octave, 'spectrum': self.spectrum,
                'flank_width': list(self.flank_width), 'flank_gap': list(self.flank_gap),
                'flank_level': self.flank_level, 'ripple_density': self.ripple_density,
                'mod_rate': self.mod_rate, 'direction': self.direction,
                'ripple_phase': self.ripple_phase, 'steady': self.steady,
                'modulated': self.modulated, 'ramp': self.ramp,
                'depth_ramp': self.depth_ramp, 'level_rove': self.level_rove,
                'equalize': self.equalize,
                # Options added later enter the key only when not default, so
                # cached runs of existing configurations keep their keys.
                **({} if self.power_normalize else {'power_normalize': False})}

    def _band_positions(self, lo, hi):
        # Tones at the centres of equal log-frequency cells, so that tone
        # density is uniform and no tone sits exactly on a band edge.
        n = int(round((hi - lo) * self.tones_per_octave))
        return lo + (np.arange(n) + 0.5) * (hi - lo) / max(n, 1)

    def _build_components(self):
        half = self.bandwidth / 2
        (w_lo, w_hi), (g_lo, g_hi) = self.flank_width, self.flank_gap
        x_target = self._band_positions(-half, half)
        x_lower = self._band_positions(-half - g_lo - w_lo, -half - g_lo) if w_lo > 0 else np.zeros(0)
        x_upper = self._band_positions(half + g_hi, half + g_hi + w_hi) if w_hi > 0 else np.zeros(0)
        x = np.concatenate([x_lower, x_target, x_upper])
        band = np.concatenate([np.full(x_lower.size, -1), np.zeros(x_target.size, int),
                               np.full(x_upper.size, 1)])
        freq = self.fc * 2 ** x
        amp = np.sqrt(freq / self.fc) if self.spectrum == 'flat' else np.ones_like(freq)
        amp[band != 0] *= 10 ** (self.flank_level / 20)
        # Scale to unit expected RMS of the unmodulated complex.
        amp /= np.sqrt(np.sum(amp ** 2) / 2)
        return {'x': x, 'freq': freq, 'amplitude': amp, 'band': band}

    def components(self):
        '''
        Carrier tones: dict of arrays ``x`` (octaves re fc), ``freq`` (Hz),
        ``amplitude`` (unit-RMS complex, before level scaling) and ``band``
        (-1 lower flanker, 0 target, 1 upper flanker).
        '''
        return {k: v.copy() for k, v in self._components.items()}

    def band_edges(self):
        '''
        Nominal edges (Hz) of the lower flanker, target band and upper
        flanker (None for an absent flanker).
        '''
        half = self.bandwidth / 2
        (w_lo, w_hi), (g_lo, g_hi) = self.flank_width, self.flank_gap
        e = lambda a, b: (self.fc * 2 ** a, self.fc * 2 ** b)
        return {'lower': e(-half - g_lo - w_lo, -half - g_lo) if w_lo > 0 else None,
                'target': e(-half, half),
                'upper': e(half + g_hi, half + g_hi + w_hi) if w_hi > 0 else None}

    def ripple_sign(self):
        '''
        s in the ripple phase ``w t - s Omega x``: +1 up, -1 down.
        '''
        return 1.0 if self.direction == 'up' else -1.0

    def tone_phases(self, token, role):
        '''
        Random starting phases of the carrier tones and level rove (dB).
        '''
        carrier_rng, rove_rng = split_rng(self.rng(token, role))
        phases = carrier_rng.uniform(0, 2 * np.pi, self._components['freq'].size)
        return phases, rove_db(rove_rng, self.level_rove)

    def ripple_start_phase(self, token, role):
        '''
        Ripple phase (rad) at ``fc`` at the modulation onset.
        '''
        if self.ripple_phase != 'random':
            return self.ripple_phase
        # Third spawned stream: carrier phases and rove (streams 0 and 1)
        # are unchanged.
        return float(self.rng(token, role).spawn(3)[2].uniform(0, 2 * np.pi))

    def _make(self, value, token, role):
        m = depth_db_to_m(value)
        if m > 1:
            raise ValueError(f'Modulation depth {value} dB exceeds 0 dB (m > 1)')
        comp = self._components
        phases, rove = self.tone_phases(token, role)
        ripple_phase = self.ripple_start_phase(token, role)
        t, t_mod = self.layout.t, self.layout.t_mod
        m_t = m * self.layout.depth_profile()
        s = self.ripple_sign()
        x = np.zeros(self.layout.n)
        # Accumulate tones in blocks to bound memory (block x n_samples).
        block = 16
        for start in range(0, comp['freq'].size, block):
            idx = slice(start, start + block)
            carrier = np.cos(2 * np.pi * comp['freq'][idx, None] * t + phases[idx, None])
            env = np.ones((carrier.shape[0], 1))
            target = comp['band'][idx] == 0
            if m > 0 and target.any():
                ripple = 2 * np.pi * (self.mod_rate * t_mod
                                      - s * self.ripple_density * comp['x'][idx, None]) \
                    + ripple_phase
                if self.power_normalize:
                    gain = sam_gain(m_t, ripple)
                else:
                    gain = 1 + m_t * np.sin(ripple)
                env = np.where(target[:, None], gain, 1.0)
            x += np.sum(comp['amplitude'][idx, None] * env * carrier, axis=0)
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
