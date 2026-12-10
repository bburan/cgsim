'''
Go/no-go detection tasks at 4 kHz: SAM noise, FM tone, tone in noise.

Each task makes a no-go token (``stimulus(None, token)``) and go tokens
(``stimulus(value, token)``) of the same length. Noise carriers, the tone
carrier, the calibration (Pa) and all cos^2 ramps come from psiaudio; the
SAM and FM modulators are written out here because psiaudio's SAM uses a
different depth convention and it has no FM generator.

Go and no-go tokens use independent random draws (noise or carrier phase),
seeded from (task seed, role, token) so every token is reproducible.

Tasks
-----
SAMNoise
    One-octave noise centred on 4 kHz, 70 dB SPL. Go: unmodulated for
    ``steady`` s, then SAM at ``fm`` Hz with depth m (cos^2 depth ramp),
    power-equalized; value = 20 log10 m. No-go: unmodulated.
FMTone
    4-kHz tone, 70 dB SPL. Go: unmodulated for ``steady`` s, then sinusoidal
    FM at ``fm`` Hz with peak deviation df (Hz), phase-continuous, deviation
    starting at 0; value = df. Random carrier phase per token.
ToneInNoise
    Broadband noise (20 Hz-20 kHz) at ``noise_level`` dB SPL overall. Go:
    a 4-kHz tone of ``tone_duration`` s (cos^2 ramps) centred in the noise;
    value = tone level (dB SPL). No-go: noise alone.
'''
import hashlib
import json

import numpy as np
from psiaudio import stim

from .common import level_to_rms, pa_calibration


def _seed(*parts):
    '''
    32-bit integer seed from arbitrary parts (psiaudio noise takes an int seed).
    '''
    h = hashlib.sha1(json.dumps([str(p) for p in parts]).encode()).hexdigest()
    return int(h[:8], 16)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


class GoNoGoTask:
    '''
    Base: fs, overall token duration and ramp, config/key, seeds.
    '''
    name = None
    version = '1'
    variable = None
    variable_units = None

    def __init__(self, fs=100e3, duration=1.0, ramp=0.01, seed=0):
        self.fs = float(fs)
        self.duration = float(duration)
        self.ramp = float(ramp)
        self.seed = int(seed)
        self.n = int(round(self.duration * self.fs))

    def _config(self):
        return {}

    def config(self):
        return {'task': self.name, 'version': self.version, 'fs': self.fs, 'duration': self.duration,
                'ramp': self.ramp, 'seed': self.seed, **self._config()}

    @property
    def key(self):
        return hashlib.sha1(json.dumps(self.config(), sort_keys=True).encode()).hexdigest()[:16]

    def token_seed(self, value, token):
        role = 'nogo' if value is None else 'go'
        return _seed(self.name, self.seed, role, int(token))

    def gate(self, x):
        '''
        cos^2 onset/offset ramps over the whole token (psiaudio).
        '''
        return x * stim.cos2envelope(self.fs, self.duration, self.ramp, samples=self.n)

    def stimulus(self, value, token):
        raise NotImplementedError

    def analysis_window(self):
        raise NotImplementedError


class _ModulatedSegment(GoNoGoTask):
    '''
    Shared layout of SAMNoise and FMTone: steady, then modulated segment.
    '''

    def __init__(self, steady=0.5, fm=4.0, depth_ramp=0.02, **kw):
        super().__init__(**kw)
        self.steady = float(steady)
        self.fm = float(fm)
        self.depth_ramp = float(depth_ramp)
        if not 0 < self.steady < self.duration:
            raise ValueError('steady must lie inside the token')
        self.n0 = int(round(self.steady * self.fs))

    def t_mod(self):
        '''
        Time (s) re modulation onset; negative before it.
        '''
        return (np.arange(self.n) - self.n0) / self.fs

    def depth_profile(self):
        '''
        0 before the onset, cos^2 rise over depth_ramp, then 1.
        '''
        t = self.t_mod()
        if self.depth_ramp <= 0:
            return (t >= 0).astype(float)
        u = np.clip(t / self.depth_ramp, 0, 1)
        return np.sin(np.pi / 2 * u) ** 2

    def analysis_window(self):
        return (self.steady, self.duration)


class SAMNoise(_ModulatedSegment):
    name = 'sam_noise_gonogo'
    variable = 'depth_db'
    variable_units = 'dB (20 log10 m)'

    def __init__(self, level=70.0, fc=4000.0, bandwidth=1.0, filter_rolloff=0.5, **kw):
        super().__init__(**kw)
        self.level = float(level)
        self.fc = float(fc)
        self.bandwidth = float(bandwidth)
        self.filter_rolloff = float(filter_rolloff)
        self.band = (self.fc * 2 ** (-self.bandwidth / 2), self.fc * 2 ** (self.bandwidth / 2))

    def _config(self):
        return {'level': self.level, 'fc': self.fc, 'bandwidth': self.bandwidth, 'fm': self.fm,
                'steady': self.steady, 'depth_ramp': self.depth_ramp, 'filter_rolloff': self.filter_rolloff,
                'carrier': 'psiaudio.bandlimited_noise (sos)'}

    def carrier(self, value, token):
        return stim.bandlimited_noise(self.fs, 1.0, *self.band, samples=self.n,
                                      filter_rolloff=self.filter_rolloff, use_sos=True,
                                      seed=self.token_seed(value, token))

    def stimulus(self, value, token):
        c = self.carrier(value, token)
        if value is not None:
            m = 10 ** (value / 20)
            if m > 1:
                raise ValueError(f'depth {value} dB exceeds 0 dB')
            md = m * self.depth_profile()
            phase = 2 * np.pi * self.fm * np.maximum(self.t_mod(), 0)
            c = c * (1 + md * np.sin(phase)) / np.sqrt(1 + md ** 2 / 2)
        x = c * (level_to_rms(self.level) / _rms(c))      # exact overall level: no level cue
        return self.gate(x)


class FMTone(_ModulatedSegment):
    name = 'fm_tone_gonogo'
    variable = 'deviation_hz'
    variable_units = 'Hz (peak)'

    def __init__(self, level=70.0, fc=4000.0, **kw):
        kw.setdefault('depth_ramp', 0.0)
        super().__init__(**kw)
        self.level = float(level)
        self.fc = float(fc)

    def _config(self):
        return {'level': self.level, 'fc': self.fc, 'fm': self.fm, 'steady': self.steady}

    def stimulus(self, value, token):
        rng = np.random.default_rng(self.token_seed(value, token))
        phase0 = rng.uniform(0, 2 * np.pi)
        if value is None or value == 0:
            # psiaudio tone; FlatCalibration in Pa
            x = stim.tone(self.fs, self.fc, self.level, phase=phase0, calibration=pa_calibration(),
                          samples=self.n)
        else:
            t = np.arange(self.n) / self.fs
            tm = np.maximum(self.t_mod(), 0)
            # integral of 2 pi df sin(2 pi fm tm): (df / fm) (1 - cos(2 pi fm tm))
            phi = 2 * np.pi * self.fc * t + phase0 + value / self.fm * (1 - np.cos(2 * np.pi * self.fm * tm))
            x = np.sqrt(2) * level_to_rms(self.level) * np.cos(phi)
        return self.gate(x)


class ToneInNoise(GoNoGoTask):
    name = 'tone_in_noise_gonogo'
    variable = 'tone_level'
    variable_units = 'dB SPL'

    def __init__(self, noise_level=60.0, fc=4000.0, noise_band=(20.0, 20000.0), tone_duration=0.3,
                 tone_ramp=0.01, filter_rolloff=0.5, **kw):
        super().__init__(**kw)
        self.noise_level = float(noise_level)
        self.fc = float(fc)
        self.noise_band = tuple(float(f) for f in noise_band)
        self.tone_duration = float(tone_duration)
        self.tone_ramp = float(tone_ramp)
        self.filter_rolloff = float(filter_rolloff)
        self.t_on = (self.duration - self.tone_duration) / 2

    def _config(self):
        return {'noise_level': self.noise_level, 'fc': self.fc, 'noise_band': list(self.noise_band),
                'tone_duration': self.tone_duration, 'tone_ramp': self.tone_ramp,
                'filter_rolloff': self.filter_rolloff, 'noise': 'psiaudio.bandlimited_noise (sos), overall SPL'}

    def stimulus(self, value, token):
        s = self.token_seed(value, token)
        noise = stim.bandlimited_noise(self.fs, 1.0, *self.noise_band, samples=self.n,
                                       filter_rolloff=self.filter_rolloff, use_sos=True, seed=s)
        x = noise * (level_to_rms(self.noise_level) / _rms(noise))
        if value is not None:
            rng = np.random.default_rng([s, 1])
            nt = int(round(self.tone_duration * self.fs))
            i0 = int(round(self.t_on * self.fs))
            tone = stim.tone(self.fs, self.fc, value, phase=rng.uniform(0, 2 * np.pi),
                             calibration=pa_calibration(), samples=nt)
            tone = tone * stim.cos2envelope(self.fs, self.tone_duration, self.tone_ramp, samples=nt)
            x = x.copy()
            x[i0:i0 + nt] += tone
        return self.gate(x)

    def analysis_window(self):
        return (self.t_on, self.t_on + self.tone_duration)
