'''
Verhulst, Altoè & Vasilkov (2018) periphery: cochlear transmission line,
IHC receptor potential and three-SR-class AN synapse model.

Two implementations of the cochlea are available:

``'fast'`` (default)
    ``dpgram_nn.cochlea.CochleaModel``: RK4 Cython kernel, validated against
    the original for emissions; BM velocity can differ by up to ~10% at
    110 dB SPL (see dpgram-nn/CLAUDE.md).
``'canonical'``
    ``cochlear_model2018.cochlea_model`` from ``src/Verhulstetal2018Model``.
    Needs its compiled ``cochlea_utils`` library.

Both feed the canonical IHC (``inner_hair_cell2018``) and AN
(``auditory_nerve2018``) stages, following ``model2018.model2018``: BM
velocity x 0.118 -> IHC potential -> FIR decimation by 5 -> per-class rates.
'''
import sys
import warnings

import numpy as np
from scipy import signal

from ..data import make_an_response
from ..registry import PERIPHERY
from ..util import verhulst_path
from .base import PeripheryBackend


# Scale from BM velocity to IHC stereocilia drive, from model2018.py.
MAGIC_CONSTANT = 0.118
# AN spont indices used by auditory_nerve_fiber, in LSR, MSR, HSR order.
SPONT_INDEX = (0, 1, 2)


def _import_canonical(module):
    path = str(verhulst_path())
    if path not in sys.path:
        sys.path.append(path)
    return __import__(module)


def nh_poles():
    '''
    Normal-hearing pole function (1001 values).
    '''
    from dpgram_nn.poles import load_nh_poles
    return np.asarray(load_nh_poles(), dtype=float)


def poles_for_hearing(hearing):
    '''
    Pole function (1001 values) for a :class:`~cgsim.profiles.HearingProfile`.

    Uses an explicit override in ``hearing.params['verhulst2018']['poles']``
    (array or path to a one-column text/CSV file) if given; normal hearing
    returns the NH poles; otherwise the audiogram is mapped with
    ``deafferentation_model.poles.compute_poles_audiogram``.
    '''
    override = hearing.params.get('verhulst2018', {}).get('poles')
    if override is not None:
        if isinstance(override, str):
            override = np.loadtxt(override, delimiter=',' if override.endswith('.csv') else None)
        poles = np.asarray(override, dtype=float).ravel()
        if poles.size != 1001:
            raise ValueError(f'Pole function must have 1001 values, got {poles.size}')
        return poles
    if hearing.is_normal:
        return nh_poles()
    from deafferentation_model.poles import _compute_poles_audiogram
    return np.asarray(_compute_poles_audiogram(hearing.audiogram_series()), dtype=float)


def max_ohc_loss():
    '''
    Largest threshold shift (dB) the pole function can produce at each CF.

    The Verhulst model's OHC gain is bounded: the maximum pole (0.302)
    removes about 18 dB at 250 Hz, 26 dB at 1 kHz, 31 dB at 4 kHz and 32 dB
    at 8 kHz. Audiogram values above this are clipped by
    ``compute_poles_audiogram`` (the pole saturates).

    Returns
    -------
    cf : array, shape (1000,)
    loss : array, shape (1000,)
    '''
    from deafferentation_model.poles import _load_pole_constants
    cf, nh, s_max = _load_pole_constants()
    poles = np.arange(0.036, 0.3025, 0.001)
    i = np.round(np.interp(nh, poles, np.arange(len(poles)))).astype(int)
    return cf, s_max[i, np.arange(cf.size)] - s_max[-1]


def ohc_shortfall(hearing):
    '''
    Part of the audiogram (dB) at each CF that OHC loss cannot reproduce.

    Returns
    -------
    cf, shortfall : arrays, shape (1000,)
        ``max(audiogram - max_ohc_loss, 0)``. Non-zero values mean the
        simulated listener has less cochlear-gain loss than requested; the
        remainder would have to come from IHC or neural loss.
    '''
    cf, loss = max_ohc_loss()
    return cf, np.clip(hearing.interp(cf) - loss, 0, None)


@PERIPHERY.register('verhulst2018')
class Verhulst2018(PeripheryBackend):
    '''
    Verhulst et al. (2018) periphery.

    Parameters
    ----------
    implementation : {'fast', 'canonical'}
        Cochlea solver (see module docstring).
    fs : float
        Model sampling rate (Hz); stimuli must be generated at this rate.
        The AN output is at ``fs / decimation``.
    probe : {'all', 'half', 'abr'}
        Cochlear sections to output. 'all' = 1000 CFs (~24 Hz to 20.4 kHz).
    decimation : int
        Decimation factor from BM to AN rate (5 in model2018).
    irregularities : bool
        Zweig irregularities (reflection emissions). Off by default, as in
        deafferentation_model.simulations, since they add CF-to-CF roughness
        that is irrelevant to neural coding here.
    irr_pct : float
        Size of the irregularities.
    subject : int
        Seed of the irregularities.
    nonlinearity : {'vel', 'none'}
        BM nonlinearity type.
    cf_block : int
        Number of CFs passed through the IHC/AN stages at a time. The stages
        loop over time in Python, so fewer, larger blocks are much faster
        (70 ms stimulus: 9.7 s with 100, 2.7 s with 1000); smaller blocks
        only reduce the IHC-potential buffer. Does not change the output.
    '''
    version = '1'

    def __init__(self, implementation='fast', fs=100e3, probe='all', decimation=5,
                 irregularities=False, irr_pct=0.05, subject=1, nonlinearity='vel',
                 cf_block=1000):
        if implementation not in ('fast', 'canonical'):
            raise ValueError(f'Unknown implementation {implementation!r}')
        self.implementation = implementation
        self.input_fs = float(fs)
        self.probe = probe
        self.decimation = int(decimation)
        self.irregularities = bool(irregularities)
        self.irr_pct = float(irr_pct)
        self.subject = int(subject)
        self.nonlinearity = nonlinearity
        self.cf_block = int(cf_block)

    def config(self):
        # cf_block is excluded: it does not change the output.
        return {
            'implementation': self.implementation,
            'fs': self.input_fs,
            'probe': self.probe,
            'decimation': self.decimation,
            'irregularities': self.irregularities,
            'irr_pct': self.irr_pct if self.irregularities else 0,
            'subject': self.subject,
            'nonlinearity': self.nonlinearity,
        }

    def _cochlea(self):
        if self.implementation == 'fast':
            from dpgram_nn.cochlea import CochleaModel
            return CochleaModel(species='human')
        return _import_canonical('cochlear_model2018').cochlea_model()

    def bm_velocity(self, waveform, poles):
        '''
        Solve the cochlea; return (velocity (n_time, n_cf), cf).
        '''
        model = self._cochlea()
        model.init_model(
            stim=np.asarray(waveform, dtype=float),
            samplerate=self.input_fs,
            sections=1000,
            probe_freq=self.probe,
            sheraPo=poles,
            Zweig_irregularities=int(self.irregularities),
            IrrPct=self.irr_pct if self.irregularities else 0,
            non_linearity_type=self.nonlinearity,
            subject=self.subject,
        )
        model.solve()
        return np.asarray(model.Vsolution), np.asarray(model.cf)

    def an_rates(self, velocity):
        '''
        IHC and AN stages for BM ``velocity`` (n_time, n_cf).

        Returns
        -------
        rates : array, shape (3, n_cf, n_time_an)
            Rate (spikes/s) of one fibre per class, LSR, MSR, HSR.
        fs_an : float
        '''
        ihc = _import_canonical('inner_hair_cell2018')
        anf = _import_canonical('auditory_nerve2018')
        fs = self.input_fs
        fs_an = fs / self.decimation
        n_cf = velocity.shape[1]
        blocks = []
        for start in range(0, n_cf, self.cf_block):
            v = velocity[:, start:start + self.cf_block]
            vm = ihc.inner_hair_cell_potential(v * MAGIC_CONSTANT, fs)
            if self.decimation > 1:
                vm_d = signal.decimate(vm, self.decimation, axis=0, n=30, ftype='fir')
                # Resting value, to remove the decimation filter's start-up
                # transient (as in model2018.py).
                vm_d[0:5, :] = vm[0, 0]
            else:
                vm_d = vm
            del vm
            r = np.stack([anf.auditory_nerve_fiber(vm_d, fs_an, s) * fs_an
                          for s in SPONT_INDEX])
            blocks.append(np.transpose(r, (0, 2, 1)).astype(np.float32))
        return np.concatenate(blocks, axis=1), fs_an

    def _run(self, waveform, fs, hearing, synaptogram=None):
        poles = poles_for_hearing(hearing)
        velocity, cf = self.bm_velocity(waveform, poles)
        rates, fs_an = self.an_rates(velocity)
        del velocity
        attrs = {'implementation': self.implementation, 'hearing': hearing.name}
        if not hearing.is_normal and 'poles' not in hearing.params.get('verhulst2018', {}):
            cf_s, short = ohc_shortfall(hearing)
            # Judge saturation over the audiometric range only: the pole
            # model's maximum OHC loss falls to a few dB at the apical and
            # basal ends, so nearly every profile "saturates" there.
            short = short[(cf_s >= 250) & (cf_s <= 8000)]
            attrs['ohc_shortfall_max_db'] = float(short.max())
            if short.max() > 0.5:
                warnings.warn(f'Hearing profile {hearing.name!r} exceeds the maximum OHC loss '
                              f'of the Verhulst model by up to {short.max():.1f} dB; the pole '
                              f'function saturates there.', stacklevel=2)
        return make_an_response(rates, cf, fs_an, backend='verhulst2018', **attrs)
