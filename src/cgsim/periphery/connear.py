'''
CoNNear periphery: convolutional-network emulation of the Verhulst et al.
(2018) cochlea, IHC and three AN fibre types (Baby et al. 2021; Drakopoulos
et al. 2021, 2023).

Model files
-----------
The trained networks are the Keras ``.json`` architectures and ``.h5`` weights
of https://github.com/HearingTechnology/CoNNear_periphery (folder
``connear``). cgsim looks for them in ``CGSIM_CONNEAR_PATH`` or, by default,
``<cg-simulations>/src/CoNNear_periphery/connear``.

Execution
---------
The published code needs TensorFlow/Keras, which has no build for the Python
version cgsim uses. The networks only use standard layers (Conv1D, Conv2D and
Conv2DTranspose with 'same' padding, tanh/sigmoid/PReLU activations,
concatenation skip connections, reshapes and cropping), so this module runs
them with a small NumPy executor that reads the Keras graph and weights
directly (:class:`KerasGraph`). No TensorFlow is needed. The executor follows
TensorFlow's 'same'-padding conventions; it has not been compared with a
TensorFlow run on this machine (see docs/periphery_validation.md).

Pipeline (as in ``connear_example.py``)
---------------------------------------
waveform (Pa) -> resample to 20 kHz -> 7936 samples of zero context on the
left and 256 on the right, zero-padded to a multiple of 16384 -> cochlea
(201 channels, 12 kHz to 113 Hz, uncropped) -> IHC (per channel, uncropped)
-> HSR, MSR and LSR ANF models (per channel; their cropping removes the
context) -> rates x 100 (spikes/s).

Hearing loss
------------
CoNNear has no continuous OHC-loss parameter. It ships four
hearing-impaired cochlea networks trained on the Verhulst Flat25, Flat35,
Slope25 and Slope35 pole profiles (IHC and ANF networks are shared). A
:class:`~cgsim.profiles.HearingProfile` is mapped to the variant whose
target audiogram is closest (largest absolute difference between 250 Hz and
8 kHz); if no variant is within ``tolerance_db`` the run fails. Name a
variant explicitly with ``hearing.params['connear'] = {'variant': 'Slope25'}``.
'''
import json
import os
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.special import expit

from ..data import make_an_response
from ..registry import PERIPHERY
from ..util import cg_simulations_root
from .base import PeripheryBackend


FS = 20e3
CONTEXT_LEFT = 7936
CONTEXT_RIGHT = 256
# The ANF networks have 14 stride-2 encoder layers, so the input length must
# be a multiple of 2**14.
BLOCK = 2 ** 14
# Output scalings of connear_example.py.
COCHLEA_SCALING = 1e6
IHC_SCALING = 1e1
AN_SCALING = 1e-2

# Target losses (dB) of the Verhulst profiles each hearing-impaired cochlea
# network was trained on, from Verhulstetal2018Model/Poles.zip (profile.txt).
_SLOPE_F = (250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 16000)
VARIANTS = {
    'NH': ('cochlea.h5', {250: 0.0, 16000: 0.0}),
    'Flat25': ('cochlea_flat25.h5', {250: 25.0, 16000: 25.0}),
    'Flat35': ('cochlea_flat35.h5', {250: 35.0, 16000: 35.0}),
    'Slope25': ('cochlea_slope25.h5', dict(zip(_SLOPE_F, (
        0, 0, 0, 4.61, 8.0, 12.88, 16.4, 21.42, 25.01, 27.81, 30.1, 33.73)))),
    'Slope35': ('cochlea_slope35.h5', dict(zip(_SLOPE_F, (
        0, 0, 0, 6.46, 11.2, 18.03, 22.96, 29.99, 35.02, 38.93, 42.14, 47.22)))),
}


def connear_path():
    '''
    Folder holding the CoNNear ``.json``/``.h5`` files and ``cf.txt``.
    '''
    if 'CGSIM_CONNEAR_PATH' in os.environ:
        return Path(os.environ['CGSIM_CONNEAR_PATH'])
    return cg_simulations_root() / 'src' / 'CoNNear_periphery' / 'connear'


def connear_available(path=None):
    '''
    True if the CoNNear model files and h5py are present.
    '''
    try:
        import h5py  # noqa: F401
    except ImportError:
        return False
    path = Path(path) if path else connear_path()
    needed = ['cf.txt', 'cochlea.json', 'cochlea.h5', 'ihc_1cf.json', 'ihc.h5'] + \
        [f'anf{c}_1cf.json' for c in 'hml'] + [f'anf{c}.h5' for c in 'hml']
    return all((path / n).exists() for n in needed)


def _missing_message(path):
    return (f'CoNNear model files not found in {path}. Download the "connear" folder of '
            'https://github.com/HearingTechnology/CoNNear_periphery (json, h5 and cf.txt '
            'files) and set CGSIM_CONNEAR_PATH to it, or place it at '
            '<cg-simulations>/src/CoNNear_periphery/connear. h5py is also required.')


def connear_cf(path=None):
    '''
    CoNNear channel CFs (Hz), in the model's order (descending).
    '''
    path = Path(path) if path else connear_path()
    return np.loadtxt(path / 'cf.txt') * 1e3


###############################################################################
# NumPy executor for the Keras graphs
###############################################################################
def _conv_same(x, kernel, bias, stride):
    '''
    Keras/TensorFlow 'same' convolution along time.

    x : (batch, time, c_in); kernel : (k, c_in, c_out).
    '''
    b, n, _ = x.shape
    k, _, c_out = kernel.shape
    n_out = -(-n // stride)
    pad = max((n_out - 1) * stride + k - n, 0)
    left = pad // 2
    xp = np.zeros((b, n + pad, x.shape[2]), dtype=np.float32)
    xp[:, left:left + n] = x
    y = np.zeros((b, n_out, c_out), dtype=np.float32)
    last = (n_out - 1) * stride + 1
    # One matrix product per kernel tap avoids building a (time x k x c_in)
    # im2col buffer, which would need several GB for the cochlea layers.
    for j in range(k):
        y += xp[:, j:j + last:stride] @ kernel[j]
    if bias is not None:
        y += bias
    return y


def _conv_transpose_same(x, kernel, bias, stride):
    '''
    Keras/TensorFlow 'same' transposed convolution along time.

    x : (batch, time, c_in); kernel : (k, c_out, c_in) as stored by Keras.
    Output length is ``time * stride``.
    '''
    b, n, c_in = x.shape
    k, c_out, _ = kernel.shape
    n_out = n * stride
    # Same offset as the forward 'same' convolution this op is the gradient of.
    left = max(k - stride, 0) // 2
    n_taps = -(-k // stride)
    x2 = np.ascontiguousarray(x, dtype=np.float32).reshape(b * n, c_in)
    y = np.empty((b, n_out, c_out), dtype=np.float32)
    # Polyphase form: tap j = p + stride * q writes full-length sample
    # stride * (t + q) + p, so each phase p is a stride-1 sum over q of
    # shifted, contiguous blocks. This avoids strided scatter-adds.
    for p in range(stride):
        acc = np.zeros((b, n + n_taps - 1, c_out), dtype=np.float32)
        for q in range(n_taps):
            j = p + stride * q
            if j >= k:
                break
            acc[:, q:q + n] += (x2 @ np.ascontiguousarray(kernel[j].T)).reshape(b, n, c_out)
        # Output sample t is full-length sample t + left.
        t0 = (p - left) % stride
        u0 = (t0 + left - p) // stride
        count = len(range(t0, n_out, stride))
        y[:, t0::stride] = acc[:, u0:u0 + count]
    if bias is not None:
        y += bias
    return y


def _activation(x, name):
    if name == 'linear':
        return x
    if name == 'tanh':
        return np.tanh(x)
    if name == 'sigmoid':
        return expit(x)
    if name == 'relu':
        return np.maximum(x, 0)
    raise NotImplementedError(f'Activation {name!r} is not supported')


class KerasGraph:
    '''
    A CoNNear Keras model executed with NumPy.

    Supports the subset of Keras layers the CoNNear networks use, with
    tensors held as (batch, time, channels); the width-1 spatial axis of
    their Conv2D layers is dropped.

    Parameters
    ----------
    json_file, h5_file : str or Path
        Keras architecture and weights (``model.save_weights`` layout).
    crop : bool
        If False, return the output of the layer feeding the final
        Cropping1D (``crop=0`` in ``connear_functions.load_connear_model``).
    '''

    def __init__(self, json_file, h5_file, crop=True):
        import h5py
        outer = json.loads(Path(json_file).read_text())['config']
        inner_layer = next(l for l in outer['layers'] if l['class_name'] in ('Model', 'Functional'))
        inner = inner_layer['config']
        self.name = inner['name']
        self.layers = inner['layers']
        out_name = inner['output_layers'][0][0]
        if not crop:
            last = next(l for l in self.layers if l['config']['name'] == out_name)
            if last['class_name'] != 'Cropping1D':
                raise ValueError('Model output is not a Cropping1D layer')
            out_name = last['inbound_nodes'][0][0][0]
        self.output = out_name
        self.weights = {}
        with h5py.File(h5_file, 'r') as f:
            group = f[self.name]
            for layer in self.layers:
                lname = layer['config']['name']
                if lname in group:
                    self.weights[lname] = {k.split(':')[0]: np.asarray(v, dtype=np.float32)
                                           for k, v in group[lname].items()}
        needs = [l['config']['name'] for l in self.layers
                 if l['class_name'] in ('Conv1D', 'Conv2D', 'Conv2DTranspose', 'PReLU')]
        missing = [n for n in needs if n not in self.weights]
        if missing:
            raise ValueError(f'No weights for layers {missing} in {h5_file}')
        # Index of the last layer that reads each tensor, to free it early.
        self._last_use = {}
        for i, layer in enumerate(self.layers):
            for node in (layer['inbound_nodes'][0] if layer['inbound_nodes'] else []):
                self._last_use[node[0]] = i

    def __call__(self, x):
        '''
        Run the graph on ``x`` (batch, time, channels); return the output.
        '''
        tensors = {}
        for i, layer in enumerate(self.layers):
            cls = layer['class_name']
            cfg = layer['config']
            name = cfg['name']
            inputs = [tensors[n[0]] for n in layer['inbound_nodes'][0]] if layer['inbound_nodes'] else []
            if cls == 'InputLayer':
                y = np.asarray(x, dtype=np.float32)
            elif cls == 'Reshape':
                y = self._reshape(inputs[0], cfg['target_shape'])
            elif cls in ('Conv1D', 'Conv2D', 'Conv2DTranspose'):
                y = self._conv(cls, cfg, self.weights[name], inputs[0])
            elif cls == 'Activation':
                y = _activation(inputs[0], cfg['activation'])
            elif cls == 'PReLU':
                alpha = self.weights[name]['alpha'].reshape(-1)
                y = np.where(inputs[0] >= 0, inputs[0], inputs[0] * alpha)
            elif cls == 'Concatenate':
                if cfg.get('axis', -1) not in (-1, 3, 2):
                    raise NotImplementedError('Concatenate only along channels is supported')
                y = np.concatenate(inputs, axis=-1)
            elif cls == 'Cropping1D':
                a, b = cfg['cropping']
                y = inputs[0][:, a:inputs[0].shape[1] - b]
            else:
                raise NotImplementedError(f'Layer type {cls} is not supported')
            tensors[name] = y
            if name == self.output:
                return y
            for n in [k for k, last in self._last_use.items() if last == i]:
                tensors.pop(n, None)
        raise RuntimeError(f'Output layer {self.output} was never reached')

    @staticmethod
    def _reshape(x, target):
        # CoNNear reshapes only add or drop the width-1 spatial axis.
        if target[0] != -1 or any(t != 1 for t in target[1:-1]) or target[-1] not in (x.shape[-1], -1):
            raise NotImplementedError(f'Reshape to {target} is not supported')
        return x

    @staticmethod
    def _conv(cls, cfg, w, x):
        if cfg['padding'] != 'same' or any(d != 1 for d in cfg.get('dilation_rate', [1])):
            raise NotImplementedError('Only dilation-free "same" convolutions are supported')
        kernel = w['kernel']
        if kernel.ndim == 4:
            if kernel.shape[1] != 1 or cfg['strides'][1] != 1:
                raise NotImplementedError('Only width-1 Conv2D kernels are supported')
            kernel = kernel[:, 0]
        stride = cfg['strides'][0]
        bias = w.get('bias') if cfg.get('use_bias', True) else None
        if cls == 'Conv2DTranspose':
            y = _conv_transpose_same(x, kernel, bias, stride)
        else:
            y = _conv_same(x, kernel, bias, stride)
        return _activation(y, cfg.get('activation', 'linear'))


###############################################################################
# Hearing profile -> network variant
###############################################################################
def variant_audiogram_error(hearing, variant, f_range=(250.0, 8000.0)):
    '''
    Largest |difference| (dB) between ``hearing`` and a variant's target
    audiogram over ``f_range``.
    '''
    from ..profiles import HearingProfile
    f = np.geomspace(*f_range, 64)
    target = HearingProfile(variant, VARIANTS[variant][1]).interp(f)
    return float(np.max(np.abs(hearing.interp(f) - target)))


def variant_for_hearing(hearing, tolerance_db=3.0, f_range=(250.0, 8000.0)):
    '''
    Name of the CoNNear cochlea variant for a hearing profile.

    Returns ``hearing.params['connear']['variant']`` if given; otherwise the
    variant whose target audiogram is closest. Raises ValueError if none is
    within ``tolerance_db``.
    '''
    explicit = (hearing.params.get('connear', {}) or {}).get('variant')
    if explicit is not None:
        match = {v.lower(): v for v in VARIANTS}.get(str(explicit).lower())
        if match is None:
            raise ValueError(f'Unknown CoNNear variant {explicit!r}; available: {list(VARIANTS)}')
        return match
    if hearing.is_normal:
        return 'NH'
    errors = {v: variant_audiogram_error(hearing, v, f_range) for v in VARIANTS}
    best = min(errors, key=errors.get)
    if errors[best] > tolerance_db:
        raise ValueError(
            f'Hearing profile {hearing.name!r} is not within {tolerance_db} dB of any CoNNear '
            f'cochlea variant (closest: {best}, {errors[best]:.1f} dB). CoNNear only has NH, '
            'Flat25, Flat35, Slope25 and Slope35 cochleae; use one of the "connear" profiles in '
            "configs/profiles.yaml or set hearing.params['connear']['variant'].")
    return best


###############################################################################
# Backend
###############################################################################
@PERIPHERY.register('connear')
class CoNNear(PeripheryBackend):
    '''
    CoNNear periphery (201 CFs, 20 kHz output).

    Parameters
    ----------
    model_dir : str or Path, optional
        Folder with the model files (default :func:`connear_path`).
    cf_block : int
        Channels passed through the IHC and ANF networks at a time. Peak
        memory of the ANF stage is roughly ``cf_block x padded length x 128 x
        4`` bytes per layer; does not change the output.
    tolerance_db : float
        Maximum audiogram mismatch accepted when choosing a variant.
    '''
    version = '1'
    # Any input rate is accepted and resampled to 20 kHz.
    input_fs = None

    def __init__(self, model_dir=None, cf_block=16, tolerance_db=3.0):
        self.model_dir = Path(model_dir) if model_dir else connear_path()
        self.cf_block = int(cf_block)
        self.tolerance_db = float(tolerance_db)
        self._graphs = {}

    def config(self):
        # model_dir and cf_block do not change the output.
        return {'fs_model': FS, 'tolerance_db': self.tolerance_db}

    def _graph(self, key):
        if key not in self._graphs:
            if not connear_available(self.model_dir):
                raise RuntimeError(_missing_message(self.model_dir))
            d = self.model_dir
            if key in VARIANTS:
                self._graphs[key] = KerasGraph(d / 'cochlea.json', d / VARIANTS[key][0], crop=False)
            elif key == 'ihc':
                self._graphs[key] = KerasGraph(d / 'ihc_1cf.json', d / 'ihc.h5', crop=False)
            else:
                self._graphs[key] = KerasGraph(d / f'{key}_1cf.json', d / f'{key}.h5', crop=True)
        return self._graphs[key]

    @staticmethod
    def resample(waveform, fs):
        '''
        Resample ``waveform`` from ``fs`` to the model's 20 kHz.
        '''
        waveform = np.asarray(waveform, dtype=float)
        if fs == FS:
            return waveform
        from fractions import Fraction
        r = Fraction(FS / fs).limit_denominator(1000)
        return signal.resample_poly(waveform, r.numerator, r.denominator)

    def stages(self, waveform, fs, variant='NH', channels=None):
        '''
        Run the networks; return BM velocity, IHC potential and AN rates.

        Parameters
        ----------
        waveform : array
            Pressure (Pa).
        fs : float
            Sampling rate of ``waveform`` (Hz).
        variant : str
            Cochlea network (key of :data:`VARIANTS`).
        channels : array of int, optional
            Channel indices (model order, see :func:`connear_cf`) to pass
            through the IHC and ANF networks. The cochlea always computes
            all 201. Restricting channels is much faster when only a few CFs
            are analysed (e.g. single-fibre rate-level functions).

        Returns
        -------
        dict
            ``vbm`` (m/s), shape (n_time, 201); ``vihc`` (V), shape
            (n_time, n_channels); ``an``, shape (3, n_channels, n_time) in
            LSR, MSR, HSR order (spikes/s); ``channels``. All at 20 kHz in
            the model's descending CF order, trimmed to the stimulus.
        '''
        x = self.resample(waveform, fs).astype(np.float32)
        n = x.size
        total = CONTEXT_LEFT + n + CONTEXT_RIGHT
        total = int(np.ceil(total / BLOCK) * BLOCK)
        stim = np.zeros((1, total, 1), dtype=np.float32)
        stim[0, CONTEXT_LEFT:CONTEXT_LEFT + n, 0] = x
        vbm = self._graph(variant)(stim)[0]                 # (total, 201)
        channels = np.arange(vbm.shape[1]) if channels is None else np.atleast_1d(channels)
        n_ch = channels.size
        vihc = np.empty((total, n_ch), dtype=np.float32)
        an = np.empty((3, n_ch, n), dtype=np.float32)
        for start in range(0, n_ch, self.cf_block):
            sl = slice(start, min(start + self.cf_block, n_ch))
            # Channels go in the batch axis of the 1-CF IHC/ANF networks.
            v = np.ascontiguousarray(vbm[:, channels[sl]].T[:, :, np.newaxis])
            ihc = self._graph('ihc')(v)
            vihc[:, sl] = ihc[:, :, 0].T
            for k, key in enumerate(('anfl', 'anfm', 'anfh')):
                an[k, sl] = self._graph(key)(ihc)[:, :n, 0] / AN_SCALING
        return {
            'vbm': vbm[CONTEXT_LEFT:CONTEXT_LEFT + n] / COCHLEA_SCALING,
            'vihc': vihc[CONTEXT_LEFT:CONTEXT_LEFT + n] / IHC_SCALING,
            'an': an,
            'channels': channels,
        }

    def _run(self, waveform, fs, hearing, synaptogram=None):
        variant = variant_for_hearing(hearing, self.tolerance_db)
        out = self.stages(waveform, fs, variant)
        cf = connear_cf(self.model_dir)
        attrs = {'hearing': hearing.name, 'variant': variant}
        if variant != 'NH' and 'variant' not in (hearing.params.get('connear', {}) or {}):
            attrs['variant_error_db'] = variant_audiogram_error(hearing, variant)
        return make_an_response(out['an'], cf, FS, backend='connear', **attrs)
