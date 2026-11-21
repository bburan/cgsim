'''
Synapse weighting and AN spike-count noise.

The population response at each CF is the summed rate of the surviving
synapses, ``sum_k n_k(cf) * rate_k(cf, t)`` (``summedAN`` in the canonical
``ic_cn2018.cochlearNuclei``). Its expected value is deterministic; the
trial-to-trial variability that makes deafferentation matter comes from
spike-count noise, whose variance scales with the number of fibres.

Spike counts are drawn as Poisson with mean ``rate * n * dt`` per bin. Real AN
fibres are somewhat more regular than Poisson at high rates because of
refractoriness (already in the mean rate of the Verhulst AN model), so this is
a slight overestimate of AN noise; ``fano`` scales the variance (Gaussian
approximation) to test sensitivity to that choice.
'''
import numpy as np
import xarray as xr

from .data import get_fs


def align_synapses(synapses, an):
    '''
    Interpolate synapse counts (fiber, cf) onto the CF grid of ``an``.
    '''
    cf = an['cf'].values
    if np.array_equal(synapses['cf'].values, cf):
        return synapses
    return synapses.interp(cf=cf, kwargs={'fill_value': 'extrapolate'})


def ihcs_per_channel(cf, spec='greenwood'):
    '''
    Number of inner hair cells each model channel stands for.

    Synaptogram counts are per IHC, but a channel of a dense cochlear model
    (e.g. one of Verhulst's 1000 sections) spans several IHCs. Multiplying the
    counts by this factor gives each channel its true number of fibres, so the
    Poisson noise of the population reflects the real fibre count.

    Parameters
    ----------
    cf : array, shape (n_cf,)
        Channel CFs (Hz), after any CF selection or stride; the cochlear
        extent of each channel is taken from the spacing of these CFs.
    spec : 'greenwood', float or dict
        'greenwood': human Greenwood map (A = 165.4, a = 0.06/mm, k = 0.88)
        with 100 IHCs/mm (about 3500 IHCs over 35 mm). A dict may override
        ``ihc_per_mm``, ``A``, ``a`` and ``k``. A number is used as a constant
        factor for every channel.

    Returns
    -------
    xarray.DataArray, dims ('cf',)
    '''
    cf = np.asarray(cf, dtype=float)
    if np.isscalar(spec) and not isinstance(spec, str):
        n = np.full(cf.size, float(spec))
    else:
        p = {'ihc_per_mm': 100.0, 'A': 165.4, 'a': 0.06, 'k': 0.88}
        if isinstance(spec, dict):
            p.update(spec)
        elif spec != 'greenwood':
            raise ValueError(f"Unknown fibres_per_section spec {spec!r}")
        x = np.log10(cf / p['A'] + p['k']) / p['a']            # mm from apex
        n = np.abs(np.gradient(x)) * p['ihc_per_mm'] if cf.size > 1 else np.ones(1)
    return xr.DataArray(n, dims=('cf',), coords={'cf': cf}, name='ihcs_per_channel')


def population_rate(an, synapses):
    '''
    Expected summed rate across surviving synapses.

    Parameters
    ----------
    an : xarray.DataArray
        AN response, dims ('fiber', 'cf', 'time').
    synapses : xarray.DataArray
        Synapses per IHC, dims ('fiber', 'cf'), e.g. from
        :meth:`cgsim.profiles.SynaptogramProfile.counts`.

    Returns
    -------
    xarray.DataArray
        dims ('cf', 'time'), spikes/s summed over fibres.
    '''
    n = align_synapses(synapses, an)
    pop = (an * n).sum('fiber')
    pop.attrs = dict(an.attrs)
    pop.attrs['n_synapses_mean'] = float(n.sum('fiber').mean())
    pop.name = 'population_rate'
    return pop


def sample_population(expected, rng, n_trials=1, fano=1.0, dtype=np.float32):
    '''
    Draw noisy population responses from an expected summed rate.

    Parameters
    ----------
    expected : xarray.DataArray
        Expected summed rate, dims ('cf', 'time'), from
        :func:`population_rate`.
    rng : numpy.random.Generator
    n_trials : int
        Number of independent draws. Memory is ``n_trials`` times the size
        of ``expected``; for long stimuli draw one trial at a time.
    fano : float
        Variance-to-mean ratio of the spike counts. 1 = Poisson (exact
        draws); other values use a Gaussian approximation, clipped at 0.

    Returns
    -------
    xarray.DataArray
        dims ('trial', 'cf', 'time'), rate (counts / bin width).
    '''
    dt = 1.0 / get_fs(expected)
    lam = np.clip(expected.values, 0, None) * dt
    shape = (n_trials,) + lam.shape
    if fano == 1.0:
        counts = rng.poisson(np.broadcast_to(lam, shape))
    else:
        counts = lam + np.sqrt(fano * lam) * rng.standard_normal(shape)
        np.clip(counts, 0, None, out=counts)
    values = (counts / dt).astype(dtype)
    da = xr.DataArray(values, dims=('trial',) + expected.dims,
                      coords={**{d: expected[d] for d in expected.dims},
                              'trial': np.arange(n_trials)},
                      attrs=dict(expected.attrs), name='population_rate')
    da.attrs['fano'] = fano
    return da
