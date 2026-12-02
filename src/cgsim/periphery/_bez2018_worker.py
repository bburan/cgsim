'''
Run the Bruce, Erfani & Zilany (2018a) AN model through ``brucezilany``.

Used by :class:`cgsim.periphery.bruce2018.Bruce2018`, either imported (when
``brucezilany`` is importable in the running interpreter) or as a script in a
separate environment::

    python _bez2018_worker.py job.npz result.npz

It depends only on numpy and brucezilany, not on cgsim, so that it can run in
an interpreter whose Python version differs from cgsim's (brucezilany ships
Windows wheels for CPython 3.10-3.12 only).

Job arrays (npz)
----------------
waveform : (n_samples,) pressure in Pa
fs : sampling rate (Hz); BEZ2018 accepts 100, 200 or 500 kHz
cf : (n_cf,) characteristic frequencies (Hz)
cohc, cihc : (n_cf,) OHC and IHC impairment factors
fiber_cf : (n_fiber,) CF index of each fibre
fiber_class : (n_fiber,) 0 = LSR, 1 = MSR, 2 = HSR
spont, tabs, trel : (n_fiber,) spontaneous rate (spikes/s), absolute and
    relative refractory periods (s)
fiber_seed : (n_fiber,) seed of each fibre's random generator
decimation : int, number of model samples summed into one output bin
species, noise, power_law : str, enum names in brucezilany
output : str, optional; 'spikes' (default) sums each fibre's spike train,
    'rate' sums its analytic expected discharge rate (BEZ2018 meanrate,
    spikes/s), averaged within each output bin

Result arrays (npz)
-------------------
spikes : (3, n_cf, n_bins) spike counts ('spikes') or expected rates in
    spikes/s ('rate'), summed over the fibres of each class
n_fibers : (3, n_cf) number of fibres simulated per class
'''
import sys

import numpy as np


def simulate(job):
    '''
    Simulate every fibre in ``job`` (dict of arrays); return the result dict.
    '''
    import brucezilany as bz
    from brucezilany import stimulus as bz_stimulus

    fs = float(job['fs'])
    waveform = np.asarray(job['waveform'], dtype=float)
    n = waveform.size
    # brucezilany sets stimulus_duration = n * (1/fs) and requires
    # simulation_duration >= stimulus_duration; n / fs can round below that
    # (e.g. n = 75000 at 100 kHz), so compute it the same way as the C++ code.
    stim = bz_stimulus.Stimulus(waveform.tolist(), int(round(fs)), n * (1.0 / int(round(fs))))
    species = getattr(bz.Species, str(job['species']))
    noise = getattr(bz.NoiseType, str(job['noise']))
    power_law = getattr(bz.PowerLaw, str(job['power_law']))
    decimation = int(job['decimation'])
    expected = 'output' in job and str(job['output']) == 'rate'
    n_bins = n // decimation

    cf = np.asarray(job['cf'], dtype=float)
    spikes = np.zeros((3, cf.size, n_bins))
    n_fibers = np.zeros((3, cf.size), dtype=int)
    fiber_cf = np.asarray(job['fiber_cf'], dtype=int)
    for i in range(cf.size):
        members = np.flatnonzero(fiber_cf == i)
        if members.size == 0:
            continue
        # The IHC stage is deterministic, so one run serves every fibre at
        # this CF.
        ihc = bz.inner_hair_cell(stim, cf=float(cf[i]), n_rep=1, cohc=float(job['cohc'][i]),
                                 cihc=float(job['cihc'][i]), species=species)
        for j in members:
            spont = float(job['spont'][j])
            mapped = bz.map_to_synapse(ihc, spont, float(cf[i]), stim.time_resolution)
            out = bz.synapse(mapped, cf=float(cf[i]), n_rep=1, n_timesteps=stim.n_simulation_timesteps,
                             time_resolution=stim.time_resolution, noise=noise, pla_impl=power_law,
                             spontaneous_firing_rate=spont,
                             abs_refractory_period=float(job['tabs'][j]),
                             rel_refractory_period=float(job['trel'][j]),
                             calculate_stats=expected,
                             rng=bz.RandomGenerator(int(job['fiber_seed'][j])))
            k = int(job['fiber_class'][j])
            if expected:
                r = np.asarray(out.mean_firing_rate, dtype=float)[:n_bins * decimation]
                spikes[k, i] += r.reshape(n_bins, decimation).mean(axis=1)
            else:
                psth = np.asarray(out.psth, dtype=float)[:n_bins * decimation]
                spikes[k, i] += psth.reshape(n_bins, decimation).sum(axis=1)
            n_fibers[k, i] += 1
    return {'spikes': spikes, 'n_fibers': n_fibers}


def main(argv):
    job_file, result_file = argv[1], argv[2]
    with np.load(job_file, allow_pickle=False) as data:
        job = {k: data[k] for k in data.files}
    result = simulate(job)
    np.savez(result_file, **result)


if __name__ == '__main__':
    main(sys.argv)
