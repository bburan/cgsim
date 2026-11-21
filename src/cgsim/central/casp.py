'''
CASP (Jepsen, Ewert & Dau 2008) post-peripheral stages, driven by the
population AN rate.

Published model::

    outer/middle ear -> DRNL -> HWR + 1 kHz low-pass (hair cell)
        -> squaring expansion -> 5 adaptation loops (overshoot limit 10)
        -> 150 Hz first-order modulation low-pass -> modulation filterbank
           (envelope only above 10 Hz; centre frequencies up to CF/4)
        -> + internal noise -> optimal (template) detector

The periphery backend replaces the outer/middle ear, DRNL and hair-cell
stages; the population AN rate is conditioned as in
:class:`~cgsim.central.dau1997.Dau1997` (see that module for the input
mapping, the filterbank output scaling, the internal noise calibration and
the role of the Observer layer's template detector, which is the published
decision device). Differences from Dau1997, all as published for CASP:

- ``expansion=2``: the conditioned input is squared before the loops.
  In CASP this undoes the DRNL compression; applied to AN rates, which are
  already compressed and adapted, it doubles the relative modulation depth
  entering the loops. Set ``expansion=1`` to skip it.
- ``mod_lowpass=150``: first-order 150 Hz low-pass before the filterbank.
- ``envelope_above=10``: channels above 10 Hz return the Hilbert envelope
  (``sqrt(2) |y|`` of the complex resonator output) instead of the real
  part, which removes modulation phase information at high rates.
- ``mfc_cf_ratio=0.25``: channels with centre frequency above CF/4 are set
  to zero for that CF (the output array stays rectangular).
- ``max_mfc=250`` by default (CASP allows up to 1 kHz; above about 200 Hz
  the 150 Hz low-pass leaves little, and each channel costs memory).

The 1 kHz first-order low-pass of the hair-cell stage is kept
(``ihc_lowpass=1000``) to remove phase-locked fine structure from the AN
rate before squaring and downsampling.

Central gain on 'an' passes through the squaring and the compressive loops
and is almost entirely removed; gain on 'adaptation' scales the
filterbank's real channels exactly and, because ``|g y| = g |y|``, its
envelope channels too.
'''
from ..registry import CENTRAL
from .dau1997 import Dau1997


@CENTRAL.register('casp')
class CASP(Dau1997):
    '''
    CASP post-peripheral stages (Jepsen et al. 2008).

    Takes the same parameters as :class:`~cgsim.central.dau1997.Dau1997`;
    only the defaults differ (see module notes). Stages: 'an',
    'adaptation', 'modfb'. Internal noise: ``post_noise={'modfb': sd}``,
    calibrated with :func:`~cgsim.central.dau1997.calibrate_internal_noise`.
    '''
    DEFAULTS = {'expansion': 2.0, 'limit': 10.0, 'mod_lowpass': 150.0,
                'envelope_above': 10.0, 'mfc_cf_ratio': 0.25, 'max_mfc': 250.0}
