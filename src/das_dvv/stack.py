from collections import OrderedDict

import numpy as np
from scipy.signal import hilbert

from .datatypes import CCFSet


def _check_alignable(ccfs):
    if not ccfs:
        raise ValueError("empty CCFSet list")
    pairs = ccfs[0].pairs
    nlags = ccfs[0].n_lags
    for c in ccfs:
        if c.pairs != pairs or c.n_lags != nlags:
            raise ValueError("CCFSets must share pairs and lag axis to stack")
    return pairs


def linear_stack(ccfs, time=None):
    """Average a list of aligned CCFSets into one."""
    pairs = _check_alignable(ccfs)
    data = np.mean([c.data for c in ccfs], axis=0)
    ref = ccfs[0]
    return CCFSet(data=data, lags=ref.lags, pairs=pairs, fs=ref.fs,
                  time=time if time is not None else ref.time)


def pws_stack(ccfs, power=2, time=None):
    """Phase-weighted stack: linear stack scaled by instantaneous-phase coherence."""
    pairs = _check_alignable(ccfs)
    arr = np.array([c.data for c in ccfs])           # (ntime, npairs, nlags)
    analytic = hilbert(arr, axis=-1)
    inst_phase = analytic / (np.abs(analytic) + 1e-12)
    coherence = np.abs(np.mean(inst_phase, axis=0)) ** power  # (npairs, nlags)
    linear = np.mean(arr, axis=0)
    ref = ccfs[0]
    return CCFSet(data=linear * coherence, lags=ref.lags, pairs=pairs, fs=ref.fs,
                  time=time if time is not None else ref.time)


def build_reference(ccfs, method="linear"):
    """Long-term stack over all input CCFSets -> single reference CCFSet."""
    if method == "linear":
        return linear_stack(ccfs)
    if method == "pws":
        return pws_stack(ccfs)
    raise ValueError(f"unknown stack method: {method}")


def build_current(ccfs, method="linear"):
    """Group CCFSets by calendar day and stack each group.

    Returns a list of CCFSets ordered by date, each ``time`` set to the day.
    """
    groups = OrderedDict()
    for c in ccfs:
        key = c.time.date if c.time is not None else None
        groups.setdefault(key, []).append(c)
    stacker = linear_stack if method == "linear" else pws_stack
    out = []
    for key in sorted(groups, key=lambda k: (k is None, k)):
        from obspy import UTCDateTime
        day_time = UTCDateTime(str(key)) if key is not None else None
        out.append(stacker(groups[key], time=day_time))
    return out
