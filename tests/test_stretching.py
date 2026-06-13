import numpy as np
from das_dvv.dvv import stretching


def test_stretching_recovers_known_dvv(coda_waveform):
    t, ref = coda_waveform
    dvv_true = -0.005  # -0.5% velocity change -> waveform stretched in time
    # current waveform = ref sampled at t*(1 - dvv_true): a slower medium
    # delays arrivals, i.e. stretches the time axis.
    cur = np.interp(t, t * (1.0 - dvv_true), ref)
    res = stretching(ref, cur, t, tmin=2.0, tmax=18.0, dvmax=0.02, nstep=201)
    assert abs(res["dvv"] - dvv_true) < 5e-4
    assert res["cc"] > 0.95


def test_stretching_zero_for_identical(coda_waveform):
    t, ref = coda_waveform
    res = stretching(ref, ref, t, tmin=2.0, tmax=18.0, dvmax=0.02, nstep=201)
    assert abs(res["dvv"]) < 1e-4
    assert res["cc"] > 0.99
