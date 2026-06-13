import numpy as np
from das_dvv.dvv import mwcs


def test_mwcs_recovers_known_dvv(coda_waveform):
    t, ref = coda_waveform
    fs = 1.0 / (t[1] - t[0])
    dvv_true = -0.004
    cur = np.interp(t, t * (1.0 - dvv_true), ref)
    res = mwcs(ref, cur, t, fs, freqmin=0.5, freqmax=5.0,
              tmin=2.0, tmax=18.0, window_len=4.0, step=1.0)
    assert abs(res["dvv"] - dvv_true) < 1e-3


def test_mwcs_zero_for_identical(coda_waveform):
    t, ref = coda_waveform
    fs = 1.0 / (t[1] - t[0])
    res = mwcs(ref, ref, t, fs, freqmin=0.5, freqmax=5.0,
              tmin=2.0, tmax=18.0, window_len=4.0, step=1.0)
    assert abs(res["dvv"]) < 5e-4
