import numpy as np
from das_dvv.dvv import wcs


def test_wcs_returns_per_frequency_dvv(coda_waveform):
    t, ref = coda_waveform
    fs = 1.0 / (t[1] - t[0])
    dvv_true = -0.004
    cur = np.interp(t, t * (1.0 - dvv_true), ref)
    res = wcs(ref, cur, t, fs, freqmin=0.5, freqmax=5.0, tmin=2.0, tmax=18.0)
    assert "freqs" in res and "dvv_per_freq" in res
    assert res["freqs"].shape == res["dvv_per_freq"].shape
    # band-averaged dv/v should be close to truth and correct sign
    assert res["dvv"] < 0
    assert abs(res["dvv"] - dvv_true) < 2e-3
