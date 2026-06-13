import numpy as np
from obspy import UTCDateTime
from das_dvv.datatypes import DASData
from das_dvv.correlate import virtual_source_ccf


def _make_das(fs=100.0, n=2000, shift=10, rng=None):
    """Channel 1 is channel 0 delayed by `shift` samples."""
    rng = rng or np.random.default_rng(1)
    base = rng.standard_normal(n)
    ch0 = base
    ch1 = np.roll(base, shift)
    data = np.vstack([ch0, ch1])
    return DASData(data=data, fs=fs, channels=np.array([0, 1]),
                   starttime=UTCDateTime(0))


def test_ccf_peak_at_known_lag():
    fs = 100.0
    shift = 10  # samples -> 0.1 s
    das = _make_das(fs=fs, shift=shift)
    ccf = virtual_source_ccf(das, ref_channels=[0], targets=[1],
                             maxlag=1.0, window_len=5.0)
    assert ccf.n_pairs == 1
    assert ccf.pairs[0] == (0, 1)
    peak_lag = ccf.lags[np.argmax(ccf.data[0])]
    assert abs(peak_lag - shift / fs) < 1.0 / fs + 1e-9


def test_lags_are_symmetric():
    das = _make_das()
    ccf = virtual_source_ccf(das, ref_channels=[0], targets=[1],
                             maxlag=1.0, window_len=5.0)
    assert np.isclose(ccf.lags[0], -1.0)
    assert np.isclose(ccf.lags[-1], 1.0)
    assert ccf.n_lags % 2 == 1  # zero lag is centered


def test_multiple_targets():
    das = _make_das()
    ccf = virtual_source_ccf(das, ref_channels=[0], targets=[0, 1],
                             maxlag=0.5, window_len=5.0)
    assert ccf.n_pairs == 2
    assert ccf.pairs == [(0, 0), (0, 1)]
