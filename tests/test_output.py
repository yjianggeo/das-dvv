import numpy as np
from obspy import UTCDateTime
from das_dvv.datatypes import CCFSet
from das_dvv.output import save_ccf_npz, plot_dvv


def _ccf(t, val=1.0):
    return CCFSet(data=np.full((2, 51), val), lags=np.linspace(-1, 1, 51),
                  pairs=[(0, 1), (0, 2)], fs=10.0, time=t)


def test_save_ccf_npz(tmp_path):
    ref = _ccf(UTCDateTime("2020-01-01"), 5.0)
    cur = [_ccf(UTCDateTime("2020-01-01"), 1.0), _ccf(UTCDateTime("2020-01-02"), 2.0)]
    save_ccf_npz(str(tmp_path), ref, cur)
    r = np.load(str(tmp_path / "reference_ccf.npz"), allow_pickle=True)
    c = np.load(str(tmp_path / "current_ccf.npz"), allow_pickle=True)
    assert r["data"].shape == (2, 51)
    assert c["data"].shape == (2, 2, 51)   # (n_epoch, n_pairs, n_lags)
    assert len(c["times"]) == 2


def test_plot_dvv_creates_png(tmp_path):
    rows = [
        {"time": "2020-01-01", "ref_channel": 0, "target_channel": 1, "dvv": -0.001, "quality": 0.9},
        {"time": "2020-01-02", "ref_channel": 0, "target_channel": 1, "dvv": -0.002, "quality": 0.9},
    ]
    p = tmp_path / "dvv.png"
    plot_dvv(rows, "stretching", str(p))
    assert p.exists() and p.stat().st_size > 0
