import numpy as np
from obspy import UTCDateTime
from das_dvv.datatypes import DASData, CCFSet


def test_dasdata_shape_props():
    d = DASData(
        data=np.zeros((3, 100)),
        fs=100.0,
        channels=np.array([1, 2, 3]),
        starttime=UTCDateTime(0),
    )
    assert d.n_channels == 3
    assert d.n_samples == 100


def test_dasdata_validates_channel_length():
    import pytest
    with pytest.raises(ValueError):
        DASData(
            data=np.zeros((3, 100)),
            fs=100.0,
            channels=np.array([1, 2]),  # wrong length
            starttime=UTCDateTime(0),
        )


def test_ccfset_props():
    c = CCFSet(
        data=np.zeros((2, 51)),
        lags=np.linspace(-1, 1, 51),
        pairs=[(0, 1), (0, 2)],
        fs=100.0,
    )
    assert c.n_pairs == 2
    assert c.n_lags == 51
