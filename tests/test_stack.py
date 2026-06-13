import numpy as np
from obspy import UTCDateTime
from das_dvv.datatypes import CCFSet
from das_dvv.stack import linear_stack, pws_stack, build_reference, build_current


def _ccf(values, t):
    return CCFSet(data=np.asarray(values, float), lags=np.linspace(-1, 1, np.asarray(values).shape[1]),
                  pairs=[(0, 1)], fs=10.0, time=t)


def test_linear_stack_averages():
    a = _ccf([[1.0, 1.0, 1.0]], UTCDateTime("2020-01-01"))
    b = _ccf([[3.0, 3.0, 3.0]], UTCDateTime("2020-01-02"))
    out = linear_stack([a, b])
    assert np.allclose(out.data, 2.0)
    assert out.n_pairs == 1


def test_pws_suppresses_incoherent_noise():
    rng = np.random.default_rng(0)
    n = 201
    signal = np.zeros(n)
    signal[100] = 1.0
    coherent = []
    incoherent = []
    for _ in range(20):
        coherent.append(_ccf((signal + 0.01 * rng.standard_normal(n))[None, :], UTCDateTime(0)))
        incoherent.append(_ccf((rng.standard_normal(n))[None, :], UTCDateTime(0)))
    pws_coh = pws_stack(coherent)
    pws_inc = pws_stack(incoherent)
    # the coherent arrival peak should dominate over the incoherent stack peak
    assert np.max(np.abs(pws_coh.data)) > np.max(np.abs(pws_inc.data))


def test_build_reference_stacks_all():
    a = _ccf([[2.0, 2.0, 2.0]], UTCDateTime("2020-01-01"))
    b = _ccf([[4.0, 4.0, 4.0]], UTCDateTime("2020-01-02"))
    ref = build_reference([a, b])
    assert np.allclose(ref.data, 3.0)


def test_build_current_groups_by_day():
    d1a = _ccf([[1.0, 1.0, 1.0]], UTCDateTime("2020-01-01T01:00"))
    d1b = _ccf([[3.0, 3.0, 3.0]], UTCDateTime("2020-01-01T02:00"))
    d2 = _ccf([[5.0, 5.0, 5.0]], UTCDateTime("2020-01-02T01:00"))
    cur = build_current([d1a, d1b, d2])
    assert len(cur) == 2
    assert np.allclose(cur[0].data, 2.0)
    assert np.allclose(cur[1].data, 5.0)
    assert cur[0].time.date == UTCDateTime("2020-01-01").date
