import numpy as np
from das_dvv.preprocess import (
    detrend_demean,
    bandpass,
    temporal_normalize,
    spectral_whiten,
    decimate,
)


def test_detrend_removes_linear_trend():
    n = 1000
    x = np.arange(n)
    data = np.vstack([3.0 + 0.5 * x, 10.0 - 0.2 * x])
    out = detrend_demean(data)
    assert np.allclose(out, 0.0, atol=1e-6)


def test_bandpass_attenuates_out_of_band():
    fs = 100.0
    n = 2000
    t = np.arange(n) / fs
    low = np.sin(2 * np.pi * 0.1 * t)   # 0.1 Hz, below band
    high = np.sin(2 * np.pi * 2.0 * t)  # 2 Hz, inside band
    data = np.vstack([low, high])
    out = bandpass(data, fs, 1.0, 5.0)
    assert np.std(out[0]) < 0.1 * np.std(out[1])


def test_onebit_normalization():
    data = np.array([[-3.0, 0.0, 2.0]])
    out = temporal_normalize(data, method="onebit")
    assert np.array_equal(out, np.array([[-1.0, 0.0, 1.0]]))


def test_ram_normalization_bounds_amplitude():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1, 1000)) * 100.0
    out = temporal_normalize(data, method="ram", window=21)
    assert np.max(np.abs(out)) < np.max(np.abs(data))


def test_spectral_whiten_flattens_spectrum():
    fs = 100.0
    n = 4096
    t = np.arange(n) / fs
    data = (np.sin(2 * np.pi * 2 * t) + 0.1 * np.sin(2 * np.pi * 10 * t))[None, :]
    out = spectral_whiten(data, fs)
    amp = np.abs(np.fft.rfft(out[0]))
    # whitened spectrum has far less dynamic range than the input
    amp_in = np.abs(np.fft.rfft(data[0]))
    assert (amp.max() / (amp.mean() + 1e-12)) < (amp_in.max() / (amp_in.mean() + 1e-12))


def test_decimate_halves_rate():
    fs = 100.0
    data = np.zeros((2, 1000))
    out, new_fs = decimate(data, fs, 50.0)
    assert new_fs == 50.0
    assert out.shape[1] == 500
