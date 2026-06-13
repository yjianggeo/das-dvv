import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend as _detrend
from scipy.signal import decimate as _sp_decimate


def detrend_demean(data):
    """Remove linear trend (and mean) from each channel (last axis)."""
    return _detrend(np.asarray(data, dtype=float), axis=-1, type="linear")


def bandpass(data, fs, freqmin, freqmax, order=4):
    """Zero-phase Butterworth bandpass along the last axis."""
    sos = butter(order, [freqmin, freqmax], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(data, dtype=float), axis=-1)


def temporal_normalize(data, method="onebit", window=None):
    """Time-domain amplitude normalization.

    'onebit' -> sign of the signal.
    'ram'    -> divide by a running absolute-mean of the given odd window length.
    """
    data = np.asarray(data, dtype=float)
    if method == "onebit":
        return np.sign(data)
    if method == "ram":
        if window is None:
            window = 21
        if window % 2 == 0:
            window += 1
        kernel = np.ones(window) / window
        out = np.empty_like(data)
        for i in range(data.shape[0]):
            weight = np.convolve(np.abs(data[i]), kernel, mode="same")
            weight[weight == 0] = 1.0
            out[i] = data[i] / weight
        return out
    raise ValueError(f"unknown normalization method: {method}")


def spectral_whiten(data, fs, freqmin=None, freqmax=None):
    """Flatten the amplitude spectrum of each channel (last axis)."""
    data = np.asarray(data, dtype=float)
    n = data.shape[-1]
    spec = np.fft.rfft(data, axis=-1)
    amp = np.abs(spec)
    amp[amp == 0] = 1.0
    white = spec / amp
    if freqmin is not None and freqmax is not None:
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        band = (freqs >= freqmin) & (freqs <= freqmax)
        white = white * band
    return np.fft.irfft(white, n=n, axis=-1)


def decimate(data, fs, target_fs):
    """Anti-alias decimate by an integer factor to (approximately) target_fs.

    Returns (decimated_data, new_fs). If the factor is <= 1, data is returned
    unchanged.
    """
    data = np.asarray(data, dtype=float)
    factor = int(round(fs / target_fs))
    if factor <= 1:
        return data, fs
    out = _sp_decimate(data, factor, axis=-1, ftype="fir", zero_phase=True)
    return out, fs / factor
