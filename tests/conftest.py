import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def fs():
    return 100.0  # Hz


@pytest.fixture
def coda_waveform(rng, fs):
    """A band-limited symmetric coda-like signal on a lag axis [-T, T]."""
    maxlag = 20.0  # seconds
    n = int(2 * maxlag * fs) + 1
    t = np.linspace(-maxlag, maxlag, n)
    sig = rng.standard_normal(n)
    # band-limit 0.5-5 Hz
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [0.5, 5.0], btype="band", fs=fs, output="sos")
    sig = sosfiltfilt(sos, sig)
    # taper edges so interpolation at boundaries is well-behaved
    sig *= np.hanning(n)
    return t, sig
