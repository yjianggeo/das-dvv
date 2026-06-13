from dataclasses import dataclass, field

import numpy as np
from obspy import UTCDateTime


@dataclass
class DASData:
    """Multi-channel DAS record. ``data`` is (n_channels, n_samples)."""

    data: np.ndarray
    fs: float
    channels: np.ndarray
    starttime: UTCDateTime
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=float)
        self.channels = np.asarray(self.channels)
        if self.data.ndim != 2:
            raise ValueError("data must be 2-D (n_channels, n_samples)")
        if len(self.channels) != self.data.shape[0]:
            raise ValueError("channels length must equal number of rows in data")

    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def n_samples(self) -> int:
        return self.data.shape[1]


@dataclass
class CCFSet:
    """Cross-correlation functions. ``data`` is (n_pairs, n_lags)."""

    data: np.ndarray
    lags: np.ndarray
    pairs: list
    fs: float
    time: UTCDateTime | None = None

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=float)
        self.lags = np.asarray(self.lags, dtype=float)
        if self.data.ndim != 2:
            raise ValueError("data must be 2-D (n_pairs, n_lags)")
        if self.data.shape[1] != len(self.lags):
            raise ValueError("lags length must equal number of columns in data")
        if self.data.shape[0] != len(self.pairs):
            raise ValueError("pairs length must equal number of rows in data")

    @property
    def n_pairs(self) -> int:
        return self.data.shape[0]

    @property
    def n_lags(self) -> int:
        return self.data.shape[1]
