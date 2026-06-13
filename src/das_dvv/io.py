import glob as _glob

import numpy as np
from obspy import read

from .datatypes import DASData


def _channel_id(trace, index):
    """Derive an integer channel id from the SAC station name, else fall back to index."""
    name = trace.stats.station.strip()
    try:
        return int(name)
    except (ValueError, TypeError):
        return index


def read_sac_gather(pattern):
    """Read many single-channel SAC files (one per DAS channel) into a DASData.

    Files are sorted by integer channel id parsed from the SAC station header.
    All traces must share the same sampling rate. Samples are truncated to the
    shortest trace so the result is a rectangular array.
    """
    files = sorted(_glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No SAC files match pattern: {pattern}")

    traces = []
    for i, f in enumerate(files):
        st = read(f, format="SAC")
        for tr in st:
            traces.append((_channel_id(tr, i), tr))

    fs_values = {round(tr.stats.sampling_rate, 6) for _, tr in traces}
    if len(fs_values) != 1:
        raise ValueError(f"Inconsistent sampling rates across files: {fs_values}")

    traces.sort(key=lambda ct: ct[0])
    npts = min(tr.stats.npts for _, tr in traces)
    data = np.array([tr.data[:npts] for _, tr in traces], dtype=float)
    channels = np.array([cid for cid, _ in traces])
    fs = traces[0][1].stats.sampling_rate
    starttime = traces[0][1].stats.starttime
    return DASData(
        data=data,
        fs=fs,
        channels=channels,
        starttime=starttime,
        metadata={"files": files},
    )
