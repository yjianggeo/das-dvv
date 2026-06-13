import numpy as np
import pytest
from obspy import Trace, Stream, UTCDateTime
from das_dvv.io import read_sac_gather


def _write_channel(tmp_path, chan_int, data, fs=100.0):
    tr = Trace(data=np.asarray(data, dtype=np.float32))
    tr.stats.sampling_rate = fs
    tr.stats.station = f"{chan_int:04d}"
    tr.stats.starttime = UTCDateTime(0)
    path = tmp_path / f"chan_{chan_int:04d}.sac"
    tr.write(str(path), format="SAC")
    return path


def test_reads_and_sorts_channels(tmp_path):
    _write_channel(tmp_path, 3, np.arange(50))
    _write_channel(tmp_path, 1, np.arange(50))
    _write_channel(tmp_path, 2, np.arange(50))
    das = read_sac_gather(str(tmp_path / "*.sac"))
    assert das.n_channels == 3
    assert das.n_samples == 50
    assert das.fs == 100.0
    assert list(das.channels) == [1, 2, 3]  # sorted ascending


def test_raises_when_no_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_sac_gather(str(tmp_path / "nope*.sac"))


def test_truncates_to_shortest(tmp_path):
    _write_channel(tmp_path, 1, np.arange(50))
    _write_channel(tmp_path, 2, np.arange(40))
    das = read_sac_gather(str(tmp_path / "*.sac"))
    assert das.n_samples == 40
