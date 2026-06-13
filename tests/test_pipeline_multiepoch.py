import math
import numpy as np
from obspy import Trace, UTCDateTime
from das_dvv.config import Config
from das_dvv.pipeline import run


def _write(d, chan, data, fs=50.0):
    d.mkdir(parents=True, exist_ok=True)
    tr = Trace(data=np.asarray(data, dtype=np.float32))
    tr.stats.sampling_rate = fs
    tr.stats.station = f"{chan:04d}"
    tr.stats.starttime = UTCDateTime(0)
    tr.write(str(d / f"chan_{chan:04d}.sac"), format="SAC")


def test_multiepoch_timeseries_and_outputs(tmp_path):
    fs = 50.0
    n = 6000
    rng = np.random.default_rng(0)
    base = rng.standard_normal(n)
    epochs_dir = tmp_path / "epochs"
    names = ["20200101", "20200102", "20200103"]
    for i, name in enumerate(names):
        d = epochs_dir / name
        ch0 = base + 0.001 * i * rng.standard_normal(n)  # slightly distinct per epoch
        ch1 = np.roll(base, 5)
        _write(d, 10, ch0, fs)
        _write(d, 11, ch1, fs)

    out_dir = tmp_path / "out"
    cfg = Config(
        epochs_dir=str(epochs_dir),
        file_glob="*.sac",
        output_dir=str(out_dir),
        preprocess={"freqmin": 0.5, "freqmax": 5.0, "normalize": "onebit", "whiten": False},
        correlate={"ref_channels": [10], "targets": [11], "maxlag": 5.0,
                   "window_len": 20.0, "overlap": 0.5},
        stack={"method": "linear"},
        dvv={"methods": ["stretching"], "tmin": 0.5, "tmax": 4.0,
             "freqmin": 0.5, "freqmax": 5.0, "dvmax": 0.02, "nstep": 101,
             "window_len": 2.0, "step": 0.5},
        output={"save_npz": True, "plot": True},
    )
    results = run(cfg)

    assert len(results["stretching"]) == 3          # 3 epochs x 1 pair
    times = sorted({r["time"] for r in results["stretching"]})
    assert len(times) == 3
    assert all(math.isfinite(r["dvv"]) for r in results["stretching"])
    assert (out_dir / "dvv_stretching.csv").exists()
    assert (out_dir / "reference_ccf.npz").exists()
    assert (out_dir / "current_ccf.npz").exists()
    assert (out_dir / "plots" / "dvv_stretching.png").exists()


def test_epochs_dir_empty_raises(tmp_path):
    import pytest
    empty = tmp_path / "epochs"
    empty.mkdir()
    cfg = Config(
        epochs_dir=str(empty),
        output_dir=str(tmp_path / "out"),
        preprocess={}, correlate={"ref_channels": [10], "targets": [11],
                                  "maxlag": 5.0, "window_len": 20.0},
        stack={"method": "linear"},
        dvv={"methods": ["stretching"], "tmin": 0.5, "tmax": 4.0,
             "freqmin": 0.5, "freqmax": 5.0},
    )
    with pytest.raises(FileNotFoundError):
        run(cfg)
