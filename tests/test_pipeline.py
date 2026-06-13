import numpy as np
from obspy import Trace, UTCDateTime
from das_dvv.config import Config
from das_dvv.pipeline import run


def _write_channel(tmp_path, chan_int, data, fs=50.0):
    tr = Trace(data=np.asarray(data, dtype=np.float32))
    tr.stats.sampling_rate = fs
    tr.stats.station = f"{chan_int:04d}"
    tr.stats.starttime = UTCDateTime(0)
    tr.write(str(tmp_path / f"chan_{chan_int:04d}.sac"), format="SAC")


def test_pipeline_end_to_end(tmp_path):
    fs = 50.0
    n = 6000
    rng = np.random.default_rng(0)
    base = rng.standard_normal(n)
    _write_channel(tmp_path, 10, base, fs)
    _write_channel(tmp_path, 11, np.roll(base, 5), fs)

    out_dir = tmp_path / "out"
    cfg = Config(
        sac_glob=str(tmp_path / "*.sac"),
        output_dir=str(out_dir),
        preprocess={"freqmin": 0.5, "freqmax": 5.0, "normalize": "onebit", "whiten": False},
        correlate={"ref_channels": [10], "targets": [11], "maxlag": 5.0,
                   "window_len": 20.0, "overlap": 0.5},
        stack={"method": "linear"},
        dvv={"methods": ["stretching"], "tmin": 0.5, "tmax": 4.0,
             "freqmin": 0.5, "freqmax": 5.0, "dvmax": 0.02, "nstep": 101,
             "window_len": 2.0, "step": 0.5},
    )
    results = run(cfg)
    assert "stretching" in results
    assert (out_dir / "dvv_stretching.csv").exists()
    # one row per (ref, target) pair
    assert results["stretching"].shape[0] == 1
