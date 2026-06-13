import numpy as np
from obspy import Trace, UTCDateTime
from das_dvv.cli import main


def _write_channel(tmp_path, chan_int, data, fs=50.0):
    tr = Trace(data=np.asarray(data, dtype=np.float32))
    tr.stats.sampling_rate = fs
    tr.stats.station = f"{chan_int:04d}"
    tr.stats.starttime = UTCDateTime(0)
    tr.write(str(tmp_path / f"chan_{chan_int:04d}.sac"), format="SAC")


def test_cli_run(tmp_path):
    fs = 50.0
    n = 6000
    rng = np.random.default_rng(0)
    base = rng.standard_normal(n)
    _write_channel(tmp_path, 10, base, fs)
    _write_channel(tmp_path, 11, np.roll(base, 5), fs)
    out_dir = tmp_path / "out"
    cfg_text = f"""
sac_glob: "{(tmp_path / '*.sac').as_posix()}"
output_dir: "{out_dir.as_posix()}"
preprocess: {{freqmin: 0.5, freqmax: 5.0, normalize: onebit, whiten: false}}
correlate: {{ref_channels: [10], targets: [11], maxlag: 5.0, window_len: 20.0, overlap: 0.5}}
stack: {{method: linear}}
dvv: {{methods: [stretching], tmin: 0.5, tmax: 4.0, freqmin: 0.5, freqmax: 5.0, dvmax: 0.02, nstep: 101, window_len: 2.0, step: 0.5}}
"""
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(cfg_text)
    rc = main(["run", "--config", str(cfg_path)])
    assert rc == 0
    assert (out_dir / "dvv_stretching.csv").exists()
