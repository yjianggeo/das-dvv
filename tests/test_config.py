from das_dvv.config import Config, load_config


def test_load_config_round_trip(tmp_path):
    yaml_text = """
sac_glob: "data/*.sac"
output_dir: "out"
preprocess:
  freqmin: 0.5
  freqmax: 5.0
  target_fs: 50.0
  normalize: onebit
  whiten: true
correlate:
  ref_channels: [10]
  targets: [11, 12, 13]
  maxlag: 10.0
  window_len: 60.0
  overlap: 0.5
stack:
  method: linear
dvv:
  methods: [stretching, mwcs, wcs]
  tmin: 2.0
  tmax: 8.0
  freqmin: 0.5
  freqmax: 5.0
  dvmax: 0.02
  nstep: 201
  window_len: 4.0
  step: 1.0
"""
    p = tmp_path / "config.yaml"
    p.write_text(yaml_text)
    cfg = load_config(str(p))
    assert isinstance(cfg, Config)
    assert cfg.sac_glob == "data/*.sac"
    assert cfg.correlate["ref_channels"] == [10]
    assert cfg.dvv["methods"] == ["stretching", "mwcs", "wcs"]
    assert cfg.preprocess["freqmin"] == 0.5


import pytest
from das_dvv.config import Config, load_config


def test_config_multiepoch_fields(tmp_path):
    yaml_text = """
epochs_dir: "data/epochs"
file_glob: "*.sac"
output_dir: "out"
preprocess: {freqmin: 0.5, freqmax: 5.0}
correlate: {ref_channels: [10], targets: [11], maxlag: 5.0, window_len: 20.0}
stack: {method: linear}
dvv: {methods: [stretching], tmin: 0.5, tmax: 4.0, freqmin: 0.5, freqmax: 5.0}
output: {save_npz: true, plot: false}
"""
    p = tmp_path / "c.yaml"
    p.write_text(yaml_text)
    cfg = load_config(str(p))
    assert cfg.epochs_dir == "data/epochs"
    assert cfg.file_glob == "*.sac"
    assert cfg.sac_glob is None
    assert cfg.output == {"save_npz": True, "plot": False}


def test_config_requires_a_source():
    with pytest.raises(ValueError):
        Config()  # neither sac_glob nor epochs_dir


def test_config_file_glob_defaults():
    cfg = Config(sac_glob="data/*.sac")
    assert cfg.file_glob == "*.sac"
    assert cfg.output == {}
