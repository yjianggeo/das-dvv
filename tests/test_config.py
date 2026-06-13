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
