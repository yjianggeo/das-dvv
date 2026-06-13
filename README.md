# das-dvv

Compute seismic velocity changes (**dv/v**) from DAS data via ambient-noise
cross-correlation. Full pipeline: read SAC → preprocess → virtual-source
cross-correlation → stack → dv/v (stretching, MWCS, WCS).

## Install

```bash
pip install -e .[dev]
```

Requires Python ≥ 3.11. Dependencies: numpy, scipy, obspy, PyWavelets, PyYAML, matplotlib.

## Quickstart (CLI)

```bash
das-dvv run --config examples/config.example.yaml
```

Outputs `dvv_<method>.csv` (columns: `time, ref_channel, target_channel, dvv, quality`)
in the configured `output_dir`.

## Multi-epoch monitoring (dv/v time series)

Organize data as one subdirectory per epoch:

```
data/epochs/
├── 20200101/  *.sac
├── 20200102/  *.sac
└── ...
```

Then run with an epoch config:

```bash
python examples/make_synthetic_epochs.py data/epochs   # demo data (optional)
das-dvv run --config examples/config.multiepoch.yaml
```

Outputs in `output_dir`:
- `dvv_<method>.csv` — one row per (epoch, channel pair): the dv/v time series.
- `reference_ccf.npz` / `current_ccf.npz` — stacked reference and per-epoch CCFs.
- `plots/dvv_<method>.png` — dv/v vs epoch, one line per channel pair.

The reference is the stack of all epochs; each epoch's dv/v is measured against it.

## Library API

```python
from das_dvv.io import read_sac_gather
from das_dvv import preprocess as pp
from das_dvv.correlate import virtual_source_ccf
from das_dvv.stack import build_reference
from das_dvv.dvv import stretching, mwcs, wcs

das = read_sac_gather("data/*.sac")
das.data = pp.bandpass(pp.detrend_demean(das.data), das.fs, 0.5, 5.0)
ccf = virtual_source_ccf(das, ref_channels=[10], targets=[11, 12],
                         maxlag=10.0, window_len=60.0)
ref = build_reference([ccf])
res = stretching(ref.data[0], ref.data[0], ref.lags, tmin=2.0, tmax=8.0)
print(res["dvv"], res["cc"])
```

## Modules

| Module | Responsibility |
|--------|----------------|
| `io` | Read multi-channel SAC gathers into `DASData` |
| `preprocess` | Detrend, bandpass, temporal normalization, spectral whitening, decimation |
| `correlate` | Virtual-source-gather cross-correlation → `CCFSet` |
| `stack` | Linear / phase-weighted stacking; reference & current builders |
| `dvv` | `stretching`, `mwcs`, `wcs` velocity-change estimators |
| `config` / `pipeline` / `cli` | YAML-driven full-pipeline runner |

## Methods

- **Stretching** — time-domain dilation search maximizing correlation in the coda.
- **MWCS** — moving-window cross-spectrum phase → delay vs lag-time fit.
- **WCS** — wavelet cross-spectrum giving dv/v as a function of frequency.

## License

MIT
