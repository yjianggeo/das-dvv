# das-dvv

Compute seismic velocity changes (**dv/v**) from DAS (Distributed Acoustic Sensing) data via ambient-noise cross-correlation.
基于环境噪声互相关，从 DAS（分布式声学传感）数据计算地震波速相对变化（**dv/v**）。

**Pipeline / 流水线:** read SAC → preprocess → virtual-source cross-correlation → stack → dv/v (stretching, MWCS, WCS)
读取 SAC → 预处理 → 虚拟震源道集互相关 → 叠加 → dv/v（拉伸法 / MWCS / WCS）

🌐 **[English](#english)** | **[中文](#中文)**

---

<a name="english"></a>

## English

### Features

- Full ambient-noise dv/v pipeline, from raw **SAC** files to a dv/v time series.
- **Virtual-source-gather** cross-correlation (one or more reference channels vs. target channels).
- Three dv/v estimators: **Stretching**, **MWCS** (moving-window cross-spectrum), **WCS** (wavelet cross-spectrum).
- **Multi-epoch monitoring**: one subdirectory per epoch → dv/v time series, with CSV / `.npz` / PNG outputs.
- Use it as a YAML-driven **CLI** or as a **Python library**.

### Install

```bash
git clone https://github.com/yjianggeo/das-dvv.git
cd das-dvv
pip install -e .[dev]
```

Requires Python ≥ 3.11. Dependencies: numpy, scipy, obspy, PyWavelets, PyYAML, matplotlib.

> **Note:** the `das-dvv` console script is installed into your Python `Scripts/` directory. If that directory is not on your `PATH`, run the CLI as `python -m das_dvv.cli ...` instead of `das-dvv ...`.

### Data layout

Each DAS channel is a single-channel **SAC** file; the integer channel id is read from the SAC `station` header (e.g. `0010`), and files are sorted by that id. For multi-epoch monitoring, organize one subdirectory per epoch:

```
data/epochs/
├── 20200101/   chan_0010.sac  chan_0011.sac  ...
├── 20200102/   chan_0010.sac  chan_0011.sac  ...
└── ...
```

The epoch label is parsed from the subdirectory name as a date (e.g. `20200101`); if it cannot be parsed, the SAC header start time is used instead.

### Quickstart — single record (CLI)

```bash
das-dvv run --config examples/config.example.yaml
```

Reads one SAC gather (`sac_glob`), builds a reference stack, and reports dv/v.
Outputs `dvv_<method>.csv` (columns: `time, ref_channel, target_channel, dvv, quality`) in `output_dir`.

### Multi-epoch monitoring — dv/v time series (CLI)

```bash
# (optional) generate a synthetic 5-epoch demo dataset
python examples/make_synthetic_epochs.py data/epochs

das-dvv run --config examples/config.multiepoch.yaml
```

The reference is the stack of **all** epochs; each epoch's dv/v is measured against that reference, giving a time series. Outputs in `output_dir`:

- `dvv_<method>.csv` — one row per (epoch, channel pair): the dv/v time series.
- `reference_ccf.npz` — the reference cross-correlation functions (2-D: `n_pairs × n_lags`).
- `current_ccf.npz` — per-epoch CCFs (3-D: `n_epoch × n_pairs × n_lags`) plus epoch times.
- `plots/dvv_<method>.png` — dv/v vs epoch, one line per channel pair.

### Configuration reference

A run is driven by one YAML file. Provide **either** `sac_glob` (single record) **or** `epochs_dir` (multi-epoch).

| Key | Meaning | Example |
|-----|---------|---------|
| `sac_glob` | Glob of SAC files for a single record | `"data/*.sac"` |
| `epochs_dir` | Parent dir; each immediate subdirectory is one epoch | `"data/epochs"` |
| `file_glob` | File pattern inside each epoch dir | `"*.sac"` |
| `output_dir` | Where outputs are written | `"out"` |
| **`preprocess`** | | |
| &nbsp;&nbsp;`freqmin`, `freqmax` | Bandpass corners (Hz) | `0.5`, `5.0` |
| &nbsp;&nbsp;`normalize` | Temporal normalization: `onebit` \| `ram` \| `none` | `onebit` |
| &nbsp;&nbsp;`whiten` | Spectral whitening (bool) | `false` |
| &nbsp;&nbsp;`target_fs` | Decimate to this rate (Hz, optional) | `50.0` |
| **`correlate`** | | |
| &nbsp;&nbsp;`ref_channels` | Virtual-source channel id(s) | `[10]` |
| &nbsp;&nbsp;`targets` | Target channel ids | `[11, 12, 13]` |
| &nbsp;&nbsp;`maxlag` | Max correlation lag (s) | `10.0` |
| &nbsp;&nbsp;`window_len` | Sub-window length for noise CCF (s) | `60.0` |
| &nbsp;&nbsp;`overlap` | Sub-window overlap fraction | `0.5` |
| **`stack`** | | |
| &nbsp;&nbsp;`method` | `linear` \| `pws` (phase-weighted) | `linear` |
| **`dvv`** | | |
| &nbsp;&nbsp;`methods` | Any of `stretching`, `mwcs`, `wcs` | `[stretching, mwcs, wcs]` |
| &nbsp;&nbsp;`tmin`, `tmax` | Coda window on \|lag\| (s) | `2.0`, `8.0` |
| &nbsp;&nbsp;`freqmin`, `freqmax` | Measurement band (Hz, MWCS/WCS) | `0.5`, `5.0` |
| &nbsp;&nbsp;`dvmax`, `nstep` | Stretching search half-range and grid size | `0.02`, `201` |
| &nbsp;&nbsp;`window_len`, `step` | MWCS window and hop (s) | `4.0`, `1.0` |
| **`output`** | | |
| &nbsp;&nbsp;`save_npz` | Save reference/current CCFs as `.npz` (bool) | `true` |
| &nbsp;&nbsp;`plot` | Save dv/v PNG plots (bool) | `true` |

### Library API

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

# measure current vs reference inside the coda window
res = stretching(ref.data[0], ccf.data[0], ref.lags, tmin=2.0, tmax=8.0)
print(res["dvv"], res["cc"])
```

### Modules

| Module | Responsibility |
|--------|----------------|
| `io` | Read multi-channel SAC gathers into `DASData` |
| `preprocess` | Detrend, bandpass, temporal normalization, spectral whitening, decimation |
| `correlate` | Virtual-source-gather cross-correlation → `CCFSet` |
| `stack` | Linear / phase-weighted stacking; reference & current builders |
| `dvv` | `stretching`, `mwcs`, `wcs` velocity-change estimators |
| `config` / `pipeline` / `cli` | YAML-driven full-pipeline runner |

### dv/v methods

- **Stretching** — time-domain dilation search that maximizes the correlation with the reference in the coda; robust at low SNR.
- **MWCS** — moving-window cross-spectrum phase → time delay per window → linear fit of delay vs lag-time (`dt/t = -dv/v`).
- **WCS** — wavelet cross-spectrum; dv/v as a function of frequency (and a band-averaged scalar).

All three return `dv/v` plus a quality metric (correlation coefficient / error / per-frequency dv/v).

### Notes & limitations

- The dv/v plot x-axis is epoch index (with time tick labels), not a true datetime axis.
- WCS is noisier than stretching on short records.
- Only SAC input and virtual-source-gather pairing are supported (by design).

### License

MIT

---

<a name="中文"></a>

## 中文

### 功能特性

- 完整的环境噪声 dv/v 流水线，从原始 **SAC** 文件直到 dv/v 时间序列。
- **虚拟震源道集**互相关（一个或多个参考道 vs 目标道）。
- 三种 dv/v 估计算法：**Stretching（拉伸法）**、**MWCS（移动窗互谱）**、**WCS（小波互谱）**。
- **多时段监测**：每个 epoch 一个子目录 → dv/v 时间序列，输出 CSV / `.npz` / PNG。
- 既可作 YAML 驱动的**命令行工具**，也可作 **Python 库**调用。

### 安装

```bash
git clone https://github.com/yjianggeo/das-dvv.git
cd das-dvv
pip install -e .[dev]
```

需要 Python ≥ 3.11。依赖：numpy、scipy、obspy、PyWavelets、PyYAML、matplotlib。

> **注意：** `das-dvv` 命令会装到 Python 的 `Scripts/` 目录。如果该目录不在你的 `PATH` 上，请用 `python -m das_dvv.cli ...` 代替 `das-dvv ...`。

### 数据组织

每个 DAS 通道是一个单道 **SAC** 文件；整数道号从 SAC 的 `station` 头段读取（如 `0010`），并据此排序。多时段监测时，按"每个 epoch 一个子目录"组织：

```
data/epochs/
├── 20200101/   chan_0010.sac  chan_0011.sac  ...
├── 20200102/   chan_0010.sac  chan_0011.sac  ...
└── ...
```

epoch 标签由子目录名解析为日期（如 `20200101`）；解析失败则用 SAC 头的起始时间。

### 快速上手 —— 单次记录（命令行）

```bash
das-dvv run --config examples/config.example.yaml
```

读取一组 SAC 数据（`sac_glob`），构建参考叠加，输出 dv/v。
结果写入 `output_dir` 下的 `dvv_<method>.csv`（列：`time, ref_channel, target_channel, dvv, quality`）。

### 多时段监测 —— dv/v 时间序列（命令行）

```bash
# （可选）生成一个合成的 5 个 epoch 演示数据集
python examples/make_synthetic_epochs.py data/epochs

das-dvv run --config examples/config.multiepoch.yaml
```

参考是**所有** epoch 的叠加；每个 epoch 相对该参考测 dv/v，得到时间序列。`output_dir` 下输出：

- `dvv_<method>.csv` —— 每个 (epoch, 道对) 一行：dv/v 时间序列。
- `reference_ccf.npz` —— 参考互相关函数（二维：`n_pairs × n_lags`）。
- `current_ccf.npz` —— 各 epoch 的互相关函数（三维：`n_epoch × n_pairs × n_lags`）及 epoch 时间。
- `plots/dvv_<method>.png` —— dv/v 随 epoch 变化，每个道对一条线。

### 配置项说明

一次运行由一个 YAML 文件驱动。`sac_glob`（单次记录）与 `epochs_dir`（多时段）**二选一**。

| 配置项 | 含义 | 示例 |
|-----|---------|---------|
| `sac_glob` | 单次记录的 SAC 文件通配符 | `"data/*.sac"` |
| `epochs_dir` | 父目录；每个直接子目录 = 一个 epoch | `"data/epochs"` |
| `file_glob` | 每个 epoch 目录内的文件模式 | `"*.sac"` |
| `output_dir` | 输出目录 | `"out"` |
| **`preprocess`** | | |
| &nbsp;&nbsp;`freqmin`, `freqmax` | 带通频带（Hz） | `0.5`, `5.0` |
| &nbsp;&nbsp;`normalize` | 时域归一化：`onebit` \| `ram` \| `none` | `onebit` |
| &nbsp;&nbsp;`whiten` | 谱白化（布尔） | `false` |
| &nbsp;&nbsp;`target_fs` | 降采样到该采样率（Hz，可选） | `50.0` |
| **`correlate`** | | |
| &nbsp;&nbsp;`ref_channels` | 虚拟震源（参考）道号 | `[10]` |
| &nbsp;&nbsp;`targets` | 目标道号 | `[11, 12, 13]` |
| &nbsp;&nbsp;`maxlag` | 最大互相关滞后（s） | `10.0` |
| &nbsp;&nbsp;`window_len` | 噪声互相关的子窗长度（s） | `60.0` |
| &nbsp;&nbsp;`overlap` | 子窗重叠比例 | `0.5` |
| **`stack`** | | |
| &nbsp;&nbsp;`method` | `linear` \| `pws`（相位加权） | `linear` |
| **`dvv`** | | |
| &nbsp;&nbsp;`methods` | `stretching`、`mwcs`、`wcs` 任意组合 | `[stretching, mwcs, wcs]` |
| &nbsp;&nbsp;`tmin`, `tmax` | coda 时窗（按 \|滞后\|，s） | `2.0`, `8.0` |
| &nbsp;&nbsp;`freqmin`, `freqmax` | 测量频带（Hz，MWCS/WCS） | `0.5`, `5.0` |
| &nbsp;&nbsp;`dvmax`, `nstep` | 拉伸搜索半幅与网格点数 | `0.02`, `201` |
| &nbsp;&nbsp;`window_len`, `step` | MWCS 窗长与步长（s） | `4.0`, `1.0` |
| **`output`** | | |
| &nbsp;&nbsp;`save_npz` | 把参考/当前互相关存为 `.npz`（布尔） | `true` |
| &nbsp;&nbsp;`plot` | 保存 dv/v PNG 图（布尔） | `true` |

### 库调用 API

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

# 在 coda 时窗内测量当前 vs 参考
res = stretching(ref.data[0], ccf.data[0], ref.lags, tmin=2.0, tmax=8.0)
print(res["dvv"], res["cc"])
```

### 模块

| 模块 | 职责 |
|--------|----------------|
| `io` | 读取多道 SAC 为 `DASData` |
| `preprocess` | 去趋势、带通、时域归一化、谱白化、降采样 |
| `correlate` | 虚拟震源道集互相关 → `CCFSet` |
| `stack` | 线性 / 相位加权叠加；参考与当前函数构建 |
| `dvv` | `stretching`、`mwcs`、`wcs` 三种 dv/v 估计 |
| `config` / `pipeline` / `cli` | YAML 驱动的全流水线运行器 |

### dv/v 方法

- **Stretching（拉伸法）** —— 在时域对参考波形做拉伸/压缩搜索，使 coda 内相关系数最大；低信噪比下稳健。
- **MWCS（移动窗互谱）** —— 分时窗测互谱相位 → 每窗时间延迟 → 延迟对滞后时间做线性拟合（`dt/t = -dv/v`）。
- **WCS（小波互谱）** —— 小波交叉谱，给出随频率变化的 dv/v（以及频带平均的标量）。

三种方法都返回 `dv/v` 及一个质量指标（相关系数 / 误差 / 随频率的 dv/v）。

### 说明与局限

- dv/v 图横轴是 epoch 序号（带时间刻度标签），并非真正的 datetime 轴。
- 在短记录上，WCS 比拉伸法更易受噪声影响。
- 仅支持 SAC 输入与虚拟震源道集配对（设计如此）。

### 许可证

MIT
