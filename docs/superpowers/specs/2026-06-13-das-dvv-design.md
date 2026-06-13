# das-dvv 设计文档

**日期**:2026-06-13
**仓库**:`yjianggeo/das-dvv`(新建独立仓库,public),本地 `D:\Projects\das-dvv`
**目标**:从 DAS(分布式声学传感)数据,经环境噪声互相关,计算地震波速相对变化 dv/v 的 Python 程序包。

## 1. 范围与定位

一个 pip 可安装的 Python 程序包,覆盖**全流水线**:

```
读取 SAC → 预处理 → 虚拟震源道集互相关 → 叠加 → dv/v 测量 → 输出
```

- 输入:原始 DAS 数据为 **SAC 格式**(每道一个 SAC 文件,obspy 读取)。
- 监测方式:**环境噪声互相关**。
- 道对选取:**虚拟震源道集**(指定参考道,与其他/范围内目标道互相关)。
- dv/v 算法:**Stretching(拉伸法)、MWCS(移动窗互谱)、WCS(小波互谱)** 三种全部实现。

架构采用**模块化库 + 轻量 CLI**(方案 A):核心是一组职责单一、输入输出明确(numpy 数组)、可独立测试的模块;再套一个 YAML 配置驱动的 CLI 跑全流水线。依赖只用 `numpy / scipy / obspy`(+ WCS 用 `pywt`)。

## 2. 包结构

```
das-dvv/
├── pyproject.toml            # pip 可装,声明依赖与 CLI 入口
├── README.md  LICENSE(MIT)  .gitignore
├── .github/workflows/ci.yml  # push/PR 时跑 pytest
├── src/das_dvv/
│   ├── __init__.py
│   ├── io.py            # 读多道 SAC → DASData
│   ├── preprocess.py    # 去趋势/带通/时域归一化/谱白化/降采样
│   ├── correlate.py     # 虚拟震源道集互相关 → CCFSet
│   ├── stack.py         # 线性/相位加权叠加;构建参考与当前 CCF
│   ├── dvv/
│   │   ├── __init__.py
│   │   ├── stretching.py
│   │   ├── mwcs.py
│   │   └── wcs.py
│   ├── config.py        # dataclass 配置 + 读 YAML
│   ├── pipeline.py      # 串起全流水线
│   └── cli.py           # 命令行入口 `das-dvv run --config ...`
├── tests/
│   ├── conftest.py      # 合成数据 fixture
│   ├── test_io.py
│   ├── test_preprocess.py
│   ├── test_correlate.py
│   ├── test_stack.py
│   ├── test_stretching.py
│   ├── test_mwcs.py
│   └── test_wcs.py
└── examples/
    ├── config.example.yaml
    └── quickstart.ipynb
```

## 3. 核心数据结构

贯穿全程的两个 dataclass:

- **`DASData`**
  - `data`:`np.ndarray`,形状 `(n_channels, n_samples)`
  - `fs`:采样率(Hz)
  - `channels`:道号/沿线距离数组,长度 `n_channels`
  - `starttime`:`obspy.UTCDateTime`
  - `metadata`:dict(可选,存原始头信息)
  - 由 `io.read_sac_gather` 从多个 SAC 文件构造。

- **`CCFSet`**
  - `data`:`np.ndarray`,形状 `(n_pairs, n_lags)`
  - `lags`:滞后时间向量(s),长度 `n_lags`
  - `pairs`:列表,每项 `(ref_channel, target_channel)`
  - `fs`:采样率
  - `time`:该 CCFSet 对应的时间(用于构建 dv/v 时间序列)

## 4. 模块接口

| 模块 | 主要函数 | 输入 → 输出 |
|---|---|---|
| `io` | `read_sac_gather(glob, ...)` | SAC 文件集合 → `DASData`(按道排序) |
| `preprocess` | `detrend_demean`, `bandpass`, `temporal_normalize(method='onebit'\|'ram')`, `spectral_whiten`, `decimate`, `preprocess(das, cfg)` | `DASData` → `DASData` |
| `correlate` | `virtual_source_ccf(das, ref_channels, targets, maxlag, window_len)` | `DASData` → `CCFSet`(频域 FFT,分子窗) |
| `stack` | `linear_stack`, `pws_stack`, `build_reference(ccfs)`, `build_current(ccfs)` | 多时段 `CCFSet` → 参考 / 当前 CCF |
| `dvv` | `stretching(...)`, `mwcs(...)`, `wcs(...)` | 参考+当前波形 + coda 时窗 → dv/v + 质量指标 |
| `config` | `load_config(yaml_path)` | YAML → 配置 dataclass |
| `pipeline` | `run(config)` | 配置 → 输出文件 |
| `cli` | `main()` | 命令行 `das-dvv run --config ...` |

**dvv 三法统一签名**(输入参考波形、当前波形、`fs`、频带、coda 时窗 `(tmin, tmax)`):
- `stretching(ref, cur, fs, freqmin, freqmax, tmin, tmax, dvmax, nstep) -> {dvv, cc, error}`
  时域拉伸/压缩参考波形,网格搜索使相关系数最大的 dv/v。
- `mwcs(ref, cur, fs, freqmin, freqmax, tmin, tmax, window_len, step) -> {dvv, error}`
  分时窗测相位延迟,对延迟-时间做加权线性拟合得 dt/t = -dv/v。
- `wcs(ref, cur, fs, freqmin, freqmax, ...) -> {dvv_per_freq, coherence, ...}`
  连续小波变换得交叉谱,在时频域给出随频率变化的 dv/v(用 `pywt`)。

## 5. 端到端数据流

```
SAC 文件(按时段组织)
   └─▶ io.read_sac_gather            每个时段 → DASData
        └─▶ preprocess               去趋势→带通→时域归一化→谱白化→降采样
             └─▶ correlate           虚拟震源道集:ref 道 × 目标道,分子窗 FFT 互相关 → CCFSet
                  └─▶ stack
                       ├─ build_reference  全时段长叠加 → 参考 CCF(每个道对一条)
                       └─ build_current    按日/按段短叠加 → 当前 CCF 序列
                            └─▶ dvv.{stretching|mwcs|wcs}  对每个道对、每个时间点测 dv/v
                                 └─▶ 输出
```

## 6. 输出

- `dvv_<method>.csv`:列 `time, ref_channel, target_channel, dvv, quality`(quality 为 cc / error / freq,依算法而定)。每种算法一个文件。
- `reference_ccf.npz` / `current_ccf.npz`:存波形,便于复查与重算。
- 可选 `plots/`:dv/v 时间序列图(matplotlib)。

## 7. 测试策略(pytest + 合成数据)

- **dvv 三法(核心校验)**:取合成噪声作"参考",按**已知 dv/v** 时间拉伸得"当前",断言每种方法恢复出的 dv/v 在容差内。
- **correlate**:两路已知时移信号,断言 CCF 峰值落在正确滞后。
- **stack**:线性/PWS 叠加的数学性质(同相信号增强、随机噪声压制)。
- **io**:临时 SAC 文件验证多道读取、排序、`DASData` 字段正确。
- `conftest.py` 提供合成 fixture,测试不依赖真实大数据,CI 可跑。

## 8. 打包 / CI / 上传

- `pyproject.toml`:setuptools 后端,`src/` 布局;依赖 `numpy scipy obspy pywt`;dev 依赖 `pytest`;CLI 入口 `das-dvv = das_dvv.cli:main`。
- `LICENSE`:MIT。`README.md`:安装、快速上手、模块说明、配置示例。
- `.github/workflows/ci.yml`:push/PR 在 Python 3.11 上 `pip install -e .[dev]` 并 `pytest`。
- **上传**:用 `gh` CLI 创建 public 仓库 `yjianggeo/das-dvv` 并首次推送(需本机 `gh` 已登录)。

## 9. 非目标(YAGNI)

- 不读 HDF5/TDMS/SEG-Y 等其他 DAS 格式(本期仅 SAC)。
- 不做全道对 / 固定间距道对(本期仅虚拟震源道集)。
- 不做单道自相关、主动源/尾波监测。
- 不做 GUI、不发布到 PyPI(仅 GitHub)。
