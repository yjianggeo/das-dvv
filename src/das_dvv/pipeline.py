import csv
import os

from obspy import UTCDateTime

from .io import read_sac_gather
from . import preprocess as pp
from .correlate import virtual_source_ccf
from .stack import build_reference
from .dvv import stretching, mwcs, wcs


def _preprocess(das, cfg):
    out = pp.detrend_demean(das.data)
    fs = das.fs
    fmin = cfg.get("freqmin")
    fmax = cfg.get("freqmax")
    if fmin and fmax:
        out = pp.bandpass(out, fs, fmin, fmax)
    norm = cfg.get("normalize", "none")
    if norm and norm != "none":
        out = pp.temporal_normalize(out, method=norm)
    if cfg.get("whiten"):
        out = pp.spectral_whiten(out, fs, fmin, fmax)
    target_fs = cfg.get("target_fs")
    if target_fs:
        out, fs = pp.decimate(out, fs, target_fs)
    das.data = out
    das.fs = fs
    return das


def _process_record(pattern, preprocess_cfg, correlate_cfg, time=None):
    """Read one SAC gather, preprocess, and cross-correlate into a CCFSet.

    If ``time`` is given it overrides the CCFSet time (used for epoch labels);
    otherwise the record start time from the SAC headers is kept.
    """
    das = read_sac_gather(pattern)
    das = _preprocess(das, preprocess_cfg)
    ccf = virtual_source_ccf(
        das,
        ref_channels=correlate_cfg["ref_channels"],
        targets=correlate_cfg["targets"],
        maxlag=correlate_cfg["maxlag"],
        window_len=correlate_cfg["window_len"],
        overlap=correlate_cfg.get("overlap", 0.5),
    )
    if time is not None:
        ccf.time = time
    return ccf


def _enumerate_epochs(epochs_dir, file_glob):
    """List immediate subdirectories of epochs_dir as (time, glob_pattern) pairs.

    Each subdirectory is one epoch. The epoch time is parsed from the directory
    name (e.g. '20200101'); if it cannot be parsed, time is None and the SAC
    header start time is used instead.
    """
    names = sorted(
        d for d in os.listdir(epochs_dir)
        if os.path.isdir(os.path.join(epochs_dir, d))
    )
    epochs = []
    for name in names:
        try:
            t = UTCDateTime(name)
        except Exception:
            t = None
        pattern = os.path.join(epochs_dir, name, file_glob)
        epochs.append((t, pattern))
    return epochs


def _measure(method, ref_wave, cur_wave, lags, fs, dcfg):
    if method == "stretching":
        r = stretching(ref_wave, cur_wave, lags,
                       tmin=dcfg["tmin"], tmax=dcfg["tmax"],
                       dvmax=dcfg.get("dvmax", 0.01), nstep=dcfg.get("nstep", 100))
        return r["dvv"], r["cc"]
    if method == "mwcs":
        r = mwcs(ref_wave, cur_wave, lags, fs,
                 freqmin=dcfg["freqmin"], freqmax=dcfg["freqmax"],
                 tmin=dcfg["tmin"], tmax=dcfg["tmax"],
                 window_len=dcfg.get("window_len", 4.0), step=dcfg.get("step", 1.0))
        return r["dvv"], r["error"]
    if method == "wcs":
        r = wcs(ref_wave, cur_wave, lags, fs,
                freqmin=dcfg["freqmin"], freqmax=dcfg["freqmax"],
                tmin=dcfg["tmin"], tmax=dcfg["tmax"])
        return r["dvv"], r["dvv"]  # quality column holds band-mean dv/v here
    raise ValueError(f"unknown dv/v method: {method}")


def run(cfg):
    """Run the full pipeline. Returns {method: rowtable} and writes outputs.

    Multi-epoch when ``cfg.epochs_dir`` is set (one CCFSet per epoch subdir,
    reference = stack of all epochs). Otherwise single-record (v0.1 behavior):
    one CCFSet, reference == current.
    """
    os.makedirs(cfg.output_dir, exist_ok=True)
    method_stack = cfg.stack.get("method", "linear")

    if cfg.epochs_dir:
        epochs = _enumerate_epochs(cfg.epochs_dir, cfg.file_glob)
        if not epochs:
            raise FileNotFoundError(
                f"No epoch subdirectories found in {cfg.epochs_dir}")
        current_ccfs = [
            _process_record(pattern, cfg.preprocess, cfg.correlate, time=t)
            for (t, pattern) in epochs
        ]
    else:
        ccf = _process_record(cfg.sac_glob, cfg.preprocess, cfg.correlate)
        current_ccfs = [ccf]

    reference = build_reference(current_ccfs, method=method_stack)

    # v0.1 single-record mode: reference and current are the same (self-consistency
    # baseline). Multi-epoch: reference is the long-term stack; current_ccfs are
    # per-epoch.
    if not cfg.epochs_dir:
        current_ccfs = [reference]

    results = {}
    for method in cfg.dvv["methods"]:
        rows = []
        for cur in current_ccfs:
            for p, (ref_ch, tgt_ch) in enumerate(reference.pairs):
                dvv_val, quality = _measure(
                    method, reference.data[p], cur.data[p],
                    reference.lags, reference.fs, cfg.dvv,
                )
                rows.append({
                    "time": str(cur.time),
                    "ref_channel": ref_ch,
                    "target_channel": tgt_ch,
                    "dvv": dvv_val,
                    "quality": quality,
                })
        results[method] = _RowTable(rows)
        _write_csv(os.path.join(cfg.output_dir, f"dvv_{method}.csv"), rows)

    out_cfg = cfg.output or {}
    if out_cfg.get("save_npz", True):
        from .output import save_ccf_npz
        save_ccf_npz(cfg.output_dir, reference, current_ccfs)
    if out_cfg.get("plot", True):
        from .output import plot_dvv
        plots_dir = os.path.join(cfg.output_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        for method in cfg.dvv["methods"]:
            plot_dvv(results[method], method,
                     os.path.join(plots_dir, f"dvv_{method}.png"))
    return results


def _write_csv(path, rows):
    fields = ["time", "ref_channel", "target_channel", "dvv", "quality"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class _RowTable(list):
    """A list of row-dicts that also exposes a numpy-like ``.shape`` for tests."""

    @property
    def shape(self):
        return (len(self), 5)
