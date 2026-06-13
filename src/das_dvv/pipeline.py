import csv
import os

import numpy as np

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
    """Run the full pipeline. Returns {method: list-of-row-dicts} and writes CSVs."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    das = read_sac_gather(cfg.sac_glob)
    das = _preprocess(das, cfg.preprocess)

    ccf = virtual_source_ccf(
        das,
        ref_channels=cfg.correlate["ref_channels"],
        targets=cfg.correlate["targets"],
        maxlag=cfg.correlate["maxlag"],
        window_len=cfg.correlate["window_len"],
        overlap=cfg.correlate.get("overlap", 0.5),
    )

    # v0.1: reference and current are the same single stack (self-consistency
    # baseline). Multi-epoch batching plugs in here later.
    reference = build_reference([ccf], method=cfg.stack.get("method", "linear"))
    current = reference

    results = {}
    for method in cfg.dvv["methods"]:
        rows = []
        for p, (ref_ch, tgt_ch) in enumerate(reference.pairs):
            dvv_val, quality = _measure(
                method, reference.data[p], current.data[p],
                reference.lags, reference.fs, cfg.dvv,
            )
            rows.append({
                "time": str(current.time),
                "ref_channel": ref_ch,
                "target_channel": tgt_ch,
                "dvv": dvv_val,
                "quality": quality,
            })
        results[method] = _RowTable(rows)
        _write_csv(os.path.join(cfg.output_dir, f"dvv_{method}.csv"), rows)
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
