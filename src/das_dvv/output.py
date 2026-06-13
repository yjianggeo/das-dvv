import os
from collections import OrderedDict

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt


def save_ccf_npz(output_dir, reference, current_ccfs):
    """Save reference and per-epoch current CCFs as .npz files.

    Writes ``reference_ccf.npz`` (data 2-D: n_pairs x n_lags) and
    ``current_ccf.npz`` (data 3-D: n_epoch x n_pairs x n_lags, plus epoch times).
    """
    np.savez(
        os.path.join(output_dir, "reference_ccf.npz"),
        data=reference.data,
        lags=reference.lags,
        pairs=np.array(reference.pairs, dtype=object),
        fs=reference.fs,
    )
    current = np.array([c.data for c in current_ccfs])
    times = np.array([str(c.time) for c in current_ccfs])
    np.savez(
        os.path.join(output_dir, "current_ccf.npz"),
        data=current,
        lags=current_ccfs[0].lags,
        pairs=np.array(current_ccfs[0].pairs, dtype=object),
        times=times,
        fs=current_ccfs[0].fs,
    )


def plot_dvv(rows, method, path):
    """Plot dv/v vs epoch index, one line per channel pair, to a PNG.

    ``rows`` is the list of row-dicts produced by the pipeline (keys: time,
    ref_channel, target_channel, dvv, quality). The x-axis is epoch index in
    input order; the epoch time strings are used as tick labels when few.
    """
    series = OrderedDict()
    for r in rows:
        key = (r["ref_channel"], r["target_channel"])
        series.setdefault(key, {"t": [], "dvv": []})
        series[key]["t"].append(r["time"])
        series[key]["dvv"].append(r["dvv"])

    fig, ax = plt.subplots(figsize=(8, 4))
    for key, s in series.items():
        ax.plot(range(len(s["dvv"])), s["dvv"], marker="o",
                label=f"{key[0]}->{key[1]}")
    first = next(iter(series.values())) if series else {"t": []}
    n = len(first["t"])
    if 0 < n <= 12:
        ax.set_xticks(range(n))
        ax.set_xticklabels(first["t"], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("dv/v")
    ax.set_title(f"dv/v time series ({method})")
    ax.axhline(0.0, color="gray", lw=0.5)
    if 0 < len(series) <= 12:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
