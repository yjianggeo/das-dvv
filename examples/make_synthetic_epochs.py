"""Generate a synthetic directory-per-epoch DAS dataset for demoing das-dvv.

Each epoch subdirectory holds two SAC channels. A progressively larger time
dilation is applied per epoch so the cross-correlation coda stretches, emulating
a monotonic velocity change across epochs. Replace the output with your own
real SAC data (one subdirectory per epoch) to run on real recordings.

Usage:
    python examples/make_synthetic_epochs.py data/epochs
"""
import os
import sys

import numpy as np
from obspy import Trace, UTCDateTime


def _write_channel(d, chan, data, fs):
    tr = Trace(data=np.asarray(data, dtype=np.float32))
    tr.stats.sampling_rate = fs
    tr.stats.station = f"{chan:04d}"
    tr.stats.starttime = UTCDateTime(0)
    tr.write(os.path.join(d, f"chan_{chan:04d}.sac"), format="SAC")


def main(out_dir):
    fs = 50.0
    n = 12000
    rng = np.random.default_rng(0)
    base = rng.standard_normal(n)
    t = np.arange(n) / fs
    names = ["20200101", "20200102", "20200103", "20200104", "20200105"]
    dilations = [0.000, 0.002, 0.004, 0.006, 0.008]  # emulated dv/v magnitudes
    for name, eps in zip(names, dilations):
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        # dilate the time axis of both channels by (1+eps): slower medium
        ch0 = np.interp(t, t * (1.0 + eps), base)
        ch1 = np.interp(t, t * (1.0 + eps), np.roll(base, 5))
        _write_channel(d, 10, ch0, fs)
        _write_channel(d, 11, ch1, fs)
        print(f"wrote epoch {name} (eps={eps})")
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/epochs"
    main(out)
