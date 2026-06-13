import numpy as np
from scipy.fft import next_fast_len

from .datatypes import CCFSet


def _xcorr(a, b, maxlag_samples):
    """Cross-correlation of a and b, returned on lags
    [-maxlag, ..., 0, ..., +maxlag] (length 2*maxlag+1).

    Positive lag k means b(t) correlates with a(t-k): if b is a delayed copy
    of a (b = a shifted later by s samples), the peak is at +s.

    Implementation uses ``conj(fa) * fb`` so that the output lag axis follows
    the convention above (i.e. positive lag = b is delayed relative to a).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    nfft = next_fast_len(2 * n - 1)
    fa = np.fft.rfft(a, nfft)
    fb = np.fft.rfft(b, nfft)
    cc_full = np.fft.irfft(np.conj(fa) * fb, nfft)
    # cc_full[0] is zero lag; positive lags in front, negative lags wrap from end
    pos = cc_full[: maxlag_samples + 1]
    neg = cc_full[-maxlag_samples:]
    return np.concatenate([neg, pos])


def virtual_source_ccf(das, ref_channels, targets, maxlag, window_len, overlap=0.5):
    """Virtual-source-gather cross-correlation.

    For every (ref, target) pair, split the record into sub-windows of
    `window_len` seconds (with fractional `overlap`), cross-correlate each
    sub-window, and average (stack) the sub-window CCFs.

    Sign convention: positive lag means the *target* channel is delayed
    relative to the *ref* channel.  For example, if ``target = roll(ref, +s)``,
    the CCF peak appears at lag ``+s / fs``.

    Returns a single CCFSet whose ``time`` is the record start time.
    """
    fs = das.fs
    maxlag_samples = int(round(maxlag * fs))
    win = int(round(window_len * fs))
    step = max(1, int(round(win * (1.0 - overlap))))
    n = das.n_samples

    chan_to_row = {int(c): i for i, c in enumerate(das.channels)}

    starts = list(range(0, n - win + 1, step))
    if not starts:
        starts = [0]
        win = n

    rows = []
    pairs = []
    for ref in ref_channels:
        for tgt in targets:
            a = das.data[chan_to_row[int(ref)]]
            b = das.data[chan_to_row[int(tgt)]]
            acc = np.zeros(2 * maxlag_samples + 1)
            count = 0
            for s in starts:
                seg_a = a[s : s + win]
                seg_b = b[s : s + win]
                if len(seg_a) < win:
                    continue
                acc += _xcorr(seg_a, seg_b, maxlag_samples)
                count += 1
            if count:
                acc /= count
            rows.append(acc)
            pairs.append((int(ref), int(tgt)))

    lags = np.arange(-maxlag_samples, maxlag_samples + 1) / fs
    return CCFSet(
        data=np.array(rows),
        lags=lags,
        pairs=pairs,
        fs=fs,
        time=das.starttime,
    )
