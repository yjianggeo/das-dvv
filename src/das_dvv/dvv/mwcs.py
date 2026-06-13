import numpy as np


def _time_delay_in_window(ref_seg, cur_seg, fs, freqmin, freqmax):
    """Estimate the time delay (seconds) between two equal-length segments via
    the cross-spectrum phase, fit linearly over [freqmin, freqmax] weighted by
    coherence. Returns (delay, weight)."""
    n = len(ref_seg)
    taper = np.hanning(n)
    fr = np.fft.rfft(ref_seg * taper)
    fc = np.fft.rfft(cur_seg * taper)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    cross = fc * np.conj(fr)
    band = (freqs >= freqmin) & (freqs <= freqmax)
    if np.count_nonzero(band) < 3:
        return 0.0, 0.0
    phase = np.unwrap(np.angle(cross[band]))
    w = np.abs(cross[band])
    f = freqs[band]
    # phase = 2*pi*f*delay -> slope m gives delay = m/(2*pi)
    W = np.sum(w)
    if W == 0:
        return 0.0, 0.0
    fbar = np.sum(w * f) / W
    pbar = np.sum(w * phase) / W
    cov = np.sum(w * (f - fbar) * (phase - pbar))
    var = np.sum(w * (f - fbar) ** 2)
    if var == 0:
        return 0.0, 0.0
    slope = cov / var
    # phase(fc * conj(fr)) = angle(fc) - angle(fr) = -2*pi*f*delay
    # so delay = -slope / (2*pi)
    delay = -slope / (2.0 * np.pi)
    return delay, W


def mwcs(ref, cur, t, fs, freqmin, freqmax, tmin, tmax, window_len, step):
    """Moving-Window Cross-Spectrum dv/v estimate.

    Slide windows of `window_len` seconds (hopping by `step` seconds) across the
    coda window [tmin, tmax] on both sides of |t|, estimate a time delay per
    window, then fit delay vs lag-time. The slope is dt/t = -dv/v, so
    dv/v = -slope. Returns {"dvv": float, "error": float}.

    Sign convention:
        cross = fc * conj(fr)  (current x conj(reference))
        phase(fc * conj(fr)) = angle(fc) - angle(fr) = -2*pi*f*delay
        where delay > 0 means current arrives later than reference
        slope = d(phase)/d(f) => delay = -slope/(2*pi)
        dv/v = -delay/t_center = slope/(2*pi*t_center) = -(-slope) ... => dv/v = -slope_of(delay vs t)
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    t = np.asarray(t, dtype=float)
    win = int(round(window_len * fs))
    hop = max(1, int(round(step * fs)))

    centers = []
    delays = []
    weights = []
    n = len(t)
    for start in range(0, n - win + 1, hop):
        seg_t = t[start : start + win]
        center = seg_t[win // 2]
        if not (tmin <= abs(center) <= tmax):
            continue
        d, w = _time_delay_in_window(ref[start : start + win],
                                     cur[start : start + win],
                                     fs, freqmin, freqmax)
        if w > 0:
            centers.append(center)
            delays.append(d)
            weights.append(w)

    if len(centers) < 2:
        return {"dvv": 0.0, "error": np.nan}

    centers = np.array(centers)
    delays = np.array(delays)
    weights = np.array(weights)
    # weighted least-squares through origin: delay = slope * center
    slope = np.sum(weights * centers * delays) / np.sum(weights * centers ** 2)
    resid = delays - slope * centers
    dof = max(1, len(centers) - 1)
    error = np.sqrt(np.sum(weights * resid ** 2) / (np.sum(weights) * dof))
    return {"dvv": float(-slope), "error": float(error)}
