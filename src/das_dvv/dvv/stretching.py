import numpy as np


def stretching(ref, cur, t, tmin, tmax, dvmax=0.01, nstep=100):
    """Estimate dv/v by stretching the reference waveform to match the current one.

    We test trial velocity changes eps in [-dvmax, dvmax]. A medium slow-down of
    eps stretches the time axis, so the stretched reference is
    ref_stretched(t) = ref(t * (1 - eps)). We pick the eps maximizing the
    correlation coefficient with `cur` inside the coda window [tmin, tmax]
    (applied symmetrically to |t|).

    Returns {"dvv": float, "cc": float}.
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    t = np.asarray(t, dtype=float)
    eps = np.linspace(-dvmax, dvmax, nstep)
    mask = (np.abs(t) >= tmin) & (np.abs(t) <= tmax)
    cur_w = cur[mask]
    ccs = np.empty(nstep)
    for i, e in enumerate(eps):
        ref_stretched = np.interp(t, t * (1.0 - e), ref)
        rw = ref_stretched[mask]
        denom = np.std(rw) * np.std(cur_w)
        ccs[i] = 0.0 if denom == 0 else np.corrcoef(rw, cur_w)[0, 1]
    imax = int(np.argmax(ccs))
    # parabolic refinement around the best sample for sub-grid resolution
    if 0 < imax < nstep - 1:
        y0, y1, y2 = ccs[imax - 1], ccs[imax], ccs[imax + 1]
        denom = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
        de = eps[1] - eps[0]
        dvv = eps[imax] + shift * de
    else:
        dvv = eps[imax]
    return {"dvv": float(dvv), "cc": float(ccs[imax])}
