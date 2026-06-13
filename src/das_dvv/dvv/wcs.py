import numpy as np
import pywt


def wcs(ref, cur, t, fs, freqmin, freqmax, tmin, tmax,
        wavelet="cmor1.5-1.0", nscales=32):
    """Wavelet Cross-Spectrum dv/v estimate.

    Compute the continuous wavelet transform (complex Morlet) of both waveforms,
    form the cross-wavelet spectrum, and estimate the phase slope vs lag-time per
    frequency scale. The slope of angle(Wc * conj(Wr)) with respect to lag-time
    gives dv/v directly:

        angle(cross)[f, t] ≈ -2*pi*f*dvv*t
        slope = d(angle)/d(t) = -2*pi*f*dvv
        dvv(f) = slope / (2*pi*f)

    The positive and negative lag windows [tmin, tmax] and [-tmax, -tmin] are
    processed separately (to avoid the phase jump at t=0) and their results are
    power-weighted averaged. The scalar ``dvv`` is the cross-power-weighted mean
    over all frequencies in [freqmin, freqmax].

    Returns dict with keys:
        "freqs"       : 1-D array of frequencies (Hz) at each scale
        "dvv_per_freq": dv/v estimate at each frequency (nan if not enough data)
        "dvv"         : scalar band-averaged dv/v

    Sign convention (consistent with MWCS in this package):
        cross = Wc * conj(Wr)  (current x conjugate-reference)
        angle(cross) = phi_c - phi_r = -2*pi*f*dvv*t
        dvv = slope_of(angle vs t) / (2*pi*f)
        dvv > 0 means medium is faster (cur arrives earlier than ref)
        dvv < 0 means medium is slower (cur arrives later than ref)
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    t = np.asarray(t, dtype=float)
    dt = 1.0 / fs

    # scales spanning the requested frequency band
    fc = pywt.central_frequency(wavelet)
    freqs = np.linspace(freqmin, freqmax, nscales)
    scales = fc / (freqs * dt)

    wr, _ = pywt.cwt(ref, scales, wavelet, sampling_period=dt)
    wc, _ = pywt.cwt(cur, scales, wavelet, sampling_period=dt)

    cross = wc * np.conj(wr)   # (nscales, ntime)

    dvv_per_freq = np.full(nscales, np.nan)
    power_per_freq = np.zeros(nscales)

    for i, fi in enumerate(freqs):
        # Process positive and negative lag windows separately to avoid the
        # phase discontinuity at t=0.
        dvv_parts = []
        w_parts = []

        for t_lo, t_hi in [(tmin, tmax), (-tmax, -tmin)]:
            idx = (t >= t_lo) & (t <= t_hi)
            if not np.any(idx):
                continue

            t_seg = t[idx]
            c_seg = cross[i, idx]
            power = np.abs(c_seg)

            # Power threshold: drop samples below 5 % of the window maximum to
            # reduce phase-unwrapping errors in low-SNR regions.
            p_max = np.max(power)
            if p_max == 0:
                continue
            good = power > 0.05 * p_max
            if good.sum() < 5:
                continue

            ph = np.unwrap(np.angle(c_seg[good]))
            tt = t_seg[good]
            pw = power[good]

            # Weighted linear fit: slope = weighted_cov(t, phase) / weighted_var(t)
            W = pw.sum()
            t_bar = np.sum(pw * tt) / W
            p_bar = np.sum(pw * ph) / W
            cov = np.sum(pw * (tt - t_bar) * (ph - p_bar))
            var = np.sum(pw * (tt - t_bar) ** 2)
            if var == 0:
                continue

            slope = cov / var
            # dvv = slope / (2*pi*f)  — see docstring for derivation
            dvv_parts.append(slope / (2.0 * np.pi * fi))
            w_parts.append(W)

        if dvv_parts:
            w_arr = np.array(w_parts)
            dvv_per_freq[i] = float(np.sum(w_arr * dvv_parts) / np.sum(w_arr))
            power_per_freq[i] = float(np.sum(w_arr))

    valid = ~np.isnan(dvv_per_freq)
    if np.any(valid):
        w = power_per_freq[valid]
        dvv = float(np.sum(w * dvv_per_freq[valid]) / np.sum(w))
    else:
        dvv = float("nan")

    return {"freqs": freqs, "dvv_per_freq": dvv_per_freq, "dvv": dvv}
