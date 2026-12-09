"""Turn clip scores into event intervals or highlight scores."""
import math
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

MIN_WIN_SEC = 2.0
MAX_WINDOWS = 10
SALIENCY_CLIP_LEN = 2.0


def decode(segments, scores, duration, task):
    """Turn a clip score curve into the output for one task."""
    if not math.isfinite(duration) or duration <= 0 or not len(scores) or len(scores) != len(segments):
        raise ValueError("Expected a positive duration and one score per segment")
    # Saved segment endpoints have two decimal places; durations have three.
    if any(not math.isfinite(x) for x in scores) or any(
        not 0 <= s < e <= duration + 0.006 for s, e in segments
    ):
        raise ValueError("Invalid score or segment")
    if task == "single":
        return list(cusum_extract(segments_to_curve(scores, segments, duration), duration))
    if task == "multiple":
        return otsu_windows(multi_curve(scores, segments, duration), 1.0, duration, 3.0)
    if task == "highlight":
        return curve_to_saliency(segments_to_curve(scores, segments, duration), duration)
    raise ValueError("task must be single, multiple or highlight")


def segments_to_curve(scores, segments, duration, resolution=1.0):
    """Average the scores where clips share a time bin; fill gaps from the nearest bin."""
    n = max(1, int(duration / resolution))
    curve = np.zeros(n)
    counts = np.zeros(n)
    for sc, (s, e) in zip(scores, segments):
        for i in range(max(0, int(s / resolution)), min(n, int(e / resolution) + 1)):
            curve[i] += sc
            counts[i] += 1
    mask = counts > 0
    curve[mask] /= counts[mask]
    if not mask.all():
        vi = np.where(mask)[0]
        if len(vi) > 1:
            f = interp1d(vi, curve[vi], kind='nearest', fill_value='extrapolate')
            curve = f(np.arange(n))
        elif len(vi) == 1:
            curve[:] = curve[vi[0]]
    return curve


def cusum_extract(curve, duration):
    """Find the interval with the largest sum of scores above or below the video mean."""
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    sigma = max(1.0, n / 15.0)
    sm = gaussian_filter1d(curve, sigma=sigma)
    shifted = sm - sm.mean()
    best, bs, be = -float('inf'), 0, 0
    cs, cstart = 0, 0
    for i in range(n):
        cs += shifted[i]
        if cs > best:
            best, bs, be = cs, cstart, i
        if cs < 0:
            cs, cstart = 0, i + 1
    return (bs / n) * duration, ((be + 1) / n) * duration


def multi_curve(scores, segments, duration, resolution=1.0):
    # The QVHighlights window evaluator rounds the number of bins instead of truncating it.
    n = max(1, int(round(duration / resolution)))
    curve = np.zeros(n); counts = np.zeros(n)
    for sc, (s, e) in zip(scores, segments):
        lo = max(0, int(s / resolution)); hi = min(n, int(e / resolution) + 1)
        for i in range(lo, hi):
            curve[i] += sc; counts[i] += 1
    mask = counts > 0
    curve[mask] /= counts[mask]
    if mask.any() and not mask.all():
        vi = np.where(mask)[0]
        if len(vi) > 1:
            curve = interp1d(vi, curve[vi], kind='nearest',
                             fill_value='extrapolate')(np.arange(n))
        else:
            curve[:] = curve[vi[0]]
    return curve


def _runs_pos(shifted):
    runs, i, n = [], 0, len(shifted)
    while i < n:
        if shifted[i] > 0:
            j = i
            while j + 1 < n and shifted[j + 1] > 0:
                j += 1
            runs.append((i, j, float(np.sum(shifted[i:j + 1]))))
            i = j + 1
        else:
            i += 1
    return runs


def _otsu_threshold(x, nbins=64):
    x = np.asarray(x, float)
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-9:
        return lo
    hist, edges = np.histogram(x, bins=nbins, range=(lo, hi))
    p = hist / max(hist.sum(), 1)
    w0 = np.cumsum(p)
    centers = (edges[:-1] + edges[1:]) / 2
    mu = np.cumsum(p * centers); mu_t = mu[-1]
    denom = w0 * (1 - w0)
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mu_t * w0 - mu) ** 2 / np.where(denom > 0, denom, np.nan)
    return centers[int(np.nanargmax(sb))]


def otsu_windows(curve, dt, duration, sigma_sec):
    sm = gaussian_filter1d(np.asarray(curve, float),
                           sigma=max(sigma_sec / dt, 1e-6))
    tau = _otsu_threshold(sm)
    runs = _runs_pos(sm - tau)
    out = [[round(a * dt, 2), round((b + 1) * dt, 2), round(s, 4)]
           for a, b, s in runs if (b - a + 1) * dt >= MIN_WIN_SEC]
    out.sort(key=lambda w: -w[2])
    # If nothing clears the threshold, return the full video with zero confidence.
    return out[:MAX_WINDOWS] if out else [[0.0, round(duration, 2), 0.0]]


def curve_to_saliency(curve, duration, clip_len=SALIENCY_CLIP_LEN):
    n_clips = int(math.ceil(duration / clip_len))
    saliency = []
    for k in range(n_clips):
        s = int(k * clip_len)
        e = max(s + 1, int(min((k + 1) * clip_len, duration)))
        chunk = curve[s:e]
        saliency.append(float(chunk.mean()) if len(chunk) > 0 else 0.0)
    return saliency
