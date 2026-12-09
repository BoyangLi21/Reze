"""Apply the multi-interval Otsu readout to single-interval files and keep its top interval.

    python experiments/otsu_on_charades.py results/charades/charades_qwen25vl_reze_seg3.0.json
"""
import argparse, json, numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

def build_curve(scores, segments, duration):
    n = max(1, int(duration))
    c, k = np.zeros(n), np.zeros(n)
    for sc, (s, e) in zip(scores, segments):
        for i in range(max(0, int(s)), min(n, int(e) + 1)):
            c[i] += sc; k[i] += 1
    m = k > 0
    c[m] /= k[m]
    if not m.all() and m.any():
        vi = np.where(m)[0]
        c = interp1d(vi, c[vi], kind='nearest', fill_value='extrapolate')(np.arange(n)) if len(vi) > 1 else np.full(n, c[vi[0]])
    return c

def otsu_threshold(vals, bins=64):
    lo, hi = vals.min(), vals.max()
    if hi - lo < 1e-9:
        return None
    hist, edges = np.histogram(vals, bins=bins, range=(lo, hi))
    p = hist / hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * centers)
    mt = m0[-1]
    w1 = 1 - w0
    valid = (w0 > 0) & (w1 > 0)
    mu0 = np.where(valid, m0 / np.maximum(w0, 1e-12), 0)
    mu1 = np.where(valid, (mt - m0) / np.maximum(w1, 1e-12), 0)
    sb = np.where(valid, w0 * w1 * (mu0 - mu1) ** 2, -1)
    return centers[int(np.argmax(sb))]

def otsu_top_run(curve, duration, sigma):
    n = len(curve)
    sm = gaussian_filter1d(curve, sigma=sigma)
    thr = otsu_threshold(sm)
    if thr is None:
        return 0.0, duration
    above = sm > thr
    best, cur_s, cur_sum, out = -np.inf, None, 0.0, None
    for i in range(n + 1):
        on = above[i] if i < n else False
        if on:
            if cur_s is None: cur_s, cur_sum = i, 0.0
            cur_sum += sm[i] - thr
        elif cur_s is not None:
            if cur_sum > best: best, out = cur_sum, (cur_s, i)
            cur_s = None
    if out is None:
        j = int(np.argmax(sm)); out = (j, j + 1)
    return (out[0] / n) * duration, (out[1] / n) * duration

def iou(ps, pe, gs, ge):
    if ps >= pe: return 0.0
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0

def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("files", nargs="+", help="REZE output files with clip scores")
    args = cli.parse_args()
    for path in args.files:
        recs = json.load(open(path, encoding="utf-8"))
        kad, r15, r3 = [], [], []
        for r in recs:
            sc, seg, dur = r.get('scores'), r.get('segments'), r.get('duration')
            if not sc or not seg or not dur: continue
            c = build_curve(sc, seg, dur)
            gs, ge = r['gt_start'], r['gt_end']
            kad.append(iou(r['pred_start'], r['pred_end'], gs, ge))
            ps, pe = otsu_top_run(c, dur, sigma=max(1.0, len(c) / 15.0))
            r15.append(iou(ps, pe, gs, ge))
            ps, pe = otsu_top_run(c, dur, sigma=3.0)
            r3.append(iou(ps, pe, gs, ge))
        print(f"{path}: max-subarray {np.mean(kad)*100:.2f}  Otsu top interval, sigma=D/15: {np.mean(r15)*100:.2f}  sigma=3 s: {np.mean(r3)*100:.2f}")


if __name__ == "__main__":
    main()
