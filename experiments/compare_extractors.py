import json, sys, argparse, glob
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d


def scores_to_curve(scores, segments, duration, resolution=1.0):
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


def compute_iou(ps, pe, gs, ge):
    if ps >= pe:
        return 0.0
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0


def extract_cusum(curve, duration):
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


def extract_zcusum(curve, duration):
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    mu, std = curve.mean(), curve.std()
    if std < 1e-6:
        return 0.0, 0.0
    z_curve = (curve - mu) / std
    sigma = max(1.0, n / 15.0)
    sm = gaussian_filter1d(z_curve, sigma=sigma)
    best, bs, be = -float('inf'), 0, 0
    cs, cstart = 0, 0
    for i in range(n):
        cs += sm[i]
        if cs > best:
            best, bs, be = cs, cstart, i
        if cs < 0:
            cs, cstart = 0, i + 1
    return (bs / n) * duration, ((be + 1) / n) * duration


def extract_percentile(curve, duration, percentile=70):
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    thresh = np.percentile(curve, percentile)
    if thresh < 1e-6:
        thresh = curve.max() * 0.5
    binary = (curve >= thresh).astype(int)

    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for i in range(n):
        if binary[i]:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_len = 0

    if best_len == 0:
        return 0.0, 0.0

    return (best_start / n) * duration, ((best_start + best_len) / n) * duration


def extract_adaptive(curve, duration, k=0.5):
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    mu, std = curve.mean(), curve.std()
    thresh = mu + k * std
    binary = (curve >= thresh).astype(int)

    for i in range(1, n - 1):
        if binary[i] == 0 and binary[i-1] == 1 and binary[i+1] == 1:
            binary[i] = 1

    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for i in range(n):
        if binary[i]:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_len = 0

    if best_len == 0:
        return 0.0, 0.0

    return (best_start / n) * duration, ((best_start + best_len) / n) * duration


def extract_maxsub_raw(curve, duration):
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    sigma = max(1.0, n / 15.0)
    sm = gaussian_filter1d(curve, sigma=sigma)
    shifted = sm - np.median(sm)
    best, bs, be = -float('inf'), 0, 0
    cs, cstart = 0, 0
    for i in range(n):
        cs += shifted[i]
        if cs > best:
            best, bs, be = cs, cstart, i
        if cs < 0:
            cs, cstart = 0, i + 1
    return (bs / n) * duration, ((be + 1) / n) * duration


EXTRACTORS = {
    'cusum':        lambda c, d: extract_cusum(c, d),
    'z-cusum':      lambda c, d: extract_zcusum(c, d),
    'pct60':        lambda c, d: extract_percentile(c, d, 60),
    'pct70':        lambda c, d: extract_percentile(c, d, 70),
    'pct80':        lambda c, d: extract_percentile(c, d, 80),
    'adaptive0.3':  lambda c, d: extract_adaptive(c, d, 0.3),
    'adaptive0.5':  lambda c, d: extract_adaptive(c, d, 0.5),
    'adaptive1.0':  lambda c, d: extract_adaptive(c, d, 1.0),
    'median-sub':   lambda c, d: extract_maxsub_raw(c, d),
}


def evaluate_file(bp_path):
    with open(bp_path) as f:
        data = json.load(f)

    name = bp_path.split('/')[-1].replace('.json', '')
    print(f"\n{'='*75}")
    print(f"  {name}  ({len(data)} samples)")
    print(f"{'='*75}")

    curves = []
    for r in data:
        scores = r.get('scores', [])
        segments = r.get('segments', [])
        dur = r['duration']
        if scores and segments:
            curve = scores_to_curve(scores, segments, dur)
        else:
            curve = np.array([])
        curves.append((curve, dur, r['gt_start'], r['gt_end']))

    print(f"\n  {'Method':<16} {'mIoU':>7} {'R@0.3':>7} {'R@0.5':>7} {'R@0.7':>7}")
    print(f"  {'-'*50}")

    best_miou, best_name = 0, ''
    for ext_name, ext_fn in EXTRACTORS.items():
        ious = []
        for curve, dur, gt_s, gt_e in curves:
            if len(curve) == 0:
                ious.append(0.0)
                continue
            ps, pe = ext_fn(curve, dur)
            ious.append(compute_iou(ps, pe, gt_s, gt_e))
        ious = np.array(ious)
        marker = ""
        if ious.mean() > best_miou:
            best_miou = ious.mean()
            best_name = ext_name
            marker = " ←"
        print(f"  {ext_name:<16} {ious.mean()*100:>7.2f} {100*(ious>=0.3).mean():>7.2f} "
              f"{100*(ious>=0.5).mean():>7.2f} {100*(ious>=0.7).mean():>7.2f}{marker}")

    print(f"\n  Best: {best_name} = {best_miou*100:.2f} mIoU")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bp_files", nargs="+", metavar="files", help="REZE output JSON files")
    args = parser.parse_args()

    files = []
    for pattern in args.bp_files:
        files.extend(glob.glob(pattern))

    for f in sorted(files):
        evaluate_file(f)


if __name__ == "__main__":
    main()
