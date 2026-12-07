import argparse, json, os
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

SIGMAS = ["auto", 2.0, 3.0, 5.0, "none"]


def scores_to_curve(scores, segments, duration, resolution=1.0):
    n = max(1, int(duration / resolution))
    curve, counts = np.zeros(n), np.zeros(n)
    for sc, (s, e) in zip(scores, segments):
        for i in range(max(0, int(s / resolution)), min(n, int(e / resolution) + 1)):
            curve[i] += sc
            counts[i] += 1
    mask = counts > 0
    curve[mask] /= counts[mask]
    if not mask.all() and mask.any():
        vi = np.where(mask)[0]
        if len(vi) > 1:
            curve = interp1d(vi, curve[vi], kind="nearest",
                             fill_value="extrapolate")(np.arange(n))
        else:
            curve = np.full(n, curve[vi[0]])
    return curve


def maxsub(curve, duration, sigma):
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    # "auto" scales with video length. A number keeps the width fixed in seconds.
    if sigma == "auto":
        sm = gaussian_filter1d(curve, sigma=max(1.0, n / 15.0))
    elif sigma == "none":
        sm = curve
    else:
        sm = gaussian_filter1d(curve, sigma=float(sigma))
    shifted = sm - sm.mean()
    best, bs, be, cs, cstart = -float("inf"), 0, 0, 0.0, 0
    for i in range(n):
        cs += shifted[i]
        if cs > best:
            best, bs, be = cs, cstart, i
        if cs < 0:
            cs, cstart = 0.0, i + 1
    return (bs / n) * duration, ((be + 1) / n) * duration


def iou(ps, pe, gs, ge):
    if ps >= pe:
        return 0.0
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def run(path, bands):
    data = json.load(open(path))
    items = []
    for r in data:
        sc, sg = r.get("scores", []), r.get("segments", [])
        c = scores_to_curve(sc, sg, r["duration"]) if sc and sg else np.array([])
        items.append((c, r["duration"], r["gt_start"], r["gt_end"], r.get("iou")))

    stored = [x[4] for x in items if x[4] is not None]
    out = {"file": os.path.basename(path), "n": len(items),
           "stored_miou": float(np.mean(stored)) * 100 if stored else None,
           "rows": []}

    durs = np.array([x[1] for x in items])
    edges = np.quantile(durs, [1 / 3, 2 / 3]) if bands else None

    for s in SIGMAS:
        ious = np.array([0.0 if len(c) == 0 else iou(*maxsub(c, d, s), gs, ge)
                         for c, d, gs, ge, _ in items])
        row = {"sigma": s, "miou": float(ious.mean()) * 100,
               "r03": float((ious >= 0.3).mean()) * 100,
               "r05": float((ious >= 0.5).mean()) * 100,
               "r07": float((ious >= 0.7).mean()) * 100}
        if bands:
            m = [durs < edges[0], (durs >= edges[0]) & (durs < edges[1]), durs >= edges[1]]
            row["bands"] = [float(ious[k].mean()) * 100 for k in m]
            row["band_edges"] = [float(e) for e in edges]
        out["rows"].append(row)
    return out


def show(res):
    print(f"\n{res['file']}  (N={res['n']})")
    if res["stored_miou"] is not None:
        print(f"  stored mIoU in dump: {res['stored_miou']:.2f}")
    has_b = "bands" in res["rows"][0]
    head = f"  {'sigma':<8}{'mIoU':>8}{'R@0.3':>8}{'R@0.5':>8}{'R@0.7':>8}"
    if has_b:
        e = res["rows"][0]["band_edges"]
        head += f"{'<%.0fs' % e[0]:>9}{'mid':>8}{'>%.0fs' % e[1]:>9}"
    print(head)
    for r in res["rows"]:
        lab = "D/15" if r["sigma"] == "auto" else ("none" if r["sigma"] == "none"
                                                   else f"{r['sigma']:.0f}s")
        line = (f"  {lab:<8}{r['miou']:>8.2f}{r['r03']:>8.2f}"
                f"{r['r05']:>8.2f}{r['r07']:>8.2f}")
        if has_b:
            line += "".join(f"{b:>9.2f}" for b in r["bands"])
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--bands", action="store_true", help="duration-stratified mIoU")
    ap.add_argument("--tag", default="sweep")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    all_res = [run(f, a.bands) for f in a.files]
    for r in all_res:
        show(r)
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, f"{a.tag}.json")
    json.dump(all_res, open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
