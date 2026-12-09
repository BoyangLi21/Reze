"""Report mIoU and Recall for single-interval outputs (Charades-STA, ActivityNet Captions).

Works on the files written by the REZE and Direct runners and on the files in results/.
"""
import argparse
import json
import math
from pathlib import Path


def interval(row, name):
    """Return (start, end) for name in {"pred", "gt"} from either output layout."""
    if name in row and row[name] is not None:           # Direct: "pred": [s, e], "gt": [s, e]
        start, end = row[name]
    else:                                                # REZE: "pred_start", "pred_end", ...
        start, end = row[f"{name}_start"], row[f"{name}_end"]
    return float(start), float(end)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("--expected", type=int, required=True,
                     help="Number of queries in the split: 3720 for Charades-STA, 17031 for ActivityNet val_2")
    args = cli.parse_args()

    rows = json.loads(args.predictions.read_text(encoding="utf-8"))
    if len(rows) != args.expected or len({r["id"] for r in rows}) != args.expected:
        cli.error(f"Expected {args.expected} unique queries, found {len(rows)} rows")

    scores = []
    for r in rows:
        s, e = interval(r, "pred")
        lo, hi = interval(r, "gt")
        if not all(map(math.isfinite, (s, e, lo, hi))) or hi <= lo:
            raise ValueError(f"Invalid timestamp for {r['id']}")
        inter = max(0.0, min(e, hi) - max(s, lo))
        union = max(e, hi) - min(s, lo)
        scores.append(inter / union if e > s and union > 0 else 0.0)

    n = len(scores)
    print(json.dumps(dict(n=n, mIoU=round(100 * sum(scores) / n, 2), **{
        f"R@{t}": round(100 * sum(x >= t for x in scores) / n, 2) for t in (0.3, 0.5, 0.7)}), indent=2))


if __name__ == "__main__":
    main()
