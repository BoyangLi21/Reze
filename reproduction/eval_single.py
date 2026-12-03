"""Report single-interval metrics from the labelled outputs of the batch runners."""
import argparse
import json
import math
from pathlib import Path


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("predictions",type=Path)
    cli.add_argument("--expected",type=int,required=True,help="Number of queries in the intended split")
    a=cli.parse_args()
    rows=json.loads(a.predictions.read_text(encoding="utf-8"))
    if not rows or len(rows)!=a.expected or len({r["id"] for r in rows})!=a.expected:
        cli.error("Incomplete split or duplicate query IDs")
    scores=[]
    for r in rows:
        s,e,l,h=map(float,(r["pred_start"],r["pred_end"],r["gt_start"],r["gt_end"]))
        if not all(map(math.isfinite,(s,e,l,h))) or h<=l:
            raise ValueError(f"Invalid timestamp for {r['id']}")
        inter=max(0.0,min(e,h)-max(s,l))
        scores.append(inter/(max(e,h)-min(s,l)))
    n=len(scores)
    print(json.dumps(dict(n=n,mIoU=100*sum(scores)/n,**{
        f"R@{t}":100*sum(x>=t for x in scores)/n for t in (.3,.5,.7)}),indent=2))


if __name__=="__main__":
    main()
