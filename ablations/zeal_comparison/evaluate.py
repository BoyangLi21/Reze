"""Compare matched-frame predictions on Charades-STA."""
import argparse
import json
from pathlib import Path
import numpy as np


def iou(p,g):
    return max(0,min(p[1],g[1])-max(p[0],g[0])) / max(1e-12,max(p[1],g[1])-min(p[0],g[0]))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--annotations', type=Path, default=Path('data/charades/annotations/charades_test.json'))
    a=ap.parse_args()
    run=a.root/'runs/zeal_charades_full3720_v1'
    manifest=[json.loads(x) for x in (a.root/'manifests/charades_full3720.jsonl').read_text().splitlines()]
    rows=[json.loads(x) for x in (run/'predictions.jsonl').read_text().splitlines()]
    wanted={r['qid']:r for r in manifest}
    new={r['qid']:r for r in rows}
    assert len(new)==len(rows)==3720 and set(new)==set(wanted)
    gt={r['id']:r for r in json.loads(a.annotations.read_text())}
    base={}
    with (a.root/'runs/charades_full3720_v2/predictions.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['arm'] in ['R6','R3']:
                base[(r['qid'],r['arm'])]=r
    per=[]
    vals={k:[] for k in ['R6','R3','ZEAL-Q']}
    oracle=[]
    for r in manifest:
        q=r['qid'];g=gt[q]
        assert g['video']==r['vid'] and g['query']==r['query']
        target=[g['start_time'],g['end_time']]
        for arm in vals:
            p=new[q] if arm=='ZEAL-Q' else base[(q,arm)]
            span=[p['pred_start'],p['pred_end']]
            score=iou(span,target)
            vals[arm].append(score)
            per.append(dict(qid=q,vid=r['vid'],arm=arm,pred=span,gt=target,iou=score))
        oracle.append(max([iou(x,target) for x in new[q]['pre_nms_candidates']]+[0.]))
    metrics={arm:{'mIoU':float(np.mean(v))*100,**{f'R@{t}':float(np.mean(np.array(v)>=t))*100 for t in [.3,.5,.7]}}
             for arm,v in vals.items()}
    vids=sorted({r['vid'] for r in manifest})
    groups={v:[i for i,r in enumerate(manifest) if r['vid']==v] for v in vids}
    paired={}
    for arm in ['R6','R3']:
        delta=np.array(vals[arm])-np.array(vals['ZEAL-Q'])
        rng=np.random.default_rng(20261025)
        b=[delta[np.concatenate([groups[v] for v in rng.choice(vids,len(vids))])].mean()*100 for _ in range(4000)]
        paired[arm+' minus ZEAL-Q']=dict(delta_mIoU_points=float(delta.mean()*100),
            video_cluster_95ci=np.percentile(b,[2.5,97.5]).tolist(),improved=int((delta>0).sum()),
            degraded=int((delta<0).sum()),gain_iou_sum=float(delta[delta>0].sum()),loss_iou_sum=float(-delta[delta<0].sum()))
    report=dict(n_videos=len(vids),n_queries=len(manifest),metrics=metrics,paired=paired,
        failed_zeal_predictions=sum(x['status']!='ok' for x in rows),
        candidate_oracle_diagnostic={'mIoU':float(np.mean(oracle))*100,'R@0.5':float(np.mean(np.array(oracle)>=.5))*100},
        timing='No matched cold end-to-end ZEAL timing yet: incremental EVA times and reused O/S/E costs must not be summed as a speed claim.')
    (run/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    (run/'per_query_metrics.json').write_text(json.dumps(per,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
