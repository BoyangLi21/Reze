"""Evaluate the paired predictions against the QVHighlights test labels."""
import argparse,csv,hashlib,json,re,sys
from pathlib import Path
import numpy as np

def load(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_id(vid):return re.sub(r'_(?:\d+(?:\.\d+)?)_(?:\d+(?:\.\d+)?)$','',vid)
def iou(a,b):
    inter=max(0.,min(a[1],b[1])-max(a[0],b[0]));union=a[1]-a[0]+b[1]-b[0]-inter
    return inter/union if union>0 else 0.
def cluster_ci(values,clusters):
    unique=sorted(set(clusters));index={v:i for i,v in enumerate(unique)}
    sums=np.zeros(len(unique));counts=np.zeros(len(unique))
    for v,c in zip(values,clusters):sums[index[c]]+=v;counts[index[c]]+=1
    rng=np.random.default_rng(20261024);boot=[]
    for _ in range(4000):
        ix=rng.integers(0,len(unique),len(unique));boot.append(100*sums[ix].sum()/counts[ix].sum())
    return dict(mean_pp=100*float(np.mean(values)),source_video_CI95_pp=np.percentile(boot,[2.5,97.5]).tolist(),n_source_videos=len(unique),reps=4000,seed=20261024)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--annotations',type=Path,default=Path('data/qvhighlights/annotations/highlight_test_with_gt.jsonl'));a=ap.parse_args()
    refs=a.root/'references';sys.path.insert(0,str(a.root/'envs/eval_deps'));sys.path.insert(0,str(refs))
    import qvh_eval_local as Q
    from standalone_eval.eval import mk_gt_scores,compute_ap_from_tuple
    manifest=a.root/'manifests/qvh_full1542.jsonl';ids=[r['qid'] for r in load(manifest)]
    gt_path=a.annotations;gt={r['qid']:r for r in load(gt_path)}
    assert len(ids)==1542 and len(set(ids))==1542 and set(ids)==set(gt)
    allrows=load(a.run/'predictions.jsonl');arms=['R6','R3','D2','DG','D3']
    assert len(allrows)==len(ids)*len(arms)
    assert len({(r['qid'],r['arm']) for r in allrows})==len(allrows)
    clusters=[source_id(gt[q]['vid']) for q in ids];summary={};vectors={};per=[]
    for arm in arms:
        pred={r['qid']:r for r in allrows if r['arm']==arm};assert set(pred)==set(ids)
        vec={k:[] for k in ['MR_mAP','MR_mIoU','R1@0.5','R1@0.7','HD_mAP','HIT1']}
        badgrade=badtime=mismatch=0
        for q in ids:
            g,r=gt[q],pred[q];assert r['query']==g['query'] and r['vid']==g['vid']
            y=(mk_gt_scores(g)>=4).astype(float);p=np.asarray(r['pred_saliency_scores'],float);assert np.isfinite(p).all()
            mismatch+=len(p)!=len(y);pp=np.zeros(len(y));pp[:min(len(p),len(y))]=p[:len(y)]
            hd=float(np.mean([compute_ap_from_tuple((0,w,y[:,w],pp))[2] for w in range(3)]));hit=float(y[np.argmax(pp)].max())
            mr=tiou=None
            if r.get('MR_applicable') is not False:
                windows=r['pred_relevant_windows'];assert all(len(w)==3 and np.isfinite(w).all() for w in windows)
                mr=float(Q.ap_detection(g['relevant_windows'][:10],windows[:10],Q.TIOU).mean())
                tiou=max([iou(windows[0],w) for w in g['relevant_windows']],default=0.) if windows else 0.
                for k,v in [('MR_mAP',mr),('MR_mIoU',tiou),('R1@0.5',float(tiou>=.5)),('R1@0.7',float(tiou>=.7))]:vec[k].append(v)
            vec['HD_mAP'].append(hd);vec['HIT1'].append(hit)
            badgrade+=r.get('grade_format_valid',True) is False;badtime+=r.get('parse_valid',True) is False
            per.append(dict(arm=arm,qid=q,vid=g['vid'],source_video=source_id(g['vid']),MR_mAP=mr,top1_IoU=tiou,HD_mAP=hd,HIT1=hit,total_s=r['cost']['total_s']))
        summary[arm]=dict(n=len(ids),**{k:100*float(np.mean(v)) if v else None for k,v in vec.items()},
            invalid_grades=badgrade,invalid_timestamp_outputs=badtime,saliency_length_mismatch=mismatch,
            mean_cost_s={k:float(np.mean([r['cost'][k] for r in pred.values()])) for k in next(iter(pred.values()))['cost']},
            mean_work={k:float(np.mean([r['work'][k] for r in pred.values()])) for k in next(iter(pred.values()))['work']})
        vectors[arm]=vec
    contrasts={}
    for x,y,m in [('R6','D2','MR_mAP'),('R6','D3','MR_mAP'),('R3','D2','MR_mAP'),('R3','D3','MR_mAP'),('R6','DG','HD_mAP'),('R6','D2','HD_mAP'),('R6','R3','MR_mAP')]:
        contrasts[f'{x}-{y}:{m}']=cluster_ci(np.array(vectors[x][m])-vectors[y][m],clusters)
    result=dict(status='new post-submission full QVHighlights test, paired frozen protocol',metrics=summary,contrasts=contrasts,
        source_hashes={str(p):digest(p) for p in [manifest,gt_path,a.run/'config.json',a.run/'predictions.jsonl',refs/'qvh_eval_local.py',refs/'standalone_eval/eval.py',refs/'standalone_eval/utils.py']},
        notes=['1542 queries retained; no dropping format failures.','HD uses Very Good threshold >=4, submitted evaluator.','Bootstrap resamples source videos, retains all their crop/query rows; descriptive 95% intervals.',
        'Each arm independently decodes/encodes inputs; operating-system file cache not flushed. Shape warm-up cost remains in first observations.',
        'DG only supports HD; exact-five-label logprob replay cost included when required.','D3 is higher measured visual-token budget, not assumed equal-time budget. Compare wall time before any matched-cost claim.'])
    (a.run/'paired_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    with (a.run/'paired_queries.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
