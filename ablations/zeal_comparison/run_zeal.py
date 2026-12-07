"""Rank candidate intervals with the query-adapted ZEAL pipeline."""
import argparse
import ast
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def emit(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def load_functions(path, names, namespace):
    nodes = [x for x in ast.parse(path.read_text()).body if isinstance(x, ast.FunctionDef) and x.name in names]
    assert {x.name for x in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--video-dir', type=Path, default=Path('data/charades/videos'))
    p.add_argument('--weights', type=Path, required=True, help='EVA02-E-14-plus CLIP checkpoint')
    p.add_argument('--zeal-dir', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    progress = a.out / 'progress.json'
    emit(progress, dict(status='waiting_asset', done=0, total=0, started_epoch=start))
    d = {'destination': str(a.weights), 'sha256': sha(a.weights)}
    lock = (a.root / 'gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    sys.path.insert(0, str(a.root / 'envs/zeal_deps'))
    import numpy as np
    import cv2
    import torch
    import open_clip
    from PIL import Image
    rows = [json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    assert len({r['qid'] for r in rows}) == len(rows)
    assert all(not {'gt', 'start_time', 'end_time'} & r.keys() for r in rows)
    source = a.root / 'runs/charades_full3720_v2/predictions.jsonl'
    wanted = {r['qid']: r for r in rows}
    z = {}
    with source.open() as f:
        for line in f:
            r = json.loads(line)
            if r['arm'] == 'Z0' and r['qid'] in wanted:
                assert r['qid'] not in z
                z[r['qid']] = r
    assert set(z) == set(wanted)
    for qid, r in z.items():
        assert r['status'] == 'ok' and r['query'] == wanted[qid]['query']
    vendor = a.zeal_dir
    ns = dict(np=np, DictConfig=object, Dict=dict, logging=__import__('logging'))
    load_functions(vendor / 'helpers/eval.py', ['segment_iou'], ns)
    load_functions(vendor / 'helpers/softnms.py', ['softnms_1d'], ns)
    functions = ['_modified_minmax_norm', '_get_action_boundaries', '_get_interval_scores',
                 '_get_valid_intervals', '_merge_intervals', '_get_action_intervals']
    load_functions(vendor / 'stage5_gen_proposals.py', functions, ns)
    cfg = SimpleNamespace(stage5=SimpleNamespace(top_p=.35, mm_eps=.05, _lambda=.1,
        max_interval_len=.95, merge_thresh=.9, score_thresh=0., nms_thresh=.5,
        nms_sigma=1.3, nms_method='soft'))
    config = dict(name='ZEAL-Q / Qwen2.5-VL-7B / local-descriptor / matched-frame-grid',
        manifest_sha256=sha(a.manifest), vlm_results_sha256=sha(source), runner_sha256=sha(__file__),
        official_commit='60d2a3864efef12964b93989845d7a063f06e19e',
        source_sha256={str(x.relative_to(vendor)): sha(x) for x in
            [vendor/'stage5_gen_proposals.py', vendor/'helpers/softnms.py', vendor/'helpers/eval.py']},
        checkpoint=d['destination'], checkpoint_sha256=d['sha256'],
        stage5=vars(cfg.stage5), open_clip='2.31.0', image_precision='FP32 parameters / FP16 autocast / normalized FP16 cached image features',
        feature_cache='query-independent per video, as official implementation',
        timing_scope='incremental EVA and proposal times only; reused Z0 time includes O/S/E and is NOT a full ZEAL latency',
        preflight=a.preflight, boundary_score='exact restricted Yes/No probability',
        candidate_time='source timestamps at candidate start/end sample; no GT, no end-padding',
        class_filter='target query supplied; omit class-vocabulary top-k; preserve mean boundary score < 0.1 filter')
    cp = a.out / 'config.json'
    if cp.exists():
        assert json.loads(cp.read_text()) == config, 'Protocol changed: use a new output directory'
    else:
        emit(cp, config)
    path = a.out / 'predictions.jsonl'
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            assert r['qid'] not in done
            done[r['qid']] = r
    emit(progress, dict(status='loading_model', done=len(done), total=len(rows), started_epoch=start))
    model, _, preprocess = open_clip.create_model_and_transforms('EVA02-E-14-plus',
        pretrained=d['destination'], device='cuda', precision='fp32')
    tokenizer = open_clip.get_tokenizer('EVA02-E-14-plus')
    model.eval()
    cache = a.root / 'runs/zeal_eva_features_v1'
    cache.mkdir(exist_ok=True)
    frame_root = a.video_dir
    current_video, current_features, current_grid = None, None, None
    warmup = False
    active = {}
    def get_features(_cfg, _video, _dir, kind):
        return active[kind]
    ns['_load_clip_features'] = get_features
    native_softnms = ns['softnms_1d']
    def record_softnms(intervals, scores, **kwargs):
        active['pre_nms_intervals'] = intervals.copy()
        active['pre_nms_scores'] = scores.copy()
        out = native_softnms(intervals, scores, **kwargs)
        active['post_nms_intervals'] = out[0].copy()
        active['post_nms_scores'] = out[1].copy()
        return out
    ns['softnms_1d'] = record_softnms
    for r in rows:
        if r['qid'] in done:
            continue
        row_start = time.perf_counter()
        zr = z[r['qid']]
        rr = {k: [x for x in zr['predicate_readouts'] if x['predicate'] == k] for k in ['S','E']}
        grid = [{k: x[k] for k in ['frame_index','time_s','pixel_sha256','size']} for x in rr['S']]
        assert [x['frame_index'] for x in rr['S']] == [x['frame_index'] for x in rr['E']]
        grid_sha = hashlib.sha256(json.dumps(grid, sort_keys=True).encode()).hexdigest()
        frame_cost = 0.
        from_cache = False
        if current_video != r['vid']:
            cp = cache / (Path(r['vid']).stem + '.npz')
            if cp.exists():
                f = np.load(cp)
                assert str(f['grid_sha']) == grid_sha
                current_features = f['features']
                from_cache = True
            else:
                t = time.perf_counter()
                cap = cv2.VideoCapture(str(frame_root / r['vid']))
                assert cap.isOpened()
                all_features = []
                for i in range(0, len(grid), 8):
                    batch = []
                    for g in grid[i:i+8]:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, g['frame_index'])
                        ok, bgr = cap.read()
                        assert ok
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        assert hashlib.sha256(rgb.tobytes()).hexdigest() == g['pixel_sha256'], 'Pixel mismatch'
                        batch.append(preprocess(Image.fromarray(rgb)))
                    x = torch.stack(batch).cuda()
                    if not warmup:
                        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                            model.encode_image(x[:1])
                        torch.cuda.synchronize()
                        warmup = True
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                        f = model.encode_image(x)
                        f = f / f.norm(dim=-1, keepdim=True)
                    all_features.append(f.half().cpu().numpy())
                    del x, f
                cap.release()
                torch.cuda.synchronize()
                frame_cost = time.perf_counter() - t
                current_features = np.concatenate(all_features)
                assert np.isfinite(current_features).all()
                np.savez_compressed(cp, features=current_features, grid_sha=grid_sha, decode_encode_s=frame_cost)
            current_video, current_grid = r['vid'], grid_sha
        else:
            assert current_grid == grid_sha
            from_cache = True
        tokens = tokenizer([zr['descriptor']['description']]).cuda()
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            f = model.encode_text(tokens)
            f = f / f.norm(dim=-1, keepdim=True)
        text_features = f.cpu().numpy()
        torch.cuda.synchronize()
        text_cost = time.perf_counter() - t
        scores = np.array([[s['p_yes_exact'], e['p_yes_exact']] for s,e in zip(rr['S'],rr['E'])])
        assert scores.shape[0] == current_features.shape[0] and np.isfinite(scores).all()
        active.clear()
        active.update(img_feats=current_features, txt_feats=text_features)
        t = time.perf_counter()
        status, intervals, values = 'ok', np.empty((0,2), int), np.array([])
        if len(scores) <= 2 or scores.sum() == 0 or scores.mean() < .1:
            status = 'official_pre_filter_empty'
        elif np.any(np.ptp(scores, axis=0) == 0):
            # Official normalization yields NaN and the fallback [0,0]; this is not a legal VTG span.
            status = 'official_constant_boundary_curve_invalid'
        else:
            intervals, values = ns['_get_action_intervals'](cfg, r['vid'], '', scores, 0)
            if len(intervals) == 0:
                status = 'official_proposals_empty'
        times = np.array([g['time_s'] for g in grid])
        candidates = []
        for (s,e), score in zip(intervals, values):
            if int(s) < int(e) and math.isfinite(float(score)):
                candidates.append([float(times[int(s)]),float(times[int(e)]),float(score)])
        candidates.sort(key=lambda x: x[2], reverse=True)
        if not candidates and status == 'ok':
            status = 'official_proposals_no_valid_span'
        pred = candidates[0][:2] if candidates else [0.,0.]
        def candidate_list(name):
            return [[float(times[int(s)]),float(times[int(e)])] for s,e in active.get(name, []) if s < e]
        result = dict(**r, arm='ZEAL-Q', status=status, pred_start=pred[0], pred_end=pred[1],
            candidates=candidates, pre_nms_candidates=candidate_list('pre_nms_intervals'),
            post_nms_candidates=candidate_list('post_nms_intervals'),
            descriptor=zr['descriptor'], grid_sha256=grid_sha,
            actionness=np.dot(current_features, text_features[0]).astype(float).tolist(),
            raw_boundary_scores=scores.tolist(), eva_image_decode_encode_s=frame_cost,
            eva_text_s=text_cost, feature_cache_hit=from_cache, proposal_s=time.perf_counter()-t,
            incremental_total_s=time.perf_counter()-row_start,
            n_frames=len(grid), peak_allocated_bytes=torch.cuda.max_memory_allocated())
        with path.open('a') as f:
            f.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        done[r['qid']] = result
        elapsed = time.time() - start
        state = dict(status='running', done=len(done), total=len(rows), started_epoch=start,
            elapsed_s=elapsed, eta_s=elapsed/len(done)*(len(rows)-len(done)), last_qid=r['qid'])
        emit(progress, state)
        print(json.dumps(state), flush=True)
    assert set(done) == set(wanted)
    failures = [dict(qid=x['qid'],status=x['status']) for x in done.values() if x['status'] != 'ok']
    emit(a.out/'completion.json', dict(complete=True, n_queries=len(rows), failures=failures,
        valid_predictions=len(rows)-len(failures), elapsed_s=time.time()-start))
    emit(progress, dict(status='complete', done=len(done), total=len(rows), started_epoch=start,
        elapsed_s=time.time()-start, eta_s=0))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
