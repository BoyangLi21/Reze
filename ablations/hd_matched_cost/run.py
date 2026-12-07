"""Compare timestamp prediction, continuous ratings and clip verification on QVHighlights."""
import argparse, ast, fcntl, hashlib, json, math, os, re, sys, time, traceback, types
from pathlib import Path
from grade_prompt import grade_prompt, parse_grade_positions


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def emit(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--resume-from',type=Path)
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--video-dir', default='data/qvhighlights/videos')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    started=time.time()
    emit(a.out/'progress.json',dict(status='waiting_gpu',done=0,total=0,started_epoch=started))
    lock=(a.root/'gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    import numpy as np, cv2, torch, vllm, transformers
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d
    from scipy.interpolate import interp1d
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from qwen_vl_utils import process_vision_info
    import qwen_vl_utils.vision_process as vision
    rows=[json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    assert rows and len({r['qid'] for r in rows})==len(rows)
    assert all(r['dataset']=='qvh' and not {'gt','relevant_windows','saliency_scores'} & r.keys() for r in rows)
    audit_path=a.root/'audit/qvh_duration_audit_20261026.json'
    audit=json.loads(audit_path.read_text())
    assert audit['manifest_sha256']==sha(a.root/'manifests/qvh_full1542.jsonl')
    assets={r['vid']:r for r in audit['rows']}
    assert {r['vid'] for r in rows}<=assets.keys()
    for r in rows:
        asset=assets[r['vid']]
        assert r['duration'] in asset['annotation_durations']
        assert asset['physical_duration']>0 and max(abs(x) for x in asset['annotation_delta'])<2
        if not asset['strict_v3_pass']:
            video=[s for s in asset['ffprobe']['streams'] if s['codec_type']=='video'][0]
            assert abs(float(video['duration'])-asset['physical_duration'])<.001
            assert abs(float(video['start_time']))<.001 and asset['last_frame_readable']
    if a.preflight:assert len({r['vid'] for r in rows})==2
    common=dict(np=np,cv2=cv2,Image=Image,math=math,os=os,re=re,gaussian_filter1d=gaussian_filter1d,
        interp1d=interp1d,MAX_WINDOWS=10,MIN_WIN_SEC=2.,SAMPLE_FPS=2.,SALIENCY_CLIP_LEN=2.)
    keep=[{'get_video_duration','resolve_video','extract_segment_frames','segments_to_curve','curve_to_saliency',
        'windows_to_saliency','build_direct_prompt','build_reze_prompt','apply_template','parse_direct_response',
        'build_user_reze','extract_pyes'}, {'segments_to_curve','_otsu_threshold','_runs_pos','otsu_windows'}]
    modules=[]
    source_paths=[a.root/'references/eval_hd.py',a.root/'references/stage1_sigma_eval.py']
    for path,names in zip(source_paths,keep):
        ns=types.SimpleNamespace(**common)
        body=[n for n in ast.parse(path.read_text()).body if
              (isinstance(n,ast.FunctionDef) and n.name in names) or
              (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SYSTEM_REZE' for t in n.targets))]
        exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),ns.__dict__)
        modules.append(ns)
    H,S=modules
    arms=['R6','R3','D2','DG','D3']
    config=dict(manifest_sha256=sha(a.manifest),runner_sha256=sha(__file__),checkpoint=a.checkpoint,
        source_sha256={p.name:sha(p) for p in source_paths},dtype='bfloat16',backend='vllm',
        vllm=vllm.__version__,transformers=transformers.__version__,torch=torch.__version__,
        arms=arms,preflight=a.preflight,clip_batch=8,max_model_len=65536,max_num_seqs=8,
        max_num_batched_tokens=8192,gpu_memory_utilization=.60,enable_prefix_caching=False,mm_processor_cache_gb=0,
        D3='3fps, total-pixel ceiling multiplied by 1.5 to avoid lowering per-frame resolution relative to D2',
        DG='same grade prompt, fixed-length JSON schema of digits 0..4; processed logprobs, then normalized within all five allowed rating tokens; no penalties or temperature scaling',
        logprobs_mode='processed_logprobs',
        score='archival top20 Yes/No, exact probability logged when both tokens returned',
        timing='each arm independently decodes video; no cross-arm cache; model excludes load, includes generation/readout transport',
        total_pixels_default=float(vision.MODEL_SEQ_LEN*28*28*.9))
    config.update(duration_audit_sha256=sha(audit_path),
        duration_policy='Preserve v3 physical frame-count/fps timeline, original media and benchmark labels. Validate each file against complete asset audit; store physical and annotation durations. Original evaluator aligns 2-second saliency grid by index, without rescaling timestamps.',
        resumed_from=str(a.resume_from) if a.resume_from else None)
    if a.resume_from:
        old=json.loads((a.resume_from/'config.json').read_text())
        assert old['runner_sha256']=='a3650a27b09c2a2c4cd2025bfd952715fa56051edc2e64ec81bec923024abe01'
        assert all(config[k]==v for k,v in old.items() if k!='runner_sha256'),'Inference protocol must remain identical'
    cp=a.out/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config,'Protocol changed; use new output directory'
    else:emit(cp,config)
    done={};pred=a.out/'predictions.jsonl'
    if a.resume_from and not pred.exists():
        source=a.resume_from/'predictions.jsonl';content=source.read_bytes()
        inherited=[json.loads(s) for s in content.decode().splitlines() if s.strip()]
        expected={(r['qid'],arm) for r in rows for arm in arms}
        assert len({(r['qid'],r['arm']) for r in inherited})==len(inherited)
        assert all((r['qid'],r['arm']) in expected for r in inherited)
        pred.write_bytes(content)
        emit(a.out/'resume_provenance.json',dict(source=str(source),sha256=sha(source),records=len(inherited),
            source_runner_sha256=old['runner_sha256'],reason='Only asset validation corrected; inference, prompts, sampling, scores, timestamps and evaluator unchanged'))
    if pred.exists():
        for line in pred.read_text().splitlines():
            r=json.loads(line);key=(r['qid'],r['arm']);assert key not in done;done[key]=r
    emit(a.out/'progress.json',dict(status='loading_model',done=len(done),total=len(rows)*len(arms),started_epoch=started))
    proc=AutoProcessor.from_pretrained(a.checkpoint,local_files_only=True)
    tok=proc.tokenizer
    def one(s):
        x=tok.encode(s,add_special_tokens=False);assert len(x)==1;(x[0]);return x[0]
    yes,no=one('Yes'),one('No');labels=[one(str(i)) for i in range(5)]
    visual_ids={tok.convert_tokens_to_ids('<|image_pad|>'),tok.convert_tokens_to_ids('<|video_pad|>')}
    llm=LLM(model=a.checkpoint,dtype='bfloat16',max_model_len=65536,gpu_memory_utilization=.60,
        max_num_seqs=8,max_num_batched_tokens=8192,limit_mm_per_prompt={'image':8,'video':{'count':1,'num_frames':450}},
        enable_prefix_caching=False,mm_processor_cache_gb=0,skip_mm_profiling=True,max_logprobs=100,logprobs_mode='processed_logprobs',seed=20261025)
    sp=SamplingParams(max_tokens=1,temperature=0,logprobs=20)
    # Shape-independent warm-up is excluded; first real shape costs remain visible.
    llm.generate(['Answer only OK'],SamplingParams(max_tokens=1,temperature=0),use_tqdm=False)
    start_run=time.time();initial_done=len(done)
    for ix,r in enumerate(rows):
        for arm in arms[ix%len(arms):]+arms[:ix%len(arms)]:
            if (r['qid'],arm) in done:continue
            t0=time.perf_counter();vp=H.resolve_video(a.video_dir,r['vid']);assert vp
            dur=H.get_video_duration(vp);asset=assets[r['vid']]
            assert abs(dur-asset['physical_duration'])<1e-6 and Path(vp).stat().st_size==asset['size'],'Audited video changed'
            row={**r,'arm':arm,'annotation_duration':r['duration'],'physical_duration':dur,
                'annotation_saliency_bins':math.ceil(r['duration']/2),'physical_saliency_bins':math.ceil(dur/2)}
            model_s=0.;decode_s=0.;extra_s=0.;input_tokens=0;visual_tokens=0;frames_n=0
            if arm in ['R6','R3']:
                jobs=[];segs=[];frame_hash=hashlib.sha256()
                for i in range(max(1,math.ceil(dur/3))):
                    s,e=3*i,min(3*(i+1),dur);ff=H.extract_segment_frames(vp,s,e,2.)
                    assert ff
                    if arm=='R3':ff=ff[::2]
                    for f in ff:frame_hash.update(np.asarray(f).tobytes())
                    frames_n+=len(ff);segs.append([s,e])
                    jobs.append(dict(prompt=H.build_reze_prompt(proc,r['query'],len(ff),False),multi_modal_data={'image':ff}))
                decode_s=time.perf_counter()-t0;scores=[];native=[]
                for i in range(0,len(jobs),8):
                    t=time.perf_counter();outputs=llm.generate(jobs[i:i+8],sp,use_tqdm=False);model_s+=time.perf_counter()-t
                    for out in outputs:
                        lp=out.outputs[0].logprobs[0];scores.append(H.extract_pyes(lp,yes,no))
                        native.append({str(k):float(lp[k].logprob) for k in [yes,no] if k in lp})
                        input_tokens+=len(out.prompt_token_ids);visual_tokens+=sum(x in visual_ids for x in out.prompt_token_ids)
                curve=H.segments_to_curve(scores,segs,dur);mc=S.segments_to_curve(scores,segs,dur,1.)
                row.update(seg_scores=scores,segs=segs,pred_relevant_windows=S.otsu_windows(mc,1.,dur,3.),
                    pred_saliency_scores=H.curve_to_saliency(curve,dur),yes_no_logprobs=native,
                    pixels_sha256=frame_hash.hexdigest(),duration=dur)
            else:
                fps=3. if arm=='D3' else 2.;n=int(math.ceil(dur/2.))
                text=grade_prompt(r['query'],n) if arm=='DG' else H.build_direct_prompt(r['query'],dur)
                video=dict(type='video',video=str(Path(vp).resolve()),fps=fps)
                if arm=='D3':video['total_pixels']=config['total_pixels_default']*1.5
                msgs=[{'role':'user','content':[video,{'type':'text','text':text}]}]
                _,vin,vkw=process_vision_info(msgs,return_video_kwargs=True,return_video_metadata=True,image_patch_size=14)
                v=vin[0];tensor=v[0] if isinstance(v,tuple) else v
                frames_n=int(tensor.shape[0]);shape=list(tensor.shape)
                prompt=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
                request=dict(prompt=prompt,multi_modal_data={'video':v},mm_processor_kwargs=vkw)
                decode_s=time.perf_counter()-t0
                structured=StructuredOutputsParams(json={'type':'array','items':{'type':'integer','enum':[0,1,2,3,4]},'minItems':n,'maxItems':n},whitespace_pattern=' ?') if arm=='DG' else None
                params=SamplingParams(max_tokens=512 if arm=='DG' else 128,temperature=0,logprobs=100 if arm=='DG' else None,structured_outputs=structured)
                t=time.perf_counter();out=llm.generate([request],params,use_tqdm=False)[0];model_s=time.perf_counter()-t
                obj=out.outputs[0];raw=obj.text.strip();ids=list(obj.token_ids)
                input_tokens=len(out.prompt_token_ids);visual_tokens=sum(x in visual_ids for x in out.prompt_token_ids)
                row.update(direct_raw=raw,generated_token_ids=ids,prompt_text=prompt,video_shape=shape,
                    video_kwargs=vkw,finish_reason=obj.finish_reason,returned_output_tokens=len(ids))
                if arm=='DG':
                    positions=parse_grade_positions(raw,ids,labels,n)
                    if positions is not None:
                        # The schema permits all five digits at every rating position.
                        # Masking other tokens changes only the shared normalizer:
                        # softmax over these five logprobs equals native five-logit softmax.
                        assert all(k in obj.logprobs[j] and math.isfinite(obj.logprobs[j][k].logprob) for j in positions for k in labels),'Five native rating alternatives must all remain legal and finite'
                    sal=[];logs=[]
                    if positions is not None:
                        for j in positions:
                            x=np.array([obj.logprobs[j][k].logprob for k in labels]);prob=np.exp(x-x.max());prob/=prob.sum()
                            sal.append(float(np.dot(prob,np.arange(5))/4));logs.append(x.tolist())
                    row.update(grade_format_valid=positions is not None,grade_token_positions=positions,
                        grade_logprobs=logs,pred_saliency_scores=sal if positions is not None else [0.]*n,
                        pred_relevant_windows=[],MR_applicable=False)
                else:
                    wins=H.parse_direct_response(raw,dur);valid=bool(wins)
                    if not wins:wins=[[0.,round(dur,2),0.]]
                    row.update(parse_valid=valid,pred_relevant_windows=wins,pred_saliency_scores=H.windows_to_saliency(wins,dur))
                del vin,v,tensor,request,out,obj
            row.update(cost=dict(total_s=time.perf_counter()-t0,decode_s=decode_s,model_s=model_s,exact_logprob_replay_s=extra_s),
                work=dict(frames=frames_n,input_tokens=input_tokens,visual_tokens=visual_tokens))
            with pred.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            done[(r['qid'],arm)]=row
            elapsed=time.time()-start_run;new_done=len(done)-initial_done
            state=dict(status='running',done=len(done),total=len(rows)*len(arms),started_epoch=started,
                elapsed_s=time.time()-started,eta_s=elapsed/new_done*(len(rows)*len(arms)-len(done)),last_qid=r['qid'],last_arm=arm)
            emit(a.out/'progress.json',state);print(json.dumps(state),flush=True)
    assert set(done)=={(r['qid'],arm) for r in rows for arm in arms}
    checks={'DG_valid':all(done[(r['qid'],'DG')]['grade_format_valid'] for r in rows),
            'Direct_valid':all(done[(r['qid'],arm)]['parse_valid'] for r in rows for arm in ['D2','D3']),
            'D3_more_visual_tokens':all(done[(r['qid'],'D3')]['work']['visual_tokens']>done[(r['qid'],'D2')]['work']['visual_tokens'] for r in rows)}
    emit(a.out/'completion.json',dict(complete=True,n_queries=len(rows),n_records=len(done),technical_checks=checks))
    emit(a.out/'progress.json',dict(status='complete',done=len(done),total=len(done),started_epoch=started,elapsed_s=time.time()-started,eta_s=0))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        if '--out' in sys.argv:
            p=Path(sys.argv[sys.argv.index('--out')+1])/'progress.json'
            if p.exists():
                state=json.loads(p.read_text());state.update(status='failed',error=str(ex),failed_epoch=time.time());emit(p,state)
        traceback.print_exc();raise
