"""Score Charades clips and collect the boundary descriptions used by ZEAL."""
import argparse, ast, hashlib, json, math, os, sys, time, textwrap, traceback
from pathlib import Path
sys.dont_write_bytecode = True

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def emit(p, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(p)

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--root', type=Path, required=True)
    a.add_argument('--manifest', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--checkpoint', required=True)
    a.add_argument('--preflight', action='store_true')
    a.add_argument('--seed-results', type=Path, help='Optional predictions from a partial run')
    a.add_argument('--runner_source', type=Path, default=Path('reproduction/backbones/qwen.py'))
    a.add_argument('--video-dir', type=Path, default=Path('data/charades/videos'))
    a.add_argument('--zeal-source', type=Path, required=True, help='ZEAL stage1_gen_vlm_queries.py')
    args = a.parse_args()
    import numpy as np, cv2, torch, scipy, transformers, vllm
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d
    from scipy.interpolate import interp1d
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    rows = [json.loads(x) for x in args.manifest.read_text().splitlines() if x.strip()]
    assert rows and len({r['qid'] for r in rows}) == len(rows)
    assert not args.preflight and len(rows)==3720 and len({r['vid'] for r in rows})==1334
    assert all(r['dataset']=='charades' and not {'gt','start_time','end_time'} & r.keys() for r in rows)
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.runner_source
    ns = dict(np=np,cv2=cv2,Image=Image,math=math,os=os,gaussian_filter1d=gaussian_filter1d,interp1d=interp1d)
    keep={'segments_to_curve','maxsubarray_extract','extract_pyes'}
    nodes=[n for n in ast.parse(source.read_text()).body if
           (isinstance(n,ast.FunctionDef) and n.name in keep) or
           (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='P3_SYSTEM' for t in n.targets))]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
    zsrc=args.zeal_source
    zn={'textwrap':textwrap}
    nodes=[n for n in ast.parse(zsrc.read_text()).body if isinstance(n,ast.Assign) and
           any(isinstance(t,ast.Name) and t.id=='LLM_PROMPT' for t in n.targets)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(zsrc),'exec'),zn)
    config=dict(manifest_sha=digest(args.manifest),source_sha=digest(source),runner_sha=digest(__file__),
                descriptor_template_sha=digest(zsrc),checkpoint=args.checkpoint,arms=['R6','R3','Z0'],
                dtype='bfloat16',backend='vllm',vllm=vllm.__version__,torch=torch.__version__,python=sys.executable,
                transformers=transformers.__version__,clip_batch=8,max_model_len=8192,
                max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.85,
                enable_prefix_caching=False,mm_processor_cache_gb=0,
                pixels='native archive PIL frames; checkpoint image processor defaults',
                seed=20261025,preflight=args.preflight,
                timing='resident vLLM; each arm decodes independently; Z0 includes descriptor cost separately',
                scope='Z0 is predicate diagnostic, not full ZEAL-Q: EVA actionness/proposals not yet available')
    cp=args.out/'config.json'
    if cp.exists(): assert json.loads(cp.read_text())==config, 'Config changed: use a new output directory'
    else: emit(cp,config)
    done={}
    pred=args.out/'predictions.jsonl'
    if not pred.exists() and args.seed_results is not None:
        seed_config=json.loads((args.seed_results.parent/'config.json').read_text())
        for k,v in config.items():
            if k not in {'manifest_sha','runner_sha'}:assert seed_config[k]==v,('Seed protocol mismatch',k)
        seed=[json.loads(x) for x in args.seed_results.read_text().splitlines()]
        assert seed and len(seed)<=540 and len({(r['qid'],r['arm']) for r in seed})==len(seed)
        wanted={r['qid']:r for r in rows}
        for r in seed:
            assert r['qid'] in wanted and r['query']==wanted[r['qid']]['query'] and r['vid']==wanted[r['qid']]['vid']
        with pred.open('x') as f:
            for r in seed:f.write(json.dumps(r,ensure_ascii=False)+'\n')
            f.flush();os.fsync(f.fileno())
        emit(args.out/'seed_provenance.json',{'path':str(args.seed_results),'sha256':digest(args.seed_results),
                                           'config_sha256':digest(args.seed_results.parent/'config.json'),'rows':len(seed)})
    if pred.exists():
        for line in pred.read_text().splitlines():
            r=json.loads(line);k=(r['qid'],r['arm']);assert k not in done;done[k]=r
    for r in rows:
        assert (args.video_dir/r['vid']).is_file(),r['vid']
    proc=AutoProcessor.from_pretrained(args.checkpoint,local_files_only=True)
    tok=proc.tokenizer
    ids={s:tok.encode(s,add_special_tokens=False) for s in ['Yes','No']}
    assert all(len(v)==1 for v in ids.values())
    yes,no=ids['Yes'][0],ids['No'][0]
    emit(args.out/'progress.json',{'status':'loading_model','done':len(done),'total':len(rows)*3})
    load_start=time.perf_counter()
    llm=LLM(model=args.checkpoint,dtype='bfloat16',max_model_len=8192,
            gpu_memory_utilization=.85,limit_mm_per_prompt={'image':8,'video':0},
            enable_prefix_caching=False,mm_processor_cache_gb=0,max_num_seqs=16,
            max_num_batched_tokens=8192,max_logprobs=-1,seed=20261025)
    sp=SamplingParams(max_tokens=1,temperature=0,logprobs=20)
    full=SamplingParams(max_tokens=1,temperature=0,logprobs=-1)
    def score(jobs, exact):
        results=[];model_s=0.;extra_s=0.
        for i in range(0,len(jobs),8):
            t=time.perf_counter();out=llm.generate(jobs[i:i+8],sp,use_tqdm=False);model_s+=time.perf_counter()-t
            for j,o in enumerate(out):
                lp=o.outputs[0].logprobs[0]
                legacy=ns['extract_pyes'](lp,yes,no)
                top20={str(k):{'logprob':float(v.logprob),'rank':v.rank} for k,v in lp.items()}
                missing=yes not in lp or no not in lp
                if exact and missing:
                    t=time.perf_counter();oo=llm.generate([jobs[i+j]],full,use_tqdm=False)[0]
                    extra_s+=time.perf_counter()-t;lp=oo.outputs[0].logprobs[0]
                py=None if yes not in lp or no not in lp else 1/(1+math.exp(max(-700,min(700,lp[no].logprob-lp[yes].logprob))))
                results.append({'score_archival':legacy,'p_yes_exact':py,'yes_logprob':float(lp[yes].logprob) if yes in lp else None,
                                'no_logprob':float(lp[no].logprob) if no in lp else None,'top20_missing':missing,
                                'top20':top20,'output':o.outputs[0].text,'input_tokens':len(o.prompt_token_ids),
                                'visual_tokens':sum(x==proc.tokenizer.convert_tokens_to_ids('<|image_pad|>') for x in o.prompt_token_ids)})
        return results,model_s,extra_s
    def frames_for(r):
        vp=args.video_dir/r['vid']
        cap=cv2.VideoCapture(str(vp));assert cap.isOpened()
        fps=cap.get(cv2.CAP_PROP_FPS);actual=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps
        # The archive scans the annotation duration; a longer container is valid.
        dur=float(r['duration']);assert actual+.1>=dur,(r['qid'],actual,dur)
        segs=[];frames=[];grids=[];s=0.
        while s<dur:
            e=min(s+3,dur)
            if e-s>.3:
                ts=np.linspace(s,e,max(1,int((e-s)*2)),endpoint=False)
                ff=[];gg=[]
                for t in ts:
                    ix=int(t*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,ix);ok,bgr=cap.read();assert ok,(vp,ix)
                    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);im=Image.fromarray(rgb);ff.append(im)
                    gg.append(dict(frame_index=ix,time_s=ix/fps,requested_time_s=float(t),size=list(im.size),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
                frames.append(ff);grids.append(gg);segs.append([s,e])
            s+=3
        cap.release();return frames,grids,segs
    def template(messages):return proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    def reze_jobs(r,frames,arm):
        jobs=[]
        for ff in frames:
            ff=ff if arm=='R6' else ff[::2]
            txt=f"Action: {r['query']}\nIs this action CLEARLY occurring in these {len(ff)} frames? Answer:"
            p=template([{'role':'system','content':ns['P3_SYSTEM']},{'role':'user','content':[{'type':'image'} for _ in ff]+[{'type':'text','text':txt}]}])
            jobs.append({'prompt':p,'multi_modal_data':{'image':ff}})
        return jobs
    warm,_,_=frames_for(rows[0]);wj=reze_jobs(rows[0],warm,'R6')[:8]
    score(wj,False);score(reze_jobs(rows[0],warm,'R3')[:8],False)
    single=warm[0][0]
    wp=template([{'role':'user','content':[{'type':'image'},{'type':'text','text':'Is a person visible? Only answer yes or no.'}]}])
    score([{'prompt':wp,'multi_modal_data':{'image':[single]}}],True)
    if args.preflight:
        one=llm.generate(wj[:1],sp,use_tqdm=False)[0].outputs[0].logprobs[0]
        many=llm.generate(wj[:1],SamplingParams(max_tokens=128,temperature=0,logprobs=20),use_tqdm=False)[0].outputs[0].logprobs[0]
        differences={str(k):abs(one[k].logprob-many[k].logprob) for k in set(one)&set(many)}
        assert max(differences.values())<1e-4, differences
        emit(args.out/'first_token_parity.json',{'max_tokens_1_vs_128_max_logprob_delta':max(differences.values())})
    llm.generate([template([{'role':'user','content':'Answer only: OK'}])],SamplingParams(max_tokens=2,temperature=0),use_tqdm=False)
    emit(args.out/'runtime.json',{'load_and_warmup_s':time.perf_counter()-load_start,'gpu':torch.cuda.get_device_name(0),
         'yes_no_ids':[yes,no],'processor':proc.image_processor.to_dict()})
    print('MODEL_READY: begin measured queries',flush=True)
    for ri,r in enumerate(rows):
        arms=['R6','R3','Z0'];arms=arms[ri%3:]+arms[:ri%3]
        for arm in arms:
            if (r['qid'],arm) in done:continue
            started=time.perf_counter();ff,grid,segs=frames_for(r);decode_s=time.perf_counter()-started
            base={**r,'arm':arm,'segs':segs,'frame_grid':grid,'decode_s':decode_s}
            if arm in ('R6','R3'):
                jobs=reze_jobs(r,ff,arm);sc,ms,extra=score(jobs,False)
                vals=[x['score_archival'] for x in sc];curve=ns['segments_to_curve'](vals,segs,r['duration'])
                s,e=ns['maxsubarray_extract'](curve,r['duration'])
                base.update(scores=vals,readouts=sc,pred_start=s,pred_end=e,
                            prompt_texts=[j['prompt'] for j in jobs],model_s=ms,exact_readout_extra_s=extra)
            else:
                dp=zn['LLM_PROMPT']['SEQ'];q=r['query']
                prompt=template([{'role':'system','content':dp['system']},{'role':'user','content':dp['user'].replace('<action>',q)}])
                t=time.perf_counter();do=llm.generate([prompt],SamplingParams(max_tokens=256,temperature=0),use_tqdm=False)[0]
                desc_s=time.perf_counter()-t;raw=do.outputs[0].text
                try:
                    ob=json.loads(raw);assert set(ob)=={q};d=ob[q]
                    assert set(d)=={'start','end','description'} and all(isinstance(x,str) and x.strip() for x in d.values())
                except Exception:
                    base.update(status='descriptor_format_failure',descriptor_raw=raw,descriptor_s=desc_s,total_s=time.perf_counter()-started)
                    with pred.open('a') as f:f.write(json.dumps(base)+'\n');f.flush();os.fsync(f.fileno())
                    done[(r['qid'],arm)]=base
                    print(json.dumps({'qid':r['qid'],'arm':arm,'status':base['status']}),flush=True)
                    continue
                subs={'O':f'Is the action described by "{q}" actually occurring in this frame?','S':d['start'],'E':d['end']}
                jobs=[];order=[]
                for si,fs in enumerate(ff):
                    for fi in range(0,len(fs),2):
                        for name,sub in subs.items():
                            text=textwrap.dedent(f'\n            This is a frame from a video of {q}.\n            {sub} Only answer yes or no.\n          ')
                            p=template([{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}])
                            jobs.append({'prompt':p,'multi_modal_data':{'image':[fs[fi]]}});order.append({'predicate':name,**grid[si][fi]})
                sc,ms,extra=score(jobs,True)
                base.update(status='ok',descriptor=d,descriptor_raw=raw,descriptor_s=desc_s,descriptor_prompt=prompt,
                            predicate_readouts=[{**a,**b} for a,b in zip(order,sc)],
                            prompt_templates=subs,model_s=ms,exact_readout_extra_s=extra)
            base.update(total_s=time.perf_counter()-started)
            with pred.open('a') as f:f.write(json.dumps(base,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            done[(r['qid'],arm)]=base
            progress={'status':'running','done':len(done),'total':len(rows)*3,'last_qid':r['qid'],'last_arm':arm,
                      'last_seconds':base['total_s'],'updated_at':time.strftime('%Y-%m-%d %H:%M:%S')}
            emit(args.out/'progress.json',progress);print(json.dumps(progress),flush=True)
    failed=[{'qid':r['qid'],'status':r.get('status')} for r in done.values() if r.get('status')=='descriptor_format_failure']
    emit(args.out/'completion.json',{'complete':True,'n_queries':len(rows),'n_arms':len(done),'descriptor_failures':failed})
    emit(args.out/'progress.json',{'status':'complete','done':len(done),'total':len(rows)*3,'descriptor_failures':len(failed)})

if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();raise
