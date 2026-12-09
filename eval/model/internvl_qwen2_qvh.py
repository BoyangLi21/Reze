"""Run Qwen2-VL or InternVL3 on QVHighlights."""

import os
import json
import math
import argparse
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoProcessor, AutoTokenizer

from eval.readouts import decode
from eval.model.qwen_qvh import (SEG_LEN, SAMPLE_FPS, SALIENCY_CLIP_LEN, SYSTEM_REZE,
    build_user_reze, build_direct_prompt, parse_direct_response, apply_template, extract_pyes,
    segments_to_curve, maxsubarray_extract, curve_to_saliency, windows_to_saliency,
    get_video_duration, extract_segment_frames, resolve_video, load_qvh, load_done_qids)

MODELS2 = {
    "qwen2vl":   {"model_id": "Qwen/Qwen2-VL-7B-Instruct",   "style": "qwen",
                  "has_thinking": False},
    "qwen25vl":  {"model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "style": "qwen",
                  "has_thinking": False},
    "qwen3vl":   {"model_id": "Qwen/Qwen3-VL-8B-Instruct",   "style": "qwen",
                  "has_thinking": True},
    "internvl3": {"model_id": "OpenGVLab/InternVL3-8B",      "style": "internvl",
                  "has_thinking": False},
}

PROMPT_VARIANTS = {
    "strict": None,
    "neutral": (
        "You are a video content verifier. Answer Yes or No.",
        lambda query, n_frames: (f"Description: {query}\nIs this content present in "
                                 f"these {n_frames} frames? Answer:"),
    ),
    "short": (
        "Answer Yes or No.",
        lambda query, n_frames: f"Does the video show: {query}? Answer:",
    ),
    "paraphrase": (
        "Act as a careful checker. Say 'No' unless the described action is plainly "
        "visible; otherwise say 'Yes'. Reply with one word.",
        lambda query, n_frames: (f"Across these {n_frames} frames, is \"{query}\" "
                                 f"plainly shown? Answer:"),
    ),
}


def reze_prompt_qwen(processor, query, n_frames, has_thinking):
    content = [{"type": "image"} for _ in range(n_frames)]
    content.append({"type": "text", "text": build_user_reze(query, n_frames)})
    messages = [{"role": "system", "content": SYSTEM_REZE},
                {"role": "user", "content": content}]
    return apply_template(processor, messages, has_thinking)


def reze_prompt_internvl(tok, query, n_frames):
    ph = "<image>\n" * n_frames
    messages = [{"role": "system", "content": SYSTEM_REZE},
                {"role": "user", "content": ph + build_user_reze(query, n_frames)}]
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)


def direct_prompt_internvl(tok, query, duration, n_frames):
    ph = "".join(f"Frame-{i+1}: <image>\n" for i in range(n_frames))
    messages = [{"role": "user",
                 "content": ph + build_direct_prompt(query, duration)}]
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)


def resize_448(frames):
    out = []
    for im in frames:
        w, h = im.size
        s = 448.0 / max(w, h)
        if s < 1.0:
            im = im.resize((max(1, int(w * s)), max(1, int(h * s))),
                           Image.BILINEAR)
        out.append(im)
    return out


def extract_uniform_frames(vpath, n):
    cap = cv2.VideoCapture(vpath)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if nf <= 0:
        cap.release()
        return []
    frames = []
    for ix in np.linspace(0, nf - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ix))
        ok, f = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def run_reze_dump(llm, tok_or_proc, style, has_thinking, by_video, args,
                  done, fout, yes_id, no_id):
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    pbar = tqdm(total=sum(len(v) for v in by_video.values()), desc="REZE")
    for vid, q_items in by_video.items():
        pending = [q for q in q_items if str(q["qid"]) not in done]
        if not pending:
            pbar.update(len(q_items))
            continue
        vpath = resolve_video(args.video_dir, vid)
        if vpath is None:
            pbar.update(len(q_items))
            continue
        duration = get_video_duration(vpath)
        if duration <= 0:
            pbar.update(len(q_items))
            continue

        segs, seg_frames = [], []
        n_segs = max(1, int(math.ceil(duration / SEG_LEN)))
        for k in range(n_segs):
            s = k * SEG_LEN
            e = min((k + 1) * SEG_LEN, duration)
            fr = extract_segment_frames(vpath, s, e, SAMPLE_FPS)
            if fr:
                if style == "internvl":
                    fr = resize_448(fr)
                segs.append((round(s, 2), round(e, 2)))
                seg_frames.append(fr)
        if not seg_frames:
            pbar.update(len(q_items))
            continue

        inputs, tri = [], []
        for q in pending:
            for si, frs in enumerate(seg_frames):
                if style == "qwen":
                    prompt = reze_prompt_qwen(tok_or_proc, q["query"],
                                              len(frs), has_thinking)
                else:
                    prompt = reze_prompt_internvl(tok_or_proc, q["query"],
                                                  len(frs))
                inputs.append({"prompt": prompt,
                               "multi_modal_data": {"image": frs}})
                tri.append((q["qid"], si))

        scores = []
        for i in range(0, len(inputs), args.reze_chunk):
            outs = llm.generate(inputs[i:i + args.reze_chunk],
                                sampling_params=sp, use_tqdm=False)
            for o in outs:
                lp = o.outputs[0].logprobs
                scores.append(extract_pyes(lp[0], yes_id, no_id) if lp else 0.0)

        per_qid = {}
        for (qid, si), sc in zip(tri, scores):
            per_qid.setdefault(qid, [0.0] * len(seg_frames))[si] = sc

        for q in pending:
            seg_scores = per_qid.get(q["qid"])
            if seg_scores is None:
                continue
            curve = segments_to_curve(seg_scores, segs, duration)
            windows = decode(segs, seg_scores, duration, "multiple")
            if not windows:
                ps, pe, sc = maxsubarray_extract(curve, duration)
                windows = [[round(ps, 2), round(pe, 2), round(sc, 4)]]
            fout.write(json.dumps({
                "qid": q["qid"], "query": q["query"], "vid": vid,
                "duration": round(duration, 3),
                "pred_relevant_windows": windows,
                "pred_saliency_scores": curve_to_saliency(curve, duration),
                "segs": segs,
                "seg_scores": [round(float(x), 6) for x in seg_scores],
            }, ensure_ascii=False) + "\n")
            done.add(str(q["qid"]))
        pbar.update(len(q_items))
    pbar.close()


def run_direct_internvl(llm, tok, by_video, args, done, fout):
    sp = SamplingParams(temperature=0.0, max_tokens=128)
    pbar = tqdm(total=sum(len(v) for v in by_video.values()), desc="IVL-Direct")
    for vid, q_items in by_video.items():
        pending = [q for q in q_items if str(q["qid"]) not in done]
        if not pending:
            pbar.update(len(q_items))
            continue
        vpath = resolve_video(args.video_dir, vid)
        if vpath is None:
            pbar.update(len(q_items))
            continue
        duration = get_video_duration(vpath)
        if duration <= 0:
            pbar.update(len(q_items))
            continue
        frames = resize_448(extract_uniform_frames(vpath, args.num_frames))
        if not frames:
            pbar.update(len(q_items))
            continue

        inputs = [{"prompt": direct_prompt_internvl(tok, q["query"], duration,
                                                    len(frames)),
                   "multi_modal_data": {"image": frames}} for q in pending]
        raws = []
        for i in range(0, len(inputs), args.batch_size):
            chunk = inputs[i:i + args.batch_size]
            try:
                outs = llm.generate(chunk, sampling_params=sp, use_tqdm=False)
                raws.extend(o.outputs[0].text.strip() for o in outs)
            except Exception as e:
                raws.extend([f"ERROR: {e}"] * len(chunk))

        for q, raw in zip(pending, raws):
            windows = parse_direct_response(raw, duration)
            if not windows:
                windows = [[0.0, round(duration, 2), 0.0]]
            fout.write(json.dumps({
                "qid": q["qid"], "query": q["query"], "vid": vid,
                "pred_relevant_windows": windows,
                "pred_saliency_scores": windows_to_saliency(windows, duration),
                "direct_raw": raw[:500],
            }, ensure_ascii=False) + "\n")
            done.add(str(q["qid"]))
        pbar.update(len(q_items))
    pbar.close()


def main(argv=None):
    global SEG_LEN, SAMPLE_FPS, SYSTEM_REZE, build_user_reze
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["reze", "direct"])
    ap.add_argument("--model", required=True, choices=list(MODELS2.keys()))
    ap.add_argument("--data_path", default="eval/dataset/qvhighlights/annotations/highlight_test_with_gt.jsonl")
    ap.add_argument("--video_dir", default="eval/dataset/qvhighlights/videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_num_seqs", type=int, default=8)
    ap.add_argument("--reze_chunk", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=4,
                    help="direct: queries per llm.generate")
    ap.add_argument("--num_frames", type=int, default=32,
                    help="internvl direct: official sparse-frame count")
    ap.add_argument("--max_model_len_direct", type=int, default=24576)
    ap.add_argument("--seg_len", type=float, default=SEG_LEN,
                    help="REZE clip length in seconds; native seg_scores are dumped at this aperture")
    ap.add_argument("--reze_fps", type=float, default=SAMPLE_FPS,
                    help="REZE frames per second within each clip (keep seg_len*reze_fps frames/clip constant)")
    ap.add_argument("--prompt_variant", default="strict", choices=list(PROMPT_VARIANTS),
                    help="REZE prompt variant")
    args = ap.parse_args(argv)
    SEG_LEN, SAMPLE_FPS = args.seg_len, args.reze_fps
    if PROMPT_VARIANTS.get(args.prompt_variant):
        SYSTEM_REZE, build_user_reze = PROMPT_VARIANTS[args.prompt_variant]

    cfg = MODELS2[args.model]
    model_id, style = cfg["model_id"], cfg["style"]
    has_thinking = cfg["has_thinking"]
    if args.mode == "direct" and style != "internvl":
        raise SystemExit("Direct in this script supports internvl3 only. Use qwen_qvh.py "
                         "for Qwen2.5-VL and Qwen3-VL, and qwen2_direct_qvh.py "
                         "for Qwen2-VL.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print("=" * 88)
    print(f"qvh_other  mode={args.mode}  model={model_id}  style={style}")
    print(f"out={args.out}")
    print("=" * 88)

    frames_per_seg = int(SEG_LEN * SAMPLE_FPS)
    llm_kw = dict(model=model_id, dtype="bfloat16", trust_remote_code=True,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  max_num_seqs=args.max_num_seqs)
    if args.mode == "reze":
        llm_kw.update(max_model_len=8192,
                      limit_mm_per_prompt={"image": frames_per_seg + 2})
    else:
        llm_kw.update(max_model_len=args.max_model_len_direct,
                      limit_mm_per_prompt={"image": args.num_frames + 2})
    if style == "internvl":
        llm_kw["mm_processor_kwargs"] = {"max_dynamic_patch": 1}
    llm = LLM(**llm_kw)

    if style == "qwen":
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tok_or_proc = proc
        yes_id = proc.tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = proc.tokenizer.encode("No", add_special_tokens=False)[0]
    else:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tok_or_proc = tok
        yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        no_id = tok.encode("No", add_special_tokens=False)[0]
    print(f"yes_id={yes_id}  no_id={no_id}")

    items = load_qvh(args.data_path)
    if args.max_samples:
        items = items[:args.max_samples]
    by_video = {}
    for it in items:
        by_video.setdefault(it["vid"], []).append(it)
    done = load_done_qids(args.out)
    if done:
        print(f"resume: {len(done)} qids done")
    print(f"queries={len(items)}  videos={len(by_video)}")

    fout = open(args.out, "a", encoding="utf-8", buffering=1)
    try:
        if args.mode == "reze":
            run_reze_dump(llm, tok_or_proc, style, has_thinking, by_video,
                          args, done, fout, yes_id, no_id)
        else:
            run_direct_internvl(llm, tok_or_proc, by_video, args, done, fout)
    finally:
        fout.close()
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
