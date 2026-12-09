"""QVHighlights inference for Qwen2.5-VL and Qwen3-VL."""
import os
from eval.readouts import decode
import re
import cv2
import json
import math
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info


SEG_LEN = 3.0
SAMPLE_FPS = 2.0
SALIENCY_CLIP_LEN = 2.0
MIN_WINDOW_LEN = 2.0
MAX_WINDOWS = 10

MODELS = {
    "qwen25vl": {"model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "has_thinking": False},
    "qwen3vl":  {"model_id": "Qwen/Qwen3-VL-8B-Instruct",   "has_thinking": True},
}


def segments_to_curve(scores, segments, duration, resolution=1.0):
    n = max(1, int(duration / resolution))
    curve = np.zeros(n)
    counts = np.zeros(n)
    for sc, (s, e) in zip(scores, segments):
        for i in range(max(0, int(s / resolution)),
                       min(n, int(e / resolution) + 1)):
            curve[i] += sc
            counts[i] += 1
    mask = counts > 0
    curve[mask] /= counts[mask]
    if not mask.all() and mask.any():
        vi = np.where(mask)[0]
        if len(vi) > 1:
            curve = interp1d(vi, curve[vi], kind='nearest',
                             fill_value='extrapolate')(np.arange(n))
        else:
            curve[:] = curve[vi[0]]
    return curve


def maxsubarray_extract(curve, duration):
    n = len(curve)
    if n == 0:
        return 0.0, 0.0, 0.0
    sigma = max(1.0, n / 15.0)
    sm = gaussian_filter1d(curve, sigma=sigma)
    shifted = sm - sm.mean()
    best, bs, be = -float('inf'), 0, 0
    cs, cstart = 0.0, 0
    for i in range(n):
        cs += shifted[i]
        if cs > best:
            best, bs, be = cs, cstart, i
        if cs < 0:
            cs, cstart = 0.0, i + 1
    return (bs / n) * duration, ((be + 1) / n) * duration, float(best)


def multi_interval_extract(curve, duration, min_len=MIN_WINDOW_LEN,
                           max_segments=MAX_WINDOWS):
    n = len(curve)
    if n == 0:
        return []
    sigma = max(1.0, n / 15.0)
    sm = gaussian_filter1d(curve, sigma=sigma)
    shifted = sm - sm.mean()
    runs = []
    in_run, run_start, run_sum = False, 0, 0.0
    for i in range(n):
        if shifted[i] > 0:
            if not in_run:
                in_run, run_start, run_sum = True, i, 0.0
            run_sum += shifted[i]
        elif in_run:
            runs.append((run_start, i, run_sum))
            in_run = False
    if in_run:
        runs.append((run_start, n, run_sum))
    out = []
    for rs, re_, sc in runs:
        s = (rs / n) * duration
        e = (re_ / n) * duration
        if e - s >= min_len:
            out.append([round(s, 2), round(e, 2), round(float(sc), 4)])
    out.sort(key=lambda x: -x[2])
    return out[:max_segments] if max_segments else out


def curve_to_saliency(curve, duration, clip_len=SALIENCY_CLIP_LEN):
    n_clips = int(math.ceil(duration / clip_len))
    saliency = []
    for k in range(n_clips):
        s = int(k * clip_len)
        e = max(s + 1, int(min((k + 1) * clip_len, duration)))
        chunk = curve[s:e]
        saliency.append(float(chunk.mean()) if len(chunk) > 0 else 0.0)
    return saliency


def windows_to_saliency(windows, duration, clip_len=SALIENCY_CLIP_LEN):
    n_clips = int(math.ceil(duration / clip_len))
    sal = [0.0] * n_clips
    for w in windows:
        s, e = float(w[0]), float(w[1])
        sc = float(w[2]) if len(w) > 2 else 1.0
        for k in range(n_clips):
            cs, ce = k * clip_len, (k + 1) * clip_len
            if max(s, cs) < min(e, ce):
                sal[k] = max(sal[k], sc)
    return sal


def extract_pyes(logprobs_dict, yes_id, no_id):
    if logprobs_dict is None:
        return 0.0
    y = logprobs_dict.get(yes_id)
    n = logprobs_dict.get(no_id)
    if y is not None and n is not None:
        m = max(y.logprob, n.logprob)
        ey, en = math.exp(y.logprob - m), math.exp(n.logprob - m)
        return ey / (ey + en)
    if y is not None:
        return math.exp(y.logprob)
    return 0.0


SYSTEM_REZE = (
    "You are a strict video content verifier. Your default answer is 'No'. "
    "Answer 'Yes' ONLY if you are highly confident the described content is "
    "clearly depicted in the frames. If there is any doubt, answer 'No'. "
    "Output: a single word 'Yes' or 'No'."
)


def build_user_reze(query, n_frames):
    return (f"Description: {query}\nIs this content CLEARLY depicted in "
            f"these {n_frames} frames? Answer:")


def build_direct_prompt(query, duration):
    return (
        f"You are given a clipped video. Its duration is {duration:.2f} seconds.\n"
        f"All timestamps must be relative to THIS clipped video.\n"
        f"The valid timestamp range is from 0.00 to {duration:.2f} seconds.\n\n"
        f"Task: find all time windows where the following description occurs:\n"
        f"\"{query}\"\n\n"
        f"Rules:\n"
        f"1. Only output timestamps inside [0.00, {duration:.2f}].\n"
        f"2. If the event appears multiple times, list every separate window.\n"
        f"3. If you are unsure, output the most likely window.\n"
        f"4. Do not include explanations.\n\n"
        f"Output format, one window per line:\n"
        f"[start_seconds, end_seconds]"
    )


def apply_template(processor, messages, has_thinking):
    """Ask for an answer without a reasoning trace when the model supports that option."""
    kw = {}
    if has_thinking:
        kw["enable_thinking"] = False
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kw)


def build_reze_prompt(processor, query, n_frames, has_thinking):
    content = [{"type": "image"} for _ in range(n_frames)]
    content.append({"type": "text", "text": build_user_reze(query, n_frames)})
    messages = [{"role": "system", "content": SYSTEM_REZE},
                {"role": "user", "content": content}]
    return apply_template(processor, messages, has_thinking)


def parse_direct_response(text, duration, max_windows=MAX_WINDOWS):
    patterns = [
        r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]",
        r"from\s+(?:second\s+)?(\d+(?:\.\d+)?)\s*(?:seconds?|s)?\s+to\s+(?:second\s+)?(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:seconds?|s)?\s*(?:to|-|,)\s*(\d+(?:\.\d+)?)",
    ]
    pairs = []
    for pat in patterns:
        for s_str, e_str in re.findall(pat, text, flags=re.IGNORECASE):
            try:
                pairs.append((float(s_str), float(e_str)))
            except ValueError:
                continue
    windows = []
    for s, e in pairs:
        if s > e:
            s, e = e, s
        s = max(0.0, min(float(s), duration))
        e = max(0.0, min(float(e), duration))
        if e - s < 0.3:
            continue
        windows.append([round(s, 2), round(e, 2), 1.0])
    uniq = []
    for w in windows:
        if not any(abs(w[0] - u[0]) < 0.5 and abs(w[1] - u[1]) < 0.5
                   for u in uniq):
            uniq.append(w)
    return uniq[:max_windows]


def get_video_duration(vpath):
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return float(nf / fps) if (fps > 0 and nf > 0) else 0.0


def extract_segment_frames(vpath, seg_s, seg_e, clip_fps=SAMPLE_FPS):
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        return []
    n = max(1, int((seg_e - seg_s) * clip_fps))
    frames = []
    for t in np.linspace(seg_s, seg_e, n, endpoint=False):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def extract_video_frames_by_fps(vpath, sample_fps=SAMPLE_FPS, max_frames=None):
    """Sample frames across the whole video. Leave max_frames unset to keep them all."""
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return [], 0.0
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if src_fps <= 0 or nf <= 0:
        cap.release()
        return [], 0.0
    duration = nf / src_fps
    n = max(1, int(round(duration * sample_fps)))
    if max_frames:
        n = min(n, max_frames)
    frames = []
    for t in np.linspace(0.0, duration, n, endpoint=False):
        idx = max(0, min(int(t * src_fps), nf - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames, float(duration)


def load_qvh(path):
    items = []
    if path.endswith(".jsonl"):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                items.append(json.loads(line))
    else:
        d = json.load(open(path, encoding="utf-8"))
        items = d if isinstance(d, list) else list(d.values())
    return items


def resolve_video(video_dir, vid):
    for ext in [".mp4", ".mkv", ".webm", ".mov"]:
        p = os.path.join(video_dir, f"{vid}{ext}")
        if os.path.exists(p):
            return p
    p = os.path.join(video_dir, vid)
    return p if os.path.exists(p) else None


def load_done_qids(path):
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                done.add(str(json.loads(line)["qid"]))
            except Exception:
                pass
    return done


def build_direct_prompt_msg(processor, query, duration, has_thinking):
    messages = [{"role": "user", "content": [
        {"type": "video"},
        {"type": "text", "text": build_direct_prompt(query, duration)},
    ]}]
    return apply_template(processor, messages, has_thinking)


def run_direct(llm, processor, by_video, args, has_thinking, done, fout):
    sp = SamplingParams(temperature=0.0, max_tokens=128)
    pbar = tqdm(total=sum(len(v) for v in by_video.values()), desc="Direct")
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

        # All queries for this video share its frames and timestamps.
        probe = [{"role": "user", "content": [
            {"type": "video", "video": os.path.abspath(vpath),
             "fps": args.sample_fps},
            {"type": "text", "text": "x"},
        ]}]
        try:
            _, video_inputs, video_kwargs = process_vision_info(
                probe, return_video_kwargs=True, return_video_metadata=True,
                image_patch_size=getattr(processor.image_processor,
                                         "patch_size", 14))
            # The processor returns a list, but each request here contains just one video.
            vid_one = video_inputs[0] if isinstance(video_inputs, list) else video_inputs
        except Exception as e:
            for q in pending:
                fb = [[0.0, round(duration, 2), 0.0]]
                fout.write(json.dumps({
                    "qid": q["qid"], "query": q["query"], "vid": vid,
                    "pred_relevant_windows": fb,
                    "pred_saliency_scores": windows_to_saliency(fb, duration),
                    "direct_raw": f"VISION_ERROR: {e}",
                }, ensure_ascii=False) + "\n")
                done.add(str(q["qid"]))
            pbar.update(len(q_items))
            continue

        inputs = [{"prompt": build_direct_prompt_msg(
                       processor, q["query"], duration, has_thinking),
                   "multi_modal_data": {"video": vid_one},
                   "mm_processor_kwargs": video_kwargs} for q in pending]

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


def run_reze(llm, processor, by_video, args, has_thinking, done, fout):
    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"  yes_id={yes_id} no_id={no_id}")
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

        # Decode each clip once, even when several queries refer to this video.
        segs, seg_frames = [], []
        seg_len, reze_fps = args.seg_len, args.reze_fps
        n_segs = max(1, int(math.ceil(duration / seg_len)))
        for k in range(n_segs):
            s = k * seg_len
            e = min((k + 1) * seg_len, duration)
            fr = extract_segment_frames(vpath, s, e, reze_fps)
            if fr:
                segs.append((s, e))
                seg_frames.append(fr)
        if not seg_frames:
            pbar.update(len(q_items))
            continue

        # Keep the query and clip together so each answer goes back to the right time.
        inputs, tri = [], []
        for q in pending:
            for si, frs in enumerate(seg_frames):
                prompt = build_reze_prompt(processor, q["query"], len(frs),
                                           has_thinking)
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
                "pred_relevant_windows": windows,
                "pred_saliency_scores": curve_to_saliency(curve, duration),
            }, ensure_ascii=False) + "\n")
            done.add(str(q["qid"]))
        pbar.update(len(q_items))
    pbar.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["direct", "reze"])
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--data_path", default="eval/dataset/qvhighlights/annotations/highlight_test_with_gt.jsonl")
    ap.add_argument("--video_dir", default="eval/dataset/qvhighlights/videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--sample_fps", type=float, default=SAMPLE_FPS)
    ap.add_argument("--max_frames", type=int, default=None,
                    help="Direct safety cap on frames; None = strict 2fps, no cap "
                         "(150s@2fps=300 fits in max_model_len=40960 at full res)")
    ap.add_argument("--max_model_len", type=int, default=40960,
                    help="Direct context length")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_num_seqs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=4,
                    help="Direct: queries per llm.chat call")
    ap.add_argument("--reze_chunk", type=int, default=128,
                    help="REZE: (query x segment) prompts per llm.generate")
    ap.add_argument("--seg_len", type=float, default=SEG_LEN,
                    help="REZE: clip length in seconds (default 3.0). Lower to "
                         "shrink the verifier aperture for short moments.")
    ap.add_argument("--reze_fps", type=float, default=SAMPLE_FPS,
                    help="REZE: frames-per-second within each clip. Raise when "
                         "shortening seg_len to keep frames-per-clip constant "
                         "(e.g. seg_len=2 reze_fps=3 -> 6 frames, same as 3x2).")
    args = ap.parse_args(argv)

    cfg = MODELS[args.model]
    model_id = cfg["model_id"]
    has_thinking = cfg["has_thinking"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print("=" * 90)
    print(f"mode={args.mode}  model={model_id}  has_thinking={has_thinking}")
    print(f"out={args.out}")
    print("=" * 90)

    if args.mode == "direct":
        # Each video request supplies its own frame rate and timestamps.
        llm = LLM(model=model_id, dtype="bfloat16", trust_remote_code=True,
                  max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  max_num_seqs=args.max_num_seqs,
                  limit_mm_per_prompt={"video": 1})
    else:
        frames_per_seg = max(1, int(round(args.seg_len * args.reze_fps)))
        print(f"  REZE clip: {args.seg_len}s @ {args.reze_fps}fps "
              f"= {frames_per_seg} frames/clip")
        llm = LLM(model=model_id, dtype="bfloat16", trust_remote_code=True,
                  max_model_len=8192,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  max_num_seqs=args.max_num_seqs,
                  limit_mm_per_prompt={"image": frames_per_seg + 2})

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    items = load_qvh(args.data_path)
    if args.max_samples:
        items = items[:args.max_samples]
    by_video = {}
    for it in items:
        by_video.setdefault(it["vid"], []).append(it)
    print(f"  queries={len(items)}  videos={len(by_video)}")

    done = load_done_qids(args.out)
    if done:
        print(f"  resume: {len(done)} done")
    fout = open(args.out, "a", encoding="utf-8", buffering=1)
    try:
        if args.mode == "direct":
            run_direct(llm, processor, by_video, args, has_thinking, done, fout)
        else:
            run_reze(llm, processor, by_video, args, has_thinking, done, fout)
    finally:
        fout.close()

    print(f"\nWrote {args.out}")
    print("Eval:\n  cd moment_detr && python -m standalone_eval.eval \\")
    print(f"    --submission_path ../{args.out} \\")
    print("    --gt_path ../eval/dataset/qvhighlights/annotations/highlight_test_with_gt.jsonl \\")
    print(f"    --save_path ../{os.path.splitext(args.out)[0]}_metrics.json")


if __name__ == "__main__":
    main()
