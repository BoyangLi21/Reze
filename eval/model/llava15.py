"""Run REZE on Charades-STA with LLaVA-1.5.

LLaVA sees one image at a time, so we average its frame scores within each clip.
"""

import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import argparse
import json
import math
import logging
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

import cv2

logging.getLogger("transformers").setLevel(logging.ERROR)


MODEL_ID = "llava-hf/llava-1.5-7b-hf"
SEG_LEN = 3.0
CLIP_FPS = 2

PROMPT_TEMPLATE = (
    "USER: <image>\n"
    "You are a strict video action verifier. Your default answer is 'No'. "
    "Answer 'Yes' ONLY if you are highly confident that the described "
    "action is clearly and actively occurring in this frame. If there is "
    "any doubt, answer 'No'. Output a single word: Yes or No.\n"
    "Action: {query}\n"
    "Is this action CLEARLY occurring in this frame? Answer:\n"
    "ASSISTANT:"
)


def extract_segment_frames(vpath, seg_s, seg_e, clip_fps=CLIP_FPS):
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return []
    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    if vid_fps <= 0:
        cap.release()
        return []
    n_frames = max(1, int((seg_e - seg_s) * clip_fps))
    times = np.linspace(seg_s, seg_e, n_frames, endpoint=False)
    frames = []
    for t in times:
        idx = int(t * vid_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def resolve_video(video_dir, video_field):
    name = os.path.splitext(video_field)[0]
    for ext in ['.mp4', '.mkv', '.webm']:
        c = os.path.join(video_dir, name + ext)
        if os.path.exists(c):
            return c
    c = os.path.join(video_dir, video_field)
    return c if os.path.exists(c) else None


def segments_to_curve(scores, segments, duration, resolution=1.0):
    n = max(1, int(duration / resolution))
    curve = np.zeros(n)
    counts = np.zeros(n)
    for sc, (s, e) in zip(scores, segments):
        for i in range(max(0, int(s / resolution)), min(n, int(e / resolution) + 1)):
            curve[i] += sc
            counts[i] += 1
    mask = counts > 0
    curve[mask] /= counts[mask]
    if not mask.all():
        vi = np.where(mask)[0]
        if len(vi) > 1:
            f = interp1d(vi, curve[vi], kind='nearest', fill_value='extrapolate')
            curve = f(np.arange(n))
        elif len(vi) == 1:
            curve[:] = curve[vi[0]]
    return curve


def maxsubarray_extract(curve, duration):
    n = len(curve)
    if n == 0:
        return 0.0, 0.0
    sigma = max(1.0, n / 15.0)
    sm = gaussian_filter1d(curve, sigma=sigma)
    shifted = sm - sm.mean()
    best, bs, be = -float('inf'), 0, 0
    cs, cstart = 0, 0
    for i in range(n):
        cs += shifted[i]
        if cs > best:
            best, bs, be = cs, cstart, i
        if cs < 0:
            cs, cstart = 0, i + 1
    return (bs / n) * duration, ((be + 1) / n) * duration


def compute_iou(ps, pe, gs, ge):
    if ps >= pe:
        return 0.0
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0


def score_segment(model, processor, frames, query, yes_id, no_id):
    prompts = [PROMPT_TEMPLATE.format(query=query)] * len(frames)
    inputs = processor(
        text=prompts,
        images=frames,
        return_tensors="pt",
        padding=True,
    ).to(model.device, dtype=torch.float16)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits[:, -1, :]
    yes_logits = logits[:, yes_id].float().cpu().numpy()
    no_logits = logits[:, no_id].float().cpu().numpy()

    m = np.maximum(yes_logits, no_logits)
    y = np.exp(yes_logits - m)
    n = np.exp(no_logits - m)
    per_frame = y / (y + n)

    return float(per_frame.mean()), per_frame.tolist()


def run_bp_llava(args):
    print(f"Loading {MODEL_ID}...")
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    tokenizer = processor.tokenizer
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"  Yes ID: {yes_id}, No ID: {no_id}")

    with open(args.data_path) as f:
        all_data = json.load(f)
    if args.max_samples:
        all_data = all_data[:args.max_samples]

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    results = []
    done_ids = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            results = json.load(f)
        done_ids = {r['id'] for r in results}
        print(f"  Resuming: {len(results)} already done")

    pending = [item for item in all_data if item['id'] not in done_ids]
    print(f"  Pending: {len(pending)} queries\n")

    pbar = tqdm(pending, desc="REZE-llava15")
    for item in pbar:
        vpath = resolve_video(args.video_dir, item['video'])
        if vpath is None:
            results.append({
                'id': item['id'], 'video': item['video'], 'query': item['query'],
                'scores': [], 'per_frame_scores': [], 'segments': [],
                'pred_start': 0.0, 'pred_end': 0.0,
                'duration': item['duration'], 'num_segments': 0,
                'gt_start': item['start_time'], 'gt_end': item['end_time'],
                'iou': 0.0, 'status': 'no_video',
            })
            continue

        dur = item['duration']
        gt_s, gt_e = item['start_time'], item['end_time']

        segments = []
        t = 0.0
        while t < dur:
            e = min(t + SEG_LEN, dur)
            if e - t > 0.3:
                segments.append((t, e))
            t += SEG_LEN

        seg_scores, per_frame_list, valid_segs = [], [], []
        for seg_s, seg_e in segments:
            frames = extract_segment_frames(vpath, seg_s, seg_e, CLIP_FPS)
            if not frames:
                continue
            try:
                seg_score, frame_scores = score_segment(
                    model, processor, frames, item['query'], yes_id, no_id
                )
            except Exception as e:
                if "CUDA out of memory" in str(e):
                    torch.cuda.empty_cache()
                else:
                    tqdm.write(f"  err on {item['id']} seg {seg_s:.1f}-{seg_e:.1f}: {e}")
                continue
            seg_scores.append(seg_score)
            per_frame_list.append(frame_scores)
            valid_segs.append((seg_s, seg_e))
            torch.cuda.empty_cache()

        if seg_scores and valid_segs:
            curve = segments_to_curve(seg_scores, valid_segs, dur)
            pred_s, pred_e = maxsubarray_extract(curve, dur)
        else:
            pred_s, pred_e = 0.0, 0.0

        iou_val = compute_iou(pred_s, pred_e, gt_s, gt_e)
        results.append({
            'id': item['id'], 'video': item['video'], 'query': item['query'],
            'scores': [round(s, 6) for s in seg_scores],
            'per_frame_scores': [[round(s, 6) for s in fl] for fl in per_frame_list],
            'segments': [(round(s, 2), round(e, 2)) for s, e in valid_segs],
            'pred_start': round(pred_s, 2), 'pred_end': round(pred_e, 2),
            'duration': dur, 'num_segments': len(valid_segs),
            'gt_start': gt_s, 'gt_end': gt_e,
            'iou': round(iou_val, 4),
            'status': 'ok' if seg_scores else 'no_scores',
        })

        if len(results) % 50 == 0:
            with open(args.out, 'w') as f:
                json.dump(results, f)
            ious = [r['iou'] for r in results]
            pbar.set_postfix(n=len(results), miou=f"{np.mean(ious)*100:.1f}")

    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)

    ious = np.array([r['iou'] for r in results])
    print(f"\n{'='*60}")
    print(f"  LLaVA-1.5-7B REZE | Charades-STA")
    print(f"  Samples: {len(results)}")
    print(f"{'='*60}")
    print(f"  mIoU:  {ious.mean()*100:.2f}")
    print(f"  R@0.3: {(ious>=0.3).mean()*100:.2f}")
    print(f"  R@0.5: {(ious>=0.5).mean()*100:.2f}")
    print(f"  R@0.7: {(ious>=0.7).mean()*100:.2f}")

    gt_scores, ngt_scores = [], []
    for r in results:
        for sc, (s, e) in zip(r.get('scores', []), r.get('segments', [])):
            mid = (s + e) / 2
            if r['gt_start'] <= mid <= r['gt_end']:
                gt_scores.append(sc)
            else:
                ngt_scores.append(sc)
    if gt_scores and ngt_scores:
        gm, nm = float(np.mean(gt_scores)), float(np.mean(ngt_scores))
        print(f"\n  GT mean:     {gm:.3f}")
        print(f"  Non-GT mean: {nm:.3f}")
        print(f"  Ratio:       {gm / max(nm, 1e-3):.2f}x")
        print(f"  FP > 0.3:    {100 * np.mean([s > 0.3 for s in ngt_scores]):.1f}%")

    print(f"\n  Saved to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="eval/dataset/charades/annotations/charades_test.json")
    parser.add_argument("--video_dir", default="eval/dataset/charades/videos")
    parser.add_argument("--out", default="outputs/charades_llava15_reze_seg3.0.json")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args(argv)
    run_bp_llava(args)


if __name__ == "__main__":
    main()
