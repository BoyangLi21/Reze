"""Run REZE or the Direct baseline on Charades-STA with InternVL3.5.

Use --mode reze to score clips or --mode direct to ask for timestamps.
"""

import os, json, re, math, argparse, time
import numpy as np
from collections import defaultdict
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


MODEL_ID = "OpenGVLab/InternVL3_5-8B"

P3_SYSTEM = (
    "You are a strict video action verifier.\n"
    "Your default answer is 'No'. You should answer 'Yes' ONLY if you are highly "
    "confident that the described action is clearly and actively occurring in the frames.\n"
    "If there is any doubt, answer 'No'.\n"
    "Output: Single word 'Yes' or 'No'."
)

ZS_PROMPT = (
    "Please find the visual event described by the sentence '{query}', "
    "determining its starting and ending times. "
    "The format should be: 'The event happens in <start time> - <end time> seconds'."
)



def extract_segment_frames(vpath, seg_s, seg_e, clip_fps=2):
    import cv2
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
        frame_idx = int(t * vid_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames


def extract_video_frames(vpath, fps=2):
    """Sample the full video for the Direct baseline."""
    import cv2
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return [], 0
    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total / vid_fps if vid_fps > 0 else 0
    if vid_fps <= 0:
        cap.release()
        return [], 0

    n_frames = max(1, int(dur * fps))
    times = np.linspace(0, dur, n_frames, endpoint=False)
    frames = []
    for t in times:
        frame_idx = int(t * vid_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames, dur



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


def cusum_extract(curve, duration):
    n = len(curve)
    if n == 0:
        return 0.0, min(duration, 5.0)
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
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0


def resolve_video(video_dir, video_field):
    name = os.path.splitext(video_field)[0]
    for c in [os.path.join(video_dir, video_field),
              os.path.join(video_dir, name + ".mp4")]:
        if os.path.exists(c):
            return c
    return None


def extract_timestamps(response, duration=999):
    clean = response.replace("<", " ").replace(">", " ").replace(",", " ")
    nums = re.findall(r"\d+\.?\d*", clean)
    valid = [float(n) for n in nums if float(n) <= duration + 10]
    if len(valid) >= 2:
        return min(valid[0], valid[1]), max(valid[0], valid[1])
    elif len(valid) == 1:
        return max(0, valid[0] - 2.5), min(duration, valid[0] + 2.5)
    return 0.0, duration


def extract_pyes(logprobs_dict, yes_id, no_id):
    y_lp = logprobs_dict.get(yes_id)
    n_lp = logprobs_dict.get(no_id)
    if y_lp is not None and n_lp is not None:
        max_l = max(y_lp.logprob, n_lp.logprob)
        y = math.exp(y_lp.logprob - max_l)
        n = math.exp(n_lp.logprob - max_l)
        return y / (y + n)
    elif y_lp is not None:
        return math.exp(y_lp.logprob)
    return 0.0



def run_bp(llm, tokenizer, all_data, args, save_path):
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"Yes ID: {yes_id}, No ID: {no_id}")

    sp = SamplingParams(max_tokens=1, logprobs=20, temperature=0.0)

    existing = []
    done_ids = set()
    if os.path.exists(save_path):
        with open(save_path) as f:
            existing = json.load(f)
        done_ids = {r['id'] for r in existing}
        print(f"Resuming: {len(existing)} done")

    pending = [item for item in all_data if item['id'] not in done_ids]
    if not pending:
        return existing

    results = list(existing)
    video_groups = defaultdict(list)
    for item in pending:
        video_groups[item['video']].append(item)

    pbar = tqdm(list(video_groups.items()), desc="BP-InternVL")
    for vi, (video_file, items) in enumerate(pbar):
        vpath = resolve_video(args.video_dir, video_file)
        if vpath is None:
            continue

        for item in items:
            query = item['query']
            dur = item['duration']
            gt_s, gt_e = item['start_time'], item['end_time']

            segments = []
            t = 0.0
            while t < dur:
                end = min(t + args.seg_len, dur)
                if end - t > 0.3:
                    segments.append((t, end))
                t += args.seg_len

            seg_inputs = []
            valid_segs = []
            for seg_s, seg_e in segments:
                frames = extract_segment_frames(vpath, seg_s, seg_e, args.clip_fps)
                if not frames:
                    continue
                n_f = len(frames)

                image_placeholders = "<image>\n" * n_f
                user_text = (
                    f"{image_placeholders}"
                    f"Action: {query}\n"
                    f"Is this action CLEARLY occurring in these {n_f} frames? Answer:"
                )
                messages = [
                    {"role": "system", "content": P3_SYSTEM},
                    {"role": "user", "content": user_text},
                ]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)

                seg_inputs.append({
                    "prompt": prompt,
                    "multi_modal_data": {"image": frames},
                })
                valid_segs.append((seg_s, seg_e))

            scores = []
            if seg_inputs:
                try:
                    outputs = llm.generate(seg_inputs, sp, use_tqdm=False)
                    for out in outputs:
                        if out.outputs[0].logprobs and len(out.outputs[0].logprobs) > 0:
                            score = extract_pyes(out.outputs[0].logprobs[0], yes_id, no_id)
                        else:
                            score = 0.5
                        scores.append(score)
                except Exception as e:
                    print(f"  Error {item['id']}: {e}")
                    scores = [0.5] * len(seg_inputs)

            if scores and valid_segs:
                curve = segments_to_curve(scores, valid_segs, dur)
                pred_s, pred_e = cusum_extract(curve, dur)
            else:
                pred_s, pred_e = 0, min(dur, 5.0)

            iou_val = compute_iou(pred_s, pred_e, gt_s, gt_e)
            results.append({
                'id': item['id'], 'video': video_file, 'query': query,
                'scores': [round(s, 6) for s in scores],
                'segments': [(round(s, 2), round(e, 2)) for s, e in valid_segs],
                'pred_start': round(pred_s, 2), 'pred_end': round(pred_e, 2),
                'duration': dur, 'num_segments': len(valid_segs),
                'gt_start': gt_s, 'gt_end': gt_e,
                'iou': round(iou_val, 4),
            })

        if (vi + 1) % 50 == 0:
            with open(save_path, 'w') as f:
                json.dump(results, f)
            ious = [r['iou'] for r in results]
            pbar.set_postfix(n=len(results), miou=f"{np.mean(ious)*100:.1f}")

    with open(save_path, 'w') as f:
        json.dump(results, f)
    return results



def run_zs(llm, tokenizer, all_data, args, save_path):
    sp = SamplingParams(max_tokens=128, temperature=0.0)

    existing = []
    done_ids = set()
    if os.path.exists(save_path):
        with open(save_path) as f:
            existing = json.load(f)
        done_ids = {r['id'] for r in existing}
        print(f"Resuming: {len(existing)} done")

    pending = [item for item in all_data if item['id'] not in done_ids]
    if not pending:
        return existing

    results = list(existing)
    video_groups = defaultdict(list)
    for item in pending:
        video_groups[item['video']].append(item)

    pbar = tqdm(list(video_groups.items()), desc="ZS-InternVL")
    for vi, (video_file, items) in enumerate(pbar):
        vpath = resolve_video(args.video_dir, video_file)
        if vpath is None:
            continue

        # Reuse the frames for every query about this video.
        frames, vid_dur = extract_video_frames(vpath, fps=args.zs_fps)
        if not frames:
            continue

        for item in items:
            query = item['query']
            dur = item['duration']
            gt_s, gt_e = item['start_time'], item['end_time']

            n_f = len(frames)
            image_placeholders = "<image>\n" * n_f
            user_text = (
                f"{image_placeholders}"
                f"{ZS_PROMPT.format(query=query)}"
            )
            messages = [
                {"role": "user", "content": user_text},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)

            try:
                outputs = llm.generate(
                    [{"prompt": prompt, "multi_modal_data": {"image": frames}}],
                    sp, use_tqdm=False)
                response = outputs[0].outputs[0].text.strip()
            except Exception as e:
                response = f"ERROR: {e}"
                print(f"  ZS Error {item['id']}: {e}")

            ps, pe = extract_timestamps(response, dur)
            iou_val = compute_iou(ps, pe, gt_s, gt_e)

            results.append({
                'id': item['id'], 'video': video_file, 'query': query,
                'response': response,
                'pred': [ps, pe],
                'gt': [gt_s, gt_e],
                'duration': dur,
                'iou': round(iou_val, 4),
                'n_frames': n_f,
            })

        if (vi + 1) % 50 == 0:
            with open(save_path, 'w') as f:
                json.dump(results, f)
            ious = [r['iou'] for r in results]
            pbar.set_postfix(n=len(results), miou=f"{np.mean(ious)*100:.1f}")

    with open(save_path, 'w') as f:
        json.dump(results, f)
    return results



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--mode", required=True, choices=["reze", "direct", "bp", "zs"])
    parser.add_argument("--data_path", default="data/charades/annotations/charades_test.json")
    parser.add_argument("--video_dir", default="data/charades/videos")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seg_len", type=float, default=3.0)
    parser.add_argument("--clip_fps", type=float, default=2.0)
    parser.add_argument("--zs_fps", type=float, default=2.0)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()
    args.mode = {"reze": "bp", "direct": "zs"}.get(args.mode, args.mode)

    os.makedirs(args.output_dir, exist_ok=True)
    model_tag = os.path.basename(args.model.rstrip('/'))

    with open(args.data_path) as f:
        all_data = json.load(f)
    if args.max_samples:
        all_data = all_data[:args.max_samples]

    if args.mode == "bp":
        frames_per_seg = max(1, int(args.seg_len * args.clip_fps))
        save_path = os.path.join(args.output_dir,
            f"charades_internvl35_reze_seg{args.seg_len}.json")
        print(f"{'='*70}")
        print(f"  InternVL3.5 Binary Probing")
        print(f"  seg={args.seg_len}s @{args.clip_fps}fps = {frames_per_seg} frames/seg")
        print(f"  Samples: {len(all_data)}")
        print(f"{'='*70}")

        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=32768,
            gpu_memory_utilization=0.9,
            limit_mm_per_prompt={"image": frames_per_seg + 2},
            trust_remote_code=True,
            mm_processor_kwargs={"max_dynamic_patch": 1},
        )

    else:
        save_path = os.path.join(args.output_dir,
            f"charades_internvl35_direct_fps{args.zs_fps}.json")
        print(f"{'='*70}")
        print(f"  InternVL3.5 Zero-Shot VTG")
        print(f"  fps={args.zs_fps}")
        print(f"  Samples: {len(all_data)}")
        print(f"{'='*70}")

        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=32768,
            gpu_memory_utilization=0.9,
            limit_mm_per_prompt={"image": 128},
            trust_remote_code=True,
            mm_processor_kwargs={"max_dynamic_patch": 1},
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if args.mode == "bp":
        results = run_bp(llm, tokenizer, all_data, args, save_path)
    else:
        results = run_zs(llm, tokenizer, all_data, args, save_path)

    if not results:
        print("No results!"); return

    ious = np.array([r['iou'] for r in results])
    print(f"\n{'='*60}")
    print(f"  InternVL3.5-8B — {args.mode.upper()}")
    if args.mode == "bp":
        print(f"  seg={args.seg_len}s @{args.clip_fps}fps")
    else:
        print(f"  fps={args.zs_fps}")
    print(f"  Samples: {len(results)}")
    print(f"{'='*60}")
    print(f"  mIoU:  {ious.mean()*100:.2f}")
    print(f"  R@0.3: {(ious>=0.3).mean()*100:.2f}")
    print(f"  R@0.5: {(ious>=0.5).mean()*100:.2f}")
    print(f"  R@0.7: {(ious>=0.7).mean()*100:.2f}")

    if args.mode == "bp":
        gt_scores, ngt_scores = [], []
        for r in results:
            for sc, (s, e) in zip(r['scores'], r['segments']):
                mid = (s + e) / 2
                if r['gt_start'] <= mid <= r['gt_end']:
                    gt_scores.append(sc)
                else:
                    ngt_scores.append(sc)
        if gt_scores:
            print(f"\n  GT scores:  mean={np.mean(gt_scores):.3f}, >0.3: {100*np.mean([s>0.3 for s in gt_scores]):.0f}%")
            print(f"  Non-GT:     mean={np.mean(ngt_scores):.3f}, >0.3: {100*np.mean([s>0.3 for s in ngt_scores]):.0f}%")
    else:
        print(f"\n  Sample responses:")
        for r in results[:5]:
            print(f"    gt={r['gt']} pred={r['pred']} iou={r['iou']:.2f} resp='{r.get('response','')[:50]}'")

    print(f"\n  Reference (Charades-STA):")
    print(f"    {'Model':<20} {'ZS':>7} {'BP seg=3':>9}")
    print(f"    {'Qwen2-VL-7B':<20} {'16.12':>7} {'51.41':>9}")
    print(f"    {'Qwen2.5-VL-7B':<20} {'42.09':>7} {'54.27':>9}")
    print(f"    {'Qwen3-VL-8B':<20} {'52.14':>7} {'55.63':>9}")
    print(f"    {'Qwen3.5-9B':<20} {'59.53':>7} {'55.15':>9}")
    print(f"    {'InternVL3.5-8B':<20} {'?':>7} {'?':>9}  ← this run")

    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {save_path}")


if __name__ == "__main__":
    main()
