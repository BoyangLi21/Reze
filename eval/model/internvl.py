"""Run REZE on InternVL or ask the same model for timestamps."""

import os, json, re, math, argparse
import numpy as np
from collections import defaultdict
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoProcessor


MODELS = {
    "qwen2vl2b": {
        "model_id": "Qwen/Qwen2-VL-2B-Instruct",
        "tag": "qwen2vl2b",
        "family": "qwen",
        "has_thinking": False,
        "zs_mode": "video_url",
    },
    "internvl25": {
        "model_id": "OpenGVLab/InternVL2_5-8B",
        "tag": "internvl25",
        "family": "internvl",
        "has_thinking": False,
        "zs_mode": "multi_image",
    },
    "internvl3": {
        "model_id": "OpenGVLab/InternVL3-8B",
        "tag": "internvl3",
        "family": "internvl",
        "has_thinking": False,
        "zs_mode": "multi_image",
    },
}

DATASETS = {
    "charades": {
        "default_data": "eval/dataset/charades/annotations/charades_test.json",
        "default_video": "eval/dataset/charades/videos",
    },
    "anet": {
        "default_data": "eval/dataset/activitynet/annotations/anet_val2_test.json",
        "default_video": "eval/dataset/activitynet/videos",
    },
}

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


def resolve_video(video_dir, video_field):
    name = os.path.splitext(video_field)[0]
    for ext in ['.mp4', '.mkv', '.webm']:
        c = os.path.join(video_dir, name + ext)
        if os.path.exists(c):
            return c
    c = os.path.join(video_dir, video_field)
    return c if os.path.exists(c) else None


def extract_timestamps(response):
    if not response or "ERROR" in response:
        return 0.0, 0.0, False
    clean = response.replace("<", " ").replace(">", " ").replace(",", " ")
    nums = re.findall(r"\d+\.?\d*", clean)
    floats = [float(n) for n in nums]
    if len(floats) >= 2:
        s, e = floats[0], floats[1]
        if s > e:
            s, e = e, s
        if s == e:
            return 0.0, 0.0, False
        return s, e, True
    return 0.0, 0.0, False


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


def run_bp_qwen(llm, tokenizer, processor, all_data, args, save_path, model_cfg):
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"  Yes ID: {yes_id}, No ID: {no_id}")

    sp = SamplingParams(max_tokens=1, logprobs=20, temperature=0.0)
    has_thinking = model_cfg['has_thinking']

    existing, done_ids = _load_existing(save_path)
    pending = [item for item in all_data if item['id'] not in done_ids]
    if not pending:
        return existing

    results = list(existing)
    video_groups = defaultdict(list)
    for item in pending:
        video_groups[item['video']].append(item)

    BATCH_VIDEOS = 50
    video_list = list(video_groups.items())

    for batch_start in range(0, len(video_list), BATCH_VIDEOS):
        batch_vids = video_list[batch_start:batch_start + BATCH_VIDEOS]
        all_inputs, input_map = [], []

        for video_file, items in batch_vids:
            vpath = resolve_video(args.video_dir, video_file)
            if vpath is None:
                continue

            dur = items[0]['duration']
            segments = _make_segments(dur, args.seg_len)
            seg_frames, valid_segs = _extract_all_seg_frames(vpath, segments, args.clip_fps)

            if not valid_segs:
                for item in items:
                    results.append(_empty_bp_result(item, video_file, dur))
                continue

            for item in items:
                start_idx = len(all_inputs)
                for seg_s, seg_e in valid_segs:
                    seg_idx = segments.index((seg_s, seg_e))
                    frames = seg_frames[seg_idx]
                    n_f = len(frames)
                    content = [{"type": "image", "image": f} for f in frames]
                    content.append({"type": "text", "text": (
                        f"Action: {item['query']}\n"
                        f"Is this action CLEARLY occurring in these {n_f} frames? Answer:"
                    )})
                    messages = [
                        {"role": "system", "content": P3_SYSTEM},
                        {"role": "user", "content": content},
                    ]
                    if has_thinking:
                        prompt = processor.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False)
                    else:
                        prompt = processor.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True)
                    all_inputs.append({
                        "prompt": prompt,
                        "multi_modal_data": {"image": frames},
                    })
                input_map.append((item, video_file, valid_segs, start_idx, len(all_inputs)))

        if not all_inputs:
            continue

        print(f"  Batch {batch_start//BATCH_VIDEOS+1}: {len(all_inputs)} segments...")
        all_scores = _batch_score(llm, all_inputs, sp, yes_id, no_id)

        for item, video_file, valid_segs, si, ei in input_map:
            scores = all_scores[si:ei]
            dur = item['duration']
            gt_s, gt_e = item['start_time'], item['end_time']
            if scores and valid_segs:
                curve = segments_to_curve(scores, valid_segs, dur)
                pred_s, pred_e = maxsubarray_extract(curve, dur)
            else:
                pred_s, pred_e = 0.0, 0.0
            iou_val = compute_iou(pred_s, pred_e, gt_s, gt_e)
            results.append({
                'id': item['id'], 'video': video_file, 'query': item['query'],
                'scores': [round(s, 6) for s in scores],
                'segments': [(round(s, 2), round(e, 2)) for s, e in valid_segs],
                'pred_start': round(pred_s, 2), 'pred_end': round(pred_e, 2),
                'duration': dur, 'num_segments': len(valid_segs),
                'gt_start': gt_s, 'gt_end': gt_e,
                'iou': round(iou_val, 4), 'status': 'ok',
            })

        _save_checkpoint(results, save_path)

    _save_checkpoint(results, save_path)
    return results


def run_bp_internvl(llm, tokenizer, all_data, args, save_path, model_cfg):
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"  Yes ID: {yes_id}, No ID: {no_id}")

    sp = SamplingParams(max_tokens=1, logprobs=20, temperature=0.0)

    existing, done_ids = _load_existing(save_path)
    pending = [item for item in all_data if item['id'] not in done_ids]
    if not pending:
        return existing

    results = list(existing)
    video_groups = defaultdict(list)
    for item in pending:
        video_groups[item['video']].append(item)

    BATCH_VIDEOS = 50
    video_list = list(video_groups.items())

    for batch_start in range(0, len(video_list), BATCH_VIDEOS):
        batch_vids = video_list[batch_start:batch_start + BATCH_VIDEOS]
        all_inputs, input_map = [], []

        for video_file, items in batch_vids:
            vpath = resolve_video(args.video_dir, video_file)
            if vpath is None:
                continue

            dur = items[0]['duration']
            segments = _make_segments(dur, args.seg_len)
            seg_frames, valid_segs = _extract_all_seg_frames(vpath, segments, args.clip_fps)

            if not valid_segs:
                for item in items:
                    results.append(_empty_bp_result(item, video_file, dur))
                continue

            for item in items:
                start_idx = len(all_inputs)
                for seg_s, seg_e in valid_segs:
                    seg_idx = segments.index((seg_s, seg_e))
                    frames = seg_frames[seg_idx]
                    n_f = len(frames)

                    image_placeholders = "<image>\n" * n_f
                    user_text = (
                        f"{image_placeholders}"
                        f"Action: {item['query']}\n"
                        f"Is this action CLEARLY occurring in these {n_f} frames? Answer:"
                    )
                    system_text = f"<|im_start|>system\n{P3_SYSTEM}<|im_end|>\n"
                    user_msg = f"<|im_start|>user\n{user_text}<|im_end|>\n"
                    asst_start = "<|im_start|>assistant\n"
                    prompt = system_text + user_msg + asst_start

                    all_inputs.append({
                        "prompt": prompt,
                        "multi_modal_data": {"image": frames},
                    })
                input_map.append((item, video_file, valid_segs, start_idx, len(all_inputs)))

        if not all_inputs:
            continue

        print(f"  Batch {batch_start//BATCH_VIDEOS+1}: {len(all_inputs)} segments...")
        all_scores = _batch_score(llm, all_inputs, sp, yes_id, no_id)

        for item, video_file, valid_segs, si, ei in input_map:
            scores = all_scores[si:ei]
            dur = item['duration']
            gt_s, gt_e = item['start_time'], item['end_time']
            if scores and valid_segs:
                curve = segments_to_curve(scores, valid_segs, dur)
                pred_s, pred_e = maxsubarray_extract(curve, dur)
            else:
                pred_s, pred_e = 0.0, 0.0
            iou_val = compute_iou(pred_s, pred_e, gt_s, gt_e)
            results.append({
                'id': item['id'], 'video': video_file, 'query': item['query'],
                'scores': [round(s, 6) for s in scores],
                'segments': [(round(s, 2), round(e, 2)) for s, e in valid_segs],
                'pred_start': round(pred_s, 2), 'pred_end': round(pred_e, 2),
                'duration': dur, 'num_segments': len(valid_segs),
                'gt_start': gt_s, 'gt_end': gt_e,
                'iou': round(iou_val, 4), 'status': 'ok',
            })

        _save_checkpoint(results, save_path)

    _save_checkpoint(results, save_path)
    return results


def run_zs_qwen(llm, all_data, args, save_path, model_cfg):
    sp = SamplingParams(max_tokens=128, temperature=0.0)
    has_thinking = model_cfg['has_thinking']

    existing, done_ids = _load_existing(save_path)
    pending = [item for item in all_data if item['id'] not in done_ids]
    if not pending:
        return existing

    results = list(existing)
    video_groups = defaultdict(list)
    for item in pending:
        video_groups[item['video']].append(item)

    n_parsed, n_failed = 0, 0
    pbar = tqdm(list(video_groups.items()), desc=f"Direct-{model_cfg['tag']}")
    for vi, (video_file, items) in enumerate(pbar):
        vpath = resolve_video(args.video_dir, video_file)
        if vpath is None:
            for item in items:
                results.append(_empty_zs_result(item, video_file, "VIDEO_NOT_FOUND"))
                n_failed += 1
            continue

        for item in items:
            video_uri = f"file://{os.path.abspath(vpath)}"
            messages = [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": video_uri}},
                {"type": "text", "text": ZS_PROMPT.format(query=item['query'])},
            ]}]

            try:
                chat_kwargs = {}
                if has_thinking:
                    chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
                outputs = llm.chat(
                    messages=[messages], sampling_params=sp, **chat_kwargs)
                response = outputs[0].outputs[0].text.strip()
            except Exception as e:
                response = f"ERROR: {e}"

            ps, pe, parsed = extract_timestamps(response)
            if parsed:
                n_parsed += 1
            else:
                n_failed += 1
            iou_val = compute_iou(ps, pe, item['start_time'], item['end_time'])
            results.append({
                'id': item['id'], 'video': video_file, 'query': item['query'],
                'response': response,
                'pred': [round(ps, 2), round(pe, 2)],
                'gt': [item['start_time'], item['end_time']],
                'duration': item['duration'], 'iou': round(iou_val, 4),
                'parsed': parsed,
            })

        if (vi + 1) % 100 == 0:
            _save_checkpoint(results, save_path)
            ious = [r['iou'] for r in results]
            pbar.set_postfix(n=len(results), miou=f"{np.mean(ious)*100:.1f}",
                             fail=f"{n_failed}/{n_parsed+n_failed}")

    _save_checkpoint(results, save_path)
    return results


def run_zs_internvl(llm, tokenizer, all_data, args, save_path, model_cfg):
    sp = SamplingParams(max_tokens=128, temperature=0.0)

    existing, done_ids = _load_existing(save_path)
    pending = [item for item in all_data if item['id'] not in done_ids]
    if not pending:
        return existing

    results = list(existing)
    video_groups = defaultdict(list)
    for item in pending:
        video_groups[item['video']].append(item)

    n_parsed, n_failed = 0, 0
    pbar = tqdm(list(video_groups.items()), desc=f"Direct-{model_cfg['tag']}")
    for vi, (video_file, items) in enumerate(pbar):
        vpath = resolve_video(args.video_dir, video_file)
        if vpath is None:
            for item in items:
                results.append(_empty_zs_result(item, video_file, "VIDEO_NOT_FOUND"))
                n_failed += 1
            continue

        frames, vid_dur = extract_video_frames(vpath, fps=args.zs_fps)
        if not frames:
            continue

        for item in items:
            n_f = len(frames)
            image_placeholders = "<image>\n" * n_f
            user_text = f"{image_placeholders}{ZS_PROMPT.format(query=item['query'])}"
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False, add_generation_prompt=True)

            try:
                outputs = llm.generate(
                    [{"prompt": prompt, "multi_modal_data": {"image": frames}}],
                    sp, use_tqdm=False)
                response = outputs[0].outputs[0].text.strip()
            except Exception as e:
                response = f"ERROR: {e}"

            ps, pe, parsed = extract_timestamps(response)
            if parsed:
                n_parsed += 1
            else:
                n_failed += 1
            iou_val = compute_iou(ps, pe, item['start_time'], item['end_time'])
            results.append({
                'id': item['id'], 'video': video_file, 'query': item['query'],
                'response': response,
                'pred': [round(ps, 2), round(pe, 2)],
                'gt': [item['start_time'], item['end_time']],
                'duration': item['duration'], 'iou': round(iou_val, 4),
                'parsed': parsed, 'n_frames': n_f,
            })

        if (vi + 1) % 100 == 0:
            _save_checkpoint(results, save_path)
            ious = [r['iou'] for r in results]
            pbar.set_postfix(n=len(results), miou=f"{np.mean(ious)*100:.1f}",
                             fail=f"{n_failed}/{n_parsed+n_failed}")

    _save_checkpoint(results, save_path)
    return results


def _load_existing(save_path):
    existing = []
    done_ids = set()
    if os.path.exists(save_path):
        with open(save_path) as f:
            existing = json.load(f)
        done_ids = {r['id'] for r in existing}
        print(f"  Resuming: {len(existing)} done")
    return existing, done_ids


def _save_checkpoint(results, save_path):
    with open(save_path, 'w') as f:
        json.dump(results, f)
    ious = [r['iou'] for r in results]
    if ious:
        print(f"    → {len(results)} done, mIoU={np.mean(ious)*100:.1f}")


def _make_segments(duration, seg_len):
    segments = []
    t = 0.0
    while t < duration:
        end = min(t + seg_len, duration)
        if end - t > 0.3:
            segments.append((t, end))
        t += seg_len
    return segments


def _extract_all_seg_frames(vpath, segments, clip_fps):
    seg_frames = {}
    valid_segs = []
    for seg_idx, (seg_s, seg_e) in enumerate(segments):
        frames = extract_segment_frames(vpath, seg_s, seg_e, clip_fps)
        if frames:
            seg_frames[seg_idx] = frames
            valid_segs.append((seg_s, seg_e))
    return seg_frames, valid_segs


def _batch_score(llm, all_inputs, sp, yes_id, no_id):
    all_scores = []
    try:
        outputs = llm.generate(all_inputs, sp, use_tqdm=False)
        for out in outputs:
            if out.outputs[0].logprobs and len(out.outputs[0].logprobs) > 0:
                score = extract_pyes(out.outputs[0].logprobs[0], yes_id, no_id)
            else:
                score = 0.0
            all_scores.append(score)
    except Exception as e:
        print(f"    Batch error: {e}")
        all_scores = [0.0] * len(all_inputs)
    return all_scores


def _empty_bp_result(item, video_file, dur):
    return {
        'id': item['id'], 'video': video_file, 'query': item['query'],
        'scores': [], 'segments': [],
        'pred_start': 0.0, 'pred_end': 0.0,
        'duration': dur, 'num_segments': 0,
        'gt_start': item['start_time'], 'gt_end': item['end_time'],
        'iou': 0.0, 'status': 'no_frames',
    }


def _empty_zs_result(item, video_file, reason):
    return {
        'id': item['id'], 'video': video_file, 'query': item['query'],
        'response': reason,
        'pred': [0.0, 0.0],
        'gt': [item['start_time'], item['end_time']],
        'duration': item['duration'], 'iou': 0.0,
        'parsed': False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--mode", required=True, choices=["reze", "direct"])
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--video_dir", default=None)
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seg_len", type=float, default=3.0)
    parser.add_argument("--clip_fps", type=float, default=2.0)
    parser.add_argument("--zs_fps", type=float, default=2.0)
    parser.add_argument("--max_pixels", type=int, default=360*640)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args(argv)
    args.mode = {"reze": "bp", "direct": "zs"}.get(args.mode, args.mode)

    model_cfg = MODELS[args.model]
    model_id = model_cfg['model_id']
    tag = model_cfg['tag']
    family = model_cfg['family']
    ds_cfg = DATASETS[args.dataset]

    if args.data_path is None:
        args.data_path = ds_cfg['default_data']
    if args.video_dir is None:
        args.video_dir = ds_cfg['default_video']

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.data_path) as f:
        all_data = json.load(f)
    if args.max_samples:
        all_data = all_data[:args.max_samples]

    save_path = os.path.join(args.output_dir,
        f"{args.dataset}_{tag}_{'reze' if args.mode == 'bp' else 'direct'}"
        f"{'_seg' + str(args.seg_len) if args.mode == 'bp' else '_fps' + str(args.zs_fps)}"
        f".json")

    print(f"{'='*70}")
    print(f"  {model_id}")
    print(f"  Dataset: {args.dataset} | Mode: {args.mode.upper()}")
    print(f"  Samples: {len(all_data)}")
    print(f"  Output: {save_path}")
    print(f"{'='*70}")

    if args.mode == "bp":
        frames_per_seg = max(1, int(args.seg_len * args.clip_fps))
        print(f"  REZE: seg={args.seg_len}s @{args.clip_fps}fps = {frames_per_seg} frames/seg")

        if family == "qwen":
            llm = LLM(
                model=model_id, dtype="bfloat16",
                max_model_len=8192, gpu_memory_utilization=0.9,
                limit_mm_per_prompt={"image": frames_per_seg + 2},
                trust_remote_code=True,
            )
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            results = run_bp_qwen(llm, tokenizer, processor, all_data, args, save_path, model_cfg)

        elif family == "internvl":
            llm = LLM(
                model=model_id, dtype="bfloat16",
                max_model_len=8192, gpu_memory_utilization=0.9,
                limit_mm_per_prompt={"image": frames_per_seg + 2},
                trust_remote_code=True,
                mm_processor_kwargs={"max_dynamic_patch": 1},
            )
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            results = run_bp_internvl(llm, tokenizer, all_data, args, save_path, model_cfg)

    else:
        zs_mode = model_cfg['zs_mode']
        print(f"  Direct: mode={zs_mode}, @{args.zs_fps}fps")

        if family == "qwen":
            llm = LLM(
                model=model_id, dtype="bfloat16",
                max_model_len=32768, gpu_memory_utilization=0.9,
                limit_mm_per_prompt={"video": 1},
                trust_remote_code=True,
                mm_processor_kwargs={
                    "fps": float(args.zs_fps),
                    "max_pixels": args.max_pixels,
                },
                allowed_local_media_path="/",
            )
            results = run_zs_qwen(llm, all_data, args, save_path, model_cfg)

        elif family == "internvl":
            llm = LLM(
                model=model_id, dtype="bfloat16",
                max_model_len=32768, gpu_memory_utilization=0.9,
                limit_mm_per_prompt={"image": 128},
                trust_remote_code=True,
                mm_processor_kwargs={"max_dynamic_patch": 1},
            )
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            results = run_zs_internvl(llm, tokenizer, all_data, args, save_path, model_cfg)

    if not results:
        print("No results!"); return

    ious = np.array([r['iou'] for r in results])

    print(f"\n{'='*60}")
    print(f"  Results: {model_id} | {args.dataset} | {args.mode.upper()}")
    print(f"  Samples: {len(results)}")
    print(f"{'='*60}")
    print(f"  mIoU:  {ious.mean()*100:.2f}")
    print(f"  R@0.3: {(ious>=0.3).mean()*100:.2f}")
    print(f"  R@0.5: {(ious>=0.5).mean()*100:.2f}")
    print(f"  R@0.7: {(ious>=0.7).mean()*100:.2f}")

    if args.mode == "zs":
        n_parsed = sum(1 for r in results if r.get('parsed', False))
        n_failed = sum(1 for r in results if not r.get('parsed', False))
        print(f"\n  --- Direct diagnostics ---")
        print(f"  Parsed OK:     {n_parsed} ({100*n_parsed/len(results):.1f}%)")
        print(f"  Parse failed:  {n_failed} ({100*n_failed/len(results):.1f}%)")
        if n_parsed > 0:
            parsed_ious = [r['iou'] for r in results if r.get('parsed', False)]
            print(f"  mIoU (parsed only): {np.mean(parsed_ious)*100:.2f}")
        failures = [r for r in results if not r.get('parsed', False)]
        if failures:
            print(f"\n  Sample failures:")
            for r in failures[:5]:
                print(f"    resp='{r.get('response','')[:80]}'")

    elif args.mode == "bp":
        gt_s_list, ngt_s_list = [], []
        n_zero_peak = 0
        for r in results:
            scores = r.get('scores', [])
            if not scores or max(scores) < 0.05:
                n_zero_peak += 1
            for sc, (s, e) in zip(scores, r.get('segments', [])):
                mid = (s + e) / 2
                if r['gt_start'] <= mid <= r['gt_end']:
                    gt_s_list.append(sc)
                else:
                    ngt_s_list.append(sc)
        print(f"\n  --- REZE diagnostics ---")
        if gt_s_list:
            print(f"  GT scores:  mean={np.mean(gt_s_list):.3f}, >0.3: {100*np.mean([s>0.3 for s in gt_s_list]):.0f}%")
            print(f"  Non-GT:     mean={np.mean(ngt_s_list):.3f}, >0.3: {100*np.mean([s>0.3 for s in ngt_s_list]):.0f}%")
        print(f"  Zero-peak (max<0.05): {n_zero_peak} ({100*n_zero_peak/len(results):.1f}%)")

    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {save_path}")


if __name__ == "__main__":
    main()
