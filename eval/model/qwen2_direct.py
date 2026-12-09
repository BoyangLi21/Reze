"""Direct baseline for Qwen2-VL, which is asked for frame numbers.

For REZE with the same backbone, use qwen.py instead.
"""

import cv2
import json
import os
import re
import argparse
import numpy as np
from tqdm import tqdm

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


MODELS = {
    "qwen2vl2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2vl":   "Qwen/Qwen2-VL-7B-Instruct",
}

DATASETS = {
    "charades": {
        "data": "eval/dataset/charades/annotations/charades_test.json",
        "video": "eval/dataset/charades/videos",
    },
    "anet": {
        "data": "eval/dataset/activitynet/annotations/anet_val2_test.json",
        "video": "eval/dataset/activitynet/videos",
    },
}

INPUT_FORMAT = (
    "During which frames can we see {}? "
    "Answer in the format: 'From Frame x to Frame y'."
)


def compute_iou(ps, pe, gs, ge):
    if ps >= pe:
        return 0.0
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def resolve_video(video_dir, video_field):
    name = os.path.splitext(video_field)[0]
    for ext in ['.mp4', '.mkv', '.webm']:
        c = os.path.join(video_dir, name + ext)
        if os.path.exists(c):
            return c
    c = os.path.join(video_dir, video_field)
    return c if os.path.exists(c) else None


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2vl", choices=list(MODELS.keys()))
    parser.add_argument("--dataset", default="charades", choices=list(DATASETS.keys()))
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--video_path", default=None)
    parser.add_argument("--save_path", default=None)
    parser.add_argument("--fps", type=int, default=1,
                        help="frames per second passed to qwen_vl_utils")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args(argv)

    model_id = MODELS[args.model]
    ds_cfg = DATASETS[args.dataset]
    if args.data_path is None:
        args.data_path = ds_cfg["data"]
    if args.video_path is None:
        args.video_path = ds_cfg["video"]
    if args.save_path is None:
        args.save_path = (
            f"outputs/{args.dataset}_{args.model}_direct_fps{args.fps}.json"
        )
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    print(f"{'='*70}")
    print(f"  {model_id}")
    print(f"  Dataset: {args.dataset}  fps (to processor): {args.fps}")
    print(f"  Data:   {args.data_path}")
    print(f"  Video:  {args.video_path}")
    print(f"  Output: {args.save_path}")
    print(f"{'='*70}")

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    device = next(model.parameters()).device

    with open(args.data_path) as f:
        video_list = json.load(f)
    if args.max_samples:
        video_list = video_list[:args.max_samples]

    responses = []
    if os.path.exists(args.save_path):
        with open(args.save_path, 'r') as f:
            responses = json.load(f)
        print(f"  Resuming: {len(responses)} done")
    processed_ids = {r["id"] for r in responses}

    pending = [v for v in video_list if v["id"] not in processed_ids]
    pbar = tqdm(pending, desc=f"Direct-{args.model}")
    debug_printed = False

    for item in pbar:
        vpath = resolve_video(args.video_path, item["video"])
        if vpath is None:
            responses.append({
                "id": item["id"],
                "response": "VIDEO_NOT_FOUND",
                "gt_start": item.get("start_time"),
                "gt_end": item.get("end_time"),
                "pred_start": 0,
                "pred_end": 0,
                "duration": item.get("duration"),
                "iou": 0.0,
                "parsed": False,
            })
            continue

        input_context = INPUT_FORMAT.format(item["query"])

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": vpath,
                        "fps": args.fps,
                    },
                    {"type": "text", "text": input_context},
                ],
            }
        ]

        try:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)

            if not debug_printed:
                if video_inputs:
                    shapes = [tuple(v.shape) for v in video_inputs]
                    n_passed = shapes[0][0] if shapes else 0
                    print(f"  [DEBUG] processor-sampled frame count: {n_passed}, "
                          f"video duration: {item.get('duration', 0):.2f}s, "
                          f"requested fps: {args.fps}")
                    print(f"  [DEBUG] video_inputs tensor shapes: {shapes}")
                else:
                    print(f"  [DEBUG] video_inputs empty after process_vision_info!")
                debug_printed = True

            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                )
            trimmed = [
                out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)
            ]
            response_text = processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
        except Exception as e:
            response_text = f"ERROR: {e}"

        match = re.search(
            r"from\s*(?:frame\s*)?(\d+)\s*to\s*(?:frame\s*)?(\d+)",
            response_text,
            re.IGNORECASE,
        )
        ps, pe = 0, 0
        parsed = False
        if match:
            ps = int(match.group(1))
            pe = int(match.group(2))
            if ps > pe:
                ps, pe = pe, ps
            if ps != pe:
                parsed = True

        gs = item.get("start_time")
        ge = item.get("end_time")
        iou_val = compute_iou(ps, pe, gs, ge)

        responses.append({
            "id": item["id"],
            "response": response_text,
            "gt_start": gs,
            "gt_end": ge,
            "pred_start": ps,
            "pred_end": pe,
            "duration": item.get("duration"),
            "iou": round(iou_val, 4),
            "parsed": parsed,
        })

        if len(responses) % 50 == 0:
            with open(args.save_path, 'w') as f:
                json.dump(responses, f, indent=2)
            ious = [r['iou'] for r in responses]
            pbar.set_postfix(miou=f"{np.mean(ious)*100:.2f}")

    with open(args.save_path, 'w') as f:
        json.dump(responses, f, indent=2)

    ious = np.array([r['iou'] for r in responses])
    n_parsed = sum(1 for r in responses if r.get('parsed', False))
    n_failed = len(responses) - n_parsed

    print(f"\n{'='*60}")
    print(f"  Results: {model_id}  |  {args.dataset}  |  ori-fps{args.fps}")
    print(f"  Samples: {len(responses)}")
    print(f"  mIoU:    {ious.mean()*100:.2f}")
    print(f"  R@0.3:   {(ious >= 0.3).mean()*100:.2f}")
    print(f"  R@0.5:   {(ious >= 0.5).mean()*100:.2f}")
    print(f"  R@0.7:   {(ious >= 0.7).mean()*100:.2f}")
    print(f"  Parsed:  {n_parsed} ({100*n_parsed/len(responses):.1f}%)")
    print(f"  Failed:  {n_failed} ({100*n_failed/len(responses):.1f}%)")
    print(f"  Saved:   {args.save_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
