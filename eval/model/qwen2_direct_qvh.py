"""Qwen2-VL Direct inference on QVHighlights.

The duration-aware prompt and parsing rules correspond to Appendix A. This
script writes predictions in the released QVHighlights evaluation schema.
"""

import os
import re
import cv2
import json
import math
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

from vllm import LLM, SamplingParams
from transformers import AutoProcessor


SALIENCY_CLIP_LEN = 2.0
MAX_WINDOWS = 10


def load_qvh(path):
    items = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else list(data.values())
    return items


def resolve_video(video_dir, vid):
    for ext in [".mp4", ".mkv", ".webm", ".mov"]:
        p = os.path.join(video_dir, f"{vid}{ext}")
        if os.path.exists(p):
            return p

    p = os.path.join(video_dir, vid)
    if os.path.exists(p):
        return p

    return None


def load_done_qids(path):
    done = set()
    if not os.path.exists(path):
        return done

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                done.add(str(obj["qid"]))
            except Exception:
                pass
    return done


def get_video_duration(vpath):
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return 0.0

    fps = cap.get(cv2.CAP_PROP_FPS)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or nf <= 0:
        return 0.0
    return float(nf / fps)


def extract_video_frames_by_fps(vpath, sample_fps=2.0, max_frames=None):
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return [], 0.0

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if src_fps <= 0 or nf <= 0:
        cap.release()
        return [], 0.0

    duration = nf / src_fps
    n = max(1, int(duration * sample_fps))

    if max_frames is not None and max_frames > 0:
        n = min(n, max_frames)

    times = np.linspace(0.0, duration, n, endpoint=False)

    frames = []
    for t in times:
        frame_idx = int(t * src_fps)
        frame_idx = max(0, min(frame_idx, nf - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))

    cap.release()
    return frames, float(duration)


def build_direct_prompt(query, duration):
    return (
        f"You are given a clipped video. Its duration is {duration:.2f} seconds.\n"
        f"All timestamps must be relative to THIS clipped video, not the original source video.\n"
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


def build_chat_prompt(processor, user_text):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": user_text},
            ],
        }
    ]

    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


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
                s, e = float(s_str), float(e_str)
            except ValueError:
                continue
            pairs.append((s, e))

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
        duplicate = False
        for u in uniq:
            if abs(w[0] - u[0]) < 0.5 and abs(w[1] - u[1]) < 0.5:
                duplicate = True
                break
        if not duplicate:
            uniq.append(w)

    return uniq[:max_windows]


def windows_to_saliency(windows, duration, clip_len=SALIENCY_CLIP_LEN):
    n_clips = int(math.ceil(duration / clip_len))
    sal = [0.0] * n_clips

    for w in windows:
        s, e = float(w[0]), float(w[1])
        sc = float(w[2]) if len(w) > 2 else 1.0

        for k in range(n_clips):
            cs = k * clip_len
            ce = min((k + 1) * clip_len, duration)

            if max(s, cs) < min(e, ce):
                sal[k] = max(sal[k], sc)

    return sal


def batch_direct_video(llm, processor, requests, max_tokens=256):
    if not requests:
        return []

    inputs = []

    for req in requests:
        prompt_text = build_direct_prompt(req["query"], req["duration"])
        prompt = build_chat_prompt(processor, prompt_text)

        inputs.append(
            {
                "prompt": prompt,
                "multi_modal_data": {
                    "video": req["frames"],
                },
            }
        )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
    )

    outputs = llm.generate(
        inputs,
        sampling_params=sampling_params,
        use_tqdm=False,
    )

    return [o.outputs[0].text for o in outputs]


def main(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", default="eval/dataset/qvhighlights/annotations/highlight_test_with_gt.jsonl")
    parser.add_argument("--video_dir", default="eval/dataset/qvhighlights/videos")
    parser.add_argument("--out", default="outputs/qvh_qwen2vl_direct.jsonl")

    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--sample_fps", type=float, default=2.0)
    parser.add_argument("--max_frames", type=int, default=None)

    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_model_len", type=int, default=32768)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--max_num_seqs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)

    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)

    args = parser.parse_args(argv)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print("=" * 100)
    print("QVHighlights Direct vLLM Video Eval")
    print(f"model={args.model}")
    print(f"data_path={args.data_path}")
    print(f"video_dir={args.video_dir}")
    print(f"out={args.out}")
    print(f"sample_fps={args.sample_fps}")
    print(f"max_frames={args.max_frames}")
    print(f"max_model_len={args.max_model_len}")
    print("=" * 100)

    print(f"Loading {args.model} ...")

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        limit_mm_per_prompt={"video": 1},
        mm_processor_kwargs={"fps": args.sample_fps},
        enforce_eager=args.enforce_eager,
        disable_log_stats=True,
    )

    processor = AutoProcessor.from_pretrained(
        args.model,
        trust_remote_code=True,
    )

    items = load_qvh(args.data_path)
    if args.max_samples is not None:
        items = items[:args.max_samples]

    print(f"Loaded queries: {len(items)}")

    by_video = {}
    for item in items:
        by_video.setdefault(item["vid"], []).append(item)

    print(f"Unique videos: {len(by_video)}")

    done = load_done_qids(args.out)
    if done:
        print(f"Resume: {len(done)} qids already done")

    fout = open(args.out, "a", encoding="utf-8", buffering=1)

    try:
        pbar = tqdm(total=len(items), desc="qids")

        for vid, q_items in by_video.items():
            pending = [q for q in q_items if str(q["qid"]) not in done]
            if not pending:
                pbar.update(len(q_items))
                continue

            vpath = resolve_video(args.video_dir, vid)
            if vpath is None:
                print(f"[WARN] missing video for vid={vid}")
                pbar.update(len(q_items))
                continue

            frames, duration = extract_video_frames_by_fps(
                vpath,
                sample_fps=args.sample_fps,
                max_frames=args.max_frames,
            )

            if not frames or duration <= 0:
                print(f"[WARN] bad video vid={vid}, path={vpath}")
                pbar.update(len(q_items))
                continue

            print(
                f"[video] vid={vid} duration={duration:.2f}s "
                f"frames={len(frames)} queries={len(pending)}"
            )

            requests = []
            for q in pending:
                requests.append(
                    {
                        "frames": frames,
                        "query": q["query"],
                        "duration": duration,
                    }
                )

            raws = []
            for i in range(0, len(requests), args.batch_size):
                batch = requests[i:i + args.batch_size]
                batch_raws = batch_direct_video(
                    llm,
                    processor,
                    batch,
                    max_tokens=256,
                )
                raws.extend(batch_raws)

            for q, raw in zip(pending, raws):
                windows = parse_direct_response(raw, duration)

                if not windows:
                    windows = [[0.0, round(duration, 2), 0.0]]

                saliency = windows_to_saliency(
                    windows,
                    duration,
                    clip_len=SALIENCY_CLIP_LEN,
                )

                obj = {
                    "qid": q["qid"],
                    "query": q["query"],
                    "vid": vid,
                    "pred_relevant_windows": windows,
                    "pred_saliency_scores": saliency,
                    "direct_raw": raw[:500],
                }

                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                done.add(str(q["qid"]))

            pbar.update(len(q_items))

        pbar.close()

    finally:
        fout.close()

    print("\nWrote:")
    print(f"  {args.out}")

    print("\nRun eval:")
    print("  python moment_detr/standalone_eval/eval.py \\")
    print(f"    --submission_path {args.out} \\")
    print(f"    --gt_path {args.data_path} \\")
    print("    --save_path preds/qvh_direct_qwen2vl_vllm_video_metrics.json")


if __name__ == "__main__":
    main()
