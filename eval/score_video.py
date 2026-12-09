"""Score one video/query pair using Qwen2.5-VL and write reusable clip scores."""
import argparse
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--prompt", choices=["action", "highlight"], default="action")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.video.is_file() or not args.query.strip():
        p.error("Provide an existing video and a nonempty query")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from .model.qwen import P3_SYSTEM
    from .model.qwen_qvh import SYSTEM_REZE, build_user_reze, extract_pyes, extract_segment_frames, get_video_duration
    from .readouts import decode
    duration = get_video_duration(str(args.video))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Could not read the video duration")
    proc = AutoProcessor.from_pretrained(args.model)
    yes, no = (proc.tokenizer.encode(s, add_special_tokens=False) for s in ("Yes", "No"))
    if len(yes) != 1 or len(no) != 1:
        raise ValueError("This scoring interface requires one token each for Yes and No")
    engine = LLM(model=args.model, dtype="bfloat16", max_model_len=8192,
                 gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 8})
    params = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    scores, segments, batch = [], [], []
    def flush():
        for item in engine.generate(batch, params, use_tqdm=False):
            scores.append(extract_pyes(item.outputs[0].logprobs[0], yes[0], no[0]))
        batch.clear()
    for i in range(math.ceil(duration / 3)):
        s, e = 3*i, min(3*i+3, duration)
        if args.prompt == "action" and e-s <= 0.3:
            continue
        frames = extract_segment_frames(str(args.video), s, e)
        if not frames:
            raise ValueError(f"No frames decoded at {s}-{e}s")
        n = len(frames)
        prompt = (f"Action: {args.query}\nIs this action CLEARLY occurring in these {n} frames? Answer:"
                  if args.prompt == "action" else build_user_reze(args.query, n))
        msgs = [{"role":"system","content":P3_SYSTEM if args.prompt == "action" else SYSTEM_REZE},
                {"role":"user","content":[{"type":"image"} for _ in frames]+[{"type":"text","text":prompt}]}]
        batch.append({"prompt":proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                      "multi_modal_data":{"image":frames}})
        segments.append([s,e])
        if len(batch) == 8:
            flush()
    if batch:
        flush()
    if len(scores) != len(segments) or not scores:
        raise RuntimeError("No scores or incomplete output")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(duration=duration, segments=segments, scores=scores,
        query=args.query, model=args.model, prompt=args.prompt,
        prediction=decode(segments, scores, duration, "single" if args.prompt == "action" else "multiple")),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
