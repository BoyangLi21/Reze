"""Reproduce the paired InternVL3-8B comparison on ActivityNet Captions val_2."""
import argparse
import hashlib
import json
import math
import random
from functools import lru_cache
from pathlib import Path


SEED = 20261028
MODEL = "OpenGVLab/InternVL3-8B"
REVISION = "853e3a797a661694b1b8ece0cb72dc2b23e3dac9"
VIDEO_IDS = Path(__file__).with_name("splits") / "activitynet-val2-videos.txt"
SPLITS = {
    "full": (17031, "33b4a9c9910617ab70800abf9d4cd4d2a6f95f135b5f51b13f3dffe7af3b8460"),
    "subset": (4000, "51134730f2dd89ee639589968ac7ad3d93e638a13fd3b59b3f2f834194070bfb"),
}


def queries(path, split):
    raw = json.loads(path.read_text(encoding="utf-8"))
    videos = set(VIDEO_IDS.read_text().splitlines())
    if isinstance(raw, dict):
        raw = [dict(r, video_id=k) for k, r in raw.items()]
    rows = []
    for r in raw:
        if "sentences" not in r:
            if Path(r["video"]).stem in videos:
                rows.append(r)
            continue
        vid = r["video_id"]
        if vid not in videos:
            continue
        if len(r["sentences"]) != len(r["timestamps"]):
            raise ValueError(f"Missing sentence or timestamp for {vid}")
        for i, (q, (s, e)) in enumerate(zip(r["sentences"], r["timestamps"])):
            rows.append(dict(id=f"{vid}_{i}", video=vid, query=q, duration=r["duration"],
                             start_time=s, end_time=e))
    rows.sort(key=lambda r: r["id"])
    random.Random(SEED).shuffle(rows)
    for name in ("full", split):
        n, expected = SPLITS[name]
        ids = sorted(r["id"] for r in (rows if name == "full" else rows[:n]))
        if len(ids) != n or hashlib.sha256("\n".join(ids).encode()).hexdigest() != expected:
            raise ValueError(f"Query IDs do not match the published {name} split")
    n = SPLITS[split][0]
    return [r for i in range(0, n, 2000)
            for r in sorted(rows[i:min(i+2000, n)], key=lambda r: (r["video"], r["id"]))]


def predictions(path, arm):
    result = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["arm"] != arm or r["id"] in result:
                raise ValueError(f"Mixed arms or duplicate query ID in {path}: {r['id']}")
            if not all(map(math.isfinite, r["pred"])) or len(r["pred"]) != 2:
                raise ValueError(f"Invalid interval for {r['id']}")
            result[r["id"]] = r["pred"]
    return result


def report(rows, directory):
    for arm in ("direct", "reze"):
        pred = predictions(directory / arm / "predictions.jsonl", arm)
        scores = []
        for r in rows:
            s, e = pred[r["id"]]  # A missing prediction is an incomplete run, not a zero.
            g, h = r["start_time"], r["end_time"]
            union = max(e, h) - min(s, g)
            scores.append(max(0, min(e, h) - max(s, g)) / union if union > 0 else 0.)
        n = len(scores)
        print(f"{arm}: {n:,} queries, mIoU {100*sum(scores)/n:.2f}", end="")
        for t in (.3, .5, .7):
            print(f", R@{t} {100*sum(v >= t for v in scores)/n:.2f}", end="")
        print()


def run(rows, directory, video_dir, arm):
    from reproduction.backbones import internvl35 as shared  # Shared prompts, parser and readout.
    from PIL import Image
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import cv2
    import numpy as np

    out = directory / arm / "predictions.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = predictions(out, arm) if out.exists() else {}
    pending = [r for r in rows if r["id"] not in done]
    if not pending:
        return
    reze = arm == "reze"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    yes, = tok.encode("Yes", add_special_tokens=False)
    no, = tok.encode("No", add_special_tokens=False)
    llm = LLM(model=MODEL, revision=REVISION, trust_remote_code=True, dtype="bfloat16",
              max_model_len=32768, max_num_seqs=4 if reze else 1, seed=SEED,
              gpu_memory_utilization=.75, enable_prefix_caching=False,
              limit_mm_per_prompt={"image": 8 if reze else 64},
              mm_processor_kwargs={"max_dynamic_patch": 1})
    params = (SamplingParams(temperature=0, max_tokens=1, logprobs=20) if reze
              else SamplingParams(temperature=0, max_tokens=128))

    def job(frames, user):
        chat = ([{"role": "system", "content": shared.P3_SYSTEM}] if reze else [])
        chat.append({"role": "user", "content": user})
        return dict(prompt=tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True),
                    multi_modal_data={"image": frames})

    @lru_cache(maxsize=1)
    def clips(path, duration):
        batches, spans = [], []
        for t in range(0, math.ceil(duration), 3):
            end = min(t + 3., duration)
            if end - t > .3:
                frames = shared.extract_segment_frames(str(path), t, end, 2.)
                if frames:
                    batches.append(frames)
                    spans.append([t, end])
        if not spans:
            raise ValueError(f"No decodable clips in {path}")
        return batches, spans

    with out.open("a", encoding="utf-8") as f:
        for r in pending:
            stem = Path(r["video"]).stem
            path = next((p for p in (video_dir / r["video"], video_dir / (stem + ".mp4"),
                                     video_dir / (stem + ".mkv"), video_dir / (stem + ".webm"))
                         if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(stem)
            q, dur = r["query"], r["duration"]
            if reze:
                batches, spans = clips(path, dur)
                scores = []
                for i in range(0, len(spans), 4):
                    jobs = [job(ff, "<image>\n"*len(ff) +
                                f"Action: {q}\nIs this action CLEARLY occurring in these {len(ff)} frames? Answer:")
                            for ff in batches[i:i+4]]
                    for o in llm.generate(jobs, params, use_tqdm=False):
                        scores.append(shared.extract_pyes(o.outputs[0].logprobs[0], yes, no))
                pred = shared.cusum_extract(shared.segments_to_curve(scores, spans, dur), dur)
            else:
                cap = cv2.VideoCapture(str(path))
                try:
                    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if not (fps > 0 and count > 0):
                        raise ValueError(f"Cannot read {path}")
                    length = count / fps
                    times = np.linspace(0, length, min(64, max(1, int(length*2))), endpoint=False)
                    frames, labels = [], []
                    for t in times:
                        idx = int(t * fps)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError(f"Cannot read frame {idx} of {path}")
                        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                        labels.append(f"Frame at {idx/fps:.3f} seconds: <image>\n")
                finally:
                    cap.release()
                user = "".join(labels) + f"Video duration: {length:.3f} seconds.\n" + shared.ZS_PROMPT.format(query=q)
                result = llm.generate([job(frames, user)], params, use_tqdm=False)[0]
                pred = shared.extract_timestamps(result.outputs[0].text, dur)
            print(json.dumps(dict(id=r["id"], arm=arm, pred=pred)), file=f, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["run", "report"])
    cli.add_argument("--annotations", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--split", choices=SPLITS, default="full")
    cli.add_argument("--videos", type=Path)
    cli.add_argument("--arm", choices=["direct", "reze"])
    a = cli.parse_args()
    if a.action == "run" and (a.videos is None or not a.arm):
        cli.error("run needs --videos and --arm")
    rows = queries(a.annotations, a.split)
    if a.action == "report":
        report(rows, a.output)
    else:
        run(rows, a.output, a.videos, a.arm)


if __name__ == "__main__":
    main()
