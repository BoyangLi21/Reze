"""Sample video frames and build the questions we ask Qwen."""
import math
import cv2
import numpy as np
from PIL import Image

SAMPLE_FPS = 2.0

P3_SYSTEM = (
    "You are a strict video action verifier.\n"
    "Your default answer is 'No'. You should answer 'Yes' ONLY if you are highly "
    "confident that the described action is clearly and actively occurring in the frames.\n"
    "If there is any doubt, answer 'No'.\n"
    "Output: Single word 'Yes' or 'No'."
)

SYSTEM_REZE = (
    "You are a strict video content verifier. Your default answer is 'No'. "
    "Answer 'Yes' ONLY if you are highly confident the described content is "
    "clearly depicted in the frames. If there is any doubt, answer 'No'. "
    "Output: a single word 'Yes' or 'No'."
)


def build_user_reze(query, n_frames):
    return (f"Description: {query}\nIs this content CLEARLY depicted in "
            f"these {n_frames} frames? Answer:")


def extract_pyes(logprobs_dict, yes_id, no_id):
    if logprobs_dict is None:
        return 0.0
    y = logprobs_dict.get(yes_id)
    n = logprobs_dict.get(no_id)
    if y is not None and n is not None:
        m = max(y.logprob, n.logprob)
        ey, en = math.exp(y.logprob - m), math.exp(n.logprob - m)
        return ey / (ey + en)
    # vLLM only returns the top 20 tokens. If No is missing, keep the reported Yes probability.
    if y is not None:
        return math.exp(y.logprob)
    return 0.0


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
