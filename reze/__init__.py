"""Recognition-Based Zero-Shot Extraction."""
import math
from .readouts import segments_to_curve, cusum_extract, multi_curve, otsu_windows, curve_to_saliency


def decode(segments, scores, duration, task):
    """Read out single, multiple or highlight predictions from ordered clip scores."""
    if not math.isfinite(duration) or duration <= 0 or not len(scores) or len(scores) != len(segments):
        raise ValueError("Expected a positive duration and one score per segment")
    if any(not math.isfinite(x) for x in scores) or any(
        # Archived segment endpoints were rounded to 0.01 s, durations to 0.001 s.
        not 0 <= s < e <= duration + 0.006 for s, e in segments
    ):
        raise ValueError("Invalid score or segment")
    if task == "single":
        return list(cusum_extract(segments_to_curve(scores, segments, duration), duration))
    if task == "multiple":
        return otsu_windows(multi_curve(scores, segments, duration), 1.0, duration, 3.0)
    if task == "highlight":
        return curve_to_saliency(segments_to_curve(scores, segments, duration), duration)
    raise ValueError("task must be single, multiple or highlight")
