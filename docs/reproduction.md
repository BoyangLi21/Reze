# Reproducing REZE

## Data and input format

Obtain videos and annotations from their original benchmark distributors, observing their access terms. This repository includes neither model weights nor any benchmark videos or labels. Use the same split and video cut as the paper: Charades-STA test (3720 queries), ActivityNet Captions val_2 (17031), and QVHighlights test (1542).

For the single-interval runners, supply a JSON array with one object per query. Each object has `id`, `video`, `query`, `duration`, `start_time`, and `end_time`. All times are seconds. The last two fields are evaluation labels, not text sent to the VLM. For QVHighlights use benchmark JSONL with `qid`, `vid`, `duration`, and `query`; use the benchmark evaluator for the corresponding split.

## Batch inference

Run from the repository root. Replace paths below with locations on your system.

```bash
python reproduction/backbones/qwen.py --dataset charades --model qwen25vl --mode bp --data_path data/charades_test.json --video_dir data/charades --output_dir outputs/charades
python reproduction/backbones/internvl.py --dataset charades --model internvl3 --mode bp --data_path data/charades_test.json --video_dir data/charades --output_dir outputs/internvl3
python -m reproduction.qvh --model qwen25vl --mode reze --data_path data/qvh_test.jsonl --video_dir data/qvh --out outputs/qvh.jsonl
```

In the single-interval runners `bp` is REZE; `zs` is Direct when supported. The native Qwen2 Direct implementation is in `qwen2_direct.py`. LLaVA-1.5 uses its own image-only path; do not substitute a video prompt. See each runner's `--help` for accepted settings. Use a separate output directory for each protocol and check the returned count against the split size before reporting metrics. For QVHighlights evaluation see the [official evaluator](https://github.com/jayleicn/moment_detr/tree/main/standalone_eval).

## ActivityNet Captions with InternVL3-8B

The camera-ready comparison uses all 17,031 queries from the paper's `val_2` evaluation. The 4,000-query rebuttal subset was chosen before inference: we sorted the query IDs, shuffled with seed 20261028 and took the first 4,000. Both methods use the same IDs. Grouping queries by video within each block of 2,000 only changes the processing order.

From the repository root, point `ANN` to the ActivityNet Captions `val_2` annotations (video-keyed JSON, a list with `video_id`, or the flat format above). The runner uses the published [list of video IDs](../reproduction/splits/activitynet-val2-videos.txt) and checks the query IDs before loading the model. In flat files the query ID is the video ID, an underscore and the zero-based sentence index, e.g. `v_--6bJUbfpnQ_2`. Put the matching video files in `VIDEOS`, named by video ID.

```bash
python -m pip install -r requirements-gpu.txt
ANN=data/activitynet/val_2.json
VIDEOS=data/activitynet/videos
OUT=outputs/activitynet-internvl3

for ARM in direct reze; do
  python -m reproduction.activitynet run --arm "$ARM" --split full \
    --annotations "$ANN" --videos "$VIDEOS" --output "$OUT" || exit 1
done
```

Direct takes up to 64 frames spaced across the whole video and receives the sampled frame times in seconds. REZE instead scores consecutive 3-second clips at 2 fps. Both use the same frozen InternVL3-8B checkpoint. The runner saves one prediction per query in `$OUT/{direct,reze}/predictions.jsonl`. An interrupted run resumes from the saved IDs; use a fresh output directory if you change the model, input videos or protocol.

Score **both splits from the same predictions**, without a GPU:

```bash
python -m reproduction.activitynet report --split full   --annotations "$ANN" --output "$OUT"
python -m reproduction.activitynet report --split subset --annotations "$ANN" --output "$OUT"
```

The report recomputes interval IoU against the annotations and stops if either method is missing a requested query. To reproduce only the rebuttal result, use `--split subset` for both inference runs and for the report. You can later run `--split full` in the same output directory to finish the remaining 13,031 queries per method.

## What the three outputs compute

| Output | Readout |
| --- | --- |
| Single moment | Average overlapping clip scores on a 1-second grid. Smooth with a Gaussian of width max(1, grid length / 15), subtract the mean and return the contiguous interval with the largest sum. |
| Multiple moments | Smooth with a fixed 3-second Gaussian, apply Otsu's threshold on that video's curve and collect consecutive bins above it. Rank intervals of at least two seconds by total score above the threshold. Keep up to ten. |
| Highlights | Average the **unsmoothed** grid values in consecutive two-second bins. |

To reproduce stored predictions, retain the original grid conventions: the single and highlight paths truncate fractional grid length; the multi-interval evaluation rounds it. The vLLM scorer requests the top 20 first-token log probabilities. If both answer tokens appear it normalises over Yes and No; if only Yes appears it uses its returned probability, otherwise zero. This fallback matters when matching the archived scores.

## Checks and ablations

```bash
python -m unittest discover -s tests
python reproduction/eval_single.py outputs/charades/charades_qwen25vl_bp_seg3.0.json --expected 3720
python reproduction/ablations/sigma_sweep.py outputs/charades/charades_qwen25vl_bp_seg3.0.json --out outputs/sigma
```

The smoothing ablation consumes saved scores; it does not call a VLM. The compact readout was compared query by query with saved outputs: all 3720 Qwen3-VL-8B Charades intervals, all 1542 Qwen2.5-VL-7B QVHighlights ranked-window outputs, and all 1542 corresponding highlight vectors matched at the stored precision. This checks the decoder, not a fresh GPU end-to-end run or latency. Benchmark runners with pretrained checkpoints may require model-specific dependencies.
