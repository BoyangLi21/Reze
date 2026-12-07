# Highlight detection at similar cost

Does REZE still win if Direct can give each clip a score instead of a yes or no? We kept Direct's full-video input and asked Qwen2.5-VL-7B to rate each two-second clip from 0 to 4 in one response. Its score is the expected rating over those five tokens. For REZE, sampling three frames per clip brings the visual token count close to Direct's.

All four rows come from the same run on the 1,542 QVHighlights test queries. Direct's interval baseline assigns 1 inside a predicted interval and 0 outside.

| Setting | Visual tokens/query | Seconds/query | HD mAP | HIT@1 |
| --- | ---: | ---: | ---: | ---: |
| Direct, intervals | 31.2k | 11.52 | 24.27 | 33.59 |
| Direct, continuous scores | 31.2k | 15.20 | 16.49 | 16.60 |
| REZE, 3 frames/clip (1 fps) | 31.3k | 15.95 | 43.00 | 72.76 |
| REZE, 6 frames/clip (2 fps) | 62.5k | 21.09 | 42.14 | 70.10 |

The paper's main table uses its original predictions: 24.03 HD mAP for Direct and 42.21 for six-frame REZE. The main table does not use the timings above.

From the repository root, set `C` to the `controls` directory from the prediction archive. To score the saved predictions, install scikit-learn and put the labelled test file in [data/qvhighlights](../../data/qvhighlights/README.md).

```bash
C=reze_predictions/controls
python ablations/hd_matched_cost/evaluate.py --root "$C" --run "$C/runs/qvh_full1542_v4"
```

To run inference on a GPU, set `MODEL` to a local Qwen2.5-VL-7B-Instruct checkpoint. Use a fresh output directory:

```bash
python ablations/hd_matched_cost/run.py --root "$C" --manifest "$C/manifests/qvh_full1542.jsonl" \
  --checkpoint "$MODEL" --out outputs/qvh-controls
python ablations/hd_matched_cost/evaluate.py --root "$C" --run outputs/qvh-controls
```
