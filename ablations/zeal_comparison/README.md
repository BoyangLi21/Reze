# ZEAL on Charades-STA

Both methods use Qwen2.5-VL-7B and the same frames at 1 fps. We give ZEAL the full query in place of an action category. The model describes the action and its start and end, then scores the matching frames. ZEAL combines the frame and CLIP scores using its original proposal settings. REZE scores the event in each clip and finds the interval from these scores.

| Method | mIoU | R@0.3 | R@0.5 | R@0.7 |
| --- | ---: | ---: | ---: | ---: |
| REZE, 1 fps | 51.65 | 77.02 | 56.18 | 30.97 |
| ZEAL, adapted to queries | 24.34 | 37.66 | 16.08 | 4.65 |

These are all 3,720 test queries. REZE's 54.22 in the main table uses six frames per clip; here it uses three to match ZEAL.

**Score the saved predictions.** Set `C` to the `controls` directory from the prediction archive. Run from the repository root:

```bash
C=reze_predictions/controls
python ablations/zeal_comparison/evaluate.py --root "$C"
```

**Run inference.** You need the [ZEAL code](https://github.com/josaklil-ai/zeal) at commit `60d2a3864efef12964b93989845d7a063f06e19e`, its EVA02-E-14-plus CLIP checkpoint, OpenCLIP 2.31.0, and a local Qwen2.5-VL-7B-Instruct checkpoint. Set `ZEAL`, `EVA` and `MODEL` to those paths. Use a fresh directory for the new predictions:

```bash
W=outputs/charades-zeal
mkdir -p "$W"
cp -r "$C/manifests" "$W/"
python ablations/zeal_comparison/run_reze_1fps.py --root "$W" --manifest "$W/manifests/charades_full3720.jsonl" \
  --checkpoint "$MODEL" --zeal-source "$ZEAL/stage1_gen_vlm_queries.py" --out "$W/runs/charades_full3720_v2"
python ablations/zeal_comparison/run_zeal.py --root "$W" --manifest "$W/manifests/charades_full3720.jsonl" \
  --zeal-dir "$ZEAL" --weights "$EVA" --out "$W/runs/zeal_charades_full3720_v1"
python ablations/zeal_comparison/evaluate.py --root "$W"
```
