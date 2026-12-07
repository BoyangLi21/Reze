# Example outputs

A few per-query outputs from the paper, in exactly the format the runners write.

| File | Benchmark | Backbone | Method | Result |
| --- | --- | --- | --- | --- |
| `charades/charades_qwen25vl_reze_seg3.0.json` | Charades-STA | Qwen2.5-VL-7B | REZE | 54.22 mIoU |
| `charades/charades_internvl3_reze_seg3.0.json` | Charades-STA | InternVL3-8B | REZE | 52.91 mIoU |
| `charades/charades_internvl3_direct_fps2.0.json` | Charades-STA | InternVL3-8B | Direct | 20.16 mIoU |
| `qvhighlights/qvh_qwen25vl_reze.jsonl` | QVHighlights test | Qwen2.5-VL-7B | REZE | 40.32 MR mAP, 42.21 HD mAP |

```bash
python reproduction/eval_single.py results/charades/charades_qwen25vl_reze_seg3.0.json --expected 3720
```

A REZE record stores the clip boundaries (`segments`), the clip scores (`scores`) and the predicted interval. A QVHighlights record stores `segs`, `seg_scores`, the ranked windows and the highlight scores.

For the additional comparisons, unpack `reze_predictions.zip` at the repository root. The commands use `reze_predictions/controls/` for the query lists, saved predictions and scoring helpers.
