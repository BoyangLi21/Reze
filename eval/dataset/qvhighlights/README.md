# QVHighlights

```text
eval/dataset/qvhighlights/
├── annotations/highlight_test_with_gt.jsonl   add this file: 1,542 test queries with labels
└── videos/                                    add the clips here: <vid>.mp4
```

1. Download the raw videos linked in the [Moment-DETR repository](https://github.com/jayleicn/moment_detr) and put the clips in `eval/dataset/qvhighlights/videos/`. A clip is named after its `vid` field, for example `_6hnl_BrFvs_360.0_510.0.mp4`.
2. Download [highlight_test_with_gt.jsonl](https://github.com/jayleicn/moment_detr/blob/main/data/highlight_test_with_gt.jsonl) into `eval/dataset/qvhighlights/annotations/`. The similarly named `highlight_test_release.jsonl` has no labels.

Run and evaluate:

```bash
python eval/main.py --dataset qvh --model qwen25vl --mode reze --out outputs/qvh_qwen25vl_reze.jsonl

git clone https://github.com/jayleicn/moment_detr && cd moment_detr
python -m standalone_eval.eval --submission_path ../outputs/qvh_qwen25vl_reze.jsonl \
  --gt_path ../eval/dataset/qvhighlights/annotations/highlight_test_with_gt.jsonl \
  --save_path ../outputs/qvh_qwen25vl_reze_metrics.json
```
