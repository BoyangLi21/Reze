# Reproduce the paper

Run these commands from the repository root. Install `requirements.txt` and [prepare the dataset](dataset/README.md) first. The paper runs used Python 3.10 on Linux with a 48 GB NVIDIA GPU.

| Dataset | Models | Modes |
| --- | --- | --- |
| `charades` | `qwen2vl`, `qwen25vl`, `qwen3vl`, `internvl25`, `internvl3`, `internvl35`, `llava15` | REZE and Direct, except that the image-only LLaVA has no Direct baseline |
| `anet` | `qwen2vl`, `qwen25vl`, `qwen3vl`, `internvl3` | REZE and Direct |
| `qvh` | `qwen2vl`, `qwen25vl`, `qwen3vl`, `internvl3` | REZE and Direct |

### Charades-STA

```bash
python eval/main.py --dataset charades --model qwen25vl --mode reze
python eval/main.py --dataset charades --model qwen25vl --mode direct
python eval/metrics.py outputs/charades_qwen25vl_reze_seg3.0.json --expected 3720
```

To change the backbone, change `--model`. Qwen REZE uses 3-second clips at 2 fps. For a small run with a different clip length, keep the output separate:

```bash
python eval/main.py --dataset charades --model qwen25vl --mode reze --max_samples 10 --seg_len 4 --output_dir outputs/short-run
```

### ActivityNet Captions

All four backbones use the full val_2 split (17,031 queries). Qwen2-VL Direct returns frame numbers; the paper setting is 2 fps.

```bash
python eval/main.py --dataset anet --model qwen25vl --mode reze
python eval/main.py --dataset anet --model qwen2vl --mode direct --fps 2
python eval/metrics.py outputs/anet_qwen25vl_reze_seg3.0.json --expected 17031
```

InternVL3 saves its two runs separately. Score them together after both finish:

```bash
python eval/main.py --dataset anet --model internvl3 --mode direct
python eval/main.py --dataset anet --model internvl3 --mode reze
python -m eval.model.internvl_activitynet report --annotations eval/dataset/activitynet/annotations/anet_val2_test.json --output outputs/anet-internvl3
```

### QVHighlights

Each run writes one JSONL file with predictions for both moment retrieval and highlight detection. Use the test annotations with ground truth, not the unlabeled release file.

```bash
python eval/main.py --dataset qvh --model qwen25vl --mode reze
python eval/main.py --dataset qvh --model qwen25vl --mode direct

git clone https://github.com/jayleicn/moment_detr
cd moment_detr
python -m standalone_eval.eval --submission_path ../outputs/qvh_qwen25vl_reze.jsonl \
  --gt_path ../eval/dataset/qvhighlights/annotations/highlight_test_with_gt.jsonl \
  --save_path ../outputs/qvh_qwen25vl_reze_metrics.json
```

### A video of your own

This runs Qwen2.5-VL on one video and saves the clip scores and predicted interval (in seconds):

```bash
python -m eval.score_video --video example.mp4 --query "The person opens the cupboard." --out outputs/event.json
```
