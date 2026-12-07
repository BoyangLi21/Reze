# Reproducing REZE

## Installation

```bash
git clone https://github.com/BoyangLi21/Reze && cd Reze
pip install -r requirements.txt        # readouts and evaluation, CPU only
pip install -r requirements-gpu.txt    # inference: vLLM 0.15.0, Transformers 4.57.6
```

For GPU inference we used Python 3.10 and a 48 GB GPU. Weights are downloaded from Hugging Face on first use.

## Quick start

No GPU is needed to see what the three readouts do:

```bash
python -m reze examples/clip_scores.json --task single      # [6.0, 16.0]
python -m reze examples/clip_scores.json --task multiple    # ranked [start, end, score]
python -m reze examples/clip_scores.json --task highlight   # one score per 2 seconds
```

Ground a query in your own video (GPU):

```bash
python -m reze.score --video example.mp4 --query "The person opens the cupboard." --out scores.json
python -m reze scores.json --task single
```

## Data

See [data/README.md](../data/README.md) for the expected layout and download links. Run the commands below from the repository root.

## Running the benchmarks

Run every command from the repository root. With the data in place, no path arguments are needed. Use a separate output path when changing the model or sampling rate.

### Charades-STA

```bash
# REZE with a Qwen backbone: qwen2vl, qwen25vl or qwen3vl              (about 4 hours)
python reproduction/backbones/qwen.py --model qwen25vl --mode reze --dataset charades

# Direct with the same backbone
python reproduction/backbones/qwen.py --model qwen25vl --mode direct --dataset charades

# Evaluate
python reproduction/eval_single.py outputs/charades_qwen25vl_reze_seg3.0.json --expected 3720
```

| Backbone | Command |
| --- | --- |
| InternVL3-8B | `python reproduction/backbones/internvl.py --model internvl3 --mode reze --dataset charades` |
| InternVL2.5-8B | `python reproduction/backbones/internvl.py --model internvl25 --mode reze --dataset charades` |
| InternVL3.5-8B | `python reproduction/backbones/internvl35.py --mode reze` |
| LLaVA-1.5-7B | `python reproduction/backbones/llava15.py` |

### ActivityNet Captions

```bash
python reproduction/backbones/qwen.py --model qwen25vl --mode reze --dataset anet
python reproduction/eval_single.py outputs/anet_qwen25vl_reze_seg3.0.json --expected 17031
```

For Qwen2-VL-7B Direct, use the frame-number runner at **2 fps** to match the table. Omitting `--fps 2` selects 1 fps. This flag changes the sampled input; the runner does not rescale its parsed numbers.

```bash
python reproduction/backbones/qwen2_direct.py --dataset anet --fps 2
```

InternVL3-8B has its own runner, which evaluates Direct and REZE on the same queries:

```bash
for ARM in direct reze; do
  python -m reproduction.activitynet run --arm "$ARM" \
    --annotations data/activitynet/annotations/anet_val2_test.json \
    --videos data/activitynet/videos --output outputs/anet-internvl3
done
python -m reproduction.activitynet report \
  --annotations data/activitynet/annotations/anet_val2_test.json --output outputs/anet-internvl3
```

### QVHighlights

```bash
# qwen25vl or qwen3vl                                                  (about 9 hours)
python -m reproduction.qvh --model qwen25vl --mode reze --out outputs/qvh_qwen25vl_reze.jsonl

# qwen2vl or internvl3
python -m reproduction.qvh_other --model internvl3 --mode reze --out outputs/qvh_internvl3_reze.jsonl
```

One output file serves both tasks: `pred_relevant_windows` for moment retrieval and `pred_saliency_scores` for highlight detection. Score it with the official evaluator:

```bash
git clone https://github.com/jayleicn/moment_detr
cd moment_detr
python -m standalone_eval.eval --submission_path ../outputs/qvh_qwen25vl_reze.jsonl \
  --gt_path ../data/qvhighlights/annotations/highlight_test_with_gt.jsonl \
  --save_path ../outputs/qvh_qwen25vl_reze_metrics.json
```

## Check saved predictions

```bash
python reproduction/eval_single.py results/charades/charades_qwen25vl_reze_seg3.0.json --expected 3720
python ablations/sigma_sweep.py results/charades/charades_qwen25vl_reze_seg3.0.json --out outputs/sigma
python -m unittest discover -s tests
```

The first command should print 54.22 mIoU. See the [example outputs](../results/README.md) and [ablation guide](../ablations/README.md) for the other files.
