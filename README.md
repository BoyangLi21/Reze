# REZE: Recognition-Based Zero-Shot Extraction for Video Temporal Grounding

**AAAI 2027** · Boyang Li, Chenhui Gou, Jianfei Cai · [Paper](https://arxiv.org/abs/2608.04480) · [Reproduction guide](docs/reproduction.md)

Instead of asking a VLM to guess two timestamps, REZE asks a simpler question: **is the queried event happening in this clip?** A frozen model scores consecutive clips. The same scores can be used to find one interval, return several occurrences, or rank highlights. There is no new scoring head to train.

[![A frozen VLM scores each clip for “person drinking from a cup”. REZE reads the score curve and returns 9.2–19.4 seconds.](docs/figures/how-reze-works.png)](docs/figures/how-reze-works.png)

For “person drinking from a cup”, the model never predicts a timestamp. REZE picks the stretch with the strongest sustained evidence: **9.2–19.4 s**, against the annotated **8.6–18.1 s**.

## Try it without a GPU

From the repository root, install the CPU dependencies and decode the included example:

```bash
python -m pip install -r requirements.txt
python -m reze examples/clip_scores.json --task single
# [6.0, 16.0]  (start and end in seconds)
python -m reze examples/clip_scores.json --task multiple
python -m reze examples/clip_scores.json --task highlight
```

The example contains **synthetic scores**. To use real scores, supply the video duration in seconds, the time span of each clip, and its score. Multiple-interval output contains ranked `[start, end, score]` triples; highlight output contains one score per two seconds.

## Locate an event in your own video

On a Linux NVIDIA machine, install the GPU dependencies in a separate environment. This example uses Qwen2.5-VL-7B-Instruct; a local checkpoint directory can also be passed with `--model`.

```bash
python -m pip install -r requirements-gpu.txt
python -m reze.score --video example.mp4 --query "The person opens the cupboard." --out outputs/cupboard.json
python -m reze outputs/cupboard.json --task single
```

The default takes up to six frames per 3-second clip at 2 fps. To reproduce QVHighlights scoring, select `--prompt highlight` when collecting scores; then use `--task multiple` or `--task highlight` on that score file. Switching how the scores are read does not require another model pass.

## Selected paper results

| Benchmark | Model | Output | Result |
| --- | --- | --- | ---: |
| Charades-STA | Qwen3-VL-8B | Single interval | 55.66 mIoU |
| QVHighlights test | Qwen2.5-VL-7B | Multiple intervals | 40.32 MR mAP |
| QVHighlights test | InternVL3-8B | Highlights | 44.18 HD mAP / 73.41 HIT@1 |

### ActivityNet Captions: full split and earlier subset

On the full `val_2` split used in the paper, REZE improves InternVL3-8B by **4.38 mIoU points** over direct timestamp generation. Both methods are evaluated on exactly the same queries.

| InternVL3-8B evaluation | Queries | Videos | Direct mIoU | REZE mIoU |
| --- | ---: | ---: | ---: | ---: |
| Full `val_2` (camera-ready) | 17,031 | 4,885 | 32.66 | **37.04** |
| Earlier rebuttal subset | 4,000 | 2,912 | 32.82 | **37.36** |

The 4,000 queries are included in the 17,031, not a separate test set. [Reproduce both rows](docs/reproduction.md#activitynet-captions-with-internvl3-8b).

### What do the predictions look like?

[![Three Charades-STA examples with Qwen2-VL-7B. Predicted and annotated intervals overlap for fixing a light and sneezing, but not for eating a sandwich.](docs/figures/charades-examples.png)](docs/figures/charades-examples.png)

Green marks the annotated interval; blue is REZE. With the same Qwen2-VL-7B backbone, the first two predictions closely match the annotations. In the last video, REZE puts “eating a sandwich” too late and misses the annotated interval entirely.

## Repository layout

- `reze/` — clip scoring and the three temporal readouts.
- `examples/` and `tests/` — a small input and CPU checks.
- `reproduction/` — benchmark runners and backbone-specific implementations.
- `reproduction/ablations/` — optional analyses, not required to use REZE.

## Citation

```bibtex
@article{li2026reze,
  title={REZE: Recognition-Based Zero-Shot Extraction for Video Temporal Grounding},
  author={Li, Boyang and Gou, Chenhui and Cai, Jianfei},
  journal={arXiv preprint arXiv:2608.04480},
  year={2026}
}
```
