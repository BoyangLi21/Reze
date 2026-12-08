# REZE: Recognition-Based Zero-Shot Extraction for Video Temporal Grounding

**AAAI 2027** · Boyang Li, Chenhui Gou, Jianfei Cai · Monash University

[Paper with appendix (arXiv)](https://arxiv.org/abs/2608.04480) · [Reproduction guide](docs/reproduction.md) · [Example predictions](results/README.md)

REZE grounds a text query in a video without training and without asking the model for timestamps. A frozen VLM answers one question for every short clip: *is the queried event happening here?* The Yes/No logits give a score per clip, and a simple readout outside the model turns the score curve into one interval, several intervals, or highlight scores.

![How REZE works](docs/figures/how-reze-works.png)

## Results

The REZE results below use 3-second clips at 2 fps. *Direct* asks the same backbone to generate the timestamps itself.

**Charades-STA** (mIoU, 3,720 queries)

| Backbone | Direct | REZE |
| --- | ---: | ---: |
| LLaVA-1.5-7B | n/a | 42.37 |
| InternVL2.5-8B | 9.35 | 50.93 |
| InternVL3-8B | 20.16 | 52.91 |
| InternVL3.5-8B | 30.17 | 52.70 |
| Qwen2-VL-7B | 6.48 | 51.49 |
| Qwen2.5-VL-7B | 42.74 | 54.22 |
| Qwen3-VL-8B | 53.30 | **55.66** |

**QVHighlights test** (1,542 queries)

| Backbone | MR mAP | HD mAP | HD HIT@1 |
| --- | ---: | ---: | ---: |
| Qwen2-VL-7B | 34.99 | 43.28 | 71.66 |
| Qwen2.5-VL-7B | **40.32** | 42.21 | 69.58 |
| Qwen3-VL-8B | 28.21 | 43.37 | 71.98 |
| InternVL3-8B | 39.33 | **44.18** | **73.41** |

**ActivityNet Captions val_2** (mIoU, 17,031 queries)

| Backbone | Direct | REZE |
| --- | ---: | ---: |
| Qwen2-VL-7B | 12.83 | 35.74 |
| Qwen2.5-VL-7B | 12.61 | 36.47 |
| Qwen3-VL-8B | 36.76 | 35.43 |
| InternVL3-8B | 32.66 | **37.04** |

### What the predictions look like

![Three Charades-STA examples with Qwen2-VL-7B](docs/figures/charades-examples.png)

Green marks the annotated interval and blue the REZE prediction, both with Qwen2-VL-7B. The first two predictions closely match the annotations. In the last video, REZE places "eating a sandwich" too late and misses the annotated interval.

## Try it

The example runs on CPU. It returns the event interval in seconds.

```bash
pip install -r requirements.txt
python -m reze examples/clip_scores.json --task single   # [6.0, 16.0]
```

To run a benchmark, put the videos in `data/charades/videos/` and run:

```bash
pip install -r requirements-gpu.txt
python reproduction/backbones/qwen.py --model qwen25vl --mode reze --dataset charades
python reproduction/eval_single.py outputs/charades_qwen25vl_reze_seg3.0.json --expected 3720
```

The [reproduction guide](docs/reproduction.md) has the commands for the other backbones and benchmarks, and shows how to score your own video. The [data guide](data/README.md) lists the files you need. We include [per-query predictions](results/README.md) so you can try the evaluation without downloading a model.

## Additional comparisons

- [ZEAL on Charades-STA](ablations/zeal_comparison/README.md): with the same backbone and frames, REZE gets 51.65 mIoU and ZEAL adapted to free-form queries gets 24.34.
- [Highlight detection at similar cost](ablations/hd_matched_cost/README.md): when Direct scores each two-second clip, it gets 16.49 HD mAP at 15.20 s/query. REZE at 1 fps gets 43.00 at 15.95 s/query.

The [ablations](ablations/README.md) compare interval readouts and smoothing settings.

## Citation

```bibtex
@inproceedings{li2027reze,
  title     = {REZE: Recognition-Based Zero-Shot Extraction for Video Temporal Grounding},
  author    = {Li, Boyang and Gou, Chenhui and Cai, Jianfei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Licence and acknowledgements

The code is released under the MIT licence. The datasets and model weights keep their own licences. QVHighlights is evaluated with the official [Moment-DETR](https://github.com/jayleicn/moment_detr) evaluator.
