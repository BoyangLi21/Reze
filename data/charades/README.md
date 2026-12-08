# Charades-STA

```text
data/charades/
├── annotations/charades_test.json    included: 3,720 queries on 1,334 videos
└── videos/                           add the videos here: 00607.mp4, 0A8CF.mp4, ...
```

1. Download the original-size videos (`Charades_v1.zip`) from the [Charades page](https://prior.allenai.org/projects/charades) and unpack them.
2. Move or link the `.mp4` files into `data/charades/videos/`. File names must stay as released, for example `00607.mp4`.
3. Check: `ls data/charades/videos | wc -l` should print at least 1334 (the test videos; the full release has 9,848).

`annotations/charades_test.json` lists one query per record with the video name, the sentence, the video duration and the labelled interval in seconds. The sentences and intervals come from Charades-STA (Gao et al., ICCV 2017).

Run:

```bash
python reproduction/backbones/qwen.py --model qwen25vl --mode reze --dataset charades
python reproduction/eval_single.py outputs/charades_qwen25vl_reze_seg3.0.json --expected 3720
```
