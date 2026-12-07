# ActivityNet Captions

```text
data/activitynet/
├── annotations/anet_val2_test.json   included: 17,031 queries on 4,885 videos
└── videos/                           add the videos here: v_uqiMw7tQ1Cc.mp4, ...
```

1. Obtain the ActivityNet videos from the official ActivityNet release.
2. Keep the 4,885 videos listed in `reproduction/splits/activitynet-val2-videos.txt` and name them `v_<id>.mp4` in `data/activitynet/videos/`.

The included annotation file works with both Qwen and InternVL3.

Run:

```bash
python reproduction/backbones/qwen.py --model qwen25vl --mode reze --dataset anet
python reproduction/eval_single.py outputs/anet_qwen25vl_reze_seg3.0.json --expected 17031
python reproduction/backbones/qwen2_direct.py --dataset anet --fps 2
```
