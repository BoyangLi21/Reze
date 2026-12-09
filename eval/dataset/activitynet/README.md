# ActivityNet Captions

```text
eval/dataset/activitynet/
├── annotations/anet_val2_test.json   included: 17,031 queries on 4,885 videos
└── videos/                           add the videos here: v_uqiMw7tQ1Cc.mp4, ...
```

1. Obtain the ActivityNet videos from the official ActivityNet release.
2. Keep the 4,885 videos listed in `eval/dataset/activitynet/annotations/val2-videos.txt` and name them `v_<id>.mp4` in `eval/dataset/activitynet/videos/`.

The included annotation file works with both Qwen and InternVL3.

Run:

```bash
python eval/main.py --model qwen25vl --mode reze --dataset anet
python eval/metrics.py outputs/anet_qwen25vl_reze_seg3.0.json --expected 17031
python eval/main.py --model qwen2vl --mode direct --dataset anet --fps 2
```
