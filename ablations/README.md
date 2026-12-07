# Ablations and additional comparisons

The first three scripts read saved outputs and need no GPU.

| Script | What it does | Paper |
| --- | --- | --- |
| `sigma_sweep.py` | changes the smoothing bandwidth of the single-interval readout | Appendix C |
| `compare_extractors.py` | replaces the single-interval extractor with nine alternatives | Table 3A |
| `otsu_on_charades.py` | applies the multi-interval readout to Charades-STA and keeps the top interval | Appendix A |

```bash
python ablations/sigma_sweep.py results/charades/charades_qwen25vl_reze_seg3.0.json --out outputs/sigma
python ablations/compare_extractors.py reze_predictions/charades/charades_train_qwen3vl_reze_seg3.0.json
```

| Folder | Comparison | Result |
| --- | --- | --- |
| `zeal_comparison/` | ZEAL adapted to free-form queries, Charades-STA, Qwen2.5-VL-7B, same frames at 1 fps | REZE 51.65 vs ZEAL 24.34 mIoU |
| `hd_matched_cost/` | Direct with one score per two-second clip, QVHighlights, Qwen2.5-VL-7B | 16.49 HD mAP; REZE at 1 fps 43.00 |

Each folder has its own README with the command and the required external assets.
