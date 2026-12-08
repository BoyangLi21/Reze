# Ablations and additional comparisons

The three scripts read saved outputs and need no GPU.

| Script | What it does | Paper |
| --- | --- | --- |
| `sigma_sweep.py` | changes the smoothing bandwidth of the single-interval readout | Appendix C |
| `compare_extractors.py` | replaces the single-interval extractor with nine alternatives | Table 3A |
| `otsu_on_charades.py` | applies the multi-interval readout to Charades-STA and keeps the top interval | Appendix A |

```bash
python ablations/sigma_sweep.py results/charades/charades_qwen25vl_reze_seg3.0.json --out outputs/sigma
python ablations/otsu_on_charades.py results/charades/charades_qwen25vl_reze_seg3.0.json

gunzip -k results/charades/charades_train_qwen3vl_reze_seg3.0.json.gz
python ablations/compare_extractors.py results/charades/charades_train_qwen3vl_reze_seg3.0.json
```

| Folder | Comparison | Result |
| --- | --- | --- |
| `zeal_comparison/` | ZEAL adapted to free-form queries, Charades-STA, Qwen2.5-VL-7B, same frames at 1 fps | REZE 51.65 vs ZEAL 24.34 mIoU |
| `hd_matched_cost/` | Direct with one score per two-second clip, QVHighlights, Qwen2.5-VL-7B | Direct 16.49 vs REZE at 1 fps 43.00 HD mAP |

Each folder has a README with the setting and the full results.
