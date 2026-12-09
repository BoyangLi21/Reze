# Ablations

These scripts reuse saved REZE clip scores. They do not change how benchmark predictions are made.

| Script | What it varies |
| --- | --- |
| [compare_extractors.py](compare_extractors.py) | The rule used to turn a score curve into a single interval |
| [sigma_sweep.py](sigma_sweep.py) | The smoothing width for single-interval retrieval |
| [otsu_on_charades.py](otsu_on_charades.py) | Uses the top interval from the multi-interval readout on Charades-STA |

For example, from the repository root:

```bash
python experiments/otsu_on_charades.py results/charades/charades_qwen25vl_reze_seg3.0.json
```

The extractor comparison in the paper uses Qwen3-VL scores from the Charades-STA training split. The files under `results/charades/` are test predictions, not the inputs for that table.
