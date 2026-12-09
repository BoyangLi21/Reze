# Data

Put each dataset in its own folder. Every folder has a README with the download source and the expected layout.

| Folder | Benchmark | Queries | What you need to add |
| --- | --- | ---: | --- |
| `charades/` | Charades-STA test | 3,720 | videos |
| `activitynet/` | ActivityNet Captions val_2 | 17,031 | videos |
| `qvhighlights/` | QVHighlights test | 1,542 | videos and the test file |

Videos are not tracked by git. If your data is stored elsewhere, either create symbolic links here or pass `--data_path` and `--video_dir` to the runners.
