# ZEAL on Charades-STA

Both methods use Qwen2.5-VL-7B and the same frames at 1 fps. We give ZEAL the full query in place of an action category. The model describes the action and its start and end, then scores the matching frames. ZEAL combines the frame and CLIP scores using its original proposal settings. REZE scores the event in each clip and finds the interval from these scores.

| Method | mIoU | R@0.3 | R@0.5 | R@0.7 |
| --- | ---: | ---: | ---: | ---: |
| REZE, 1 fps | 51.65 | 77.02 | 56.18 | 30.97 |
| ZEAL, adapted to free-form queries | 24.34 | 37.66 | 16.08 | 4.65 |

These are all 3,720 test queries. REZE's 54.22 in the main table uses its default 2 fps. Here it uses 1 fps to match ZEAL.

ZEAL is run from the [official code](https://github.com/josaklil-ai/zeal) at commit `60d2a3864efef12964b93989845d7a063f06e19e` with its EVA02-E-14-plus CLIP checkpoint.
