# Highlight detection at similar cost

In the main table, Direct predicts intervals, which are converted into a binary mask. Here Direct also gives a score for every clip: Qwen2.5-VL-7B reads the full video and rates each two-second clip from 0 to 4 in one response. The clip score is the expected rating under the probabilities of these five tokens. REZE at 1 fps reads about as many visual tokens as Direct.

All four rows come from the same run on the 1,542 QVHighlights test queries.

| Setting | Visual tokens/query | Seconds/query | HD mAP | HIT@1 |
| --- | ---: | ---: | ---: | ---: |
| Direct, intervals | 31.2k | 11.52 | 24.27 | 33.59 |
| Direct, continuous scores | 31.2k | 15.20 | 16.49 | 16.60 |
| REZE, 1 fps | 31.3k | 15.95 | 43.00 | 72.76 |
| REZE, 2 fps | 62.5k | 21.09 | 42.14 | 70.10 |

Prompt for the continuous Direct scores, where `n` is the number of two-second clips:

```text
This video is divided into {n} consecutive 2-second bins, ordered from earliest to latest. Bin i covers [2*i, 2*(i+1)) seconds, with i starting at 0.
Query: {query}
Rate the relevance of EACH bin to the COMPLETE query using 0=unrelated, 1=weak, 2=moderate, 3=good, 4=very good. Judge each bin at its own time position. Output ONLY one JSON array of exactly {n} single-digit ratings, in chronological order. Do not output bin indices, timestamps, or explanations.
```
