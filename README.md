# Spam Filter Lab

[Try the interactive lab](https://jaswanth-sai.vercel.app/#dataLab) · [View my portfolio](https://jaswanth-sai.vercel.app/)

How much spam can a filter catch without flagging too many genuine comments? This interactive lab lets you set a decision threshold, inspect the errors it produces and see how the results change when spam becomes more or less common.

I built this as part of my **B.Tech in Artificial Intelligence & Data Science** portfolio, with a focus on model evaluation in social media analytics.

![Precision rises and recall falls as the threshold increases. At 0.50, the filter reaches 93.5% precision and 94.0% recall on the simulated sample.](assets/thresholds.svg)

## Run locally

Download the repository and open [`index.html`](index.html) in a browser. The page runs offline with plain HTML, CSS and JavaScript. It requires no installation, API key or server.

## Try an experiment

1. Keep **Spam in sample** at 20%. Adjust **Decision threshold** until precision reaches at least 90% and recall reaches at least 85%.
2. Open **Confusion matrix** to inspect the genuine comments flagged and the spam comments missed. **View calculations** shows the arithmetic behind each score.
3. Hold the threshold at 0.50 and reduce the spam share to 10%. Recall stays at 94.0%, but precision drops from 93.5% to 87.0%. With fewer spam comments in the sample, false positives make up a larger share of all flags.

## Results at 20% spam

The sample contains 200 spam comments and 800 genuine comments. Each row uses the same 1,000 scores.

| Threshold | Genuine flagged | Spam missed | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.40 | 37 | 5 | 84.1% | 97.5% | 90.3% |
| **0.50** | **13** | **12** | **93.5%** | **94.0%** | **93.8%** |
| 0.70 | 1 | 48 | 99.3% | 76.0% | 86.1% |

Raising the threshold from 0.40 to 0.50 prevents 24 false flags at the cost of missing 7 more spam comments. At 0.70, just one genuine comment is flagged, but almost a quarter of the spam gets through.

## How the simulation works

The lab assigns reproducible synthetic scores to comments with known labels. A score at or above the selected threshold counts as a spam prediction. The same scoring rule applies across all seven spam proportions and 81 threshold settings.

- **Precision** is the fraction of flagged comments that are spam, calculated as `TP / (TP + FP)`.
- **Recall** is the fraction of all spam comments that the filter catches, calculated as `TP / (TP + FN)`.
- **F1** is the harmonic mean of precision and recall, calculated as `2TP / (2TP + FP + FN)`.

Here, TP counts correctly flagged spam, FP counts genuine comments flagged by mistake, and FN counts spam that slipped through.

These figures describe a simulation. The lab uses no private messages, trains no model and makes no claims about performance on real email.

## Author

[Jaswanth Sai Yalamanchali](https://jaswanth-sai.vercel.app/) · AI & Data Science · Mechatronics Engineering
