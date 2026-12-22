# Spam Filter Lab

[Try the live classifier](https://jaswanth-sai.vercel.app/#dataLab) · [Explore the evaluation](web/metrics.json) · [View my portfolio](https://jaswanth-sai.vercel.app/)

I built this email classifier for my B.Tech in Artificial Intelligence & Data Science portfolio. It uses **TF–IDF and logistic regression** to score an email’s subject and body. The Python training pipeline exports one model that runs in the browser, at the command line and through a local HTTP API.

On **5,796 held-out Enron-Spam emails**, the classifier caught **2,890 of 2,900 spam messages**. It missed 10 and flagged 43 genuine emails.

| Accuracy | Precision | Recall | F1 | ROC AUC |
| ---: | ---: | ---: | ---: | ---: |
| 99.09% | 98.53% | 99.66% | 99.09% | 0.9989 |

![Precision and recall across thresholds on the test set. At the validation cutoff of 0.53, precision is 98.53% and recall is 99.66%.](assets/thresholds.svg)

## Try the decision boundary

Open [**Try an email** in the portfolio](https://jaswanth-sai.vercel.app/#dataLab) and select **Borderline**. The example “Please review this special offer before Friday.” scores about `0.5169`. Lower the threshold from `0.53` to `0.51` and its label changes from genuine to spam. The score stays the same. The browser computes predictions locally, and the chart always uses the fixed test set.

## Run locally

The repository includes the trained [model](web/model.json). Inference uses only the Python standard library. These commands were tested with Python 3.12.

```bash
git clone https://github.com/yjaswanthin/spam-filter-lab.git
cd spam-filter-lab
python -m spamfilter "Please review this special offer before Friday."
python -m spamfilter.serve
```

Open [localhost on port 8000](http://127.0.0.1:8000/). To score a plain-text file, run `python -m spamfilter < message.txt`. Use `--threshold 0.51` to override the default for a single prediction.

### Local API

With the server running, send a JSON body to `POST /api/predict`. The `threshold` field is optional. `GET /api/metrics` returns the split counts, validation trials, test results and 99 threshold settings.

```bash
curl http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Please review this special offer before Friday."}'
```

```json
{"label":"ham","score":0.5169183936077814,"threshold":0.53}
```

`ham` means genuine email. The API flags scores at or above the threshold. It listens on the loopback interface, accepts up to 64 KiB per request and does not log submitted text.

## How I evaluated the model

I used a [pinned CSV snapshot](https://github.com/rtajeswar01/email-spam-dataset-dev/tree/611f16bda8d2c9b23b661976abfab84d6adbc183) of the [Enron-Spam corpus](https://www2.aueb.gr/users/ion/data/enron-spam/). The loader verifies its SHA-256 checksum. It combines only the subject and body, excludes 54 records without usable words and removes 4,684 duplicate inputs after normalization. That leaves 28,978 of the original 33,716 emails.

| Stratified split | Spam | Genuine | Total | Purpose |
| --- | ---: | ---: | ---: | --- |
| Training | 8,700 | 8,686 | 17,386 | Fit IDF and classifier weights |
| Validation | 2,901 | 2,895 | 5,796 | Select features, regularization and cutoff |
| Test | 2,900 | 2,896 | 5,796 | Evaluate the frozen export |

- The **feature pipeline** lowercases the first 4,000 ASCII words of at least two letters each. It hashes them into 32,768 buckets and applies sublinear term frequency, smoothed inverse document frequency and L2 normalization.
- For **model selection**, I compared word unigrams with unigrams plus bigrams at `C` values of 1, 10 and 50. I tested thresholds from 0.01 to 0.99, maximizing validation F1 and breaking ties by precision.
- The **exported model** uses unigrams, `C = 50` and a **0.53** cutoff. Its validation F1 was **98.77%**. The browser and Python read the same float32 weights and IDF values. The repository excludes raw emails.

### Test confusion matrix

| Actual class | Predicted spam | Predicted genuine |
| --- | ---: | ---: |
| Spam | 2,890 | 10 |
| Genuine | 43 | 2,853 |

At a higher threshold of 0.75, false flags fall from 43 to 22 while missed spam rises from 10 to 25. The published cutoff stays at 0.53 because it was selected on validation data. The test curve illustrates the trade-off.

## Reproduce the results

Create a Python 3.12 virtual environment in the repository root and activate it. The commands below use macOS or Linux. In PowerShell, replace the activation line with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spamfilter.train
python -m spamfilter.chart
python -m unittest discover -s tests -v
```

Training downloads the pinned CSV to `data/dataset.csv` on first use. Supply `--data path/to/dataset.csv` to use a local copy of the same snapshot. The split seed is 42. Training writes [model.json](web/model.json) and [metrics.json](web/metrics.json). The chart command redraws the README figure from the saved counts.

The tests cover normalization, duplicate handling, split isolation, scoring, the API and metric calculations. With the default dataset present, they recompute every held-out confusion matrix. Node.js 18 or later enables the JavaScript and Python parity test.

## Scope and limitations

This is a historical, roughly balanced English email benchmark. The random split can place related threads or senders in different sets. Modern inboxes, short messages, other languages and different spam rates can produce very different results. Treat the score as a decision aid and review flagged mail before taking action.

The original portfolio exercise used simulated comment scores. The results above come from the trained email classifier and are specific to this evaluation.

**Dataset reference** · V. Metsis, I. Androutsopoulos and G. Paliouras, [Spam Filtering with Naive Bayes — Which Naive Bayes?](https://www2.aueb.gr/users/ion/docs/ceas2006_paper.pdf), CEAS 2006.

**Author** · [Jaswanth Sai Yalamanchali](https://jaswanth-sai.vercel.app/)
