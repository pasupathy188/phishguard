> **Live API:** [https://phishguard-api-t3y7.onrender.com/docs](https://phishguard-api-t3y7.onrender.com/docs)
# PhishGuard

A phishing URL classifier with a training pipeline, a FastAPI service, a
model registry, and GitHub Actions automation. It is trained on the
~16M-row Kaggle dataset "Malicious and Benign URLs 2010-2026".

## Current model

LightGBM over 15 lexical and structural URL features, with a decision
threshold tuned to meet a minimum recall target.

| Metric | Value |
|---|---|
| Recall | 0.8544 |
| Precision | 0.7796 |
| ROC-AUC | 0.9324 |
| Decision threshold | 0.38 |
| Training rows (weekly CI run) | 800,000 |

These come from the current entry in `model/registry.json`. The full
metrics, including the confusion matrix and feature importances, are in
`model/metrics.json`.

**Scope:** this is a URL-string-only classifier. It uses no WHOIS data, page
content, or reputation feeds. Recall of about 85% at about 78% precision is
a defensible result for that scope, not an enterprise-grade claim.

## Architecture

```
Kaggle dataset ──> scripts/fetch_dataset.py (CI only)
                          │
                          ▼
              scripts/train_model.py ──> model/ (bundle + registry.json)
                    │                         │
             app/features.py  ◄── shared ──►  app/main.py (FastAPI)
                                              │
                                       allowlist check
                                              │
                                       POST /predict   GET /health
                                       GET  /metrics
```

`app/features.py` is imported by both training and serving. It is the single
definition of how a raw URL becomes a feature vector, which prevents
train/serve skew.

## Features

| Feature | What it captures |
|---|---|
| url_length, num_dots, num_hyphens, num_underscores, num_slashes, num_digits, num_special_chars | Structural shape, after the scheme is removed |
| has_ip_host | Host is a raw IPv4 address |
| has_suspicious_keyword | login, verify, secure, and similar words |
| entropy | Character-level Shannon entropy |
| subdomain_count | Depth of the hostname |
| has_high_risk_tld | TLDs often abused for phishing (.xyz, .icu, ...) |
| has_brand_lookalike | Brand name inside a host that isn't the brand's domain |
| has_leet_brand_substitution | Brand name hidden with digits (payp4l, amaz0n) |
| domain_digit_ratio | Share of digits in the hostname |

## Engineering history

1. **Initial draft fixes.** The original tutorial code had a copy-pasted
   feature function, a masked `ZeroDivisionError`, a permissive IP regex, a
   `/health` endpoint that reported "ok" while the Kafka consumer was dead,
   and no input validation. All were fixed, with unit tests added.

2. **RandomForest was replaced with LightGBM.** Training on 16M rows pushed
   a 16 GB laptop into disk swapping and took about 47 minutes. LightGBM's
   histogram-based training finishes in minutes on the same data.

3. **The quality gate rejected early models.** Runs at 78-82% recall were
   refused by the gate (threshold 0.85). The gate worked as intended.

4. **Feature additions.** TLD risk, brand lookalike, leetspeak substitution,
   and digit ratio raised recall from about 78% to about 82%.

5. **Threshold tuning.** Lowering the decision threshold from 0.5 to 0.43
   reached 85% recall. ROC-AUC did not change, which confirms the model
   itself was not altered.

6. **A false-positive regression was found and fixed.** Testing against 20
   well-known sites showed a 100% false-positive rate at the tuned threshold.
   An allowlist of known-good domains, checked before the model runs, fixed
   it. Phishing lookalikes such as `paypal-account-verify.com` are still
   flagged.

7. **A train/serve mismatch was found and fixed.** The training CSV's URLs
   have no scheme (only about 0.07% start with `http`), so the `is_https`
   feature was always 0 in training. Serving received `https://` URLs, which
   changed the length and slash counts as well. The scheme is now stripped
   inside `extract_features`, which runs in both places, and `is_https` was
   removed. The model was then retrained.

8. **An n-gram ensemble was tried and disabled.** A character n-gram model
   (TF-IDF plus SGD logistic regression) was added as an optional second
   model. Fitting it on the full dataset exceeded the memory of the local
   machine and the CI runner, so `PHISHGUARD_NGRAM_ENABLED` is `false` in
   the weekly job. The code is kept and documented.

## Automation

- **`ci.yml`** runs on every push and pull request. It runs the unit tests
  and a smoke-test training run on synthetic data.
- **`weekly-retrain.yml`** runs every Monday at 03:00 UTC and on manual
  dispatch. It downloads the Kaggle dataset using repository secrets, trains
  on 800,000 rows, enforces the recall gate, and commits the new model and
  registry back to `main` if the gate passes.

**Limitation:** the Kaggle dataset is a fixed snapshot. The weekly job reads
the same leading rows each time and produces nearly identical models.
Retraining is verified as a working pipeline, not as adaptation to new
phishing campaigns. Adapting would require a live feed or a feedback
source, which is not implemented yet.

## Running it locally

```bat
:: 1. Install dependencies
python -m pip install -r requirements.txt

:: 2. Point at the dataset
set PHISHGUARD_RAW_DATA_FILE=C:\mlops\malicious_benign_URL_dataset_v2.csv

:: 3. Run the tests
python -m pytest tests -v

:: 4. Train (refuses to save if recall < 0.85)
set PHISHGUARD_TRAIN_SAMPLE_ROWS=800000
set PHISHGUARD_N_ESTIMATORS=500
set PHISHGUARD_NGRAM_ENABLED=false
python scripts\train_model.py

:: 5. Serve
set PHISHGUARD_API_KEYS=my-secret-key
python -m uvicorn app.main:app --reload

:: 6. Predict (in a second window, using Python to avoid PowerShell quoting issues)
python -c "import requests; print(requests.post('http://127.0.0.1:8000/predict', json={'url': 'https://secure-paypal-login.xyz/verify'}, headers={'X-API-Key': 'my-secret-key'}).json())"

:: 7. Check the counters
curl.exe http://127.0.0.1:8000/metrics
```

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Classify one URL. Body: `{"url": "..."}`. Returns `is_phishing`, `confidence`, `url_length`, `source` (`model` or `allowlist`). |
| GET | `/health` | Returns 503 if the model is not loaded. |
| GET | `/metrics` | Prediction counters since the server started. |

### Docker

```bat
docker build -t phishguard .
docker run -p 7860:7860 phishguard
```

The image serves on port 7860 and runs as a non-root user. It includes the
model in `model/`.

## Configuration

Set with environment variables. Defaults are in `app/config.py`.

| Variable | Purpose |
|---|---|
| `PHISHGUARD_RAW_DATA_FILE` | Path to the training CSV |
| `PHISHGUARD_TRAIN_SAMPLE_ROWS` | Rows to read for training |
| `PHISHGUARD_MIN_RECALL` | Quality gate minimum (default 0.85) |
| `PHISHGUARD_API_KEYS` | Comma-separated keys. Auth is off when empty. |
| `PHISHGUARD_RATE_LIMIT_PER_MINUTE` | Per-IP rate limit |
| `PHISHGUARD_NGRAM_ENABLED` | Enables the n-gram ensemble (default true locally; false in CI) |
| `PHISHGUARD_KAFKA_ENABLED` | Enables the optional streaming consumer |

## Known limitations

- **Static training data.** See the automation section above.
- **Head-of-file sampling.** Training reads the first N rows, and the file is
  ordered in blocks by domain, so each run sees a biased slice. Random
  sampling is planned.
- **No drift monitoring.** `/metrics` counts traffic but does not compare
  live feature distributions with training data.
- **Counters reset on restart.** For history, scrape `/metrics` into a
  time-series store.
- **`/metrics` and `/predict` are unauthenticated by default.** Set
  `PHISHGUARD_API_KEYS` for any shared deployment.
- **Single node.** The model registry is a local JSON file, not a shared
  store.

## Planned work

- Random sampling in `load_raw_data` so each weekly run sees a
  representative subset.
- A verified-feedback path: user-reported URLs with confirmed labels, held
  out from training as a fixed test set, and deduplicated before they enter
  the training data.
- Drift monitoring on live feature distributions.