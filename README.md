# PhishGuard

A phishing URL classifier with a training pipeline, a FastAPI service, a
model registry, and GitHub Actions automation. Trained on the ~16M-row Kaggle
dataset "Malicious and Benign URLs 2010-2026".

**Live API:** https://phishguard-api-t3y7.onrender.com/docs
(free tier: the first request after 15 minutes of inactivity can take 30–60 seconds)

## Current model

LightGBM over 15 lexical and structural URL features, with a decision
threshold tuned to meet a minimum recall target.

| Metric | Value |
|---|---|
| Recall | 0.8544 |
| Precision | 0.7796 |
| Accuracy | 0.8466 |
| F1 | 0.8153 |
| ROC-AUC | 0.9324 |
| Decision threshold | 0.38 |
| Training rows (weekly CI run) | 800,000 |
| Test rows | 200,000 |

These come from `model/metrics.json` and `model/registry.json`.

Confusion matrix on the test split (rows = actual, columns = predicted):

|  | Predicted safe | Predicted phishing |
|---|---|---|
| **Actual safe** | 101,606 | 19,145 |
| **Actual phishing** | 11,537 | 67,712 |

The threshold is set below 0.5 on purpose: missing a phishing URL costs more
than a false alarm. At the default 0.5 threshold, recall is 0.8021 and
precision is 0.8529.

**Scope:** this classifier uses only the URL string. It does not use WHOIS
data, page content, or reputation feeds. It will miss phishing that looks
normal in its text, and it will flag some legitimate URLs.

## Architecture

```
Kaggle dataset ──► scripts/fetch_dataset.py (CI only)
                          │
                          ▼
              scripts/train_model.py ──► model/ (bundle, registry.json, metrics.json)
                    │                         │
             app/features.py  ◄── shared ──►  app/main.py (FastAPI)
                                              │
                                       allowlist check (known-good domains)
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
| url_length, num_dots, num_hyphens, num_underscores, num_slashes, num_digits, num_special_chars | Structure of the URL after the scheme is removed |
| has_ip_host | Host is a raw IPv4 address |
| has_suspicious_keyword | Words such as login, verify, secure |
| entropy | Character-level Shannon entropy |
| subdomain_count | Depth of the hostname |
| has_high_risk_tld | TLDs often abused for phishing (for example .xyz, .icu) |
| has_brand_lookalike | Known brand name inside a host that is not the brand's domain |
| has_leet_brand_substitution | Brand name hidden with digits (for example payp4l) |
| domain_digit_ratio | Share of digits in the hostname |

The scheme (`http://`, `https://`) is removed before features are computed.
The training data has no schemes, so keeping them would make the model see
inputs it was never trained on.

## Engineering history

1. **Initial draft fixes.** The original tutorial code had a copy-pasted
   feature function, a masked `ZeroDivisionError`, a permissive IP regex, a
   `/health` endpoint that reported "ok" while the Kafka consumer was dead,
   and no input validation. All were fixed, with unit tests added.

2. **RandomForest was replaced with LightGBM.** Training on 16M rows pushed a
   16 GB laptop into disk swapping and took about 47 minutes. LightGBM's
   histogram-based training finishes in minutes on the same data.

3. **The quality gate rejected early models.** Runs at 78–82% recall were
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
   machine and the CI runner, so `PHISHGUARD_NGRAM_ENABLED` is `false` in the
   weekly job. The code is kept and documented.

## Automation

- **`ci.yml`** runs on every push and pull request: unit tests plus a
  smoke-test training run on synthetic data.
- **`weekly-retrain.yml`** runs every Monday at 03:00 UTC and on manual
  dispatch. It downloads the Kaggle dataset using the repository secrets
  `KAGGLE_USERNAME` and `KAGGLE_KEY`, trains on 800,000 rows, enforces the
  recall gate, and commits the new model and registry to `main` if the gate
  passes.
- **Deployment:** Render redeploys the API from `main` when a new model is
  committed.

**Limitation:** the Kaggle dataset is a fixed snapshot. The weekly job reads
the same leading rows each time and produces nearly identical models. The
pipeline is verified as working automated retraining. It does not adapt to
new phishing campaigns; that would need a live labeled data source, which is
not implemented.

## Running locally

Requires Python 3.11.

```bat
:: 1. Install dependencies
python -m pip install -r requirements.txt

:: 2. Run the tests
python -m pytest tests -v

:: 3. Serve the saved model
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs.

### Training

Training needs the Kaggle dataset `sarahhamer/malicious-and-benign-urls-2010-2026`.

```bat
set PHISHGUARD_RAW_DATA_FILE=C:\mlops\malicious_benign_URL_dataset_v2.csv
set PHISHGUARD_TRAIN_SAMPLE_ROWS=800000
set PHISHGUARD_N_ESTIMATORS=500
set PHISHGUARD_NGRAM_ENABLED=false
python scripts\train_model.py
```

The script refuses to save a model whose recall is below 0.85. A rejected run
leaves the existing model untouched.

### Calling the API

```bat
python -c "import requests; print(requests.post('http://127.0.0.1:8000/predict', json={'url': 'https://secure-paypal-login.xyz/verify'}).json())"
```

Use `curl.exe` or Python for requests on Windows; PowerShell's `curl` alias
mangles JSON quoting.

### Docker

```bat
docker build -t phishguard .
docker run -p 7860:7860 phishguard
```

The image contains the model in `model/` and runs as a non-root user.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Body `{"url": "..."}`. Returns `is_phishing`, `confidence`, `url_length`, `source` (`model` or `allowlist`). |
| GET | `/health` | 200 if the model is loaded, 503 otherwise. |
| GET | `/metrics` | Prediction counters since the server started. Resets on restart. |
| GET | `/docs` | Interactive API documentation (built into FastAPI). |

## Configuration

Set with environment variables. Defaults are in `app/config.py`.

| Variable | Purpose |
|---|---|
| `PHISHGUARD_RAW_DATA_FILE` | Path to the training CSV |
| `PHISHGUARD_TRAIN_SAMPLE_ROWS` | Rows read for training |
| `PHISHGUARD_MIN_RECALL` | Quality gate minimum (default 0.85) |
| `PHISHGUARD_API_KEYS` | Comma-separated keys for `/predict`. Auth is off when unset. |
| `PHISHGUARD_RATE_LIMIT_PER_MINUTE` | Per-IP rate limit |
| `PHISHGUARD_NGRAM_ENABLED` | Optional n-gram ensemble. Off in CI because of memory limits. |
| `PHISHGUARD_KAFKA_ENABLED` | Optional streaming consumer (off by default) |

## Known limitations

- **Static training data.** Retraining uses the same Kaggle snapshot, so the
  model barely changes between runs.
- **Biased sample.** Training reads the first N rows of a file ordered in
  blocks by domain. Random sampling is planned.
- **No drift monitoring.** `/metrics` counts traffic. It does not compare live
  inputs with the training data.
- **Counters reset on restart.** `/metrics` keeps no history.
- **No feedback path.** The model cannot receive corrected labels.
- **Single instance.** The model registry is a JSON file in the repository,
  not a shared store.
- **Free-tier hosting.** Cold starts and a 512 MB memory limit apply.
- **Open API by default.** `/predict` accepts requests without a key unless
  `PHISHGUARD_API_KEYS` is set.

## Planned work (not implemented)

1. Random sampling in the training loader, so each weekly run sees a
   representative subset.
2. Compare each new model with the current production model on a fixed
   holdout before replacing it.
3. Drift monitoring: PSI on request features against the training sample,
   using logged live traffic.
4. A trusted labeled data source, so retraining can learn from new data.

## Reusing parts of this project

- **Feature extraction** (`app/features.py`) is self-contained and tested.
  Copy it into another project to get the same URL features.
- **Quality-gated training** (`scripts/train_model.py`,
  `app/model_registry.py`) can be adapted to any scikit-learn-compatible
  classifier.
- **The CI workflows** show how to run tests, train in CI with repository
  secrets, and commit artifacts back to the repository.

## Repository layout

```
app/                  FastAPI service, feature extraction, registry, config
scripts/              training, dataset fetch, false-positive check
tests/                unit tests (pytest)
model/                model bundle, metrics.json, registry.json
.github/workflows/    ci.yml, weekly-retrain.yml
```

## Dataset

Kaggle: "Malicious and Benign URLs 2010-2026" (sarahhamer). About 16 million
labeled URLs. The dataset is not stored in this repository.