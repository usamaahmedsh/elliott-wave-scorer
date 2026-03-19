# Elliott Wave Scorer — Architecture & Planning

## Overview

This document captures the full architecture and design decisions for building an Elliott Wave quality scorer on top of the synthetic data generator. The scorer takes detected Elliott Wave patterns (from the wave analyzer pipeline) and assigns a geometric quality score between 0 and 1.

---

## Problem Statement

The wave analyzer detects Elliott Wave patterns from real OHLCV data. Not all detected patterns are geometrically sound — some have poor Fibonacci alignment or unusual wave proportions. We want a model that scores each detected pattern on how well it conforms to Elliott Wave Theory geometry.

We do not have OHLCV data in this repo. The features are dimensionless geometric ratios (wave height and duration ratios), which are scale-invariant and sufficient for scoring.

---

## Two Pipelines

### 1. Synthetic Data Generator (this repo)
- Source: `data/results.json` — 779 real Elliott Wave patterns detected from market data
- Generates synthetic wave patterns using MVN sampling + 4-tier filtering
- Produces `training_dataset.parquet` — 500k rows labeled good (1) or bad (0)
- Already defines the feature extraction logic in `src/generate_synthetic_scaled.py:extract_features()`

### 2. Elliott Wave Analyzer (`elliot-wave-analyzer-usamaahmedsh`)
- Detects Elliott Wave patterns from OHLCV data (yfinance or HuggingFace)
- Outputs JSON with detected patterns including wave objects: `length` (abs(high-low)) and `duration` (bars)
- Same output format as `results.json` — the two pipelines are already aligned

---

## Feature Extraction

Each detected wave pattern is reduced to 4–5 dimensionless geometric ratios. These are identical to the `geo_*` features used in training.

**Corrective (3-wave A-B-C):**
```
geo_0 = wave2.length / wave1.length     # WB/WA
geo_1 = wave3.length / wave1.length     # WC/WA
geo_2 = wave2.duration / wave1.duration # DurB/DurA
geo_3 = wave3.duration / wave1.duration # DurC/DurA
geo_4 = -1.0 (sentinel, unused)
```

**Impulse / Bearish Impulse (5-wave):**
```
geo_0 = wave2.length / wave1.length     # W2/W1 retracement
geo_1 = wave3.length / wave1.length     # W3/W1 extension
geo_2 = wave4.length / wave3.length     # W4/W3 correction
geo_3 = wave5.length / wave1.length     # W5/W1 projection
geo_4 = wave3.duration / wave1.duration # DurW3/W1 time ratio
```

---

## Feature Engineering

Starting from the raw geo ratios, we engineer additional features before training.

### Features to include

| Feature | Count | Description |
|---------|-------|-------------|
| `geo_0` to `geo_4` | 5 | Raw geometric ratios |
| `has_geo4` | 1 | Boolean — True for impulse/bearish, False for corrective |
| `rule` (one-hot) | 2 | 3 wave types → 2 dummy columns |
| `fib_dist_0` to `fib_dist_4` | 5 | Distance to nearest Fibonacci level per ratio |
| `fib_nearest_0` to `fib_nearest_4` | 5 | Which Fibonacci level is nearest (integer 0–10) |
| `W3_vs_W5` balance ratio | 1 | `geo_1 / geo_3` — impulse only, 0 for corrective |
| **Total** | **19** | |

Fibonacci levels used: `[0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.272, 1.618, 2.0, 2.618, 4.236]`

### Features to exclude

- `ensemble_score` — circular, was used to define the good/bad label
- `fib_score` — circular, was used to define the good/bad label
- Elliott Wave rule flags (e.g. "is W3 longest") — all bad samples already passed Tier 1 so these have zero variance
- Polynomial interactions (geo_0 × geo_1, etc.) — tree models capture these natively

---

## Model

### Architecture: Soft-Voting Ensemble

Three base models trained on the same data, their output probabilities averaged:

| Model | Strength |
|-------|----------|
| Logistic Regression | Linear baseline, fast, interpretable |
| Random Forest | Non-linear, robust to noise |
| XGBoost | Complex patterns, typically highest raw accuracy on tabular data |

**Why soft voting over stacking:** The feature space is only 19 dimensions with 15M training samples. All three models will be well-calibrated and broadly agree. Averaging probabilities gives robustness without the added complexity of a meta-model.

**Why one model over three separate models (one per wave type):** With 15M training rows the data is large enough to train one unified model. The `rule` one-hot encoding lets the model learn type-specific behavior internally. Simpler to maintain and deploy.

### Output
`predict_proba()` from the voting classifier → score between 0.0 and 1.0

- Score near 1.0 → wave geometry strongly conforms to EWT Fibonacci relationships
- Score near 0.0 → wave geometry is geometrically implausible

### What the score means
- **Does mean:** This wave has proper Fibonacci proportions and matches the statistical distribution of real Elliott Waves
- **Does not mean:** This wave will play out profitably — that requires market outcome data

---

## Data Generation Plan

The current training dataset (500k rows) is too small to meaningfully use Apache Spark. We scale up to 15M rows.

### Target
- 5M synthetic samples per wave type (Corrective, impulse, bearish_impulse)
- ~15M total training rows after combining all types + real patterns

### How to generate
The synthetic generator already supports this via CLI:
```bash
python3 src/generate_synthetic_scaled.py --target 5000000 --workers 8 --train-target 15000000
```

### Estimated generation time
- ~4–12 hours on M4 Pro (8 workers) running overnight

---

## Full Pipeline Architecture

```
1. Generate 15M rows
   └── python3 src/generate_synthetic_scaled.py --target 5000000
   └── Output: training_dataset.parquet (~15M rows, label 0/1)

2. Preprocess with Apache Spark (local mode)
   ├── Load parquet
   ├── Compute Fibonacci distance features (fib_dist_0..4)
   ├── Compute fib_nearest_0..4
   ├── Compute W3_vs_W5 balance ratio
   ├── One-hot encode rule
   ├── Train/test split (80/20)
   └── Save processed parquet to disk

3. Train soft-voting ensemble (local sklearn)
   ├── Load processed parquet via pandas
   ├── Train Logistic Regression + Random Forest + XGBoost
   ├── Soft vote (average probabilities)
   ├── Evaluate: AUC, F1, feature importances
   └── Save model artifact (pickle / joblib)

4. Upload model to S3
   └── aws s3 cp model.pkl s3://<bucket>/wave-scorer/model.pkl

5. Deploy SageMaker endpoint
   └── ml.t2.medium instance
   └── Active for ~1 day while in use

6. Wave analyzer calls REST API
   └── Input: wave ratios + rule type
   └── Output: quality score 0.0–1.0

7. Shut down SageMaker endpoint
   └── $0 ongoing cost after deletion
```

---

## Cost Estimate

| Step | Service | Cost |
|------|---------|------|
| Data generation | Local Mac | Free |
| Spark preprocessing | Local Spark | Free |
| Model training | Local sklearn | Free |
| Upload model to S3 | S3 (< 500MB) | ~$0.01 |
| SageMaker endpoint (1 day, `ml.t2.medium`) | SageMaker | ~$1.34 |
| S3 storage during deployment | S3 | ~$0.01 |
| **Total** | | **~$1.50** |

---

## Sanity Check After Training

After training, validate the model is learning real signal and not just replicating pipeline rules:

1. **Feature importances** — if Fibonacci distance features dominate entirely, the model is mostly replicating the Tier 2 filter (which already exists in the pipeline). Raw geo features should also carry weight (capturing the MVN/Tier 3 boundary).
2. **Calibration check** — apply model scores to the 779 real patterns from `results.json` and compare against their existing `ensemble_score` and `fib_score`. Scores should broadly correlate.
3. **AUC on held-out test set** — expect > 0.90 given clean synthetic labels. If significantly lower, investigate feature leakage or preprocessing issues.

---

## Files To Be Created

| File | Purpose |
|------|---------|
| `src/preprocess_spark.py` | PySpark feature engineering pipeline |
| `src/train_scorer.py` | Soft-voting ensemble training script |
| `src/score_waves.py` | Load model + score wave analyzer output |
| `src/deploy_sagemaker.py` | Upload model to S3 + deploy endpoint |
| `src/inference.py` | SageMaker inference handler |

---

*Last updated: 2026-03-18*
