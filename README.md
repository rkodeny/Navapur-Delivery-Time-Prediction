# Navapur Delivery Time Prediction

**Team Nirvi | AIC20260017 | AI Confluence 2026 | IIT Guwahati**

A hybrid machine learning solution combining structural delivery-time modelling, geographical inference, probabilistic courier assignment and residual learning.

## Problem Statement and Dataset

The objective is to predict delivery duration in minutes using only the supplied competition data.

- **Training orders:** 77,382
- **Test orders:** 33,061
- **Unique dates:** 120
- **Evaluation metric:** Root Mean Squared Error (RMSE)

No external datasets, mapping APIs, weather services or traffic data are used.

## Performance Evaluation

**Locally reproduced CV RMSE: 4.596072**

The following results were obtained on a MacBook Air M3 with 8 GB RAM using two CPU workers.

| Split | Orders | Reference RMSE | V4 RMSE |
|---|---:|---:|---:|
| Fold 1 | 15,477 | 4.628756 | **4.609867** |
| Fold 2 | 15,477 | 4.593389 | **4.564096** |
| Fold 3 | 15,476 | 4.645374 | **4.620987** |
| Fold 4 | 15,476 | 4.584540 | **4.542626** |
| Fold 5 | 15,476 | 4.665750 | **4.642044** |
| **Pooled CV** | **77,382** | **4.623664** | **4.596072** |

### Development Benchmarks and Robustness Analysis

| Evaluation | Reference RMSE | V4 RMSE |
|---|---:|---:|
| Five-fold development CV | 4.62312 | **4.59566** |
| Extra split 1 | 4.58540 | **4.54092** |
| Extra split 2 | 4.64432 | **4.63119** |
| Last 20 days | 5.01478 | **5.00293** |

- V4 improves upon the reference across all eight original validation splits.
- Local RMSE improves by approximately 0.597% over the reference.
- Local results differ from the original development RMSE by approximately 0.009%.
- Total squared error decreases on 90 of 120 dates.
- Errors exceeding 20 minutes remain challenging: 382 for V4 versus 381 for the reference.

The displayed local execution resumed completed checkpoints and successfully generated the submission.

## Methodology/Architecture 

```text
Competition Data
       ↓
Data Cleaning and Feature Engineering
       ↓
Geographical and Route Inference
       ↓
Structural Delivery-Time Estimation
       ↓
Probabilistic Courier Assignment
       ↓
CatBoost + Neural Networks + Regime Models
       ↓
Profile-Specific Residual Corrections
       ↓
Local Spatial-Temporal Calibration
       ↓
Five-Fold Ensemble
       ↓
Final Submission
```

## Technical Approach

### 1. Data Standardisation and Temporal Feature Extraction

Parse three timestamp formats, align UTC timestamps to local time, standardise vehicle and payment categories, handle missing rider ages and extract temporal features.

### 2. Spatial Clustering and Route Reconstruction

Use DBSCAN to identify recurring kitchens and delivery locations. Infer a smooth river boundary using dynamic programming and estimate three potential crossings through robust numerical optimisation.

These inferred structures account for route detours beyond straight-line distance.

### 3. Structural Estimation of Delivery Duration

Decompose delivery duration into fixed delays and distance-dependent travel:

```text
Delivery Time = Fixed Delay + Travel Time
Travel Time = Effective Distance × Travel Pace
```

Estimate kitchen preparation, order workload, vehicle speed, courier effects and temporal travel conditions using regularised statistical modelling.

Kitchen and demand features use seven historical windows ranging from 5 to 60 minutes.

### 4. Courier Profiling and Assignment Inference

Construct approximate courier profiles using rider age, rating, vehicle category and timestamp-source information.

Evaluate up to 12 earlier candidate deliveries using estimated completion times, geographical proximity and courier availability. Account for overlapping assignments and downweight older deliveries that already explain intervening pickups.

### 5. Hybrid Residual Learning and Regime Specialisation

Combine complementary models to correct structural predictions.

| Model | Purpose |
|---|---|
| CatBoost | Nonlinear residual prediction |
| MLP neural networks | Complex feature interactions |
| Ridge regression | Regularised corrections |
| Two-component regression | Heterogeneous delivery-duration regimes |
| Specialist regressors | Profile-specific and pickup-delay corrections |

Different correction strategies are applied to consistent, mixed and frequently short-duration courier profiles.

### 6. Spatial-Temporal Calibration and Ensemble Aggregation

Estimate residual corrections using nearby pickup locations, similar times of day and weekday/weekend patterns.

Shrink corrections toward zero when historical evidence is limited. Average five outer-fold predictions and align order IDs with the submission template.

## Experimental Design and Validation Protocol

- Five shuffled development folds using seed `42`.
- Three inner splits for cross-fitted feature construction in the additional V4 models.
- Two additional disjoint validation folds using seed `917`, covering 30,954 orders.
- Chronological holdout using the first 100 dates for training and the final 20 dates for validation.

The two additional disjoint folds achieve a pooled RMSE of **4.58628**, compared with 4.61495 for the reference.

Feature and ensemble settings were selected on the development folds and held fixed for additional checks.

## Modelling Assumptions and Evaluation Limitations

- Inferred courier profiles may represent multiple individuals.
- River boundaries and crossings are statistical approximations, not verified geographical structures.
- Short-duration regimes describe recorded patterns rather than confirmed operational causes.
- Static location clustering uses unlabelled attributes from both training and test files.
- Order-history features assume earlier order records are available.
- Same-day label-dependent effects and local residual summaries may incorporate observations occurring after the prediction timestamp.
- The reference model reuses outer-training route geometry during inner feature construction.
- The chronological holdout reduces dependence on same-day labels but retains shared unlabelled location clustering.

Consequently, the original development RMSE is not a strictly causal, prediction-time evaluation. A real-time implementation would require stricter chronological feature construction.

All reported scores are validation metrics, not private leaderboard results.

## Implementation and Dependencies

Python 3.12 · NumPy · Pandas · SciPy · Scikit-learn · CatBoost

The pipeline runs entirely on CPU and does not require a GPU.

## Project Organisation

```text
Navapur_v4/
├── train.py
├── Navapur_v4.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

Raw datasets, checkpoints and generated predictions are excluded from the public repository.

## Local Setup and Reproducibility

Create a Python 3.12 environment and install dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the competition files inside `data/` or alongside `train.py`:

```text
data/
├── train.csv
├── test.csv
└── sample_submission.csv
```

Run training:

```bash
python train.py
```

For two parallel CPU workers on macOS:

```bash
caffeinate -i python train.py --workers 2
```

Completed folds are cached in `runs/checkpoints/` and reused when code and inputs remain unchanged. Clear checkpoints before reproducing results in a different environment.

Run additional validation:

```bash
python train.py --audit
```

This evaluates additional splits without modifying the submission or correcting the original information-availability assumptions.

## Cloud Execution via Google Colab

Open `Navapur_v4.ipynb` in a Python 3.12 runtime, execute the cells sequentially and upload all three competition CSV files when prompted.

Exact numerical results may vary slightly across hardware and software environments.

## Output Artifacts and Submission Format

| File | Description |
|---|---|
| `runs/submission_v4.csv` | Final test predictions |
| `runs/scores.csv` | Fold-level RMSE |
| `runs/oof.csv` | Out-of-fold predictions |
| `runs/audit.csv` | Additional validation results |
| `runs/checkpoints/` | Cached fold results |

The submission contains 33,061 predictions in the required format:

```csv
id,delivery_minutes
```

## Acknowledgements

- OpenAI ChatGPT — for assistance with code implementation, experimentation, debugging, validation and documentation.
- AI Confluence 2026, IIT Guwahati — for organising the competition and providing the dataset and problem statement.

All model development and evaluation were conducted using the supplied competition dataset, without external datasets or mapping services.

**Team Nirvi · AIC20260017**