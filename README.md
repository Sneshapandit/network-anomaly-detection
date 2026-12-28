# AI Network Anomaly Detection

An end-to-end machine-learning system for detecting anomalous network traffic in the UNSW-NB15 dataset. The project combines a normal-only autoencoder, reproducible preprocessing, validation-based threshold selection, a Streamlit dashboard, and batch inference for new CSV files.

**Live app:** https://network-anomaly-detection.streamlit.app

## Results

On the 82,332 records of the official test set, which are not used for training or for choosing the threshold:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Autoencoder | 84.0% | 87.3% | 83.1% | 0.851 | 0.900 |
| Isolation Forest (baseline) | 73.5% | 72.9% | 82.5% | 0.774 | 0.780 |

The autoencoder still raises a false alarm on 14.8% of normal traffic and misses 16.9% of attacks.

## What it does

```text
UNSW-NB15 CSV
  → training-fitted scaler + one-hot encoder
  → normal-only autoencoder
  → reconstruction error
  → validation-selected threshold
  → Normal / Anomaly prediction
  → Streamlit analysis and CSV export
```

## Key engineering decisions

- **Normal-only training:** the autoencoder is fitted only on `label == 0` traffic.
- **No leakage:** the encoder and scaler are fitted on the training partition only; validation, test, and uploaded traffic reuse the same artifacts.
- **Threshold discipline:** the anomaly threshold maximizes F1 on a held-out validation set. The test set is evaluated only after that threshold is fixed.
- **Reproducible inference:** model, preprocessing metadata, column ordering, threshold, and training metadata are saved together.
- **Safe uploaded data:** expected columns are validated, optional target columns are ignored, and unseen categorical values are handled without refitting.
- **Operational visibility:** results include precision/recall/F1 alongside balanced accuracy, ROC-AUC, average precision, false-positive rate, and false-negative rate.
- **Service safeguards:** uploads are size- and format-checked, inference endpoints can require an API key, and every request receives a traceable request ID.

## Repository layout

```text
dashboard/app.py                 Streamlit analytics and upload inference UI
src/preprocess.py                Train/validation/test split and artifact persistence
src/model.py                     Normal-only autoencoder training and threshold selection
src/inference/predict.py         Reusable dataframe inference module
src/evaluation/evaluate.py       Final held-out test evaluation
src/evaluation/benchmark.py      Isolation Forest unsupervised baseline
src/evaluation/metrics.py        Shared classification and ranking metrics
api/main.py                      FastAPI inference service
compose.yaml                     Deploys dashboard and API together
tests/                           Unit tests for preprocessing and inference contracts
.streamlit/config.toml           Pastel light dashboard theme
```

## Run locally

Prerequisites: Python 3.11+ and the UNSW-NB15 train/test CSV files in `data/raw/`.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Create train/validation/test arrays and preprocessing artifacts.
python -m src.preprocess

# Train the autoencoder and save model, threshold, metrics, and metadata.
python -m src.model

# Evaluate the saved production configuration on the untouched test set.
python -m src.evaluation.evaluate

# Optional: compare against a normal-only Isolation Forest baseline.
python -m src.evaluation.benchmark

# Launch the dashboard. It uses the saved model directly.
streamlit run dashboard\app.py

# Optional: run the inference API, and set INFERENCE_API_URL to make the dashboard use it.
uvicorn api.main:app --port 8000
```

Optional API protection: copy `.env.example` to `.env`, choose a long random
value, and set `INFERENCE_API_KEY` in both service environments. The dashboard
sends it as `X-API-Key`; `/health` remains public for deployment probes.

## Saved artifacts

All runtime artifacts are written under `data/processed/`. The files the dashboard needs are in the repository, so it runs without retraining. The raw data and training arrays are ignored by Git:

| Artifact | Purpose |
|---|---|
| `anomaly_autoencoder.keras` | Trained Keras autoencoder |
| `encoder.pkl`, `scaler.pkl` | Fitted preprocessing objects |
| `preprocessing_metadata.pkl` | Feature order, column types, and imputation values |
| `threshold.json` | Single source of truth for the production threshold |
| `model_metadata.json` | Architecture, seed, data sizes, and training configuration |
| `experiment_results.json` | Validation/test metrics for the autoencoder run |
| `isolation_forest_baseline.json` | Optional comparable unsupervised baseline metrics |

## Dashboard capabilities

- Current test-set performance, confusion matrix, and reconstruction-error analysis
- Model-status panel with feature count, saved threshold, and training date
- Upload an UNSW-NB15-style CSV for real inference, or try the included `sample_traffic.csv` (120 test records)
- Download predictions containing `sample_id`, reconstruction error, binary prediction, and readable label
- Data-quality report for missing fields, numeric mean shifts, and unseen categories
- Baseline comparison when `python -m src.evaluation.benchmark` has been run

The dashboard never trains a model. It loads the saved artifacts only.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The included tests verify unknown-category handling, required-column validation,
safe removal of optional target columns, operational metric calculations, and
API-key/empty-upload behaviour. GitHub Actions compiles the application and runs
this suite on every push and pull request.

## Docker

Run the dashboard and its inference API together. Train first so that
`data/processed/` contains the saved artifacts.

```powershell
docker compose up --build
```

Open `http://localhost:8501`; interactive API documentation is at
`http://localhost:8000/docs`. Raw datasets and trained artifacts stay outside
the images and are mounted read-only.

## Limitations and next steps

The autoencoder trains on normal traffic only, but choosing its threshold uses
labelled validation data. It is a baseline, not a claim of production-ready
intrusion prevention. Before a real security deployment, add organization-level
identity/authentication, external secret storage, load testing, alert routing,
and a supervised benchmark with per-attack-category analysis.

## Data

[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset): N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems", MilCIS, 2015.
