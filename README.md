# DataDrift-Shield

A self-healing machine learning system for customer churn prediction. It trains a
baseline model, detects when incoming data has drifted away from the training
data, explains *why* using SHAP, and uses Google's Gemini API to turn that
evidence into a plain-language diagnostic report. It then decides whether the
model should be retrained and automatically replaces the production model only
if the retrained version is actually better.

Dataset: IBM Telco Customer Churn sample data (7,043 customers, 21 columns), from IBM's GitHub repo `IBM/telco-customer-churn-on-icp4d`. It is sample data for a fictional telecom company.

## Pipeline

```
train_baseline.py  -->  detect_drift.py  -->  explain_model.py  -->  generate_report.py  -->  retrain_validate.py
   (Module 1)           (Module 2)            (Module 3)             (Module 4)               (Module 5)
```

| Module | Script | What it does | Status |
|---|---|---|---|
| 1. Baseline model | `src/train_baseline.py` | Trains an XGBoost classifier on the Telco churn dataset. | Done |
| 2. Drift detection | `src/detect_drift.py` | Runs a Kolmogorov–Smirnov test comparing a reference batch against an incoming batch; includes a controlled experiment (MonthlyCharges shifted +20%). | Done |
| 3. Explainability | `src/explain_model.py` | Computes SHAP values and saves feature-importance and summary plots. | Done |
| 4. GenAI reporting | `src/generate_report.py` | Sends the drift + SHAP evidence to Gemini, which writes a plain-language diagnostic report. | Done |
| 5. Retraining & validation | `src/retrain_validate.py` | Retrains a "challenger" model on newer data and only promotes it if it beats the current "champion" on the same test set. | Done |
| 6. Monitoring dashboard | `app.py` (Streamlit) | Shows drift status, SHAP plots, the Gemini report, and model version history in one dashboard. | Done |

## Self-healing (one command)

`src/self_heal.py` joins Modules 2 to 5 into one automatic loop:

1. Check new data for drift (KS-test for numbers, chi-square for text columns).
2. If drift is found, explain it with SHAP and write a plain-language report (Gemini, or a template if Gemini is not available).
3. Train a challenger on the old data plus part of the new data.
4. Test champion and challenger on held-out **new** data and on the **original** test data.
5. Replace the champion only if the challenger is better on new data **and** not much worse on the original data. The old model is archived in `models/archive/` first, so any change can be undone. Every run is saved to `outputs/pipeline_log.csv`.

```bash
python src/self_heal.py                                   # demo: simulate +20% drift on MonthlyCharges
python src/self_heal.py --shift MonthlyCharges=1.2 --concept-drift MonthlyCharges   # drift + a real pattern change
python src/self_heal.py --new-data data/incoming/new_batch.csv     # your own new data (same columns)
python src/self_heal.py --new-data new.csv --dry-run               # check only, change nothing
```

The same thing is available in the dashboard (section 5): upload a CSV and press **Run self-healing**.

**Use it on another project:** edit only `config.yaml` (dataset path, label column, positive label, columns to monitor). Nothing in the code is specific to churn.

**Limits (honest):** retraining needs *labelled* new data. If the new file has no label column, the pipeline reports the drift and waits for labels. Drift in the data does not always hurt the model, so the system only replaces the model when a new one is measurably better.

## Results (baseline)

- Accuracy: about **80%**
- ROC-AUC: about **0.84**

## Project structure

```
DataDrift-Shield/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                     # Streamlit dashboard (Module 6)
├── config.yaml                # settings; change this to reuse on another dataset
├── data/
│   └── Telco-Customer-Churn.csv   # not committed (see .gitignore); see Setup
├── src/
│   ├── train_baseline.py      # Module 1
│   ├── detect_drift.py        # Module 2
│   ├── explain_model.py       # Module 3
│   ├── generate_report.py     # Module 4
│   ├── retrain_validate.py    # Module 5
│   └── self_heal.py           # Modules 2-5 in one self-healing loop
├── tests/
│   └── test_drift_and_model.py
├── docs/
│   └── design.md              # architecture + requirements mapping
├── reports/                   # SHAP plots + Gemini diagnostic report (generated)
├── models/                    # saved model files (generated, not committed)
└── outputs/                   # retraining/validation logs (generated)
```

## Setup

```bash
pip install -r requirements.txt
```

Place `Telco-Customer-Churn.csv` in `data/` (not committed to keep the repo light).
For the GenAI report, create a `.env` file in the project root with:

```
GEMINI_API_KEY=your_key_here
```

## Running it

```bash
python src/train_baseline.py        # trains and saves the baseline model
python src/detect_drift.py          # runs the KS-test drift experiment
python src/explain_model.py         # SHAP plots -> reports/
python src/generate_report.py       # Gemini diagnostic report -> reports/
python src/retrain_validate.py      # retrain, validate, and promote if better
python src/self_heal.py             # self-healing loop (drift -> explain -> retrain -> safe replace)
streamlit run app.py                # monitoring dashboard
```

## Tests

```bash
pytest tests/
```

## Requirements document

Full functional/non-functional requirements and the module/sprint plan: see
`docs/requirements.md` (also submitted separately as a Word document to the guide).

## Live self-healing (watch mode)

```
python src/self_heal.py --watch      # terminal 1: heals automatically when a CSV lands in data/incoming/
streamlit run app.py                 # terminal 2: live dashboard (status, steps, model version, charts)
python src/self_heal.py --demo-file  # drop a drifted demo CSV into data/incoming/
python src/self_heal.py --restore    # bring back the previous model
```
Processed files move to `data/processed/`; bad files move to `data/failed/` with an error note.
Before a demo, reset the model with `python src/train_baseline.py`.
