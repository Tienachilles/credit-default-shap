# Explaining and Calibrating Credit Card Default Prediction

A SHAP-based visual analysis of the UCI *Default of Credit Card Clients* dataset.

![Python](https://img.shields.io/badge/python-3.13-blue)
![Notebooks](https://img.shields.io/badge/notebooks-3-orange)
![Data](https://img.shields.io/badge/data-UCI%20(CC%20BY%204.0)-lightgrey)

This project predicts whether a credit card client defaults next month, then opens the model with SHAP to see what it relies on and whether its probabilities can be trusted. It was written for the Data Visualisation course at the National Economics University (NEU).

<p align="center">
  <img src="figures/fig00_method.png" alt="Study design and a worked SHAP example" width="90%">
</p>

## Research questions

| | Question | Notebook |
|---|---|---|
| **RQ1** Explore | Which payment-history, credit-limit and demographic characteristics separate clients who default from those who do not? | `01_eda.ipynb` |
| **RQ2** Apply | Does XGBoost beat a logistic regression baseline (ROC-AUC, PR-AUC, Brier score), and are its probabilities calibrated? | `02_models.ipynb` |
| **RQ3** Explain | What does SHAP say drives the predictions, does it agree with RQ1, and is performance even across age and credit-limit groups? | `03_shap.ipynb` |

## Key results

Test set of 6,000 clients, used once.

| Metric | Logistic regression | XGBoost |
|---|---|---|
| ROC-AUC | 0.734 | **0.780** |
| PR-AUC | 0.498 | **0.558** |
| Brier score | 0.144 | **0.135** |
| Expected calibration error | 0.030 | **0.013** |

- Recent payment status (`PAY_0`) dominates: the default rate rises from 13.8% (paid on time) to about 70% (two or more months late).
- The SHAP feature ranking agrees with the exploratory ranking (Spearman rho = 0.82). The exception is the latest bill amount, which has a U-shaped effect that a simple correlation misses.
- ROC-AUC stays between 0.76 and 0.79 across age and credit-limit groups. The highest-limit group is under-predicted (14.3% predicted vs 17.0% observed).

## Figures

| | | |
|---|---|---|
| <img src="figures/fig02_default_by_pay0.png" width="260"><br>Default rate by payment status | <img src="figures/fig09_calibration_test.png" width="260"><br>Calibration on the test set | <img src="figures/fig10_shap_beeswarm.png" width="260"><br>SHAP global importance |
| <img src="figures/fig08_roc_pr_test.png" width="260"><br>ROC and PR curves | <img src="figures/fig12_shap_dependence.png" width="260"><br>SHAP dependence | <img src="figures/fig13_shap_local.png" width="260"><br>Two individual explanations |

All figures are in [`figures/`](figures/).

## Data

UCI *Default of Credit Card Clients* (Yeh and Lien, 2009): 30,000 clients in Taiwan (April to September 2005), 23 features, 22.1% default. Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Files in `data/raw/` are never modified. `data/processed/` is created by notebook 01.

## Getting started

Requires Python 3.13.

```bash
git clone https://github.com/Tienachilles/credit-default-shap.git
cd credit-default-shap
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order, each with "Restart & Run All":

| Step | File | Outputs |
|---|---|---|
| 1 | `notebooks/01_eda.ipynb` | `fig01`-`fig06`, `data/processed/` |
| 2 | `notebooks/02_models.ipynb` | `fig07`-`fig09`, `models/` |
| 3 | `notebooks/03_shap.ipynb` | `fig10`-`fig14`, `models/subgroup_metrics.csv` |
| 4 | `python -m src.make_method_figure` | `fig00` |

Notebook 03 needs the outputs of notebook 02. The random seed is set once (`SEED = 42` in `src/data.py`).

## Method in brief

- Stratified 80/20 train/test split. The test set is used once, at the end.
- All preprocessing and tuning sit inside scikit-learn pipelines and cross-validation on the training set, so nothing leaks from the test set.
- Models: logistic regression (baseline) and XGBoost (grid search, 5-fold CV, log loss).
- Evaluation: ROC-AUC, PR-AUC, Brier score, expected calibration error, reliability diagram, paired bootstrap for differences.
- Explanation: TreeSHAP on the test set, in log-odds, with an additivity check.

## Repository structure

```
.
├── data/
│   ├── raw/            original data (read-only)
│   └── processed/      cleaned data and rankings
├── notebooks/          01_eda, 02_models, 03_shap
├── src/                data.py, viz.py, models.py, make_method_figure.py
├── figures/            PNG figures (300 dpi)
├── models/             fitted models and result tables
├── docs/learning_log/  project log and the paper (PDF)
├── requirements.txt
└── README.md
```

## Paper

The full IEEE-format write-up is at [`docs/learning_log/paper.pdf`](docs/learning_log/paper.pdf).

## Use of AI

I am the author of this project and responsible for its content. An AI assistant (Claude) was used as a support tool for code, figures and text editing.

## Data citation

Yeh, I-C., and Lien, C-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.

## Author

Be Thanh Tien, National Economics University.
