# CIS 5450 · Indego Long-Ride Prediction

Can information available at checkout predict whether a Philadelphia Indego bike-share trip will last **more than 20 minutes**? This project uses historical trips to compare binary classifiers and select a decision threshold for a later operating period.

## Run the notebook

From the repository root, create a Python environment and launch JupyterLab.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open [indego_trips_analysis.ipynb](indego_trips_analysis.ipynb), select the Python kernel from `.venv`, and run the cells in order. The first run builds `data/full_data.csv` from the bundled quarterly CSVs. Feature preparation writes the train, validation, and test splits as Parquet files in `data/processed/`.

## Data and evaluation

The input files cover 2024 Q1 through 2026 Q3. Checkout features include bike type, passholder type, cyclic time features, and the start station's planning district. The tree and kernel experiments also evaluate checkout coordinates. Trip duration defines the label.

| Period | Use |
| --- | --- |
| 2024–2025 | Model fitting, chronological hyperparameter tuning, and calibration where applicable |
| 2026 Q1–Q2 | Common validation set for comparing models and selecting decision thresholds |
| 2026 Q3 | Reserved final test set |

The notebook covers data cleaning, exploratory analysis, feature engineering, and model selection. Section 5 compares L1 Logistic Regression, Random Forest, Histogram Gradient Boosting, XGBoost, an approximate RBF kernel SVM, and a PyTorch multilayer perceptron. The two Random Forest weighting settings enter the comparison separately. Section 5.5 summarizes the hyperparameter searches and selects the model and cutoff using validation F1.

## Validation results (Section 5.5)

These scores use the same 689,135 validation rides from 2026 Q1–Q2. Average precision (AP) measures ranking quality, and each model's cutoff maximizes its validation F1.

| Candidate | AP | Tuned F1 |
| --- | ---: | ---: |
| XGBoost | 0.4521 | 0.4715 |
| Histogram Gradient Boosting | 0.4510 | 0.4709 |
| Random Forest, unweighted | 0.4419 | 0.4670 |
| Random Forest, balanced | 0.4398 | 0.4657 |
| Approximate RBF SVM | 0.4198 | 0.4550 |
| PyTorch MLP | 0.4163 | 0.4514 |
| Logistic Regression | 0.4059 | 0.4441 |

Section 5.5 selected **XGBoost** and froze the decision cutoff at `0.21916623413562775`.

## 2026 Q3 final test results (Section 6)

The XGBoost model was evaluated on **541,198 held-out trips** using the frozen cutoff above. Long rides made up **17.48%** of the test set. The saved Section 6 results come from a local XGBoost 3.0.1 rebuild of the selected configuration.

| Metric | Test estimate | 95% confidence interval |
| --- | ---: | ---: |
| AP | 0.4214 | 0.4045–0.4360 |
| Precision | 0.3640 | 0.3526–0.3752 |
| Recall | 0.5835 | 0.5605–0.6030 |
| F1 | 0.4484 | 0.4334–0.4614 |

Section 6.2 calculates percentile intervals from **1,999 bootstrap replicates** using **13 calendar blocks** of seven or eight days. The model scores and cutoff are fixed throughout resampling.

## Data sources

- Quarterly trip records and the trip-field dictionary are available from Indego. [Indego Trip Data](https://www.rideindego.com/about/data/)
- Planning district boundaries are used to map starting locations to Philadelphia's 18 planning districts. [Philadelphia Planning Districts metadata](https://metadata.phila.gov/#home/datasetdetails/5543864620583086178c4e7d/representationdetails/55438a839b989a05172d0cfd/)
