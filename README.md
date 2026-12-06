# Prediction of Hypothyroidism Based on Thyroid Hormone Levels and Machine Learning Analysis

This project trains and compares seven machine learning classifiers that predict hypothyroidism from patient sex, age and thyroid hormone levels (TSH, T3, TT4, T4U). It reports accuracy and F1 for each model, picks the best one, and produces comparison plots (ROC curves, confusion matrices, accuracy and F1 bar charts, correlation heatmap and hormone boxplots).

## Models

* XGBoost
* Decision Tree
* Random Forest
* K-Nearest Neighbors (KNN)
* Logistic Regression
* Support Vector Machine (SVM)
* Gradient Boosting

## Project structure

```
.
├── main.py                         # Runs every model, picks the best one and draws all plots
├── hypo3.csv                       # Dataset used by the classifiers
├── hypothyroidism-negative.csv     # Full dataset used by the statistical analysis scripts
├── Hypothyroid_Classifier.pkl      # Saved trained classifier
├── requirements.txt
├── modules/
│   ├── load_dataframe.py           # Loads hypo3.csv and selects the feature columns
│   ├── xgboost.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── knn.py
│   ├── logistic_regression.py
│   ├── svm.py
│   ├── gratient_boosting.py
│   └── visualizations.py           # ROC, confusion matrix, accuracy/F1, heatmap and boxplots
└── statistical_analylis/
    ├── df_description.py           # Descriptive statistics of the dataset
    ├── tumor_hypo.py               # Tumor counts by hypothyroid / negative status
    └── IQR.ipynb                   # IQR based outlier analysis
```

## Dataset

The data comes from the **Thyroid Disease** dataset in the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/102/thyroid+disease

It is a collection of thyroid databases from the Garavan Institute in Sydney, donated by Ross Quinlan in 1986, and is released under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The two CSV files in this repository are prepared versions of that data, restricted to the `hypothyroid` and `negative` classes.

If you use the data, please cite it as:

> Quinlan, R. (1986). Thyroid Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5D010

Both CSV files are in the project root and are loaded automatically. You do not need to move them or set any path.

| File | Used by | Columns used |
|---|---|---|
| `hypo3.csv` | `main.py` and all models | `sex`, `age`, `TSH`, `T3`, `TT4`, `T4U`, `target` |
| `hypothyroidism-negative.csv` | `statistical_analylis/` | all columns, including `FTI` and `tumor` |

The `target` column has two classes: `hypothyroid` and `negative`.

## Requirements

* **Python 3.11** (3.10 and 3.12 should also work). Python 3.13 is **not** supported because the pinned `pandas==2.1.4` and `matplotlib==3.7.5` have no builds for it.
* pip

## Setting up the environment

### Option 1: venv

**Windows (PowerShell)**

```powershell
cd Prediction-of-hypothyroidism-based-on-thyroid-hormone-levels-and-machine-learning-analysis
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install shap
```

If PowerShell blocks the activation script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Windows (Command Prompt)**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install shap
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install shap
```

### Option 2: conda

```bash
conda create -n hypothyroid python=3.11 -y
conda activate hypothyroid
pip install -r requirements.txt
pip install shap
```

> `shap` is imported by `modules/xgboost.py` but is not listed in `requirements.txt`, so it has to be installed separately as shown above.

To leave the environment later, run `deactivate` (venv) or `conda deactivate` (conda).

## How to run

### Train and compare all models

With the environment activated, from the project root:

```bash
python main.py
```

What happens:

1. The dataset head and the class counts are printed.
2. All seven models are trained and evaluated, and each prints its classification report.
3. The best model (by score) is printed, for example:

   ```
   ==========================================
   Best Algorithm: XGBOOST with Score: 95.03%
   ==========================================
   ```

4. The plots open one after another. **Close each plot window to continue to the next one.**
5. The scores of every model are written to `Scores.txt` in the folder you ran the command from. The file is deleted and recreated on every run.

### Statistical analysis

These scripts find the dataset on their own, so they can be run from any folder:

```bash
python statistical_analylis/df_description.py
python statistical_analylis/tumor_hypo.py
```

### IQR notebook

Jupyter is not part of `requirements.txt`, so install it first:

```bash
pip install notebook
```

Then start Jupyter **from inside the `statistical_analylis` folder**, because the notebook looks for the dataset one folder up from where Jupyter was started:

```bash
cd statistical_analylis
jupyter notebook IQR.ipynb
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'shap'` | Run `pip install shap` |
| `pip install` fails while building pandas or matplotlib | You are on Python 3.13 or newer. Create the environment with Python 3.11 |
| `FileNotFoundError` for a CSV in the notebook | Start Jupyter from inside `statistical_analylis` |
| The script seems stuck after printing the best model | A plot window is open. Close it to continue |
