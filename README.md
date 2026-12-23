# CosmiCode Data Science Internship

Weekly tasks from my Data Science internship at CosmiCode. Over 8 weeks the notebooks go from loading and cleaning a housing dataset, through visualization, feature engineering and classic scikit-learn models, to PCA, time series forecasting, NLP preprocessing, a small Keras model served with Flask, and a capstone project on the Pokemon dataset with a written report. Each task has short notes explaining the concept and what the output shows.

## What is inside

The task sheet for each week is embedded at the top of its notebook.

| File | Tasks |
| --- | --- |
| `Week  (1).ipynb`, `week-1.py` | Housing dataset: summary and missing data check, NumPy operations, cleaning, line and bar charts. `week-1.py` combines the steps into one script. |
| `Week  (2).ipynb` | Outlier handling, MinMax and Standard scaling, missing values, merging datasets, type conversion. |
| `Week  (3).ipynb` | Histograms and box plots, Seaborn pair plots, correlation heatmap, subplots, a reusable plotting function. |
| `Week  (4).ipynb` | Feature engineering, a synthetic time series, processing a large dataset in chunks and with Dask, PCA, removing multicollinearity with VIF. |
| `Week (5).ipynb` | Linear regression for house prices, a price-category classifier, cross-validation, GridSearchCV tuning. |
| `Week  (6).ipynb` | K-Means clustering of houses, then Random Forest, Decision Tree, SVM and a scikit-learn Pipeline trained to predict those cluster labels. |
| `Week  (7).ipynb` | PCA on the Wine dataset, ARIMA forecasting on Air Passengers, NLTK tokenization, stop words, stemming and lemmatization, a Keras classifier on Wine, and a Flask API that serves it. |
| `Week  (8).ipynb` | Capstone on the Kaggle Pokemon dataset (801 rows, 41 columns): cleaning, EDA, a Random Forest classifier for legendary status and a Random Forest regressor for `base_total`. |
| `Week-8-Documentation.ipynb` | Written capstone report: dataset, method, results, challenges and solutions. |
| `datasets/wine/` | UCI Wine dataset used in Week 7. |

## Key results (from the saved notebook outputs)

- **House price regression (Week 5):** R squared 0.646.
- **House price category classifier (Week 5):** 82.9% accuracy, 0.818 F1, 79.1% mean 5-fold cross-validation accuracy, 79.4% after GridSearchCV.
- **Cluster label classifiers (Week 6):** 94% (Random Forest), 96% (SVM) and 95% (Pipeline) accuracy on a 164-row test split.
- **Wine classifier (Week 7):** 100% test accuracy on the small Wine test set.
- **Pokemon capstone (Week 8):** 95.65% accuracy for legendary classification (recall on the rare legendary class is lower because of class imbalance), and R squared 0.849 for `base_total` regression.

## Tech

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, statsmodels (ARIMA), NLTK, Dask, TensorFlow / Keras, Flask, Jupyter.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels nltk dask tensorflow flask notebook
jupyter notebook
```

Most notebooks read data from a local `Datasets/` folder (for example `Datasets/House Price Prediction/Housing.csv`, `Datasets/AirPassengers.csv` and the Kaggle Pokemon CSV), which is not committed. Download those datasets into `Datasets/` before running. `Week  (4).ipynb` still contains a leftover git merge marker in its metadata, so some Jupyter versions may refuse to open it until that is cleaned up.
