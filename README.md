# Forest Fire Analysis: Can Weather Conditions Predict Burned Area?

An exploratory data analysis and machine learning project investigating the relationship between environmental conditions and forest fire damage using the UCI Forest Fires dataset.

## Dataset

- **Source:** [Kaggle – Forest Fires Data Set](https://www.kaggle.com/datasets/elikplim/forest-fires-data-set)
- **Observations:** 517
- **Features:** 12 input variables
- **Target:** Burned area in hectares

The dataset contains geographic coordinates, weather measurements, fire-weather indices, and recorded burned area.

## Exploratory Data Analysis

Key findings:

- 517 observations with no missing values.
- 247 observations (47.8%) recorded zero burned area.
- Mean burned area: 12.85 hectares.
- Median burned area: 0.52 hectares.
- Maximum burned area: 1,090.84 hectares.
- August and September account for 356 observations.

The target variable is heavily right-skewed: most recorded fires burned relatively small areas, while a few burned substantially larger areas.

Initial correlation analysis also showed weak linear relationships between individual environmental variables and burned area.

## Machine Learning

I evaluated several regression approaches:

- Dummy Regressor (median baseline)
- Linear Regression
- Linear Regression with a log-transformed target
- Random Forest
- Random Forest with a log-transformed target
- Extra Trees
- Extra Trees with a log-transformed target

Models were evaluated using five-fold shuffled cross-validation.

### Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Baseline | 12.84 | 64.77 | -0.037 |
| Linear Regression (Log) | 13.03 | 64.39 | -0.025 |
| Random Forest (Log) | 13.19 | 64.50 | -0.029 |
| Extra Trees (Log) | 13.47 | 64.66 | -0.034 |
| Linear Regression | 20.24 | 63.87 | -0.009 |
| Extra Trees | 20.44 | 67.39 | -0.123 |
| Random Forest | 22.68 | 69.47 | -0.193 |

The median baseline achieved the lowest MAE. None of the tested machine learning models meaningfully outperformed it.

Log-transforming the target improved the MAE of the tree-based models, but did not produce a substantial improvement over the baseline.

## Conclusion

The experiments suggest that the available geographic and environmental features alone are insufficient to reliably predict burned area in this dataset.

The limited dataset size, heavily skewed target distribution, and lack of strong relationships between individual features and burned area make accurate predictions difficult.

An important limitation is that the dataset contains recorded fire incidents rather than a complete record of days with and without fires. Consequently, this project investigates burned-area prediction for recorded incidents, not wildfire occurrence prediction.

## Project Structure

```text
forest-fire-analysis/
├── data/
│   └── forestfires.csv
├── outputs/
│   └── plots/
│       ├── model_comparison.csv
│       ├── feature_importance.csv
│       ├── monthly_analysis.csv
│       └── oof_predictions.csv
├── src/
│   ├── data_loader.py
│   ├── exploration.py
│   ├── target_analysis.py
│   ├── train.py
│   └── final_report.py
├── main.py
├── requirements.txt
└── README.md
```

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run exploratory analysis:

```bash
python3 -m src.exploration
```

Run target analysis:

```bash
python3 -m src.target_analysis
```

Run model experiments:

```bash
python3 -m src.train
```

Generate final reports and visualizations:

```bash
python3 -m src.final_report
```

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
