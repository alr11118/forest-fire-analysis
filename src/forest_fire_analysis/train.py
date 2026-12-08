import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from forest_fire_analysis.data_loader import load_data
#from forest_fire_analysis.data_loader import load_data


RANDOM_STATE = 42

NUMERICAL_FEATURES = [
    "X", "Y", "FFMC", "DMC", "DC",
    "ISI", "temp", "RH", "wind", "rain"
]

CATEGORICAL_FEATURES = ["month", "day"]

def build_preprocessor():
    # Encode categorical features and keep numerical ones

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES
            )
        ]
    )
def build_model(model, log_target=False):
    # Build the preprocessig and modeling pipeline

    pipeline = Pipeline([
        ("preprocesssor", build_preprocessor()),
        ("model", model)
    ])

    if log_target:
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1
        )

    return pipeline

def evaluate_model(model, x, y, cv):
    # Evaluate model using out-og-fold predictions

    predictions = cross_val_predict(
        model, 
        x, 
        y, 
        cv = cv, 
        n_jobs=-1
    )

    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

def run_experiments():
    df = load_data()

    x = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df["area"]

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = {
        "Dummy Baseline": build_model(
            DummyRegressor(strategy="median")
        ),
        "Linear Regression": build_model(
            LinearRegression()
        ),
        "Linear Regression (Log)": build_model(
            LinearRegression(),
            log_target=True
        ),
        "Random Forest": build_model(
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        ),
        "Random Forest (Log)": build_model(
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1
            ),
            log_target=True
        ),
        "Extra Trees": build_model(
            ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        ),
        "Extra Trees (Log)": build_model(
           ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1
            ),
            log_target=True
        )
    }

    results = []

    print("\n========== MODEL EXPERIMENTS ==========")

    for name, model in models.items():
        print(f"\nTraining: {name}")

        metrics = evaluate_model(model, x, y, cv)

        results.append({
            "Model": name,
            **metrics
        })

        print(
            f"MAE{metrics['MAE']:.3F} | "
            f"RMSE{metrics['RMSE']:.3F} | "
            f"R2{metrics['R2']:.3F} | "
        )

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("MAE")

    print("\n========== FINAL RESULTS ==========")
    print(results_df.to_string(index=False))

    return results_df

if __name__ == "__main__":
    run_experiments()

