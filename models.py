import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURE_COLUMNS = [
    "living_area_sqft",
    "bedrooms",
    "bathrooms",
    "year_built",
]


def create_models():
    """Create models with preprocessing kept inside each training pipeline."""
    linear_regression = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    random_forest = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
        ]
    )

    return [
        ("Linear Regression", linear_regression),
        ("Random Forest", random_forest),
    ]


def evaluate_dataset(dataset_name, data):
    """Train and evaluate both models for one dataset's standardized columns."""
    data = data.dropna(subset=["sale_price"])
    features = data[FEATURE_COLUMNS]
    target = data["sale_price"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )

    cross_validation = KFold(n_splits=10, shuffle=True, random_state=42)
    metric_rows = []
    model_details = {}

    for model_name, model in create_models():
        # Use cross-validation on the training data; save the test data for the final check.
        cv_scores = cross_val_score(
            model,
            x_train,
            y_train,
            cv=cross_validation,
            scoring="r2",
        )

        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        absolute_error = np.abs(y_test.to_numpy() - predictions)
        wape = absolute_error.sum() / np.abs(y_test.to_numpy()).sum() * 100

        metrics = {
            "Dataset": dataset_name,
            "Model": model_name,
            "CV R2 Mean": cv_scores.mean(),
            "CV R2 Std": cv_scores.std(),
            "Test MAE": mean_absolute_error(y_test, predictions),
            "Test RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "Test R2": r2_score(y_test, predictions),
            "Test WAPE (%)": wape,
        }
        metric_rows.append(metrics)

        details = {
            "cv_scores": cv_scores,
            "metrics": metrics,
            "predictions": pd.DataFrame(
                {
                    "actual": y_test,
                    "predicted": predictions,
                },
                index=y_test.index,
            ),
        }
        if model_name == "Random Forest":
            details["feature_importance"] = model.named_steps[
                "model"
            ].feature_importances_

        model_details[model_name] = details

    return pd.DataFrame(metric_rows), model_details
