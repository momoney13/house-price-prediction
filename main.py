from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data_utils import (
    DATASET_PATHS,
    get_comparable_data,
    inspect_data,
    load_data,
)
from models import evaluate_dataset


OUTPUT_FOLDER = Path(__file__).parent / "outputs"


def create_visualizations(dataset_name, comparable_data):
    """Save a price histogram and a living-area-versus-price scatter plot."""
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    prices = comparable_data["sale_price"].dropna()
    living_area_and_price = comparable_data.dropna(
        subset=["living_area_sqft", "sale_price"]
    )
    file_prefix = dataset_name.lower().replace(" ", "_")

    plt.figure(figsize=(8, 5))
    plt.hist(prices, bins=30, edgecolor="black")
    plt.title(f"{dataset_name}: Sale Price Distribution")
    plt.xlabel("Sale price")
    plt.ylabel("Number of homes")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / f"{file_prefix}_price_distribution.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(
        living_area_and_price["living_area_sqft"],
        living_area_and_price["sale_price"],
        alpha=0.35,
    )
    plt.title(f"{dataset_name}: Living Area and Sale Price")
    plt.xlabel("Living area (square feet)")
    plt.ylabel("Sale price")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / f"{file_prefix}_living_area_vs_price.png")
    plt.close()


def create_model_visualizations(dataset_name, model_details):
    """Save model comparison, prediction, residual, and feature-importance charts."""
    file_prefix = dataset_name.lower().replace(" ", "_")

    model_names = list(model_details)
    cv_scores = [model_details[name]["cv_scores"] for name in model_names]
    plt.figure(figsize=(8, 5))
    plt.boxplot(cv_scores, tick_labels=model_names)
    plt.title(f"{dataset_name}: Training Cross-Validation R²")
    plt.xlabel("Model")
    plt.ylabel("R² score")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / f"{file_prefix}_cross_validation.png")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, metric, title in zip(
        axes,
        ["Test MAE", "Test RMSE"],
        ["Test MAE", "Test RMSE"],
    ):
        values = [
            model_details[name]["metrics"][metric]
            for name in model_names
        ]
        bars = axis.bar(model_names, values)
        axis.bar_label(bars, fmt="%.0f", padding=3)
        axis.set_title(title)
        axis.set_ylabel("Error (dollars)")
        axis.tick_params(axis="x", rotation=12)
    fig.suptitle(f"{dataset_name}: Test-Set Errors")
    fig.tight_layout()
    fig.savefig(OUTPUT_FOLDER / f"{file_prefix}_test_errors.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, model_name in zip(axes, model_names):
        predictions = model_details[model_name]["predictions"]
        actual = predictions["actual"]
        predicted = predictions["predicted"]
        minimum = min(actual.min(), predicted.min())
        maximum = max(actual.max(), predicted.max())

        axis.scatter(actual, predicted, alpha=0.5)
        axis.plot([minimum, maximum], [minimum, maximum], "r--")
        axis.set_title(model_name)
        axis.set_xlabel("Actual sale price ($)")
        axis.set_ylabel("Predicted sale price ($)")
    fig.suptitle(f"{dataset_name}: Actual vs. Predicted Prices")
    fig.tight_layout()
    fig.savefig(OUTPUT_FOLDER / f"{file_prefix}_predictions.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, model_name in zip(axes, model_names):
        predictions = model_details[model_name]["predictions"]
        residuals = predictions["actual"] - predictions["predicted"]
        axis.scatter(predictions["predicted"], residuals, alpha=0.5)
        axis.axhline(0, color="red", linestyle="--")
        axis.set_title(model_name)
        axis.set_xlabel("Predicted sale price ($)")
        axis.set_ylabel("Actual - predicted ($)")
    fig.suptitle(f"{dataset_name}: Test-Set Residuals")
    fig.tight_layout()
    fig.savefig(OUTPUT_FOLDER / f"{file_prefix}_residuals.png")
    plt.close(fig)

    importances = model_details["Random Forest"]["feature_importance"]
    feature_names = [
        "Living area",
        "Bedrooms",
        "Bathrooms",
        "Year built",
    ]
    order = importances.argsort()
    plt.figure(figsize=(8, 5))
    plt.barh(
        [feature_names[index] for index in order],
        importances[order],
    )
    plt.title(f"{dataset_name}: Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / f"{file_prefix}_feature_importance.png")
    plt.close()


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    print("Shared feature candidates (standardized names):")
    print("Sale price, living area (square feet), bedrooms, bathrooms, and year built.")
    print(
        "Note: Ames FullBath counts full bathrooms above ground. King County "
        "bathrooms can include partial bathrooms, so these measures are not equivalent."
    )
    print("\nCSV files:")
    for dataset_name, path in DATASET_PATHS.items():
        print(f"{dataset_name}: {path.relative_to(Path(__file__).parent)}")

    all_metrics = []
    for dataset_name in DATASET_PATHS:
        data = load_data(dataset_name)
        inspect_data(dataset_name, data)
        comparable_data = get_comparable_data(dataset_name, data)

        print("\nSale price statistics:")
        print(comparable_data["sale_price"].describe().to_string())

        create_visualizations(dataset_name, comparable_data)
        metrics, model_details = evaluate_dataset(dataset_name, comparable_data)
        all_metrics.append(metrics)

        for model_name, details in model_details.items():
            model_metrics = details["metrics"]
            print(
                f"\n{dataset_name} - {model_name}: "
                f"CV R2 = {model_metrics['CV R2 Mean']:.3f} "
                f"(+/- {model_metrics['CV R2 Std']:.3f})"
            )

        create_model_visualizations(dataset_name, model_details)

    results = pd.concat(all_metrics, ignore_index=True)
    results.to_csv(OUTPUT_FOLDER / "model_evaluation_results.csv", index=False)
    print("\nHeld-out test results:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
    print(f"\nCharts and metrics saved in: {OUTPUT_FOLDER.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
