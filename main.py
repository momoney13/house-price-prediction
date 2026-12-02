from pathlib import Path

import matplotlib.pyplot as plt

from data_utils import (
    DATASET_PATHS,
    get_comparable_data,
    inspect_data,
    load_data,
)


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
    plt.xlabel("Above-ground living area (square feet)")
    plt.ylabel("Sale price")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / f"{file_prefix}_living_area_vs_price.png")
    plt.close()


def main():
    print("Shared feature candidates (standardized names):")
    print("Sale price, living area (square feet), bedrooms, bathrooms, and year built.")
    print(
        "Note: Ames FullBath counts full bathrooms above ground. King County "
        "bathrooms can include partial bathrooms, so these measures are not equivalent."
    )
    print("\nCSV files:")
    for dataset_name, path in DATASET_PATHS.items():
        print(f"{dataset_name}: {path.relative_to(Path(__file__).parent)}")

    for dataset_name in DATASET_PATHS:
        data = load_data(dataset_name)
        inspect_data(dataset_name, data)
        comparable_data = get_comparable_data(dataset_name, data)

        print("\nSale price statistics:")
        print(comparable_data["sale_price"].describe().to_string())

        create_visualizations(dataset_name, comparable_data)

    print(f"\nExploration charts saved in: {OUTPUT_FOLDER.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
