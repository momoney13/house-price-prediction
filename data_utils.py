from pathlib import Path

import pandas as pd


DATA_FOLDER = Path(__file__).parent / "data"
DATASET_PATHS = {
    "Ames": DATA_FOLDER / "ames_housing.csv",
    "King County": DATA_FOLDER / "king_county_housing.csv",
}

# These columns are present in both CSVs. The bathroom columns are not identical
# measures: Ames counts full bathrooms above ground; King County includes partial baths.
COMPARABLE_COLUMNS = {
    "Ames": {
        "sale_price": "SalePrice",
        "living_area_sqft": "GrLivArea",
        "bedrooms": "BedroomAbvGr",
        "bathrooms": "FullBath",
        "year_built": "YearBuilt",
    },
    "King County": {
        "sale_price": "price",
        "living_area_sqft": "sqft_living",
        "bedrooms": "bedrooms",
        "bathrooms": "bathrooms",
        "year_built": "yr_built",
    },
}


def load_data(dataset_name):
    """Load one of the project CSV files without changing the source file."""
    if dataset_name not in DATASET_PATHS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return pd.read_csv(DATASET_PATHS[dataset_name])


def inspect_data(dataset_name, data):
    """Print the dataset structure, descriptive statistics, missing values, and duplicates."""
    print(f"\n{'=' * 20} {dataset_name} {'=' * 20}")
    print(f"Rows: {data.shape[0]:,} | Columns: {data.shape[1]:,}")

    print("\nColumn data types:")
    print(data.dtypes.to_string())

    print("\nDescriptive statistics:")
    print(data.describe(include="all").T.to_string())

    missing_counts = data.isna().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    print("\nColumns with missing values:")
    if missing_counts.empty:
        print("None")
    else:
        print(missing_counts.to_string())

    print(f"\nDuplicate rows: {data.duplicated().sum():,}")


def get_comparable_data(dataset_name, data):
    """Return price and shared property features with consistent names."""
    if dataset_name not in COMPARABLE_COLUMNS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    column_map = COMPARABLE_COLUMNS[dataset_name]
    missing_columns = [column for column in column_map.values() if column not in data.columns]
    if missing_columns:
        raise ValueError(
            f"{dataset_name} dataset is missing expected columns: {missing_columns}"
        )

    return data[list(column_map.values())].rename(
        columns={source: standard for standard, source in column_map.items()}
    )
