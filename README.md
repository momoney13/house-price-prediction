# House Price Prediction and Comparison

An introductory machine-learning project exploring and comparing historical home sales
from Ames, Iowa and King County, Washington. The source CSV files are read as-is; any
column renaming happens in Python, and the original files are not changed.

## Project structure

```text
house-price-prediction/
├── app.py
├── data/
│   ├── ames_housing.csv
│   └── king_county_housing.csv
├── data_utils.py
├── main.py
├── models.py
├── outputs/
├── project_writeup.md
├── requirements.txt
└── ames_models.py           # Earlier Ames-only modeling version
```

`data_utils.py` loads and inspects the datasets and maps shared columns to common names.
`models.py` trains and evaluates Linear Regression and Random Forest separately for each
market. `main.py` runs the full exploration and modeling workflow. `ames_models.py` is an
earlier Ames-only version; use `main.py` for the current two-market analysis.
This project is command-line based; it does not include a Streamlit interface.

## Setup and run

Keep both CSV files in the `data` folder. From the project folder, install the dependencies
and run the project:

```bash
python -m pip install -r requirements.txt
python main.py
```

The script reports each dataset's dimensions, column data types, descriptive statistics,
missing values, and duplicate-row count. It also prints sale-price statistics, trains the
two models for each dataset, and saves exploratory/model charts plus
`outputs/model_evaluation_results.csv`.

For each market, the code uses an 80/20 train/test split with `random_state=42`.
Ten-fold cross-validation is run on the training portion only. Median imputation is kept
inside each model pipeline; Linear Regression also scales its numeric features, while
Random Forest does not need scaling. The selected columns currently have no missing
values in the provided CSVs, but the imputer makes the pipeline able to handle missing
feature values without learning from the test set. Rows without a sale price are excluded.

The results CSV reports test MAE, RMSE, R², and WAPE. Compare the two algorithms within
each market; the dollar errors should not be read as a direct ranking between markets.
WAPE gives a relative error measure, but the datasets still cover different locations,
periods, and housing characteristics.

The script saves these charts in `outputs/` for both datasets: price distribution,
living area versus price, training cross-validation scores, test-set errors, actual versus
predicted prices, residuals, and Random Forest feature importance.

## Initial shared feature candidates

The inspected CSVs contain the following candidate features in both datasets:

| Standard name | Ames column | King County column |
|---|---|---|
| Sale price (target) | `SalePrice` | `price` |
| Living area (sq. ft.) | `GrLivArea` | `sqft_living` |
| Bedrooms | `BedroomAbvGr` | `bedrooms` |
| Bathrooms | `FullBath` | `bathrooms` |
| Year built | `YearBuilt` | `yr_built` |

These are a small, interpretable starting point, not a final feature decision. In
particular, the bathroom measures are **not equivalent**: Ames `FullBath` counts full
bathrooms above ground, while King County `bathrooms` can include fractional/partial
bathrooms. Any direct comparison using this feature must retain that limitation.

The markets also differ in location, sale period, and housing characteristics. This Ames
file records sales from 2006–2010; the King County file covers May 2014–May 2015. Model
results describe these historical datasets and should not be presented as estimates of
current home values.

## Writeup and interpretation

`project_writeup.md` summarizes the project, results, limitations, and data references.
The model files are trained when the script runs; they are not saved for reuse.
