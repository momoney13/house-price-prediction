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
└── saved_models/
```

`models.py` and `app.py` are placeholders for later phases. The current phase only loads
and explores the two datasets.

## Setup and run

Keep both CSV files in the `data` folder. From the project folder, install the current
phase's dependencies and run the exploration script:

```bash
python -m pip install -r requirements.txt
python main.py
```

The script reports each dataset's dimensions, column data types, descriptive statistics,
missing values, and duplicate-row count. It also prints sale-price statistics and saves
four charts in `outputs/`: one price histogram and one living-area-versus-price scatter
plot for each market.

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

## Later phases

The next phase can split each dataset into training and testing data, add preprocessing
pipelines, train Linear Regression and Random Forest models, and compare their evaluation
metrics. Charts and findings should be interpreted with the differences between markets
in mind.
