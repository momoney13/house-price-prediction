# House Price Predictor

An introductory machine-learning project using the Ames Housing dataset from Kaggle's
[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

## Project structure

```text
house-price-prediction/
├── data/
│   └── train.csv          
├── outputs/               # Charts and results will be saved here later
├── app.py                  # Streamlit interface will be added later
├── data_utils.py          # CSV loading and preprocessing setup
├── main.py                # Basic dataset inspection for now
├── models.py               # Model training will be added later
└── requirements.txt
```

Model training, evaluation, and the Streamlit interface are planned for later steps.

## Setup and run

1. Install the project dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Run the initial data inspection:

   ```bash
   python main.py
   ```

The script prints the dataset size, a few sample rows, summary statistics for `SalePrice`,
and the number of missing values in each affected column.

## How preprocessing is set up

`split_features_target` separates `SalePrice` (the value we want to predict) from the
property features. It also leaves out `Id`, since it identifies a row but does not describe
the house.

`create_preprocessor` builds a scikit-learn `ColumnTransformer` with separate steps for
numeric and categorical columns:

- Numeric missing values are filled with the column median. The median is less affected
  by unusually high or low values than the mean.
- Categorical missing values are filled with the most common value, then
  `OneHotEncoder` turns categories into numeric indicator columns. Unknown categories are
  ignored so new values do not cause an error during prediction.

Creating the preprocessor does **not** learn any values from the data. In the modeling
step, first split the raw features and target into training and testing sets. Then put
this preprocessor and a model together in a scikit-learn `Pipeline` and fit that pipeline
on the training set only. The test set is transformed by the already-fitted pipeline.
This keeps information from the test set out of the training process (data leakage).

## Next steps

Add a small test using the downloaded CSV, then build the training and evaluation
workflow with Linear Regression and Random Forest. After that, add the prediction charts
and a basic Streamlit interface.
