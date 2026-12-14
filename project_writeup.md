# House Price Prediction and Comparison

## Project and data

Our project compares models that predict historical home sale prices in Ames, Iowa, and
King County, Washington. We used the Ames training dataset from Kaggle's *House Prices:
Advanced Regression Techniques* competition and Kaggle's *House Sales in King County,
USA* dataset. The Ames data contains sales from 2006–2010; the King County data covers
May 2014–May 2015. Since these are different markets and time periods, our results
describe these datasets only and should not be treated as estimates of current home
values.

## Data preparation and modeling

We loaded the original CSV files with pandas and inspected their size, column types,
summary statistics, missing values, and duplicate rows. We chose four shared numeric
features: living area, bedrooms, bathrooms, and year built. The target is sale price.
The source-specific column names are mapped to common names in Python; the CSV files
themselves are unchanged. One limitation is that Ames `FullBath` counts full bathrooms
above ground, while King County `bathrooms` can include partial bathrooms.

For each market, we removed rows without a sale price, then made a separate 80/20
train/test split using `random_state=42`. We compared Linear Regression with a Random
Forest Regressor. Each model is in a scikit-learn pipeline, so its median imputer is fit
only on the training data (and, during cross-validation, within each training fold).
Linear Regression also uses standardized features; Random Forest does not require
scaling. The selected feature columns have no missing values in the provided files, so
imputation does not change these particular inputs. We used ten-fold cross-validation
on the training split and reserved the test split for final evaluation.

We reported MAE, RMSE, R², and WAPE on the held-out test data. The figures below are
from the current run of `main.py`.

| Market | Model | Test MAE | Test RMSE | Test R² | Test WAPE |
|---|---|---:|---:|---:|---:|
| Ames | Linear Regression | $32,045 | $47,468 | 0.706 | 17.9% |
| Ames | Random Forest | $24,145 | $34,730 | 0.843 | 13.5% |
| King County | Linear Regression | $166,777 | $262,986 | 0.543 | 30.4% |
| King County | Random Forest | $163,266 | $272,371 | 0.509 | 29.7% |

## Results and limitations

In Ames, Random Forest performed better on all four held-out test metrics. In King
County, the comparison is mixed: Random Forest had slightly lower MAE and WAPE, while
Linear Regression had lower RMSE and higher R². We therefore cannot call one model the
clear winner for King County based on every measure.

The actual-versus-predicted and residual plots show that errors grow for expensive
properties; both models tend to underpredict some of the highest-priced homes. The
Random Forest feature-importance charts identify living area as the most influential of
the four selected features in both markets. Feature importance describes this fitted
model and does not establish that a feature causes a higher sale price.

Dollar errors should mainly be compared between models within the same market. The
markets have different price levels, places, sale periods, and housing characteristics,
so even percentage metrics do not make the datasets fully equivalent. We used only four
features, and the bathroom measures are not directly equivalent. Our project also did
not compare scaled against unscaled Linear Regression; scaling was included in its
pipeline, while Random Forest was left unscaled.

## References and AI assistance

- Kaggle. “House Prices: Advanced Regression Techniques.”
  https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
- Harlfoxem. “House Sales in King County, USA.”
  https://www.kaggle.com/datasets/harlfoxem/housesalesprediction
- Both dataset pages accessed December 12, 2026.
- GitHub Copilot was used to help integrate parts of the model and plotting
  workflow. The group reviewed and ran the code and is responsible for understanding
  and verifying the submitted work.
