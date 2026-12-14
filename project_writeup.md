# Project Writeup Outline


## Project goal and data

Our group developed a Python program that uses machine learning to predict and analyze house prices across two different housing markets: Ames, Iowa, and King County, Washington. The goal of our project was to determine how effectively Linear Regression and Random Forest could predict house prices based on selected housing characteristics. We also wanted to explore whether the performance of these models differed between housing markets.

Our project uses two historical housing datasets obtained from Kaggle. The Ames Housing dataset contains sales from 2006–2010, while the King County Housing dataset contains sales from May 2014–May 2015. These datasets differ in geographic location, sale periods, and housing characteristics. Therefore, our results should not be interpreted as predictions of current market prices.

## Code and method

To maintain consistency between the two datasets, we selected four shared independent variables: living area in square feet, number of bedrooms, number of bathrooms, and year built. Sale price was selected as our dependent variable. One limitation of our selected variables is that the Ames dataset counts full bathrooms above ground (FullBath), while the King County dataset includes fractional bathrooms (bathrooms).

Using Pandas, we loaded both CSV files and inspected the datasets' dimensions, data types, descriptive statistics, missing values, and duplicate rows. We also standardized the names of the selected columns to allow both datasets to be processed using the same code.

We divided responsibilities among our group members. Ben found the two datasets and worked on data preparation and preprocessing. Maria and Dominic worked on implementing, training, testing, and evaluating the machine learning models for the Ames Housing and King County Housing datasets, respectively.

We first developed an independent Python script (ames_models.py) to train, test, and evaluate both machine learning models using the Ames dataset. We originally planned to develop separate scripts for each dataset but then decided, with the help of AI, to consolidate our code into a single implementation that processes, trains, tests, and evaluates both datasets independently using a consistent methodology.

For each dataset, we used an 80/20 training and testing split and performed 10-fold cross-validation on the training data.

We selected Linear Regression to examine linear relationships between housing characteristics and sale prices, while Random Forest was selected for its ability to identify more complex, nonlinear relationships.

We evaluated both models using R², Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Weighted Absolute Percentage Error (WAPE). Using Matplotlib, we generated visualizations to better understand the datasets and compare model performance.

## Results and limitations

- Later: report measured test-set results and compare models within each market.
- Discuss errors in context rather than treating raw dollar errors across markets as
  directly comparable.
- Note important data and feature limitations.

## References

- Kaggle. “House Prices: Advanced Regression Techniques” (Ames training data).
  https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
- Harlfoxem. “House Sales in King County, USA” (Kaggle dataset; `kc_house_data.csv`).
  https://www.kaggle.com/datasets/harlfoxem/housesalesprediction
- GitHub Copilot (AI assistance): used to help improve the plotting code and chart
  presentation.
