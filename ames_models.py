import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold # Performs cross-validation for regression models

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from sklearn.linear_model import LinearRegression # First model
from sklearn.ensemble import RandomForestRegressor # Second Model

from data_utils import load_data, get_comparable_data

# Load Ames Housing dataset
df = load_data("Ames")
#Select and standardize columns
df = get_comparable_data("Ames", df)

# Define independent variables (features)
X = df[["living_area_sqft", "bedrooms", "bathrooms", "year_built"]]
# Define dependent variable
y = df["sale_price"]

# Split data into training and validation sets
X_train, X_validation, Y_train, Y_validation = train_test_split(
X, y, test_size=0.20, random_state=1, shuffle=True
)

# Define models
models = []
models.append(('Linear Regression', LinearRegression()))
models.append(('Random Forest', RandomForestRegressor(random_state=1)))

# Evaluate models
results = []
fnames = []
for name, model in models:
    kfold = KFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, Y_train, cv=kfold, scoring='r2')

    results.append(cv_results)
    fnames.append(name)
    print('Model: %s: Mean R2 Score: %f, Standard Deviation: %f' % (name, cv_results.mean(), cv_results.std()))

# Compare performance
plt.boxplot(results, tick_labels=fnames)
plt.title('Ames Housing - Algorithm Comparison')
plt.xlabel('Machine Learning Model')
plt.ylabel('R2 Score')
plt.savefig('outputs/ames_algorithm_comparison.png')
plt.show()

# Store evaluation results and predictions
r2_results = []
mae_results = []
rmse_results = []
all_predictions = []

# Training and testing both models
for name, model in models: # Goes through both models
    model.fit(X_train, Y_train)
    predictions = model.predict(X_validation)

    print("\nModel:", name)
    print("Predicted prices:", predictions[:5])
    print("Actual prices:", Y_validation.values[:5])

# Evaluate model performance
    r2 = r2_score(Y_validation, predictions)
    mae = mean_absolute_error(Y_validation, predictions)
    rmse = np.sqrt(mean_squared_error(Y_validation, predictions))

# Save results for visuals
    r2_results.append(r2)
    mae_results.append(mae)
    rmse_results.append(rmse)
    all_predictions.append(predictions)

    print("R2 Score:", r2) # Overall model performance
    print("Mean Absolute Error:", mae)
    print("Root Mean Squared Error:", rmse)

# Compare final R2 scores
plt.figure()
bars = plt.bar(fnames, r2_results)
plt.bar_label(bars, fmt='%.4f', padding=3) # AI help, displays actual scores above each bar
plt.title('Ames Housing - Model Performance')
plt.xlabel('Machine Learning Model')
plt.ylabel("R2 Score")
plt.ylim(0,1)
plt.savefig('outputs/ames_r2_comparison.png')
plt.show()

# Compare MAE and RMSE
plt.figure()

x = np.arange(len(fnames))
width = 0.35

plt.bar(x - width/2, mae_results, width, label='MAE')
plt.bar(x + width/2, rmse_results, width, label='RMSE')

plt.title('Ames Housing - Prediction Error Comparison')
plt.xlabel('Machine Learning Model')
plt.ylabel('Prediction Error ($)')
plt.xticks(x, fnames)
plt.legend()
plt.savefig('outputs/ames_error_comparison.png')
plt.show()

# Compare actual and predicted house prices, AI helped here!
for name, predictions in zip(fnames, all_predictions):
    plt.figure()

    plt.scatter(Y_validation, predictions, alpha=0.5)

    # Add a line representing perfect predictions
    minimum = min(Y_validation.min(), predictions.min())
    maximum = max(Y_validation.max(), predictions.max())

    plt.plot([minimum, maximum], [minimum, maximum],
             color='red', linestyle='--')

    plt.title('Ames Housing - ' + name)
    plt.xlabel('Actual House Price ($)')
    plt.ylabel('Predicted House Price ($)')

    plt.savefig('outputs/ames_' + name.replace(' ', '_') + '_predictions.png')
    plt.show()