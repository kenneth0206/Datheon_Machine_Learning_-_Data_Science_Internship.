#Real Estate Housing Price Prediction (Ridge and Lasso Regression)


#Step 1: Import Libraries and load the dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR =Path(__file__).resolve().parent#Finding the folder where housing_price_regression.py is saved
#Read housing.csv into a pandas DataFrame
df= pd.read_csv(BASE_DIR / "housing.csv")
print("Dataset shape:", df.shape)
print("\nmissing values per column:\n", df.isnull().sum())

#Note: pandas/numpy handle tables and math.
#Note: matplotlib/seaborn draw charts.
#Note: scikit-learn provides preprocessing, cross-validation, regression models


#Step 2: Correlation heatmap of numeric columns
numeric_df = df.select_dtypes(include=[np.number])

plt.figure(figsize=(10,7))
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap of Numeric Features")
plt.tight_layout()
plt.show()

#Note:Correlations that are between +1 or -1 between input columns suggest overlapping feature


#Step 3: Engineer interaction and ratio features
df_fe = df.copy()

#Create ratio features per household/room and an income-by-rooms interaction feature
df_fe["rooms_per_household"] = df_fe["total_rooms"] / df_fe["households"]
df_fe["bedrooms_per_room"] = df_fe["total_bedrooms"] / df_fe["total_rooms"]
df_fe["population_per_household"] = df_fe["population"] / df_fe["households"]
df_fe["income_x_rooms"] = df_fe["median_income"] * df_fe["rooms_per_household"]

#Convert any infinite values to Nan so they can be imputed cleanly
df_fe.replace([np.inf, -np.inf], np.nan, inplace=True)


target = "median_house_value"
X = df_fe.drop(columns=[target])
y = df_fe[target]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

#NB: So X holds predictor features; y holds the target house value we want to predict 
#Step 4: Split into train/test sets and create preprocessing pipeline
X_train, X_test, y_train, y_test = train_test_split(
    X, y , test_size=0.2, random_state=42)

#Impute missing numbers with median and standardize so features are on a comparable scale
num_transformer =Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

#Impute missing categories with most frequent value and one-hot encode text categories

cat_transformer=Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")),("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))])

preprocessor = ColumnTransformer(transformers=[("num", num_transformer, num_cols),("cat", cat_transformer, cat_cols)])

#Step 5: Train OLS, Ridge, AND LASSO
ols_model = Pipeline(steps=[("prep", preprocessor),("reg",LinearRegression())])
ols_model.fit(X_train, y_train)
ols_pred=ols_model.predict(X_test)

ridge_pipe = Pipeline(steps=[("prep", preprocessor),("reg",Ridge(max_iter=1000))])

ridge_grid =GridSearchCV(
    ridge_pipe,
    param_grid={"reg__alpha":[0.01, 0.1, 1.0, 10.0, 50.0,100.0,500.0]},
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)
ridge_grid.fit(X_train, y_train)
ridge_pred = ridge_grid.predict(X_test)

lasso_pipe =Pipeline(steps=[
    ("prep", preprocessor),
    ("reg", Lasso(max_iter=20000))
])

lasso_grid = GridSearchCV(
    lasso_pipe,
    param_grid={"reg__alpha": [0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]},
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)
lasso_pred = lasso_grid.predict(X_test)


# Step 6: Compare RMSE, MAE, and R² scores
def evaluate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2

results = pd.DataFrame({
    "OLS": evaluate_metrics(y_test, ols_pred),
    f"Ridge (alpha={ridge_grid.best_params_['reg__alpha']})": evaluate_metrics(y_test, ridge_pred),
    f"Lasso (alpha={lasso_grid.best_params_['reg__alpha']})": evaluate_metrics(y_test, lasso_pred),
}, index=["RMSE", "MAE", "R2"]).T

print("\nModel Comparison:\n", results.round(4))

# Note: Lower RMSE and MAE mean smaller errors; R2 closer to 1.0 means more variance explained.

# %%
# Step 7: Plot Predicted vs Actual values and Residual Distributions
models_preds = {
    "OLS": ols_pred,
    "Ridge": ridge_pred,
    "Lasso": lasso_pred
}
print("Best Ridge alpha:", ridge_grid.best_params_["reg__alpha"])
print("Best Lasso alpha:", lasso_grid.best_params_["reg__alpha"])

print("\nModel Comparison:\n", results.round(4))



fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, preds) in zip(axes, models_preds.items()):
    ax.scatter(y_test, preds, alpha=0.3, s=12)
    min_val = min(y_test.min(), preds.min())
    max_val = max(y_test.max(), preds.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Ideal Fit")
    ax.set_title(f"{name}: Predicted vs Actual")
    ax.set_xlabel("Actual Median House Value")
    ax.set_ylabel("Predicted Median House Value")
    ax.legend()
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, preds) in zip(axes, models_preds.items()):
    residuals = y_test - preds
    sns.histplot(residuals, kde=True, bins=50, ax=ax)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_title(f"{name}: Residual Distribution")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Count")
plt.tight_layout()
plt.show()