""" 
Train and compare three regression models on scikit-learn's diebetes dataset: 
- LinearRegression 
- Ridge 
- RandomForestRegressor 

outputs evaluation metrics for train and test sets and saves model_metrics.csv. 
"""

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
try:
    # sklearn >= 1.4
    from sklearn.metrics import root_mean_squared_error
    _has_rmse_fn = True
except Exception:
    _has_rmse_fn = False

data = load_diabetes(as_frame=True)
X = data.data 
y = data.target
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Feature names:", list(X.columns))
print("First 5 rows:\n", X.head())

random_state = 42
test_size = 0.2
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
print("Scaled train first 5 rows:\n", X_train_scaled_df.head())

def _rmse(y_true, y_pred):
    """Return root mean squared error with backward compatibility."""
    if _has_rmse_fn:
        return root_mean_squared_error(y_true, y_pred)
    # fallback for older sklearn
    return mean_squared_error(y_true, y_pred, squared=False)


def evaluate_model(model, X_train, y_train, X_test, y_test):  # evaluates model and returns metrics
    # fit and predict using the passed arrays / DataFrames
    model.fit(X_train, y_train)
    preds_train = model.predict(X_train)
    preds_test = model.predict(X_test)

    return {
        "r2_train": r2_score(y_train, preds_train),
        "r2_test": r2_score(y_test, preds_test),
        "rmse_train": _rmse(y_train, preds_train),
        "rmse_test": _rmse(y_test, preds_test),
        "mae_train": mean_absolute_error(y_train, preds_train),
        "mae_test": mean_absolute_error(y_test, preds_test),
    }
#defines models to evaluate 
models = {
    "LinearRegression": LinearRegression(),
    "Ridge_alpha1": Ridge(alpha=1.0, random_state=random_state),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=random_state),
}

results = []

for name, model in models.items():
    metrics = evaluate_model(model, X_train_scaled, y_train, X_test_scaled, y_test)
    metrics["model"] = name
    results.append(metrics)

df_results = pd.DataFrame(results).set_index("model")
print(df_results.round(4))
#saves results to csv
df_results.round(4).to_csv("model_metrics.csv") 
print("Saved model_metrics.csv")