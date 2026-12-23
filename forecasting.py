import pandas as pd

df = pd.read_csv("Medical_appointment_data.csv")

df["appointment_date_continuous"] = pd.to_datetime(
    df["appointment_date_continuous"]
)

daily_demand = df.groupby(
    "appointment_date_continuous"
).size().reset_index(name="appointments")

print(daily_demand.head(10))
print(daily_demand.shape)
print(daily_demand.tail(10))

daily_demand["day_of_week"] = daily_demand["appointment_date_continuous"].dt.dayofweek

daily_demand["month"] = daily_demand["appointment_date_continuous"].dt.month

daily_demand["day"] = daily_demand["appointment_date_continuous"].dt.day

daily_demand["is_weekend"] = (
    daily_demand["day_of_week"] >= 5
).astype(int)

print(daily_demand.head(10))
all_dates = pd.date_range(
    start=daily_demand["appointment_date_continuous"].min(),
    end=daily_demand["appointment_date_continuous"].max()
)

missing_dates = all_dates.difference(
    daily_demand["appointment_date_continuous"]
)

print("Missing dates:", len(missing_dates))

daily_demand["lag_1"] = daily_demand["appointments"].shift(1)

daily_demand["lag_7"] = daily_demand["appointments"].shift(7)

daily_demand["rolling_mean_7"] = (
    daily_demand["appointments"].shift(1).rolling(7).mean()
)

daily_demand = daily_demand.dropna().reset_index(drop=True)

print(daily_demand.head())

X = daily_demand.drop(
    columns=["appointment_date_continuous", "appointments"]
)

y = daily_demand["appointments"]

split = int(len(daily_demand) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import r2_score

import numpy as np

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mape = mean_absolute_percentage_error(y_test, predictions) * 100
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2
    })

results_df = pd.DataFrame(results)

print("\nForecasting Model Comparison:")
print(results_df.to_string(index=False))

print("\nDaily Demand Statistics:")
print(daily_demand["appointments"].describe())

print("\nMonthly Appointment Demand:")

monthly_demand = daily_demand.groupby(
    daily_demand["appointment_date_continuous"].dt.to_period("M")
)["appointments"].agg(["sum", "mean", "min", "max"])

print(monthly_demand)

print("\nTraining Demand Average:")
print(y_train.mean())

print("\nTesting Demand Average:")
print(y_test.mean())
import joblib

best_forecast_model = models["Random Forest"]

best_forecast_model.fit(X, y)

joblib.dump(
    best_forecast_model,
    "demand_forecast_model.joblib"
)

results_df.to_csv("forecasting_results.csv", index=False)

print("Forecasting model saved successfully")

# Specialty-wise Forecasting

specialty_models = {}
specialty_results = []

for specialty in df["specialty"].dropna().unique():

    data = df[df["specialty"] == specialty]

    demand = data.groupby(
        "appointment_date_continuous"
    ).size()

    demand = demand.reindex(
        all_dates, fill_value=0
    )

    demand = demand.rename("appointments").to_frame()

    demand["day_of_week"] = demand.index.dayofweek
    demand["month"] = demand.index.month
    demand["day"] = demand.index.day

    demand["is_weekend"] = (
        demand["day_of_week"] >= 5
    ).astype(int)

    demand["lag_1"] = demand["appointments"].shift(1)
    demand["lag_7"] = demand["appointments"].shift(7)

    demand["rolling_mean_7"] = (
        demand["appointments"].shift(1).rolling(7).mean()
    )

    demand = demand.dropna()

    X_sp = demand.drop(columns=["appointments"])
    y_sp = demand["appointments"]

    split_sp = int(len(demand) * 0.8)

    model_sp = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model_sp.fit(
        X_sp.iloc[:split_sp],
        y_sp.iloc[:split_sp]
    )

    pred_sp = model_sp.predict(X_sp.iloc[split_sp:])

    specialty_results.append({
        "Specialty": specialty,
        "MAE": mean_absolute_error(
            y_sp.iloc[split_sp:], pred_sp
        ),
        "R2": r2_score(
            y_sp.iloc[split_sp:], pred_sp
        )
    })

    model_sp.fit(X_sp, y_sp)

    specialty_models[specialty] = model_sp

    print("Model trained:", specialty)

joblib.dump(
    specialty_models,
    "specialty_models.joblib"
)

pd.DataFrame(specialty_results).to_csv(
    "specialty_results.csv", index=False
)

print("Specialty models saved successfully")
