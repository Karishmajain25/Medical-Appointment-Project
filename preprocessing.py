import pandas as pd

df = pd.read_csv("Medical_appointment_data.csv")

df["appointment_date_continuous"] = pd.to_datetime(
    df["appointment_date_continuous"]
)

print(df["appointment_date_continuous"].dtype)
df["specialty"] = df["specialty"].fillna("Unknown")
df["disability"] = df["disability"].fillna("Unknown")
df["place"] = df["place"].fillna("Unknown")
df["month"] = df["appointment_date_continuous"].dt.month
df["day_of_week"] = df["appointment_date_continuous"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

print(df[["appointment_date_continuous", "month", "day_of_week", "is_weekend"]].head())

print(df.isnull().sum())
X = df.drop(columns=["no_show", "appointment_date_continuous"])
y = df["no_show"].map({"no": 0, "yes": 1})
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(X_train.shape)
print(X_test.shape)
numerical_cols = X_train.select_dtypes(include="number").columns
categorical_cols = X_train.select_dtypes(exclude="number").columns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)

print("Model training completed successfully")
y_pred = model.predict(X_test)

print("Predicted values:", y_pred[:10])
print("Actual values:", y_test.head(10).to_numpy())
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, roc_auc_score

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

y_prob = model.predict_proba(X_test)[:, 1]
print("ROC AUC:", roc_auc_score(y_test, y_prob))
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

rf_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

print("Random Forest Results:")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))
print("ROC AUC:", roc_auc_score(y_test, rf_prob))
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

gb_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ))
])

weights = compute_sample_weight(
    class_weight="balanced", y=y_train
)

gb_model.fit(
    X_train, y_train,
    classifier__sample_weight=weights
)

gb_pred = gb_model.predict(X_test)
gb_prob = gb_model.predict_proba(X_test)[:, 1]

print("Gradient Boosting Results:")
print("Accuracy:", accuracy_score(y_test, gb_pred))
print(classification_report(y_test, gb_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, gb_pred))
print("ROC AUC:", roc_auc_score(y_test, gb_prob))
from sklearn.model_selection import RandomizedSearchCV

param_grid = {
    "classifier__n_estimators": [100, 150, 200],
    "classifier__max_depth": [3, 4, 5],
    "classifier__learning_rate": [0.05, 0.1, 0.2]
}

search = RandomizedSearchCV(
    gb_model,
    param_distributions=param_grid,
    n_iter=5,
    cv=3,
    scoring="f1",
    random_state=42,
    verbose=2
)

search.fit(
    X_train, y_train,
    classifier__sample_weight=weights
)

print("Best Settings:", search.best_params_)
print("Best Validation F1:", search.best_score_)
best_model = search.best_estimator_

best_pred = best_model.predict(X_test)
best_prob = best_model.predict_proba(X_test)[:, 1]

print("Tuned Gradient Boosting Results:")
print("Accuracy:", accuracy_score(y_test, best_pred))
print(classification_report(y_test, best_pred))
print("ROC AUC:", roc_auc_score(y_test, best_prob))
import joblib

joblib.dump(best_model, "no_show_model.joblib")

print("Model saved successfully")