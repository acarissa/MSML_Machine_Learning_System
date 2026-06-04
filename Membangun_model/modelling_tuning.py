import mlflow
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("MLflow_UI-angeli_carissa")

# Akses train dan test data
train_data = pd.read_csv("laptop_price_preprocessing/train.csv")
test_data = pd.read_csv("laptop_price_preprocessing/test.csv")

# Splitting ulang
X_train, y_train = train_data.drop("Price_Category", axis=1), train_data["Price_Category"]
X_test, y_test = test_data.drop("Price_Category", axis=1), test_data["Price_Category"]

input_example = X_train[0:5]

# Define parameter tuning
n_estimators_range = np.linspace(10, 1000, 5, dtype=int)  # 5 evenly spaced values
max_depth_range = np.linspace(1, 50, 5, dtype=int)  # 5 evenly spaced values

best_accuracy = 0

for n_estimators in n_estimators_range:
    for max_depth in max_depth_range:
        with mlflow.start_run(run_name=f"random_forest_{n_estimators}_{max_depth}"):
            
            # Log parameter
            mlflow.log_params({"n_estimators": n_estimators, "max_depth": max_depth})

            # Train model
            model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
            model.fit(X_train, y_train)

            # Prediksi & metrik
            y_pred = model.predict(X_test)
            metrics = {
                "accuracy":  accuracy_score(y_test, y_pred),
                "f1_score":  f1_score(y_test, y_pred, average="weighted"),
                "precision": precision_score(y_test, y_pred, average="weighted"),
                "recall":    recall_score(y_test, y_pred, average="weighted"),
            }
            mlflow.log_metrics(metrics)

            # Log model & artifact hanya untuk model terbaik
            if metrics["accuracy"] > best_accuracy:
                best_accuracy = metrics["accuracy"]

                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    input_example=input_example
                )