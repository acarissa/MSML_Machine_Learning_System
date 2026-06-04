import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("MLflow_UI-angeli_carissa")

# Akses train dan test data
train_data = pd.read_csv("laptop_price_preprocessing/train.csv")
test_data = pd.read_csv("laptop_price_preprocessing/test.csv")

# Splitting ulang
X_train, y_train = train_data.drop("Price_Category", axis=1), train_data["Price_Category"]
X_test, y_test = test_data.drop("Price_Category", axis=1), test_data["Price_Category"]

input_example = X_train[0:5]

with mlflow.start_run():
    # Log parameters
    n_estimators = 505
    max_depth = 37
    mlflow.autolog()
    # Train model
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
    model.fit(X_train, y_train)
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        input_example=input_example
    )