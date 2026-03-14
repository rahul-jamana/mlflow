import pandas as pd
import numpy as np
import argparse
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error, r2_score
import dagshub


dagshub.init(repo_owner='rahuljamana5', repo_name='mlflow', mlflow=True)
# argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=float, default=0.5)
parser.add_argument("--l1_ratio", type=float, default=0.7)
parser.add_argument("--max_iter", type=int, default=1000)

args = parser.parse_args()

alpha = args.alpha
l1_ratio = args.l1_ratio
max_iter = args.max_iter

# load data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/wine.csv"

columns = [
    "Class","Alcohol","Malic acid","Ash","Alcalinity",
    "Magnesium","Total phenols","Flavanoids",
    "Nonflavanoid phenols","Proanthocyanins",
    "Color intensity","Hue","OD280","Proline"
]

data = pd.read_csv(url, names=columns)

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run():

    model = ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        max_iter=max_iter
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    mlflow.log_param("alpha", alpha)
    mlflow.log_param("l1_ratio", l1_ratio)
    mlflow.log_param("max_iter", max_iter)

    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2_score", r2)

    mlflow.sklearn.log_model(model, "elasticnet_model")

    print("RMSE:", rmse)
    print("R2:", r2)