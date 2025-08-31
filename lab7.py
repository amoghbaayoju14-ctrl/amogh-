# lab07.py
# Comprehensive Lab07 solutions: preprocessing, experiments (A1-A5), SHAP (O1), LIME (O2)

import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    RandomForestRegressor, AdaBoostRegressor
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_percentage_error, r2_score, silhouette_score
)

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = None
    XGBRegressor = None
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception:
    CatBoostClassifier = None
    CatBoostRegressor = None

# -------------------- Preprocessing --------------------
def load_and_clean(path="dataset.csv"):
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    split_data = [line.replace('"', '').strip().split("\t") for line in lines]
    df = pd.DataFrame(split_data)
    if df.shape[1] < 6:
        split_data = [line.replace('"', '').strip().split() for line in lines]
        df = pd.DataFrame(split_data)
    df = df.iloc[:, :6].copy()
    df.columns = ["Source","Station_ID","Datetime","Timezone","Value","Status"]
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"].astype(str).str.replace("[^0-9.+-eE]", "", regex=True), errors="coerce")
    df = df.dropna(subset=["Datetime","Value"]).reset_index(drop=True)
    return df.sort_values("Datetime").reset_index(drop=True)

def create_regression_features(df, n_lags=3):
    data = df.copy()
    for lag in range(1, n_lags+1):
        data[f"lag_{lag}"] = data["Value"].shift(lag)
    data = data.dropna().reset_index(drop=True)
    X = data[[f"lag_{i}" for i in range(1, n_lags+1)]].values
    y = data["Value"].values
    return data, X, y

def make_classification_labels(df, method="median"):
    df = df.copy()
    if method == "median":
        thresh = df["Value"].median()
        df["Target"] = (df["Value"] > thresh).astype(int)
    return df

# -------------------- A1: Baseline Regression --------------------
def run_A1():
    df = load_and_clean("dataset.csv")
    data, X, y = create_regression_features(df, 5)
    split_idx = int(len(data)*0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("A1 Test RMSE:", mean_squared_error(y_test, y_pred, squared=False))

# -------------------- A2: RandomizedSearchCV --------------------
def run_A2():
    from scipy.stats import randint
    df = load_and_clean("dataset.csv")
    data, X, y = create_regression_features(df, 5)
    tscv = TimeSeriesSplit(n_splits=5)
    params = {
        "n_estimators": randint(50,300),
        "max_depth": randint(3,20)
    }
    model = RandomForestRegressor(random_state=42)
    search = RandomizedSearchCV(model, params, n_iter=20, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    search.fit(X, y)
    print("Best Params:", search.best_params_)

# -------------------- A3: Classification Models --------------------
def run_A3():
    df = make_classification_labels(load_and_clean("dataset.csv"))
    for lag in range(1,6): df[f"lag_{lag}"] = df["Value"].shift(lag)
    df = df.dropna().reset_index(drop=True)
    X = df[[f"lag_{i}" for i in range(1,6)]].values
    y = df["Target"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
    scaler = StandardScaler(); X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)
    models = {"SVM": SVC(probability=True), "DecisionTree": DecisionTreeClassifier(), "RandomForest": RandomForestClassifier()}
    for name, m in models.items():
        m.fit(X_train, y_train); print(name, accuracy_score(y_test, m.predict(X_test)))

# -------------------- A4: Regression Models --------------------
def run_A4():
    df = load_and_clean("dataset.csv")
    data, X, y = create_regression_features(df, 6)
    split_idx = int(len(X)*0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]; y_train, y_test = y[:split_idx], y[split_idx:]
    scaler = StandardScaler(); X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)
    models = {"SVR": SVR(), "RF": RandomForestRegressor(), "MLP": MLPRegressor(max_iter=500)}
    for n,m in models.items():
        m.fit(X_train, y_train); pred = m.predict(X_test)
        print(n, mean_squared_error(y_test, pred, squared=False))

# -------------------- A5: Clustering --------------------
def run_A5():
    df = load_and_clean("dataset.csv").set_index("Datetime")
    agg = df["Value"].resample("1H").agg(["mean","std","min","max"]).dropna()
    X = StandardScaler().fit_transform(agg.values)
    for k in range(2,5):
        km = KMeans(n_clusters=k, random_state=42).fit(X)
        print("KMeans k",k,"silhouette",silhouette_score(X, km.labels_))

# -------------------- O1: SHAP --------------------
def run_O1():
    import shap
    df = load_and_clean("dataset.csv")
    data, X, y = create_regression_features(df, 6)
    model = RandomForestRegressor().fit(X, y)
    explainer = shap.Explainer(model, X)
    shap.summary_plot(explainer(X), X, feature_names=[f"lag_{i}" for i in range(1,7)], show=True)

# -------------------- O2: LIME --------------------
def run_O2():
    from lime import lime_tabular
    df = load_and_clean("dataset.csv")
    data, X, y = create_regression_features(df, 5)
    model = RandomForestRegressor().fit(X,y)
    explainer = lime_tabular.LimeTabularExplainer(X, feature_names=[f"lag_{i}" for i in range(1,6)], mode="regression")
    exp = explainer.explain_instance(X[0], model.predict, num_features=5)
    exp.save_to_file("lime_explanation.html")

if __name__ == "__main__":
    print("Use run_A1(), run_A2(), run_A3(), run_A4(), run_A5(), run_O1(), run_O2() as needed.")
