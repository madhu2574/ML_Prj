import streamlit as st
import pandas as pd
import numpy as np
import zipfile
import urllib.request
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
import subprocess
import sys


from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
def pip_install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

try:
    from xgboost import XGBClassifier
except ModuleNotFoundError:
    st.warning("⚠ XGBoost not found. Installing now...")
    pip_install("xgboost")
    st.success("XGBoost installed! Please click 'Rerun' above.")
    st.stop()

st.title("Bank Marketing ML Project (UCI Dataset)")

st.write("This Streamlit app downloads the dataset, trains ML models and shows evaluation results.")


# STEP 1 — DOWNLOAD DATA


url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
zip_path = "bank_marketing.zip"

csv_path = "bank_data/bank_full/bank-full.csv"

st.header("Step 1: Download Dataset")

download_clicked = st.button("Download Dataset")

if download_clicked:
    try:
        urllib.request.urlretrieve(url, zip_path)

        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall("bank_data")

        with zipfile.ZipFile("bank_data/bank.zip", 'r') as z:
            z.extractall("bank_data/bank_full")

        st.success("Dataset downloaded and extracted!")
    except Exception as e:
        st.error(f"Error downloading dataset: {e}")


# STEP 2 — LOAD DATA


st.header("Step 2: Load Dataset")

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path, sep=';')
    st.success("Dataset loaded successfully!")
    st.write(df.head())
else:
    st.warning("Dataset not found. Please click 'Download Dataset'.")
    st.stop()


# STEP 3 — PREPROCESSING

st.header("Step 3: Preprocessing")

df['y'] = df['y'].map({'yes': 1, 'no': 0})

X = df.drop('y', axis=1)
y = df['y']

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocess = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

st.success("Preprocessing complete.")


# STEP 4 — TRAIN MODELS

st.header(" Step 4: Train Models")

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(),
    "Gaussian NB": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200),
    "XGBoost": XGBClassifier(
        eval_metric='logloss',
        use_label_encoder=False,
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6
    )
}

def evaluate_model(name, model):
    pipeline = Pipeline([
        ('preprocess', preprocess),
        ('model', model)
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probas = pipeline.predict_proba(X_test)[:, 1]

    return [
        name,
        accuracy_score(y_test, preds),
        roc_auc_score(y_test, probas),
        precision_score(y_test, preds),
        recall_score(y_test, preds),
        f1_score(y_test, preds),
        matthews_corrcoef(y_test, preds)
    ]

if st.button("Train All Models"):
    results = []

    for name, model in models.items():
        st.write(f"Training **{name}**...")
        out = evaluate_model(name, model)
        results.append(out)

    result_df = pd.DataFrame(
        results,
        columns=["Model", "Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"]
    )

    st.header(" Model Performance Results")
    st.dataframe(result_df)
