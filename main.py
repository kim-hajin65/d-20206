from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(
    page_title="서울 공공자전거(따릉이) 수요 분석 및 예측 대시보드",
    page_icon="🚲",
    layout="wide"
)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")


@st.cache_data
def load_and_preprocess_data(file_source):
    try:
        raw_df = pd.read_csv(file_source, encoding="cp949")
    except UnicodeDecodeError:
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_df = pd.read_csv(file_source, encoding="latin1")

    df = raw_df[raw_df["Functioning Day"] == "Yes"].copy()
    df.drop(columns=["Functioning Day"], inplace=True)

    dew_cols = [c for c in df.columns if "Dew point" in c]
    if dew_cols:
        df.drop(columns=dew_cols, inplace=True)

    temp_col = [c for c in df.columns if "Temperature" in c][0]

    X_raw = df.drop(columns=["Date", "Rented Bike Count"])
    y = df["Rented Bike Count"]

    cat_cols = ["Seasons", "Holiday"]
    num_cols = [c for c in X_raw.columns if c not in cat_cols]

    X_encoded = pd.get_dummies(X_raw, columns=cat_cols, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

    return {
        "raw_df": raw_df,
        "clean_df": df,
        "X_raw": X_raw,
        "X_encoded_cols": X_encoded.columns.tolist(),
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "temp_col": temp_col,
        "scaler": scaler,
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
    }


@st.cache_resource
def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = []
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        results.append(
            {
                "Model": name,
                "R2": r2_score(y_test, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
                "MAE": mean_absolute_error(y_test, y_pred),
            }
        )

    res_df = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
    return models, res_df, predictions


st.sidebar.title("🚲 따릉이 수요 분석 설정")
uploaded_file = st.sidebar.file_uploader(
    "CSV 파일 업로드 (미업로드 시 기본 SeoulBikeData.csv 사용)", type=["csv"]
)

BASE_DIR = Path(__file__).resolve().parent
default_csv_path = BASE_DIR / "SeoulBikeData.csv"
data_source = uploaded_file if uploaded_file is not None else default_csv_path

try:
    data = load_and_preprocess_data(data_source)
except FileNotFoundError:
    st.error("`SeoulBikeData.csv` 파일을 찾을 수 없습니다. GitHub 저장소(main.py와 같은 위치)에 파일을 올리거나 사이드바에서 업로드해 주세요.")
    st.stop()

models, res_df, predictions = train_models(
    data["X_train"], data["X_test"], data["y_train"], data["y_test"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📌 전처리 파이프라인 요약")
st.sidebar.write(f"- 원본 데이터: **{len(data['raw_df']):,}행**")
st.sidebar.write(f"- 운영일 필터링 후: **{len(data['clean_df']):,}행**")
st.sidebar.write(f"- 학습 / 테스트 (8:2): **{len(data['X_train']):,} / {len(data['X_test']):,}행**")
