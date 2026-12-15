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

# 페이지 기본 설정
st.set_page_config(
    page_title="서울 공공자전거(따릉이) 수요 분석 및 예측 대시보드",
    page_icon="🚲",
    layout="wide"
)

# 그래프 스타일 설정
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")


@st.cache_data
def load_and_preprocess_data(file_source):
    # 1. cp949 인코딩으로 데이터 로드 (실패 시 latin1 fallback)
    try:
        raw_df = pd.read_csv(file_source, encoding="cp949")
    except UnicodeDecodeError:
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_df = pd.read_csv(file_source, encoding="latin1")

    # 2. 비운영일 제거 (Functioning Day == 'Yes'만 유지)
    df = raw_df[raw_df["Functioning Day"] == "Yes"].copy()
    df.drop(columns=["Functioning Day"], inplace=True)

    # 3. 기온과 상관계수가 매우 높은 이슬점 온도 컬럼 제거
    dew_cols = [c for c in df.columns if "Dew point" in c]
    if dew_cols:
        df.drop(columns=dew_cols, inplace=True)

    # 기온 컬럼명 안전하게 추출 (cp949 디코딩 시 Temperature(캜) 대응)
    temp_col = [c for c in df.columns if "Temperature" in c][0]

    # 4. 피처(X)와 타겟(y) 분리 및 원-핫 인코딩
    X_raw = df.drop(columns=["Date", "Rented Bike Count"])
    y = df["Rented Bike Count"]

    cat_cols = ["Seasons", "Holiday"]
    num_cols = [c for c in X_raw.columns if c not in cat_cols]

    X_encoded = pd.get_dummies(X_raw, columns=cat_cols, dtype=int)

    # 5. 학습용 : 테스트용 = 8 : 2 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )

    # 6. 수치형 변수 표준화 (학습 데이터 기준 fit -> 테스트 데이터 transform)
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
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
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


# --- 사이드바 ---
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
st.sidebar.write(f"- 입력 피처 수: **{len(data['X_encoded_cols'])}개** (이슬점 제거 완료)")

# --- 메인 타이틀 ---
st.title("🚲 서울 공공자전거(따릉이) 대여량 분석 및 예측 대시보드")
st.caption("데이터 기간: 2017.12.01 ~ 2018.11.30 | 전처리 및 머신러닝 비교·검증 웹 애플리케이션")

# 상단 KPI 지표
col1, col2, col3, col4 = st.columns(4)
col1.metric("운영일 평균 대여량", f"{data['clean_df']['Rented Bike Count'].mean():.1f} 대/시")
col2.metric("최대 시간당 대여량", f"{data['clean_df']['Rented Bike Count'].max():,} 대/시")
col3.metric("최고 성능 모델", res_df.iloc[0]["Model"])
col4.metric("최고 테스트 R² 점수", f"{res_df.iloc[0]['R2']:.4f}", f"RMSE {res_df.iloc[0]['RMSE']:.1f}대")

# --- 탭 구성 ---
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 1. 데이터 탐색(EDA)", "⚙️ 2. 전처리 데이터 확인", "🏆 3. 모델 성능 비교 & 검증", "🔮 4. 실시간 대여량 예측"]
)

# ==========================================
# TAB 1: 데이터 탐색 (EDA)
# ==========================================
with tab1:
    st.subheader("계절 · 시간대 · 기온별 수요 패턴 분석 (운영일 기준)")
    clean_df = data["clean_df"]
    temp_col = data["temp_col"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    season_order = ["Spring", "Summer", "Autumn", "Winter"]
    palette = {"Spring": "#2ecc71", "Summer": "#e74c3c", "Autumn": "#e67e22", "Winter": "#3498db"}

    # 1. 계절별 시간대 수요
    sns.lineplot(
        data=clean_df, x="Hour", y="Rented Bike Count", hue="Seasons",
        hue_order=season_order, palette=palette, marker="o", errorbar=None, ax=axes[0, 0]
    )
    axes[0, 0].set_title("Average Hourly Demand by Season", fontweight="bold")
    axes[0, 0].set_xticks(range(0, 24, 2))

    # 2. 기온 vs 대여량 (statsmodels 없이 numpy 다항 추세선 적용)
    sns.scatterplot(
        data=clean_df, x=temp_col, y="Rented Bike Count", hue="Seasons",
        hue_order=season_order, palette=palette, alpha=0.35, s=15, ax=axes[0, 1], legend=False
    )
    x_vals = clean_df[temp_col].values
    y_vals = clean_df["Rented Bike Count"].values
    poly_coeffs = np.polyfit(x_vals, y_vals, deg=3)
    x_line = np.linspace(x_vals.min(), x_vals.max(), 200)
    y_line = np.polyval(poly_coeffs, x_line)
    axes[0, 1].plot(x_line, y_line, color="black", linewidth=2, label="Trend (Degree 3)")
    axes[0, 1].set_title("Temperature vs. Rented Bike Count", fontweight="bold")
    axes[0, 1].set_xlabel("Temperature (C)")
    axes[0, 1].legend()

    # 3. 평일 vs 공휴일 시간대 수요
    sns.lineplot(
        data=clean_df, x="Hour", y="Rented Bike Count", hue="Holiday",
        palette={"No Holiday": "#2c3e50", "Holiday": "#9b59b6"}, marker
