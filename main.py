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
    # 1. cp949 인코딩으로 데이터 로드 (실패 시 latin1/utf-8 fallback)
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
data_source = uploaded_file if uploaded_file is not None else "SeoulBikeData.csv"

try:
    data = load_and_preprocess_data(data_source)
except FileNotFoundError:
    st.error("`SeoulBikeData.csv` 파일을 찾을 수 없습니다. 같은 폴더에 파일을 두거나 사이드바에서 업로드해 주세요.")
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

    # 2. 기온 vs 대여량
    sns.scatterplot(
        data=clean_df, x=temp_col, y="Rented Bike Count", hue="Seasons",
        hue_order=season_order, palette=palette, alpha=0.35, s=15, ax=axes[0, 1], legend=False
    )
    sns.regplot(
        data=clean_df, x=temp_col, y="Rented Bike Count",
        scatter=False, lowess=True, color="black", line_kws={"linewidth": 2}, ax=axes[0, 1]
    )
    axes[0, 1].set_title("Temperature vs. Rented Bike Count", fontweight="bold")
    axes[0, 1].set_xlabel("Temperature (C)")

    # 3. 평일 vs 공휴일 시간대 수요
    sns.lineplot(
        data=clean_df, x="Hour", y="Rented Bike Count", hue="Holiday",
        palette={"No Holiday": "#2c3e50", "Holiday": "#9b59b6"}, marker="s", errorbar=None, ax=axes[1, 0]
    )
    axes[1, 0].set_title("Hourly Demand: Regular Days vs. Holidays", fontweight="bold")
    axes[1, 0].set_xticks(range(0, 24, 2))

    # 4. 상관계수 히트맵
    corr_mat = clean_df[["Rented Bike Count"] + data["num_cols"]].corr()
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1, 1], annot_kws={"size": 8})
    axes[1, 1].set_title("Feature Correlation Matrix", fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("📋 기초 통계량 테이블 보기"):
        st.dataframe(clean_df.describe().T.round(2), use_container_width=True)

# ==========================================
# TAB 2: 전처리 데이터 확인
# ==========================================
with tab2:
    st.subheader("전처리 적용 결과 및 학습/테스트 분할 데이터")
    st.markdown(
        """
        1. **인코딩 로드:** `cp949` 인코딩으로 로드 완료  
        2. **비운영일 제거:** `Functioning Day == 'No'` (295건) 제거 및 단일값 컬럼 삭제  
        3. **다중공선성 제거:** 기온과 상관계수(`r = 0.91`)가 높은 `Dew point temperature` 제거  
        4. **인코딩 및 스케일링:** 범주형(`Seasons`, `Holiday`) 원-핫 인코딩 + 수치형 8개 피처 `StandardScaler` 표준화  
        5. **데이터 분할:** 학습용(80%, 6,772건) : 테스트용(20%, 1,693건)
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.write("**표준화 및 원-핫 인코딩 완료된 X_train (상위 10행)**")
        st.dataframe(data["X_train"].head(10).round(3), use_container_width=True)
    with c2:
        st.write("**표준화 검증 통계 (평균 ≈ 0, 표준편차 ≈ 1)**")
        st.dataframe(
            data["X_train"][data["num_cols"]].agg(["mean", "std", "min", "max"]).T.round(3),
            use_container_width=True,
        )

# ==========================================
# TAB 3: 모델 성능 비교 & 검증
# ==========================================
with tab3:
    st.subheader("3종 회귀 모델 성능 비교 (테스트 데이터 1,693건)")
    st.dataframe(
        res_df.style.format({"R2": "{:.4f}", "RMSE": "{:.2f}", "MAE": "{:.2f}"}),
        use_container_width=True,
    )

    selected_model_name = st.selectbox(
        "상세 검증 및 잔차 분석할 모델 선택", res_df["Model"].tolist(), index=0
    )
    y_test = data["y_test"]
    y_pred = predictions[selected_model_name]
    residuals = y_test - y_pred

    # 2x2 검증 차트
    fig2, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Actual vs Predicted
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.4, s=20, color="#2980b9", ax=axes[0, 0])
    max_val = max(y_test.max(), y_pred.max())
    axes[0, 0].plot([0, max_val], [0, max_val], "r--", lw=2, label="Ideal (y = x)")
    axes[0, 0].set_title(f"Actual vs. Predicted ({selected_model_name})", fontweight="bold")
    axes[0, 0].set_xlabel("Actual Count")
    axes[0, 0].set_ylabel("Predicted Count")
    axes[0, 0].legend()

    # 2. Residuals vs Predicted
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.4, s=20, color="#8e44ad", ax=axes[0, 1])
    axes[0, 1].axhline(0, color="red", linestyle="--", lw=2)
    axes[0, 1].set_title("Residuals vs. Predicted Values", fontweight="bold")
    axes[0, 1].set_xlabel("Predicted Count")
    axes[0, 1].set_ylabel("Residual (Actual - Predicted)")

    # 3. Residual Distribution
    sns.histplot(residuals, bins=45, kde=True, color="#27ae60", ax=axes[1, 0])
    axes[1, 0].axvline(0, color="red", linestyle="--", lw=2)
    axes[1, 0].set_title("Residual Distribution", fontweight="bold")
    axes[1, 0].set_xlabel("Residual")

    # 4. Feature Importance or Hourly Comparison
    eval_df = data["X_raw"].loc[y_test.index].copy()
    eval_df["Actual"] = y_test
    eval_df["Predicted"] = y_pred
    hourly_comp = eval_df.groupby("Hour")[["Actual", "Predicted"]].mean().reset_index()

    axes[1, 1].plot(hourly_comp["Hour"], hourly_comp["Actual"], marker="o", lw=2, color="#2c3e50", label="Actual Mean")
    axes[1, 1].plot(hourly_comp["Hour"], hourly_comp["Predicted"], marker="s", lw=2, linestyle="--", color="#e74c3c", label="Predicted Mean")
    axes[1, 1].set_title("Hourly Mean: Actual vs. Predicted", fontweight="bold")
    axes[1, 1].set_xlabel("Hour")
    axes[1, 1].set_xticks(range(0, 24, 2))
    axes[1, 1].legend()

    plt.tight_layout()
    st.pyplot(fig2)

    # 피처 중요도 (트리 기반 모델인 경우)
    chosen_model = models[selected_model_name]
    if hasattr(chosen_model, "feature_importances_"):
        st.subheader(f"📌 {selected_model_name} 변수 중요도 (Feature Importance)")
        fi = (
            pd.Series(chosen_model.feature_importances_, index=data["X_encoded_cols"])
            .sort_values(ascending=False)
            .reset_index()
        )
        fi.columns = ["Feature", "Importance"]
        st.bar_chart(fi.set_index("Feature"))

# ==========================================
# TAB 4: 실시간 대여량 예측 시뮬레이터
# ==========================================
with tab4:
    st.subheader("🔮 기상 및 시간 조건 입력 시뮬레이터")
    st.write("원하는 시간과 날씨 조건을 설정하면 학습된 모델이 예상 자전거 대여량을 계산합니다.")

    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            in_hour = st.slider("시간 (Hour)", 0, 23, 18)
            in_season = st.selectbox("계절 (Seasons)", ["Spring", "Summer", "Autumn", "Winter"], index=2)
            in_holiday = st.selectbox("공휴일 여부 (Holiday)", ["No Holiday", "Holiday"], index=0)
        with col_b:
            in_temp = st.slider("기온 (°C)", -20.0, 40.0, 22.0, step=0.5)
            in_humidity = st.slider("습도 (%)", 0, 100, 55)
            in_wind = st.slider("풍속 (m/s)", 0.0, 8.0, 1.5, step=0.1)
        with col_c:
            in_vis = st.slider("시정 (10m 단위)", 20, 2000, 1800, step=10)
            in_solar = st.slider("일사량 (MJ/m²)", 0.0, 3.6, 0.5, step=0.05)
            in_rain = st.number_input("강수량 (mm)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
            in_snow = st.number_input("적설량 (cm)", min_value=0.0, max_value=20.0, value=0.0, step=0.5)

        sim_model_name = st.selectbox("예측에 사용할 모델", res_df["Model"].tolist(), index=0)
        submitted = st.form_submit_button("예상 대여량 예측하기")

    if submitted:
        # 입력값을 원본 피처 형태의 DataFrame으로 구성
        input_dict = {
            "Hour": [in_hour],
            data["temp_col"]: [in_temp],
            "Humidity(%)": [in_humidity],
            "Wind speed (m/s)": [in_wind],
            "Visibility (10m)": [in_vis],
            "Solar Radiation (MJ/m2)": [in_solar],
            "Rainfall(mm)": [in_rain],
            "Snowfall (cm)": [in_snow],
            "Seasons": [in_season],
            "Holiday": [in_holiday],
        }
        input_df = pd.DataFrame(input_dict)

        # 원-핫 인코딩 후 학습 컬럼 구조와 정확히 일치시킴
        input_encoded = pd.get_dummies(input_df, columns=data["cat_cols"], dtype=int)
        input_encoded = input_encoded.reindex(columns=data["X_encoded_cols"], fill_value=0)

        # 학습된 StandardScaler로 수치형 피처 변환
        input_encoded[data["num_cols"]] = data["scaler"].transform(input_encoded[data["num_cols"]])

        pred_count = models[sim_model_name].predict(input_encoded)[0]
        pred_count = max(0, int(round(pred_count)))

        st.success(f"### 🎯 [{sim_model_name}] 예상 시간당 대여량: **{pred_count:,} 대**")
