import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import io

# ==========================================
# 1. 페이지 설정 및 초기화
# ==========================================
st.set_page_config(page_title="CSV 데이터로 배우는 선형회귀 실험실", page_icon="📈", layout="wide")

# 한글 폰트 깨짐 방지 (Matplotlib/Seaborn 용)
plt.rc('font', family='Malgun Gothic') # 윈도우 맑은고딕 (맥의 경우 'AppleGothic'으로 변경)
plt.rcParams['axes.unicode_minus'] = False

# Session State 초기화 (탭을 이동해도 데이터를 유지하기 위함)
if 'df' not in st.session_state:
    st.session_state['df'] = None
if 'simple_results' not in st.session_state:
    st.session_state['simple_results'] = None
if 'multi_results' not in st.session_state:
    st.session_state['multi_results'] = None

# ==========================================
# 2. 공통 함수 정의
# ==========================================
def generate_sample_data():
    """학생들을 위한 미세먼지 예측 예제 데이터를 생성합니다."""
    np.random.seed(42)
    n = 150
    temp = np.random.uniform(0, 35, n) # 기온
    humidity = np.random.uniform(30, 90, n) # 습도
    wind_speed = np.random.uniform(0, 15, n) # 풍속
    rainfall = np.random.exponential(2, n) # 강수량 (대부분 적음)
    
    # PM2.5 (초미세먼지) 생성식: 기온이 높고 바람이 불고 비가 오면 감소, 습도가 높으면 다소 증가하는 경향
    pm25 = 80 - (1.5 * temp) - (3.0 * wind_speed) + (0.5 * humidity) - (4.0 * rainfall) + np.random.normal(0, 10, n)
    pm25 = np.maximum(pm25, 5) # 미세먼지 농도는 음수가 될 수 없으므로 최솟값 처리
    
    df = pd.DataFrame({
        'temperature': np.round(temp, 1),
        'humidity': np.round(humidity, 1),
        'wind_speed': np.round(wind_speed, 1),
        'rainfall': np.round(rainfall, 1),
        'pm25': np.round(pm25, 1)
    })
    return df

def load_csv(file):
    """업로드된 CSV 파일을 읽습니다. 인코딩 오류를 방지합니다."""
    try:
        return pd.read_csv(file, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            return pd.read_csv(file, encoding='cp949')
        except Exception as e:
            st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")
            return None

def calculate_metrics(y_true, y_pred, n, p):
    """모델 성능 평가 지표를 계산합니다."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # 조정된 결정계수 (Adjusted R-squared)
    # 데이터 수(n)가 예측변수 수(p)보다 작거나 같으면 계산 불가
    if n > p + 1:
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    else:
        adj_r2 = np.nan
        
    return mae, mse, rmse, r2, adj_r2

# ==========================================
# 3. UI 및 레이아웃 구성
# ==========================================
st.title("📈 CSV 데이터로 배우는 선형회귀 실험실")

# 사이드바 구성
with st.sidebar:
    st.header("💡 핵심 용어 사전")
    st.info("**독립변수 (X):** 원인이 되는 변수 (예: 풍속)")
    st.info("**종속변수 (y):** 결과가 되는 변수 (예: 미세먼지 농도)")
    st.info("**회귀계수:** 변수가 결과에 미치는 영향력 (기울기)")
    st.info("**잔차:** 실제 데이터와 모델의 예측값 사이의 차이 (오차)")

# 6개의 탭 생성
tabs = st.tabs([
    "1. 학습 안내", 
    "2. 데이터 업로드", 
    "3. 데이터 탐색", 
    "4. 단순선형회귀", 
    "5. 다중선형회귀", 
    "6. 모델 평가 및 비교"
])

# ------------------------------------------
# 탭 1: 학습 안내
# ------------------------------------------
with tabs[0]:
    st.header("📚 선형회귀(Linear Regression)란 무엇일까요?")
    
    st.write("""
    **회귀(Regression)**란 과거의 데이터 패턴을 바탕으로 연속적인 수치(예: 내일의 기온, 미세먼지 농도, 주택 가격 등)를 예측하는 인공지능 기법입니다.
    그 중 **선형회귀**는 데이터 사이에 **직선 모양의 관계(선형 관계)**가 있다고 가정하고, 데이터를 가장 잘 설명하는 최적의 직선을 찾는 방법입니다.
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("""
        ### 단순선형회귀 (Simple)
        * 독립변수(원인)가 **1개**일 때 사용합니다.
        * 예: 풍속(X) 하나만으로 미세먼지(y) 예측하기
        """)
        st.latex(r"\hat{y} = b_0 + b_1x")
        st.write("* $\hat{y}$: 예측값, $b_0$: 절편, $b_1$: 기울기(회귀계수)")
    with col2:
        st.success("""
        ### 다중선형회귀 (Multiple)
        * 독립변수(원인)가 **2개 이상**일 때 사용합니다.
        * 예: 풍속, 기온, 습도를 모두 고려해 미세먼지 예측하기
        """)
        st.latex(r"\hat{y} = b_0 + b_1x_1 + b_2x_2 + ... + b_nx_n")
        st.write("* 각 변수($x_1, x_2$)마다 고유한 기울기($b_1, b_2$)가 존재합니다.")

    st.warning("""
    **🚨 주의: 상관관계 ≠ 인과관계**
    선형회귀는 두 변수가 같이 변하는 경향(상관관계)을 수식으로 만들 뿐입니다. 
    예를 들어 '아이스크림 판매량'과 '상어 공격 횟수'가 같이 증가한다고 해서, 아이스크림이 상어 공격의 **원인**이 되는 것은 아닙니다! (진짜 원인은 '여름이라는 계절'일 것입니다.)
    """)

    with st.expander("🤔 탐구 질문: 선형회귀 직선은 모든 데이터를 지나갈까요?"):
        st.write("아닙니다. 현실의 데이터는 오차가 존재하기 때문에 하나의 직선 위에 모두 놓일 수 없습니다. 선형회귀는 점들과 직선 사이의 거리(오차)가 **가장 최소화되는 가운데를 관통하는 선**을 찾는 과정입니다.")

# ------------------------------------------
# 탭 2: CSV 데이터 업로드
# ------------------------------------------
with tabs[1]:
    st.header("📂 데이터 준비하기")
    
    # 예제 데이터 다운로드
    sample_df = generate_sample_data()
    csv_buffer = io.BytesIO()
    sample_df.to_csv(csv_buffer, index=False, encoding='utf-8')
    
    st.write("먼저 실습에 사용할 데이터가 필요합니다. 아래에서 예제 데이터(미세먼지)를 다운로드하거나, 여러분이 직접 만든 CSV 파일을 업로드해주세요.")
    st.download_button(
        label="📥 예제 데이터 다운로드 (pm25_weather.csv)",
        data=csv_buffer.getvalue(),
        file_name="pm25_weather.csv",
        mime="text/csv"
    )
    
    st.divider()
    
    uploaded_file = st.file_uploader("분석할 CSV 파일을 업로드하세요.", type=['csv'])
    
    if uploaded_file is not None:
        df = load_csv(uploaded_file)
        if df is not None:
            st.session_state['df'] = df
            st.success("데이터가 성공적으로 업로드되었습니다!")
            
    # 세션에 데이터가 있을 경우 정보 표시
    if st.session_state['df'] is not None:
        df = st.session_state['df']
        
        col1, col2, col3 = st.columns(3)
        col1.metric("전체 데이터 수 (행)", f"{df.shape[0]}개")
        col2.metric("전체 변수 수 (열)", f"{df.shape[1]}개")
        
        # 숫자형/문자형 구분
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        col3.metric("숫자형 변수 수", f"{len(num_cols)}개")
        
        if len(num_cols) < 2:
            st.error("🚨 숫자형 변수가 2개 미만입니다. 선형회귀를 실행하려면 원인(X)과 결과(y)가 될 숫자형 변수가 최소 2개 필요합니다. 다른 데이터를 업로드해주세요.")
        
        st.subheader("미리보기 (앞 5줄)")
        st.dataframe(df.head())
        
        st.subheader("데이터 열 정보 및 결측값 확인")
        info_df = pd.DataFrame({
            '데이터 유형(Type)': df.dtypes,
            '결측값 개수(Missing)': df.isnull().sum()
        })
        st.dataframe(info_df)
else:
    if tabs[1]:
        st.info("👆 위에서 CSV 파일을 업로드해주세요.")

# ------------------------------------------
# 탭 3: 데이터 탐색 (EDA)
# ------------------------------------------
with tabs[2]:
    st.header("🔍 데이터 탐색하기")
    
    if st.session_state['df'] is not None:
        df = st.session_state['df']
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(num_cols) >= 2:
            st.subheader("📊 1. 변수의 분포 확인 (히스토그램)")
            hist_col = st.selectbox("분포를 확인할 변수를 선택하세요:", num_cols, key='hist_select')
            fig_hist = px.histogram(df, x=hist_col, nbins=30, title=f"{hist_col}의 분포")
            st.plotly_chart(fig_hist, use_container_width=True)
            
            st.subheader("📈 2. 두 변수의 관계 확인 (산점도)")
            col1, col2 = st.columns(2)
            with col1:
                scatter_x = st.selectbox("X축 (원인으로 예상되는 변수):", num_cols, index=0, key='scat_x')
            with col2:
                # y축은 기본적으로 x축과 다른 변수를 선택하도록 처리
                y_idx = 1 if len(num_cols) > 1 else 0
                scatter_y = st.selectbox("Y축 (결과로 예상되는 변수):", num_cols, index=y_idx, key='scat_y')
                
            fig_scatter = px.scatter(df, x=scatter_x, y=scatter_y, title=f"{scatter_x}와(과) {scatter_y}의 관계")
            st.plotly_chart(fig_scatter, use_container_width=True)
            
            # 학생을 위한 안내 질문
            st.info(f"**🧐 관찰 포인트:**\n* 두 변수는 양의 관계(우상향)인가요, 음의 관계(우하향)인가요?\n* 점들이 일정한 직선 패턴을 보이나요, 아니면 무작위로 흩어져 있나요?\n* 동떨어진 점(이상치)이 보이나요?")
            
            st.subheader("🔥 3. 전체 변수 간의 상관계수 (Heatmap)")
            st.write("상관계수는 -1에서 1 사이의 값을 가집니다. 1에 가까울수록 강한 양의 관계, -1에 가까울수록 강한 음의 관계, 0에 가까울수록 관계가 없음을 의미합니다.")
            
            # 결측치를 제거하고 상관계수 계산
            corr = df[num_cols].dropna().corr()
            fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, ax=ax_corr)
            st.pyplot(fig_corr)
            
            with st.expander("🤔 탐구 질문: 상관관계가 높은 변수를 발견했을 때 인과관계라고 말할 수 있는가?"):
                st.write("아닙니다! 데이터 탐색에서 강한 상관관계(예: 0.8)를 보인다고 해서, 무조건 X 때문에 y가 변했다고 단정 지을 수는 없습니다. 단순한 우연이거나, 제3의 다른 요인이 두 변수를 모두 움직였을 수 있기 때문입니다. 인과관계는 데이터 수집 방법이나 논리적인 과학적 근거가 뒷받침되어야 합니다.")
        else:
            st.warning("탐색할 숫자형 변수가 부족합니다.")
    else:
        st.info("데이터 업로드 탭에서 CSV 파일을 먼저 업로드해주세요.")

# ------------------------------------------
# 탭 4: 단순선형회귀
# ------------------------------------------
with tabs[3]:
    st.header("📏 단순선형회귀 모델 만들기")
    
    if st.session_state['df'] is not None:
        df = st.session_state['df']
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(num_cols) >= 2:
            st.write("1개의 독립변수(X)로 종속변수(y)를 예측하는 가장 단순한 선형 모델을 학습해봅니다.")
            
            col1, col2, col3 = st.columns([1.5, 1.5, 1])
            with col1:
                simple_x_col = st.selectbox("독립변수 (X):", num_cols, index=0, key='sim_x')
            with col2:
                # y는 X와 겹치지 않게 목록 조정 (선택은 가능하나 유효성 검사로 차단)
                simple_y_col = st.selectbox("종속변수 (y):", num_cols, index=1 if len(num_cols) > 1 else 0, key='sim_y')
            with col3:
                test_size = st.slider("테스트 데이터 비율(%)", 10, 40, 20, step=5) / 100
                
            if simple_x_col == simple_y_col:
                st.error("🚨 독립변수와 종속변수는 서로 달라야 합니다.")
            else:
                # 결측값 제거
                df_clean = df[[simple_x_col, simple_y_col]].dropna()
                n_rows = len(df_clean)
                
                if n_rows < 10:
                    st.error("🚨 결측치를 제외하고 나니 데이터가 10개 미만입니다. 학습을 진행할 수 없습니다.")
                else:
                    if n_rows < 30:
                        st.warning("⚠️ 데이터가 30개 미만입니다. 결과 해석에 주의하세요.")
                        
                    X = df_clean[[simple_x_col]]
                    y = df_clean[simple_y_col]
                    
                    # 학습/테스트 분리
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
                    
                    # 모델 학습
                    model_simple = LinearRegression()
                    model_simple.fit(X_train, y_train)
                    
                    # 예측
                    y_pred_train = model_simple.predict(X_train)
                    y_pred_test = model_simple.predict(X_test)
                    
                    # 결과 도출
                    coef = model_simple.coef_[0]
                    intercept = model_simple.intercept_
                    
                    # 성능 평가 (테스트 데이터 기준)
                    mae, mse, rmse, r2, adj_r2 = calculate_metrics(y_test, y_pred_test, len(y_test), 1)
                    
                    # 결과를 세션에 저장 (탭 6 비교용)
                    st.session_state['simple_results'] = {
                        'features': [simple_x_col],
                        'target': simple_y_col,
                        'model': model_simple,
                        'y_test': y_test,
                        'y_pred_test': y_pred_test,
                        'metrics': {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2, 'Adj_R2': adj_r2}
                    }
                    
                    st.success("✅ 모델 학습 완료!")
                    st.write(f"학습에 사용된 데이터: **{len(X_train)}개**, 테스트에 사용된 데이터: **{len(X_test)}개**")
                    
                    # 회귀식 표시
                    st.subheader("📝 학습된 회귀식")
                    equation = f"예측 {simple_y_col} = {coef:.4f} × {simple_x_col} {'+' if intercept >= 0 else '-'} {abs(intercept):.4f}"
                    st.code(equation, language='text')
                    
                    # 기울기 자동 해석
                    st.info(f"**해석:** {simple_x_col} 변수가 1만큼 증가할 때, {simple_y_col} 예측값은 평균적으로 약 **{abs(coef):.4f}만큼 {'증가' if coef > 0 else '감소'}**합니다. (이 수치는 상관성을 나타낼 뿐 직접적인 인과관계를 의미하지는 않습니다.)")
                    
                    # 그래프 시각화 (산점도 + 회귀선)
                    st.subheader("📊 데이터와 회귀선 시각화")
                    fig = go.Figure()
                    
                    # 학습 데이터 점
                    fig.add_trace(go.Scatter(x=X_train[simple_x_col], y=y_train, mode='markers', name='학습 데이터', marker=dict(color='blue')))
                    # 테스트 데이터 점
                    fig.add_trace(go.Scatter(x=X_test[simple_x_col], y=y_test, mode='markers', name='테스트 데이터', marker=dict(color='red', symbol='cross')))
                    
                    # 회귀선 (전체 X 범위에 대해)
                    x_range = np.linspace(X.min()[0], X.max()[0], 100)
                    y_range = model_simple.predict(x_range.reshape(-1, 1))
                    fig.add_trace(go.Scatter(x=x_range, y=y_range, mode='lines', name='회귀선 (모델)', line=dict(color='black', width=3)))
                    
                    fig.update_layout(xaxis_title=simple_x_col, yaxis_title=simple_y_col)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 예측해보기 위젯
                    st.subheader("🔮 새로운 값 예측해보기")
                    user_x = st.number_input(f"가상의 {simple_x_col} 값을 입력하세요:", value=float(X.mean()[0]))
                    user_pred = model_simple.predict([[user_x]])[0]
                    st.write(f"👉 모델이 예측한 {simple_y_col} 값: **{user_pred:.4f}**")
                    
                    if user_pred < 0:
                        st.warning("⚠️ 예측값이 음수가 나왔습니다! 미세먼지 농도처럼 현실에서 음수가 될 수 없는 데이터임에도 모델이 음수를 뱉을 수 있습니다. 이는 선형(직선) 모델이 데이터 범위를 벗어난 극단적인 값을 예측할 때 가지는 한계점입니다.")
                    
                    st.caption("※ 이 값은 데이터에서 학습한 선형적인 경향을 이용한 예측값이며 실제값과 다를 수 있습니다.")

                    with st.expander("🤔 탐구 질문: 기울기의 부호는 무엇을 의미하는가?"):
                        st.write("기울기(회귀계수)가 양수(+)라는 것은 독립변수(X)가 증가할 때 종속변수(y)도 증가하는 양의 관계임을 뜻합니다. 반대로 음수(-)라면 X가 증가할 때 y는 감소하는 음의 관계임을 뜻합니다.")
        else:
            st.warning("탐색할 숫자형 변수가 부족합니다.")
    else:
        st.info("데이터 업로드 탭에서 CSV 파일을 먼저 업로드해주세요.")

# ------------------------------------------
# 탭 5: 다중선형회귀
# ------------------------------------------
with tabs[4]:
    st.header("📐 다중선형회귀 모델 만들기")
    
    if st.session_state['df'] is not None:
        df = st.session_state['df']
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(num_cols) >= 3:
            st.write("여러 개의 독립변수(X)를 동시에 사용하여 종속변수(y)를 더 정확하게 예측해봅니다.")
            
            multi_y_col = st.selectbox("종속변수 (y):", num_cols, index=len(num_cols)-1, key='mul_y')
            
            # 종속변수를 제외한 나머지 변수를 X 후보로 설정
            x_candidates = [col for col in num_cols if col != multi_y_col]
            multi_x_cols = st.multiselect("독립변수 (X) 선택 (최소 2개 이상):", x_candidates, default=x_candidates[:2])
            
            use_scaler = st.checkbox("데이터 표준화(Standardization) 적용하기", value=False)
            
            if len(multi_x_cols) < 2:
                st.error("🚨 다중선형회귀를 실행하려면 독립변수를 최소 2개 이상 선택해야 합니다.")
            else:
                # 결측치 제거
                cols_to_use = multi_x_cols + [multi_y_col]
                df_clean_multi = df[cols_to_use].dropna()
                n_rows = len(df_clean_multi)
                
                if n_rows < 10:
                    st.error("데이터가 너무 적어 학습할 수 없습니다.")
                else:
                    X_m = df_clean_multi[multi_x_cols]
                    y_m = df_clean_multi[multi_y_col]
                    
                    X_m_train, X_m_test, y_m_train, y_m_test = train_test_split(X_m, y_m, test_size=0.2, random_state=42)
                    
                    # 파이프라인으로 모델 구축 (스케일러 적용 여부)
                    if use_scaler:
                        model_multi = Pipeline([
                            ('scaler', StandardScaler()),
                            ('regressor', LinearRegression())
                        ])
                        st.info("💡 **표준화(Standardization)란?** 변수마다 단위(예: 기온은 ℃, 강수량은 mm)와 흩어진 정도가 다릅니다. 이를 평균 0, 분산 1을 갖는 동일한 스케일로 맞추어, 회귀계수의 크기를 상대적으로 비교하기 쉽게 만들어주는 과정입니다.")
                    else:
                        model_multi = Pipeline([
                            ('regressor', LinearRegression())
                        ])
                    
                    # 학습
                    model_multi.fit(X_m_train, y_m_train)
                    
                    # 회귀계수 추출
                    reg = model_multi.named_steps['regressor']
                    coefs = reg.coef_
                    intercept = reg.intercept_
                    
                    # 테스트 데이터 예측 및 성능 평가
                    y_m_pred_test = model_multi.predict(X_m_test)
                    mae, mse, rmse, r2, adj_r2 = calculate_metrics(y_m_test, y_m_pred_test, len(y_m_test), len(multi_x_cols))
                    
                    st.session_state['multi_results'] = {
                        'features': multi_x_cols,
                        'target': multi_y_col,
                        'model': model_multi,
                        'y_test': y_m_test,
                        'y_pred_test': y_m_pred_test,
                        'metrics': {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2, 'Adj_R2': adj_r2}
                    }
                    
                    st.success("✅ 다중선형회귀 모델 학습 완료!")
                    
                    # 회귀계수 표 및 그래프
                    st.subheader("📊 변수별 회귀계수 (영향력)")
                    coef_df = pd.DataFrame({'독립변수': multi_x_cols, '회귀계수': coefs})
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.dataframe(coef_df)
                    with col2:
                        fig_bar = px.bar(coef_df, x='독립변수', y='회귀계수', title='각 변수의 회귀계수',
                                         color='회귀계수', color_continuous_scale='RdBu')
                        st.plotly_chart(fig_bar, use_container_width=True)
                    
                    st.warning("⚠️ 다중선형회귀의 회귀계수는 '다른 입력 변수들이 일정하다고 가정했을 때' 해당 변수가 1만큼 변할 때 예측값의 변화를 의미합니다. 또한, **데이터 표준화를 하지 않은 경우 변수마다 단위가 달라서 계수의 크기만으로 중요도를 직접 비교하는 것은 위험합니다!**")
                    
                    # 식 표현
                    eq_parts = [f"{c:.4f}×{x}" for c, x in zip(coefs, multi_x_cols)]
                    st.code(f"예측 {multi_y_col} = " + " + ".join(eq_parts) + f" + {intercept:.4f}")
                    
                    # 예측해보기
                    st.subheader("🔮 다중 변수값으로 예측해보기")
                    user_inputs = []
                    cols = st.columns(len(multi_x_cols))
                    for i, col in enumerate(multi_x_cols):
                        with cols[i]:
                            # 기본값은 해당 변수의 평균값
                            val = st.number_input(f"{col} 입력:", value=float(X_m[col].mean()))
                            user_inputs.append(val)
                            
                    if st.button("결과 예측하기"):
                        user_df = pd.DataFrame([user_inputs], columns=multi_x_cols)
                        user_pred = model_multi.predict(user_df)[0]
                        st.write(f"👉 입력하신 조건에 따른 {multi_y_col} 예측값: **{user_pred:.4f}**")
                        
                    with st.expander("🤔 탐구 질문: 독립변수를 많이 넣으면 항상 좋은 모델이 되는가?"):
                        st.write("그렇지 않습니다. 종속변수와 전혀 관계없는 쓸모없는 변수(노이즈)를 마구 집어넣어도 $R^2$(결정계수) 수치는 약간씩 증가하는 성질이 있습니다. 이를 보완하기 위해 나온 지표가 '조정된 $R^2$' 이며, 불필요한 변수가 추가되면 이 값은 오히려 떨어집니다. 가장 좋은 모델은 최소한의 변수로 현상을 훌륭하게 설명하는 '단순한 모델'입니다.")
                        
        else:
            st.warning("다중선형회귀를 위해서는 최소 3개 이상의 숫자형 변수가 필요합니다 (독립변수 2개 이상, 종속변수 1개).")
    else:
        st.info("데이터 업로드 탭에서 CSV 파일을 먼저 업로드해주세요.")

# ------------------------------------------
# 탭 6: 모델 평가 및 비교
# ------------------------------------------
with tabs[5]:
    st.header("🏆 모델 평가 및 성능 비교")
    
    st.write("""
    학습한 단순선형회귀 모델과 다중선형회귀 모델의 성적표를 확인합니다.  
    *어느 모델의 오차(MAE, RMSE)가 더 작고, 설명력($R^2$)이 더 높은지 비교해보세요.*
    """)
    
    # 두 모델의 결과가 모두 세션에 있는지 확인
    if st.session_state['simple_results'] is not None and st.session_state['multi_results'] is not None:
        sim_res = st.session_state['simple_results']
        mul_res = st.session_state['multi_results']
        
        # 타겟 변수가 같은지 확인
        if sim_res['target'] != mul_res['target']:
            st.error("🚨 단순선형회귀와 다중선형회귀의 종속변수(y)가 다릅니다. 동일한 종속변수를 선택한 후 다시 학습시키고 비교해주세요.")
        else:
            # 평가 지표 표 생성
            metrics_data = {
                '구분': ['단순선형회귀', '다중선형회귀'],
                '사용된 독립변수': [", ".join(sim_res['features']), ", ".join(mul_res['features'])],
                'MAE ↓': [sim_res['metrics']['MAE'], mul_res['metrics']['MAE']],
                'MSE ↓': [sim_res['metrics']['MSE'], mul_res['metrics']['MSE']],
                'RMSE ↓': [sim_res['metrics']['RMSE'], mul_res['metrics']['RMSE']],
                'R² ↑': [sim_res['metrics']['R2'], mul_res['metrics']['R2']],
                '조정된 R² ↑': [sim_res['metrics']['Adj_R2'], mul_res['metrics']['Adj_R2']]
            }
            metrics_df = pd.DataFrame(metrics_data)
            
            st.subheader("📊 성능 지표 비교")
            st.dataframe(metrics_df.style.format({
                'MAE ↓': '{:.4f}', 'MSE ↓': '{:.4f}', 'RMSE ↓': '{:.4f}', 
                'R² ↑': '{:.4f}', '조정된 R² ↑': '{:.4f}'
            }))
            
            st.info("""
            **💡 평가지표 해석 가이드**
            * **MAE (평균 절대 오차):** 실제값과 예측값 차이의 절댓값 평균입니다. (작을수록 좋음)
            * **MSE (평균 제곱 오차):** 오차를 제곱하여 평균 낸 값으로, 큰 오차에 더 큰 벌점을 줍니다.
            * **RMSE:** MSE에 루트(제곱근)를 씌워 원래 y와 단위가 같아 해석하기 쉽습니다. (작을수록 좋음)
            * **R² (결정계수):** 모델이 종속변수의 변화(분산)를 어느 정도 설명하는지 0~1 사이로 나타낸 값입니다. 1에 가까울수록 설명력이 높습니다.
            * **조정된 R²:** 다중선형회귀에서 무의미한 독립변수를 많이 넣어서 R²가 억지로 커지는 현상을 수학적으로 보정한(패널티를 준) 값입니다.
            """)
            
            # 시각화 비교
            st.subheader("📈 시각적 평가: 실제값 vs 예측값 & 잔차 분석")
            
            model_type = st.radio("그래프를 확인할 모델을 선택하세요:", ("단순선형회귀", "다중선형회귀"), horizontal=True)
            
            if model_type == "단순선형회귀":
                current_y_test = sim_res['y_test']
                current_y_pred = sim_res['y_pred_test']
            else:
                current_y_test = mul_res['y_test']
                current_y_pred = mul_res['y_pred_test']
                
            residuals = current_y_test - current_y_pred
            
            col1, col2 = st.columns(2)
            
            # 1. 실제값 vs 예측값 산점도
            with col1:
                fig_avp = go.Figure()
                fig_avp.add_trace(go.Scatter(x=current_y_test, y=current_y_pred, mode='markers', name='데이터'))
                
                # 기준선 (y=x)
                min_val = min(current_y_test.min(), current_y_pred.min())
                max_val = max(current_y_test.max(), current_y_pred.max())
                fig_avp.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], mode='lines', name='완벽한 예측 (y=x)', line=dict(dash='dash', color='gray')))
                
                fig_avp.update_layout(title="실제값 vs 예측값", xaxis_title="실제값", yaxis_title="예측값")
                st.plotly_chart(fig_avp, use_container_width=True)
                
            # 2. 잔차 산점도 (예측값 vs 잔차)
            with col2:
                fig_res = go.Figure()
                fig_res.add_trace(go.Scatter(x=current_y_pred, y=residuals, mode='markers'))
                fig_res.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="오차 0")
                fig_res.update_layout(title="잔차 산점도 (Residual Plot)", xaxis_title="예측값", yaxis_title="잔차 (실제값 - 예측값)")
                st.plotly_chart(fig_res, use_container_width=True)
            
            # 자동 해석 텍스트
            st.write("✅ **그래프 해석:**")
            st.write("1. **실제값 vs 예측값:** 점들이 회색 점선(기준선) 가까이에 모여 있을수록 예측이 실제값과 비슷하다는 뜻입니다.")
            st.write("2. **잔차 산점도:** 점(오차)들이 0(가로 점선)을 중심으로 위아래로 무작위로 고르게 흩어져 있다면 선형회귀 모델이 적절하다고 볼 수 있습니다.")
            st.write("3. 만약 잔차에 특정 곡선 패턴이나 U자 형태가 보인다면, 데이터의 관계가 직선(선형)이 아닐 가능성이 높습니다.")
            
            with st.expander("🤔 탐구 질문: 잔차가 양수(+)인 경우, 실제값과 예측값 중 어느 것이 더 큰가요?"):
                st.write("잔차 공식은 `실제값 - 예측값`입니다. 따라서 잔차가 양수라는 것은 실제값이 모델이 예측한 값보다 더 크다는 것을 의미합니다.")
                
            with st.expander("🤔 탐구 질문: 다중선형회귀의 R²가 더 높게 나왔다면 무조건 다중선형회귀를 써야 할까요?"):
                st.write("아닙니다. 다중선형회귀는 정보(변수)를 많이 사용했기 때문에 R²가 높아지기 쉽습니다. 하지만 모델이 너무 복잡해지면 계산량이 많아지고, 새로운 데이터를 예측할 때 오히려 성능이 떨어지는 현상(과적합, Overfitting)이 발생할 수 있습니다. MAE, RMSE가 유의미하게 줄어들었는지 함께 확인하고, 비슷한 성능이라면 더 단순한 모델을 선택하는 것이 좋습니다.")

    else:
        st.info("단순선형회귀 탭과 다중선형회귀 탭에서 각각 모델 학습을 완료해야 비교할 수 있습니다.")
