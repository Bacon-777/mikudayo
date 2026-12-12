import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st

import app
from config import Config

st.set_page_config(
    page_title="Dự đoán - Ca sĩ ảo",
    page_icon="🤖",
    layout="wide",
)

app.menu()

st.title("🤖 Dự đoán lượt xem (Huấn luyện / Kiểm thử)")
st.caption("Huấn luyện mô hình Hồi quy tuyến tính trên tập Train, đánh giá trên tập Test và dự đoán Lượt xem từ Lượt thích.")


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["Time (s)", "Views", "Likes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


if not os.path.exists(Config.TRAIN_PATH):
    st.error(f"Không tìm thấy file dữ liệu tại: `{Config.TRAIN_PATH}`")
    st.stop()

df = load_data(Config.TRAIN_PATH)
clean_df = df.dropna(subset=["Likes", "Views"]).copy()

if len(clean_df) < 10:
    st.warning("Cần ít nhất 10 dòng dữ liệu hợp lệ (có đủ Lượt thích và Lượt xem) để chia Train/Test.")
    st.stop()

# --- Cấu hình Train / Test ở Sidebar ---
st.sidebar.subheader("Cấu hình Train / Test")
test_size = st.sidebar.slider("Tỷ lệ tập Test", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
random_state = int(st.sidebar.number_input("Seed ngẫu nhiên (Random State)", min_value=0, max_value=9999, value=42, step=1))

X = clean_df[["Likes"]].values
y = clean_df["Views"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

model = LinearRegression()
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

slope = float(model.coef_[0])
intercept = float(model.intercept_)

# --- 1. Phương trình & Đánh giá trên tập Test ---
st.subheader("1. Đánh giá mô hình trên tập Test")
st.info(
    f"**Phương trình hồi quy (học từ tập Train):** "
    f"`Lượt xem = {slope:,.2f} × Lượt thích + {intercept:,.2f}`"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Số mẫu Train / Test", f"{len(X_train)} / {len(X_test)}")
c2.metric("R² tập Test", f"{test_r2:.4f}", delta=f"R² tập Train: {train_r2:.4f}")
c3.metric("MSE tập Test", f"{test_mse:.3e}")

# --- 2. Biểu đồ Train, Test & Đường hồi quy ---
st.subheader("2. Biểu đồ Train / Test và đường hồi quy tuyến tính")
x_min = float(clean_df["Likes"].min())
x_max = float(clean_df["Likes"].max())
x_line = np.linspace(x_min, x_max, 100)
y_line = model.predict(x_line.reshape(-1, 1))

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=X_train.flatten(),
        y=y_train,
        mode="markers",
        name="Tập Train",
        marker=dict(color="#636EFA", size=8, opacity=0.75),
    )
)
fig.add_trace(
    go.Scatter(
        x=X_test.flatten(),
        y=y_test,
        mode="markers",
        name="Tập Test (Thực tế)",
        marker=dict(color="#00CC96", size=10, symbol="diamond"),
    )
)
fig.add_trace(
    go.Scatter(
        x=x_line,
        y=y_line,
        mode="lines",
        name="Đường hồi quy (Train)",
        line=dict(color="#FF4B4B", width=2.5, dash="dash"),
    )
)
fig.update_layout(
    xaxis_title="Lượt thích (Likes)",
    yaxis_title="Lượt xem (Views)",
    hovermode="closest",
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Xem bảng so sánh Thực tế vs Dự đoán trên tập Test"):
    comp_df = pd.DataFrame({
        "Lượt thích": X_test.flatten().astype(int),
        "Lượt xem thực tế": y_test.astype(int),
        "Lượt xem dự đoán": np.round(y_test_pred).astype(int),
        "Sai số (Thực tế - Dự đoán)": np.round(y_test - y_test_pred).astype(int),
    })
    st.dataframe(comp_df, use_container_width=True)

st.divider()

# --- 3. Công cụ dự đoán tương tác ---
st.subheader("3. Thử dự đoán Lượt xem cho một bài hát mới")
input_likes = st.number_input(
    "Nhập số lượng Lượt thích kỳ vọng",
    min_value=0,
    value=1000000,
    step=50000,
)

predicted_views = max(0.0, float(model.predict([[input_likes]])[0]))
st.success(f"🎯 Với **{int(input_likes):,}** Lượt thích, mô hình dự đoán lượt xem khoảng: **{predicted_views:,.0f} Lượt xem**")
