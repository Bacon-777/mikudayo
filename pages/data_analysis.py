import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import streamlit as st

import app
from config import Config

st.set_page_config(
    page_title="Phân tích dữ liệu - Ca sĩ ảo",
    page_icon="📊",
    layout="wide",
)

app.menu()

st.title("📊 Phân tích tập dữ liệu")
st.caption("Khám phá phân phối thể loại, giọng ca sử dụng và mối quan hệ giữa thời lượng, lượt thích và lượt xem.")


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["Time (s)", "Views", "Likes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates().copy()
    df["Like Ratio (%)"] = np.where(
        df["Views"] > 0, (df["Likes"] / df["Views"]) * 100, np.nan
    )
    df["Views per Min"] = np.where(
        df["Time (s)"] > 0, df["Views"] / (df["Time (s)"] / 60.0), np.nan
    )
    return df


if not os.path.exists(Config.TRAIN_PATH):
    st.error(f"Không tìm thấy file dữ liệu tại: `{Config.TRAIN_PATH}`")
    st.stop()

df = load_data(Config.TRAIN_PATH)

# --- Bộ lọc dữ liệu ---
st.sidebar.subheader("Bộ lọc dữ liệu")

genres = ["Tất cả"] + sorted(df["Genre"].dropna().unique().tolist())
selected_genre = st.sidebar.selectbox("Thể loại (Genre)", genres)

all_singers = sorted({
    singer.strip()
    for items in df["Voicebank Used"].dropna().astype(str)
    for singer in items.split(",")
    if singer.strip()
})
selected_singer = st.sidebar.selectbox("Giọng ca (Voicebank Used)", ["Tất cả"] + all_singers)

filtered_df = df.copy()
if selected_genre != "Tất cả":
    filtered_df = filtered_df[filtered_df["Genre"] == selected_genre]
if selected_singer != "Tất cả":
    filtered_df = filtered_df[
        filtered_df["Voicebank Used"].astype(str).str.contains(selected_singer, case=False, na=False)
    ]

# --- Thống kê tổng quan ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Số bài hát", len(filtered_df))
c2.metric("Tổng lượt xem", f"{int(filtered_df['Views'].sum()):,}" if not filtered_df.empty else "0")
c3.metric("Tổng lượt thích", f"{int(filtered_df['Likes'].sum()):,}" if not filtered_df.empty else "0")
c4.metric(
    "Thời lượng trung bình (giây)",
    f"{filtered_df['Time (s)'].mean():.1f}" if not filtered_df.empty else "0.0",
)

st.divider()

if filtered_df.empty:
    st.warning("Không có bài hát nào khớp với bộ lọc hiện tại. Hãy thử chọn lại nhé!")
    st.stop()

# --- Bảng dữ liệu & Thống kê mô tả ---
st.subheader("1. Bảng dữ liệu đã lọc")
st.dataframe(
    filtered_df,
    use_container_width=True,
    column_config={
        "YouTube Link": st.column_config.LinkColumn(
            "Liên kết YouTube",
            display_text="Nghe thử 🔗",
        )
    },
)

with st.expander("Xem thống kê mô tả các biến số (describe)"):
    st.dataframe(filtered_df[["Time (s)", "Views", "Likes"]].describe(), use_container_width=True)

# --- Trực quan hóa ---
st.subheader("2. Biểu đồ trực quan")
col_left, col_right = st.columns(2)

with col_left:
    genre_counts = filtered_df["Genre"].value_counts().reset_index()
    genre_counts.columns = ["Genre", "Count"]
    fig_genre = px.bar(
        genre_counts,
        x="Genre",
        y="Count",
        title="Số lượng bài hát theo thể loại",
        text_auto=True,
    )
    st.plotly_chart(fig_genre, use_container_width=True)

with col_right:
    reg_df = filtered_df[["Song name", "Genre", "Likes", "Views"]].dropna()
    if len(reg_df) >= 2 and reg_df["Likes"].nunique() > 1:
        X = reg_df[["Likes"]].values
        y = reg_df["Views"].values

        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)

        r2 = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)

        x_line = np.linspace(reg_df["Likes"].min(), reg_df["Likes"].max(), 100)
        y_line = model.predict(x_line.reshape(-1, 1))

        fig_scatter = px.scatter(
            reg_df,
            x="Likes",
            y="Views",
            hover_name="Song name",
            color="Genre",
            title="Tương quan & Hồi quy tuyến tính giữa Lượt thích và Lượt xem",
        )
        fig_scatter.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Đường hồi quy (OLS)",
                line=dict(color="#FF4B4B", width=2.5, dash="dash"),
            )
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        m1, m2 = st.columns(2)
        m1.metric("Chỉ số R²", f"{r2:.4f}")
        m2.metric("Chỉ số MSE", f"{mse:.3e}")
    else:
        st.info("Cần ít nhất 2 điểm dữ liệu hợp lệ (với Lượt thích khác nhau) để vẽ đường hồi quy, tính R² và MSE.")

top_songs = filtered_df.sort_values("Views", ascending=False).head(10)
fig_views = px.bar(
    top_songs.iloc[::-1],
    x="Views",
    y="Song name",
    orientation="h",
    title="Top bài hát có nhiều lượt xem nhất",
    text_auto=".2s",
)
st.plotly_chart(fig_views, use_container_width=True)
