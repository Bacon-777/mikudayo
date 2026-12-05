import os
import pandas as pd
import streamlit as st

import app
from config import Config

st.set_page_config(
    page_title="Input Records - Virtual Singer",
    page_icon="📝",
    layout="wide",
)

app.menu()

st.title("📝 Nhập dữ liệu bài hát mới (Input Records)")
st.caption("Thêm bản ghi bài hát mới trực tiếp vào tập dữ liệu CSV để mở rộng phân tích và huấn luyện mô hình.")

BASE_COLUMNS = [
    "Song name",
    "Producer",
    "Genre",
    "Time (s)",
    "Views",
    "Likes",
    "Voicebank Used",
]


def load_or_init_df(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return pd.DataFrame(columns=BASE_COLUMNS)


df = load_or_init_df(Config.TRAIN_PATH)

existing_genres = sorted(df["Genre"].dropna().unique().tolist()) if not df.empty else []
default_genres = ["Pop", "Rock", "Electronic", "Experimental", "Ballad"]
genre_options = sorted(set(default_genres + existing_genres))

existing_singers = (
    sorted({
        singer.strip()
        for items in df["Voicebank Used"].dropna().astype(str)
        for singer in items.split(",")
        if singer.strip()
    })
    if not df.empty
    else []
)
default_singers = [
    "Hatsune Miku",
    "Kagamine Rin",
    "Kagamine Len",
    "Megurine Luka",
    "Kasane Teto",
    "KAITO",
    "MEIKO",
    "GUMI",
]
singer_options = sorted(set(default_singers + existing_singers))

st.subheader("1. Biểu mẫu thêm bài hát")

with st.form("add_song_form", clear_on_submit=True):
    col1, col2 = st.columns(2)

    with col1:
        song_name = st.text_input("Tên bài hát (Song name) *", placeholder="VD: Konton Boogie")
        producer = st.text_input("Tác giả / Producer *", placeholder="VD: jon-YAKITORY")
        genre = st.selectbox("Thể loại (Genre) *", genre_options)
        custom_genre = st.text_input("Hoặc nhập thể loại mới (nếu không có ở trên)", placeholder="Để trống nếu dùng mục trên")

    with col2:
        time_s = st.number_input("Thời lượng - giây (Time (s)) *", min_value=1, max_value=3600, value=180, step=1)
        views = st.number_input("Lượt xem (Views) *", min_value=0, value=1000000, step=10000)
        likes = st.number_input("Lượt thích (Likes) *", min_value=0, value=50000, step=1000)
        selected_singers = st.multiselect(
            "Giọng ca sử dụng (Voicebank Used) *",
            options=singer_options,
            default=["Hatsune Miku"],
        )

    extra_singer = st.text_input(
        "Thêm giọng ca khác (cách nhau bởi dấu phẩy nếu nhiều)",
        placeholder="VD: Kaai Yuki, Otomachi Una",
    )
    youtube_link = st.text_input(
        "Link YouTube (tùy chọn)",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    submitted = st.form_submit_button("💾 Lưu bài hát vào dữ liệu", use_container_width=True)

if submitted:
    final_genre = custom_genre.strip() if custom_genre.strip() else genre

    singers_list = list(selected_singers)
    if extra_singer.strip():
        singers_list.extend([s.strip() for s in extra_singer.split(",") if s.strip()])
    # Loại bỏ trùng lặp nhưng giữ nguyên thứ tự
    singers_list = list(dict.fromkeys(singers_list))

    if not song_name.strip() or not producer.strip() or not singers_list:
        st.error("⚠️ Vui lòng nhập đầy đủ Tên bài hát, Producer và chọn ít nhất một Giọng ca!")
    else:
        new_row = {
            "Song name": song_name.strip(),
            "Producer": producer.strip(),
            "Genre": final_genre,
            "Time (s)": int(time_s),
            "Views": int(views),
            "Likes": int(likes),
            "Voicebank Used": ", ".join(singers_list),
        }

        if youtube_link.strip() or "YouTube Link" in df.columns:
            if "YouTube Link" not in df.columns:
                df["YouTube Link"] = ""
            new_row["YouTube Link"] = youtube_link.strip()

        new_df = pd.DataFrame([new_row])
        updated_df = pd.concat([df, new_df], ignore_index=True)
        updated_df.to_csv(Config.TRAIN_PATH, index=False, encoding="utf-8-sig")

        # Xóa cache để các trang khác đọc dữ liệu mới nhất
        st.cache_data.clear()
        df = updated_df
        st.success(f"✅ Đã thêm bài **{song_name.strip()}** vào `{Config.TRAIN_PATH}` thành công!")

st.divider()

# --- Xem nhanh các bản ghi mới nhất & Tùy chọn xóa dòng cuối nếu nhập nhầm ---
st.subheader(f"2. Xem nhanh dữ liệu hiện tại ({len(df)} bài hát)")
st.dataframe(
    df.iloc[::-1],
    use_container_width=True,
    height=350,
)

if not df.empty:
    with st.expander("🗑️ Hoàn tác (Xóa bản ghi cuối cùng vừa thêm)"):
        last_song = df.iloc[-1]["Song name"]
        st.warning(f"Bản ghi cuối cùng hiện tại là: **{last_song}**")
        if st.button("Xóa bản ghi cuối cùng này"):
            df = df.iloc[:-1]
            df.to_csv(Config.TRAIN_PATH, index=False, encoding="utf-8-sig")
            st.cache_data.clear()
            st.success(f"Đã xóa **{last_song}** khỏi dữ liệu!")
            st.rerun()