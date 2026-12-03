import streamlit as st
from modules.ui import setup_page

st.set_page_config(page_title="DeepVARX · Dự báo giá cà phê", layout="wide")


def _render_home() -> None:
    setup_page("Trang chủ", icon="")

    st.title("TÌM HIỂU MÔ HÌNH DEEPVARX VÀ ỨNG DỤNG VÀO BÀI TOÁN DỰ BÁO GIÁ THU MUA CÀ PHÊ Ở VIỆT NAM")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**1. Triệu Phúc Hiếu** — MSSV: 23110217")
    with col2:
        st.markdown("**2. Bùi Quốc Hậu** — MSSV: 23110211")
    st.caption("Ngành Công nghệ thông tin (Chuyên ngành Hệ thống Thông tin) — Trường Đại học Công nghệ Kỹ thuật TP. Hồ Chí Minh")
    st.divider()

    st.subheader("Giới thiệu đề tài")
    st.markdown(
        "Hệ thống hỗ trợ tiền xử lý, kiểm định kinh tế lượng và đánh giá thực nghiệm các mô hình dự báo "
        "đa biến giá thu mua cà phê tại Việt Nam. Các biến nội sinh và ngoại sinh được kiểm định tính phù hợp "
        "trên tập huấn luyện trước khi đưa vào cùng một cấu hình đầu vào cho nhóm mô hình tuyến tính "
        "(**VAR**, **VARX**) và học sâu (**LSTM**, **DeepVAR**, **DeepVARX**) để đối chiếu công bằng."
    )

    st.subheader("Quy trình hệ thống")
    c = st.columns(7)
    cards = [
        ("1. Dữ liệu", "Kiểm tra khuyết thiếu, nội suy chống rò rỉ và lọc đa cộng tuyến."),
        ("2. Tuyến tính", "Kiểm định tính dừng ADF/KPSS, tương quan Pearson/Spearman và Granger Causality."),
        ("3. Phi tuyến", "Đánh giá đóng góp phi tuyến của các biến ngoại sinh bằng XGBoost Feature Importance."),
        ("4. Tổng hợp dữ liệu", "Lọc biến đạt kiểm định (Luồng 1 & 2) và chuẩn bị dữ liệu A/B/C."),
        ("5. Mô hình", "Cấu hình siêu tham số và huấn luyện 5 mô hình dự báo."),
        ("6. Báo cáo", "Đánh giá chỉ số sai số, đường dự báo và chẩn đoán phần dư."),
        ("7. Kiểm định DM", "Kiểm định thống kê Diebold–Mariano theo từng tỉnh cho các mô hình."),
    ]
    for col, (t, body) in zip(c, cards):
        with col:
            with st.container(border=True):
                st.markdown(f"**{t}**")
                st.caption(body)


pg = st.navigation([
    st.Page(_render_home, title="Trang chủ", default=True),
    st.Page("pages/1_Tai_du_lieu_va_Lam_sach.py", title="1 · Tải dữ liệu & Làm sạch"),
    st.Page("pages/2_Kiem_dinh_Tuyen_tinh.py", title="2 · Kiểm định tuyến tính"),
    st.Page("pages/3_Kham_pha_Phi_tuyen.py", title="3 · Khám phá phi tuyến"),
    st.Page("pages/4_Tong_hop_va_Chuan_bi_du_lieu.py", title="4 · Tổng hợp & Chuẩn bị dữ liệu"),
    st.Page("pages/5_Dac_ta_Mo_hinh_va_Huan_luyen.py", title="5 · Đặc tả mô hình & Huấn luyện"),
    st.Page("pages/6_Bao_cao_Thuc_nghiem.py", title="6 · Báo cáo thực nghiệm"),
    st.Page("pages/7_Kiem_dinh_Thong_ke_DM.py", title="7 · Kiểm định thống kê DM"),
])
pg.run()
