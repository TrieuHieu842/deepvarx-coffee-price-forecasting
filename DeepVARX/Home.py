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
        "Hệ thống hỗ trợ tiền xử lý nhân quả, kiểm định kinh tế lượng và đánh giá thực nghiệm sáu cấu hình mô hình chính thức "
        "theo biểu diễn **Simple Return** cho bốn tỉnh Tây Nguyên trên cùng 3.556 ô lợi suất thực quan sát (1.083 ngày kiểm thử): "
        "nhóm tuyến tính (**VAR(2)**, **VARX(4,2)** với Masked OLS), mạng điểm (**LSTM** với Masked MSE), và nhóm học sâu xác suất đa biến "
        "(**DeepVAR**, **DeepVARX**, và **DeepVARX_ImpNoise** trên kiến trúc **GaussianVecLSTM + Faithful** tách gradient MSE và Low-Rank Joint NLL, "
        "khóa bậc trễ và số epoch qua 5-Fold RO-CV trên tập Train, tổng hợp hỗn hợp 5 seeds nguyên bản)."
    )

    st.subheader("Quy trình hệ thống")
    c = st.columns(7)
    cards = [
        ("1. Dữ liệu", "Kiểm tra khuyết thiếu, nội suy chống rò rỉ và lọc đa cộng tuyến."),
        ("2. Tuyến tính", "Kiểm định tính dừng ADF/KPSS, tương quan Pearson/Spearman và Granger Causality."),
        ("3. Phi tuyến", "Đánh giá đóng góp phi tuyến của các biến ngoại sinh bằng XGBoost Feature Importance."),
        ("4. Tổng hợp dữ liệu", "Chốt 4 biến nội sinh (Y) + 6 biến ngoại sinh (X) và biểu diễn Simple Return đồng nhất."),
        ("5. Mô hình", "Cấu hình khóa từ 5-Fold RO-CV và huấn luyện 6 mô hình Simple Return."),
        ("6. Báo cáo", "Đánh giá dự báo điểm, dự báo xác suất (Joint NLL, Energy Score, PI 90%) và phân tích theo năm."),
        ("7. Kiểm định DM", "Kiểm định thống kê Diebold–Mariano (HAC + HLN) so sánh các mô hình."),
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
