"""Hồ sơ học thuật (Academic Profile) và quy tắc cấp phát dữ liệu cho 5 mô hình."""
from __future__ import annotations

ORDER = ["VAR", "VARX", "LSTM", "DeepVAR", "DeepVARX"]

PROFILES = {
    "VAR": {
        "title": "VAR (Vector Autoregression)", "family": "linear",
        "latex": [r"Y_t = c + \Phi_1 Y_{t-1} + \dots + \Phi_p Y_{t-p} + \epsilon_t"],
        "use": "Mô hình cơ sở (Baseline) đánh giá động lực nội sinh của giá.",
        "pros": ["Đơn giản, dễ diễn giải", "Lý thuyết thống kê hoàn thiện"],
        "cons": ["Phân rã nhanh khi số biến tăng (Curse of Dimensionality)", "Chỉ nắm bắt quan hệ tuyến tính",
                 "Không dùng biến ngoại sinh"],
        "impl": "OLS trên chuỗi sai phân bậc d (hoặc mức gốc khi không sai phân), dự báo 1 bước rồi quy đổi về VNĐ/kg.",
    },
    "VARX": {
        "title": "VARX (VAR with Exogenous Variables)", "family": "linear",
        "latex": [r"Y_t = c + \sum_{i=1}^{p} \Phi_i Y_{t-i} + \sum_{j=0}^{q} B_j X_{t-j} + \epsilon_t"],
        "use": "Đánh giá tác động tuyến tính của biến ngoại sinh đã được Granger xác nhận.",
        "pros": ["Khai thác thông tin vĩ mô, thời tiết (X)"],
        "cons": ["Nhạy cảm với đa cộng tuyến", "Dễ overfit nếu chọn sai biến X"],
        "impl": "Dùng trễ j = 1..q (không dùng X_t) để dự báo 1 bước không cần X tương lai; bổ sung số hạng hiệu chỉnh sai số ECT nếu Johansen r > 0.",
    },
    "LSTM": {
        "title": "LSTM (Long Short-Term Memory)", "family": "deep",
        "latex": [r"f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)",
                  r"i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i),\quad o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)"],
        "use": "Cơ chế cổng (Forget, Input, Output) kiểm soát luồng thông tin theo thời gian.",
        "pros": ["Nắm bắt phụ thuộc dài hạn", "Không cần dữ liệu phải dừng hoá"],
        "cons": ["Hộp đen (Black-box), khó giải thích biến nào đóng góp nhiều nhất"],
        "impl": "Mạng hồi quy trượt theo chuỗi (Y + X), hỗ trợ dự báo đồng thời các biến nội sinh.",
    },
    "DeepVAR": {
        "title": "DeepVAR (Salinas et al., 2019; Rangapuram et al., 2021)", "family": "deep",
        "latex": [r"\Theta_t = \Psi(y_{t-1:t-p}, h_{t-1}; \Phi) = (\mu_t, \Sigma_t),\qquad \Sigma_t = D_t + V_t V_t^\top",
                  r"\mathcal{L}_{\text{NLL}}(\Phi) = -\sum_t \log p(\Delta Y_t \mid \mu_t, \Sigma_t)"],
        "use": "Kiến trúc tự hồi quy đa biến chuẩn công bố của Salinas et al. (NeurIPS 2019) và Rangapuram et al. (ICML 2021): "
               "dùng một mạng hồi quy toàn cục (Global LSTM) chia sẻ tham số trên toàn bộ K chuỗi nội sinh Y và tham số hóa phân phối chuẩn đa biến N(mu_t, Sigma_t).",
        "pros": ["Mô hình chuẩn học thuật được công bố rộng rãi, nắm bắt phi tuyến và tương quan chéo qua trạng thái ẩn chung và hiệp phương sai Low-Rank",
                 "Khử xu hướng sai phân bậc 1 kết hợp Gaussian NLL giúp ổn định trên chuỗi giá không dừng"],
        "cons": ["Thuần nội sinh (không dùng biến ngoại sinh X)",
                 "Không có cơ chế Variable Gate và Temporal Attention để định lượng đóng góp biến/bước thời gian"],
        "impl": "Global LSTM trên chuỗi sai phân nội sinh ΔY (StandardScaler chỉ fit trên Sub-train), tối ưu bằng Gaussian NLL, dự báo 1 bước từ kỳ vọng mu_t cộng Y_{t-1}.",
    },
    "DeepVARX": {
        "title": "DeepVARX (Mô hình đề xuất)", "family": "deep",
        "latex": [r"Y_t = Y_{t-1} + \Delta_\theta\!\left(Y_{t-1:t-p},\, X_{t-1:t-p}\right)",
                  r"\alpha_{t,v}=\mathrm{softmax}_v\!\left(W_a x_t + b_a\right),\qquad c=\sum_{\tau}\beta_\tau h_\tau"],
        "use": "Kiến trúc học sâu đa biến có ngoại sinh (Y và X) hướng dự báo điểm: kết hợp khung tự hồi quy đa biến toàn cục (tương đồng nhánh kỳ vọng Vec-LSTM của Salinas et al., 2019) "
               "với cơ chế Chú ý hai cấp Variable Gate + Temporal Attention (tham chiếu DA-RNN, Qin et al., IJCAI 2017) và Residual Learning.",
        "pros": ["Xử lý chuỗi giá phi dừng mạnh nhờ Residual Learning Y_{t-1} + Δ",
                 "Variable Gate (α) và Temporal Attention (β) điều chỉnh trọng số đầu vào theo thời gian"],
        "cons": ["Là kiến trúc tổng hợp (không phải một paper đơn lẻ), cần thí nghiệm đối chứng (Tầng 2) để tách đóng góp kiến trúc và biến X"],
        "impl": "LSTM đa biến nhận đồng thời (Y, X) qua cửa sổ trượt; Variable Gate (α), Temporal Attention (β) và Residual Head xuất dự báo điểm VNĐ/kg.",
    },
}


def allocation(name: str, base: list[str], ext: list[str], endog_cols: list[str] | None = None,
               mode: str = "panel", **kwargs) -> dict:
    """Dữ liệu cấp phát: tập biến (nội sinh bổ sung + ngoại sinh X) và phạm vi huấn luyện."""
    if endog_cols is None and "endog_cols" in kwargs:
        endog_cols = kwargs["endog_cols"]
    other_endog = [c for c in endog_cols[1:]] if (endog_cols and len(endog_cols) > 1) else []
    table = {
        "VAR": ("Mô hình đa biến VAR (chỉ dùng hệ biến nội sinh Y)", "A", list(other_endog), "local"),
        "VARX": ("Mô hình đa biến tuyến tính VARX (Y + X)", "A", list(other_endog + [c for c in base if c not in other_endog]), "local"),
        "LSTM": ("Mô hình học sâu LSTM (Y + X)", "C", list(other_endog + [c for c in ext if c not in other_endog]), "global"),
        "DeepVAR": ("Mô hình học sâu DeepVAR (chỉ dùng hệ biến nội sinh Y)", "C", list(other_endog), "global"),
        "DeepVARX": ("Mô hình học sâu DeepVARX (Y + X)", "C", list(other_endog + [c for c in ext if c not in other_endog]), "global"),
    }
    label, pkg, feats, scope = table[name]
    if mode == "wide":
        scope = "wide"
    return {"label": label, "pkg": pkg, "feats": feats, "scope": scope}
