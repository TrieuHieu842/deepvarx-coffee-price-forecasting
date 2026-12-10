"""Hồ sơ mô hình và quy tắc cấp phát dữ liệu cho 6 cấu hình chính thức trên Simple Return."""
from __future__ import annotations

ORDER = ["VAR", "VARX", "LSTM", "DeepVAR", "DeepVARX", "DeepVARX_ImpNoise"]

PROFILES = {
    "VAR": {
        "title": "VAR",
        "family": "linear",
        "latex": [
            r"\mathbf{r}_t = \mathbf{c} + \sum_{i=1}^{p} A_i \mathbf{r}_{t-i} + \boldsymbol{\varepsilon}_t,\qquad \widehat{P}_{t,k} = P_{t-1,k}(1 + \widehat{r}_{t,k})"
        ],
        "use": "Mô hình tự hồi quy tuyến tính cơ sở chỉ dùng 4 chuỗi Simple Return nội sinh nhân quả.",
        "pros": ["Đơn giản, minh bạch, lý thuyết thống kê hoàn chỉnh", "Không phụ thuộc biến ngoại sinh"],
        "cons": ["Chỉ nắm bắt quan hệ tuyến tính", "Không khai thác thông tin thị trường quốc tế và tỷ giá"],
        "impl": "Masked OLS theo từng phương trình trên lợi suất thực quan sát (obs_mask), bậc trễ p=2 chọn từ 5-Fold RO-CV trên Train.",
    },
    "VARX": {
        "title": "VARX",
        "family": "linear",
        "latex": [
            r"\mathbf{r}_t = \mathbf{c} + \sum_{i=1}^{p} A_i \mathbf{r}_{t-i} + \sum_{j=1}^{q} B_j \mathbf{x}_{t-j} + \boldsymbol{\varepsilon}_t"
        ],
        "use": "Mở rộng VAR tuyến tính bằng 6 biến ngoại sinh (trễ quá khứ past_only) trên cùng chuỗi Simple Return nhân quả.",
        "pros": ["Khai thác đồng thời giá quốc tế, dầu Brent, DXY, USD/VND và mùa vụ", "Ước lượng Masked OLS nhanh và ổn định"],
        "cons": ["Giới hạn ở hàm ánh xạ tuyến tính", "Hệ số tĩnh từ giai đoạn trước 2022 suy giảm độ chính xác khi thị trường biến động mạnh giai đoạn 2024–2025"],
        "impl": "Masked OLS trên 4 chuỗi nội sinh Y và 6 biến ngoại sinh quá khứ (past_only), cặp bậc (p=4, q=2) chọn từ 5-Fold RO-CV trên Train.",
    },
    "LSTM": {
        "title": "LSTM",
        "family": "deep",
        "latex": [
            r"\mathbf{h}_{t-1} = \operatorname{LSTM}(\mathbf{r}_{t-L:t-1}),\qquad \widehat{\mathbf{r}}_t = W\mathbf{h}_{t-1} + \mathbf{b}"
        ],
        "use": "Mạng LSTM một tầng tiêu chuẩn chỉ dùng 4 chuỗi Simple Return nội sinh nhân quả, dự báo điểm đồng thời 4 tỉnh.",
        "pros": ["Học biểu diễn phi tuyến của chuỗi lợi suất nội sinh", "Cùng giao thức RO-CV chọn số epoch cố định và tổng hợp 5 seeds"],
        "cons": ["Thuần nội sinh (không dùng 6 biến ngoại sinh X)", "Chỉ đưa ra dự báo điểm (không có phân phối xác suất)"],
        "impl": "LSTM 1 tầng (L=20, H=16, 4Y nhân quả, Z-score fit trên Full Train), tối ưu Masked MSE bằng AdamW (epochs=10, constant LR, raw 5-seed ensemble).",
    },
    "DeepVAR": {
        "title": "DeepVAR",
        "family": "deep",
        "latex": [
            r"\mathbf{r}_t \mid \mathbf{r}_{t-L:t-1} \sim \mathcal{N}(\boldsymbol{\mu}_{r,t}, \Sigma_{r,t}),\qquad \Sigma_{r,t} = V_t V_t^\top + \operatorname{diag}(\mathbf{d}_t)"
        ],
        "use": "Mô hình học sâu xác suất đa biến thuần nội sinh (4 biến Y nhân quả), kiến trúc GaussianVecLSTM tách gradient Faithful.",
        "pros": [
            "Tách gradient Faithful: nhánh kỳ vọng (mu_head) tối ưu Masked MSE, nhánh hiệp phương sai tách gradient tối ưu Low-Rank + Diagonal Joint NLL",
            "Khoảng dự báo 90% co giãn theo mức giá P_{t-1} từ hỗn hợp Gaussian 5 seeds"
        ],
        "cons": ["Thuần nội sinh (không dùng 6 biến ngoại sinh X)"],
        "impl": "GaussianVecLSTM + Faithful (L=20, H=32, layers=1, rank=2, epochs=10 từ 5-Fold RO-CV, raw equal-weight 5-seed mixture).",
    },
    "DeepVARX": {
        "title": "DeepVARX",
        "family": "deep",
        "latex": [
            r"\mathbf{r}_t \mid (\mathbf{r}_{t-L:t-1}, \mathbf{x}_{t-L:t-1}) \sim \mathcal{N}(\boldsymbol{\mu}_{r,t}, \Sigma_{r,t}),\qquad \Sigma_{P,t} = D_{t-1}\,\Sigma_{r,t}\,D_{t-1}^\top"
        ],
        "use": "Mở rộng trực tiếp DeepVAR Faithful bằng 6 biến ngoại sinh X nhân quả (cùng lõi, cùng hàm mất mát Masked MSE + Low-Rank Joint NLL).",
        "pros": [
            "Tách biệt hoàn toàn tác động của 6 biến ngoại sinh so với DeepVAR trên cùng kiến trúc Faithful",
            "Dự báo đồng thời giá kỳ vọng và hiệp phương sai có điều kiện đa biến 4 tỉnh"
        ],
        "cons": [
            "Loại bỏ hoàn toàn các ngày thiếu dữ liệu khỏi hàm mục tiêu khi huấn luyện"
        ],
        "impl": "GaussianVecLSTM + Faithful (L=20, H=32, layers=1, rank=2, 4Y + 6X nhân quả, Masked MSE + Marginalized Low-Rank NLL, epochs=10 từ 5-Fold RO-CV, raw 5-seed mixture).",
    },
    "DeepVARX_ImpNoise": {
        "title": "DeepVARX_ImpNoise",
        "family": "deep",
        "latex": [
            r"\mathbf{r}_t \mid (\mathbf{r}_{t-L:t-1}, \mathbf{x}_{t-L:t-1}) \sim \mathcal{N}\!\left(\boldsymbol{\mu}_{r,t},\, V_t V_t^\top + \operatorname{diag}(\mathbf{d}_t + \boldsymbol{\sigma}_{\text{imp},t}^2)\right)"
        ],
        "use": "Biến thể quality-aware của DeepVARX giữ lại các ngày có giá nội suy trong huấn luyện kèm phương sai sai số đo ước lượng sigma_imp^2.",
        "pros": [
            "Tận dụng toàn bộ chuỗi huấn luyện thay vì bỏ các ngày nội suy, giảm trọng số MSE theo nghịch đảo phương sai và cộng sigma_imp^2 vào đường chéo NLL",
            "Đạt sai số điểm (RMSE, MAE, R2_ret, DA) và Energy Score tốt nhất trên cả giai đoạn biến động 2024–2026"
        ],
        "cons": [
            "Phương sai sai số nội suy sigma_imp^2 được ước lượng dựa trên giả định nội suy tuyến tính trong tập huấn luyện"
        ],
        "impl": "GaussianVecLSTM + Faithful (L=20, H=32, layers=1, rank=2, 4Y + 6X nhân quả, use_imp_noise=True, epochs=10 từ 5-Fold RO-CV, raw 5-seed mixture).",
    },
}


def allocation(
    name: str,
    base: list[str],
    ext: list[str],
    endog_cols: list[str] | None = None,
    mode: str = "panel",
    **kwargs,
) -> dict:
    """Dữ liệu cấp phát: VAR, LSTM, DeepVAR chỉ dùng 4 biến nội sinh Y; VARX, DeepVARX, DeepVARX_ImpNoise dùng Y + 6 biến X."""
    if endog_cols is None and "endog_cols" in kwargs:
        endog_cols = kwargs["endog_cols"]
    other_endog = [c for c in endog_cols[1:]] if (endog_cols and len(endog_cols) > 1) else []
    exog_src = ext if ext else base
    exog_all = list(other_endog + [c for c in exog_src if c not in other_endog])
    table = {
        "VAR": ("Mô hình tuyến tính VAR (Simple Return · chỉ 4 biến nội sinh Y)", "A", list(other_endog), "wide"),
        "VARX": ("Mô hình tuyến tính VARX (Simple Return · 4 biến Y + 6 biến X)", "A", exog_all, "wide"),
        "LSTM": ("Mô hình học sâu LSTM (Simple Return · chỉ 4 biến nội sinh Y)", "C", list(other_endog), "wide"),
        "DeepVAR": ("Mô hình học sâu DeepVAR (Simple Return · chỉ 4 biến nội sinh Y)", "C", list(other_endog), "wide"),
        "DeepVARX": ("Mô hình học sâu DeepVARX (Simple Return · 4 biến Y + 6 biến X)", "C", exog_all, "wide"),
        "DeepVARX_ImpNoise": ("Mô hình học sâu DeepVARX_ImpNoise (Simple Return · 4 biến Y + 6 biến X + ImpNoise)", "C", exog_all, "wide"),
    }
    label, pkg, feats, scope = table[name]
    if mode != "wide" and name in ("VAR", "VARX"):
        scope = "local"
    elif mode != "wide":
        scope = "global"
    return {"label": label, "pkg": pkg, "feats": feats, "scope": scope}
