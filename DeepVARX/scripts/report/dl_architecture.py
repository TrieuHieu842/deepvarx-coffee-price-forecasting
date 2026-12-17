from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from modules.project_paths import REPORT_FIGURES_DIR

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def draw_box(ax, x, y, w, h, title, subtitle="", fill="#F8F9FA", edge="#222222", lw=1.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.10",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    cx, cy = x + w / 2, y + h / 2
    if subtitle:
        ax.text(cx, cy + h * 0.22, title, ha="center", va="center",
                fontsize=8.1, fontweight="bold", color="#111111", zorder=4)
        ax.text(cx, cy - h * 0.16, subtitle, ha="center", va="center",
                fontsize=7.4, color="#222222", linespacing=1.28, zorder=4)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=8.1, fontweight="bold", color="#111111", zorder=4)


def draw_arrow(ax, start, end):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color="#222222",
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(arrow)


def draw_ortho_arrow(ax, x0, y0, x_mid, x1, y1):
    """Vẽ đường nối gấp khúc vuông góc từ (x0, y0) -> (x_mid, y0) -> (x_mid, y1) -> (x1, y1)."""
    ax.plot([x0, x_mid, x_mid], [y0, y0, y1], color="#222222", linewidth=1.0, zorder=2)
    draw_arrow(ax, (x_mid, y1), (x1, y1))


def build_lstm_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(9.5, 1.75), dpi=300)
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 1.85)
    ax.axis("off")

    w, h, y = 2.75, 1.32, 0.26
    blocks = [
        (0.15,  "Tiền xử lý nội sinh", "Đồng bộ thời gian,\nforward-fill, Z-score",     "#F5F7FA", 1.0),
        (3.45,  "Đầu vào chuỗi",       "Bậc trễ nội sinh ($p=2$)\n$X_t \\in \\mathbb{R}^{2\\times 4}$", "#FFFFFF", 1.0),
        (6.75,  "Mạng LSTM",           "1 lớp LSTM ($H=32$)\n& lớp tuyến tính (MSE)",   "#EEF2F6", 1.15),
        (10.05, "Dự báo lợi suất",     "Lợi suất điểm 4 tỉnh\n$\\hat{r}_t$",             "#FFFFFF", 1.0),
        (13.35, "Quy đổi về giá",      "Quy đổi sang VNĐ/kg\nbằng giá neo $P_{t-1}$",    "#F5F7FA", 1.0),
    ]
    for x, title, sub, fill, lw in blocks:
        draw_box(ax, x, y, w, h, title, sub, fill=fill, lw=lw)

    cy = y + h / 2
    for i in range(len(blocks) - 1):
        draw_arrow(ax, (blocks[i][0] + w + 0.03, cy), (blocks[i + 1][0] - 0.03, cy))

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def build_deepvar_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(11.2, 3.0), dpi=300)
    ax.set_xlim(0, 21.4)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    w, h = 3.0, 1.28
    y_top, y_bot, y_mid = 1.76, 0.16, 0.96

    # Tiền xử lý -> Đầu vào -> LSTM
    draw_box(ax, 0.15, y_mid, w, h, "Tiền xử lý nội sinh",
             "Đồng bộ thời gian,\nforward-fill, Z-score", fill="#F5F7FA")
    draw_box(ax, 3.65, y_mid, w, h, "Đầu vào chuỗi",
             "Bậc trễ nội sinh ($p=2$)\n$X_t \\in \\mathbb{R}^{2\\times 4}$", fill="#FFFFFF")
    draw_box(ax, 7.15, y_mid, w, h, "Mạng LSTM",
             "1 lớp LSTM ($H=32$)\nDropout = 0,1", fill="#EEF2F6", lw=1.15)

    # Tách 2 nhánh đầu ra: Trung bình & Hiệp phương sai
    draw_box(ax, 10.90, y_top, w, h, "Nhánh trung bình",
             "Ước lượng kỳ vọng $\\hat{\\mu}_t$\n(Masked MSE)", fill="#FFFFFF")
    draw_box(ax, 10.90, y_bot, w, h, "Nhánh hiệp phương sai",
             "Đường chéo $D_t$ & hạng thấp\n$W_t$ ($r=2$, NLL tách grad)", fill="#F2F4F7")

    # Dự báo phân phối -> Quy đổi giá
    draw_box(ax, 14.65, y_mid, w, h, "Dự báo phân phối",
             "Lợi suất $\\hat{r}_t$ & khoảng\ntin cậy 4 tỉnh", fill="#FFFFFF")
    draw_box(ax, 18.15, y_mid, w, h, "Quy đổi về giá",
             "Quy đổi sang VNĐ/kg\nbằng giá neo $P_{t-1}$", fill="#F5F7FA")

    cy_mid = y_mid + h / 2
    draw_arrow(ax, (0.15 + w + 0.03, cy_mid), (3.65 - 0.03, cy_mid))
    draw_arrow(ax, (3.65 + w + 0.03, cy_mid), (7.15 - 0.03, cy_mid))

    # Phân nhánh từ LSTM -> 2 đầu ra
    x_lstm_r = 7.15 + w + 0.03
    x_split = 10.52
    x_head_l = 10.90 - 0.03
    draw_ortho_arrow(ax, x_lstm_r, y_mid + h * 0.68, x_split, x_head_l, y_top + h / 2)
    draw_ortho_arrow(ax, x_lstm_r, y_mid + h * 0.32, x_split, x_head_l, y_bot + h / 2)

    # Gộp 2 nhánh -> Dự báo phân phối -> Quy đổi giá
    x_head_r = 10.90 + w + 0.03
    x_merge = 14.27
    x_dist_l = 14.65 - 0.03
    draw_ortho_arrow(ax, x_head_r, y_top + h / 2, x_merge, x_dist_l, y_mid + h * 0.68)
    draw_ortho_arrow(ax, x_head_r, y_bot + h / 2, x_merge, x_dist_l, y_mid + h * 0.32)

    draw_arrow(ax, (14.65 + w + 0.03, cy_mid), (18.15 - 0.03, cy_mid))

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def build_deepvarx_diagram(out_path: Path, imp_noise: bool = False):
    fig, ax = plt.subplots(figsize=(11.2, 3.3), dpi=300)
    ax.set_xlim(0, 21.6)
    ax.set_ylim(0, 3.5 if imp_noise else 3.2)
    ax.axis("off")

    w, h = 3.0, 1.24
    if imp_noise:
        y_top, y_bot, y_mid = 1.98, 0.22, 1.10
    else:
        y_top, y_bot, y_mid = 1.76, 0.16, 0.96

    # Nhánh đầu vào nội sinh & ngoại sinh
    draw_box(ax, 0.15, y_top, w, h, "Tiền xử lý nội sinh",
             "Đồng bộ thời gian,\nforward-fill, Z-score", fill="#F5F7FA")
    draw_box(ax, 3.65, y_top, w, h, "Đầu vào nội sinh",
             "Bậc trễ nội sinh ($p=4$)\n$X_t \\in \\mathbb{R}^{4\\times 4}$", fill="#FFFFFF")

    draw_box(ax, 0.15, y_bot, w, h, "Dữ liệu ngoại sinh",
             "Robusta, Arabica, Brent,\nDXY, USD/VND, sin(doy)", fill="#F2F4F7")
    draw_box(ax, 3.65, y_bot, w, h, "Đầu vào ngoại sinh",
             "Bậc trễ ngoại sinh ($q=1$)\n$Z_t \\in \\mathbb{R}^{4\\times 6}$ (giữ $t-1$)", fill="#FFFFFF")

    # Lõi LSTM
    draw_box(ax, 7.35, y_mid, w, h, "Mạng LSTM",
             "1 lớp LSTM ($H=32$)\nĐầu vào gộp 10 chiều", fill="#EEF2F6", lw=1.15)

    # 2 nhánh đầu ra
    if imp_noise:
        draw_box(ax, 11.10, y_top, w, h, "Nhánh trung bình",
                 "Ước lượng kỳ vọng $\\hat{\\mu}_t$\n(MSE trọng số nội suy)", fill="#FFFFFF")
        draw_box(ax, 11.10, y_bot, w, h, "Hiệp phương sai",
                 "$D_t + \\sigma^2_{\\mathrm{imp}}$ & hạng thấp $W_t$\n($r=2$, NLL tách grad)", fill="#EAECEF", lw=1.1)
    else:
        draw_box(ax, 11.10, y_top, w, h, "Nhánh trung bình",
                 "Ước lượng kỳ vọng $\\hat{\\mu}_t$\n(Masked MSE)", fill="#FFFFFF")
        draw_box(ax, 11.10, y_bot, w, h, "Nhánh hiệp phương sai",
                 "Đường chéo $D_t$ & hạng thấp\n$W_t$ ($r=2$, NLL tách grad)", fill="#F2F4F7")

    # Dự báo phân phối -> Quy đổi giá
    draw_box(ax, 14.85, y_mid, w, h, "Dự báo phân phối",
             "Lợi suất $\\hat{r}_t$ & khoảng\ntin cậy 4 tỉnh", fill="#FFFFFF")
    draw_box(ax, 18.35, y_mid, w, h, "Quy đổi về giá",
             "Quy đổi sang VNĐ/kg\nbằng giá neo $P_{t-1}$", fill="#F5F7FA")

    # Mũi tên đầu vào
    draw_arrow(ax, (0.15 + w + 0.03, y_top + h / 2), (3.65 - 0.03, y_top + h / 2))
    draw_arrow(ax, (0.15 + w + 0.03, y_bot + h / 2), (3.65 - 0.03, y_bot + h / 2))

    # Gộp đầu vào -> LSTM
    x_in_r = 3.65 + w + 0.03
    x_elbow_in = 7.00
    x_lstm_l = 7.35 - 0.03
    draw_ortho_arrow(ax, x_in_r, y_top + h / 2, x_elbow_in, x_lstm_l, y_mid + h * 0.68)
    draw_ortho_arrow(ax, x_in_r, y_bot + h / 2, x_elbow_in, x_lstm_l, y_mid + h * 0.32)

    # Phân nhánh LSTM -> 2 đầu ra
    x_lstm_r = 7.35 + w + 0.03
    x_split = 10.72
    x_head_l = 11.10 - 0.03
    draw_ortho_arrow(ax, x_lstm_r, y_mid + h * 0.68, x_split, x_head_l, y_top + h / 2)
    draw_ortho_arrow(ax, x_lstm_r, y_mid + h * 0.32, x_split, x_head_l, y_bot + h / 2)

    # Gộp 2 nhánh -> Dự báo phân phối -> Quy đổi giá
    x_head_r = 11.10 + w + 0.03
    x_merge = 14.47
    x_dist_l = 14.85 - 0.03
    draw_ortho_arrow(ax, x_head_r, y_top + h / 2, x_merge, x_dist_l, y_mid + h * 0.68)
    draw_ortho_arrow(ax, x_head_r, y_bot + h / 2, x_merge, x_dist_l, y_mid + h * 0.32)

    draw_arrow(ax, (14.85 + w + 0.03, y_mid + h / 2), (18.35 - 0.03, y_mid + h / 2))

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    out_dir = REPORT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        ("LSTM", out_dir / "So_do_khoi_LSTM.png"),
        ("DeepVAR", out_dir / "So_do_khoi_DeepVAR.png"),
        ("DeepVARX", out_dir / "So_do_khoi_DeepVARX.png"),
        ("DeepVARX_ImpNoise", out_dir / "So_do_khoi_DeepVARX_ImpNoise.png"),
    ]
    build_lstm_diagram(paths[0][1])
    build_deepvar_diagram(paths[1][1])
    build_deepvarx_diagram(paths[2][1], imp_noise=False)
    build_deepvarx_diagram(paths[3][1], imp_noise=True)
    for name, p in paths:
        print(f"Saved {name}: {p}")


if __name__ == "__main__":
    main()
