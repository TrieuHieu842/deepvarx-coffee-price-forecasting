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
                fontsize=9.2, fontweight="bold", color="#111111", zorder=4)
        ax.text(cx, cy - h * 0.16, subtitle, ha="center", va="center",
                fontsize=8.0, color="#222222", linespacing=1.30, zorder=4)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="#111111", zorder=4)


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


def build_var_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(9.5, 1.75), dpi=300)
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 1.85)
    ax.axis("off")

    w, h, y = 2.75, 1.32, 0.26
    blocks = [
        (0.15,  "Tiền xử lý dữ liệu", "Đồng bộ thời gian,\nforward-fill & lợi suất",     "#F5F7FA", 1.0),
        (3.45,  "Đầu vào nội sinh",  "Chuỗi trễ 4 tỉnh\n$r_{t-1}, r_{t-2}$ ($p = 2$)",    "#FFFFFF", 1.0),
        (6.75,  "Mô hình VAR (OLS)", "Ước lượng OLS từng\nphương trình (có hằng số)",     "#EEF2F6", 1.15),
        (10.05, "Dự báo lợi suất",   "Lợi suất dự báo 4 tỉnh\n$\\hat{r}_t$",             "#FFFFFF", 1.0),
        (13.35, "Quy đổi về giá",    "Quy đổi sang VNĐ/kg\nbằng giá neo $P_{t-1}$",      "#F5F7FA", 1.0),
    ]

    for x, title, sub, fill, lw in blocks:
        draw_box(ax, x, y, w, h, title, sub, fill=fill, lw=lw)

    cy = y + h / 2
    for i in range(len(blocks) - 1):
        draw_arrow(ax, (blocks[i][0] + w + 0.03, cy), (blocks[i + 1][0] - 0.03, cy))

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def build_varx_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(9.5, 3.0), dpi=300)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    w, h = 2.75, 1.28
    y_top, y_bot, y_mid = 1.76, 0.16, 0.96

    # Nhánh trên: Tiền xử lý -> Đầu vào nội sinh
    draw_box(ax, 0.15, y_top, w, h, "Tiền xử lý nội sinh",
             "Đồng bộ thời gian,\nforward-fill & lợi suất", fill="#F5F7FA")
    draw_box(ax, 3.45, y_top, w, h, "Đầu vào nội sinh",
             "Chuỗi trễ 4 tỉnh\n$r_{t-1}, \\dots, r_{t-4}$ ($p = 4$)", fill="#FFFFFF")

    # Nhánh dưới: Ngoại sinh
    draw_box(ax, 0.15, y_bot, w, h, "Dữ liệu ngoại sinh",
             "Robusta, Arabica, Brent,\nDXY, USD/VND, sin(doy)", fill="#F2F4F7")
    draw_box(ax, 3.45, y_bot, w, h, "Đầu vào ngoại sinh",
             "Biến ngoại sinh quá khứ\n$x_{t-1}$ ($q = 1$)", fill="#FFFFFF")

    # Lõi -> Dự báo lợi suất -> Quy đổi giá
    draw_box(ax, 6.85, y_mid, w, h, "Mô hình VARX (OLS)",
             "Ước lượng OLS từng\nphương trình (có hằng số)", fill="#EEF2F6", lw=1.15)
    draw_box(ax, 10.15, y_mid, w, h, "Dự báo lợi suất",
             "Lợi suất dự báo 4 tỉnh\n$\\hat{r}_t$", fill="#FFFFFF")
    draw_box(ax, 13.45, y_mid, w, h, "Quy đổi về giá",
             "Quy đổi sang VNĐ/kg\nbằng giá neo $P_{t-1}$", fill="#F5F7FA")

    # Mũi tên thẳng nhánh trên & nhánh dưới
    draw_arrow(ax, (0.15 + w + 0.03, y_top + h / 2), (3.45 - 0.03, y_top + h / 2))
    draw_arrow(ax, (0.15 + w + 0.03, y_bot + h / 2), (3.45 - 0.03, y_bot + h / 2))

    # Mũi tên gấp khúc vuông góc gộp vào khối OLS
    x_right_in = 3.45 + w + 0.03
    x_elbow = 6.50
    x_left_ols = 6.85 - 0.03
    draw_ortho_arrow(ax, x_right_in, y_top + h / 2, x_elbow, x_left_ols, y_mid + h * 0.68)
    draw_ortho_arrow(ax, x_right_in, y_bot + h / 2, x_elbow, x_left_ols, y_mid + h * 0.32)

    # Mũi tên thẳng từ OLS -> Dự báo lợi suất -> Quy đổi giá
    cy_mid = y_mid + h / 2
    draw_arrow(ax, (6.85 + w + 0.03, cy_mid), (10.15 - 0.03, cy_mid))
    draw_arrow(ax, (10.15 + w + 0.03, cy_mid), (13.45 - 0.03, cy_mid))

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    out_dir = REPORT_FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    var_out = out_dir / "So_do_khoi_VAR.png"
    varx_out = out_dir / "So_do_khoi_VARX.png"
    build_var_diagram(var_out)
    build_varx_diagram(varx_out)
    print(f"Saved: {var_out}")
    print(f"Saved: {varx_out}")


if __name__ == "__main__":
    main()
