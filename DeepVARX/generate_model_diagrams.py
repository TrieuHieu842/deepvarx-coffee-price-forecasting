# -*- coding: utf-8 -*-
"""
Sinh 3 sơ đồ kiến trúc mô hình học sâu (LSTM, DeepVAR, DeepVARX / DeepVARX_ImpNoise)
đạt chuẩn trình bày học thuật & in ấn đen trắng:
- Thống nhất danh pháp: Hình 1, Hình 2, Hình 3 (Figure 1, Figure 2, Figure 3).
- Tính độc lập (Self-explanatory): Chú giải ký hiệu, số chiều tensor và hàm mất mát đầy đủ.
- Thang màu xám (Grayscale) + Họa tiết (hatch: ///, ..., xxx) phân biệt khối khi in đen trắng.
- Độ phân giải cao 300 DPI (PNG).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

STYLES = {
    "input":     dict(facecolor="#F7F7F7", edgecolor="#222222", linewidth=1.3, linestyle="-",  hatch=None),
    "exog":      dict(facecolor="#EEEEEE", edgecolor="#222222", linewidth=1.3, linestyle="-",  hatch="///"),
    "core":      dict(facecolor="#DCDCDC", edgecolor="#111111", linewidth=1.6, linestyle="-",  hatch=None),
    "mean_head": dict(facecolor="#FFFFFF", edgecolor="#111111", linewidth=1.4, linestyle="-",  hatch=None),
    "cov_head":  dict(facecolor="#EAEAEA", edgecolor="#111111", linewidth=1.4, linestyle="-",  hatch="..."),
    "loss":      dict(facecolor="#F2F2F2", edgecolor="#111111", linewidth=1.35, linestyle="--", hatch=None),
    "impnoise":  dict(facecolor="#E2E2E2", edgecolor="#111111", linewidth=1.45, linestyle="-.", hatch="xxx"),
    "output":    dict(facecolor="#D0D0D0", edgecolor="#000000", linewidth=1.6, linestyle="-",  hatch=None),
}


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    style_key: str = "input",
    title_size: float = 8.7,
    sub_size: float = 7.6,
    zorder: int = 3,
):
    """Vẽ khối bo góc đơn sắc / họa tiết với phần nhãn nền trắng rõ ràng khi có hatch."""
    st = dict(STYLES[style_key])
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=st["facecolor"],
        edgecolor=st["edgecolor"],
        linewidth=st["linewidth"],
        linestyle=st["linestyle"],
        hatch=st["hatch"],
        zorder=zorder,
    )
    ax.add_patch(box)

    cx, cy = x + w / 2.0, y + h / 2.0
    if st["hatch"] is not None:
        # Khối trong suốt nhẹ đặt trên hatch để chữ luôn sắc nét khi in trắng đen
        inner = FancyBboxPatch(
            (x + 0.14, y + 0.14), w - 0.28, h - 0.28,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor="white",
            edgecolor="none",
            alpha=0.92,
            zorder=zorder + 1,
        )
        ax.add_patch(inner)

    if subtitle:
        ax.text(
            cx, y + h * 0.72, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color="#111111", zorder=zorder + 2,
        )
        ax.text(
            cx, y + h * 0.34, subtitle,
            ha="center", va="center", fontsize=sub_size, linespacing=1.35,
            color="#222222", zorder=zorder + 2,
        )
    else:
        ax.text(
            cx, cy, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color="#111111", zorder=zorder + 2,
        )


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "",
    linestyle: str = "-",
    label_offset: tuple[float, float] = (0.0, 0.0),
    rad: float = 0.0,
    zorder: int = 5,
):
    """Vẽ mũi tên kết nối kèm nhãn có nền trắng chống đè nét."""
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        linewidth=1.3,
        linestyle=linestyle,
        color="#1A1A1A",
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        mx = (p1[0] + p2[0]) / 2.0 + label_offset[0]
        my = (p1[1] + p2[1]) / 2.0 + label_offset[1]
        ax.text(
            mx, my, label,
            ha="center", va="center", fontsize=7.5, color="#111111",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6),
            zorder=zorder + 1,
        )


def add_legend(ax, items: list[tuple[str, str]], y: float = -0.01):
    """Bảng chú giải ký hiệu & họa tiết đặt dưới đáy hình."""
    handles = [
        Patch(
            facecolor=STYLES[key]["facecolor"],
            edgecolor=STYLES[key]["edgecolor"],
            linewidth=STYLES[key]["linewidth"],
            linestyle=STYLES[key]["linestyle"],
            hatch=STYLES[key]["hatch"],
            label=label,
        )
        for label, key in items
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=len(items),
        frameon=True,
        facecolor="white",
        edgecolor="#888888",
        fontsize=7.6,
        handlelength=2.2,
        columnspacing=1.0,
    )


def save_figure(fig, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return png_path


# ==============================================================================
# HÌNH 1: KIẾN TRÚC LSTM TIÊU CHUẨN
# ==============================================================================
def plot_fig1_lstm(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(
        6.60, 5.05,
        "Kiến trúc mô hình học sâu LSTM (Dự báo điểm đa tỉnh · Thuần nội sinh Y)",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111111",
    )

    draw_box(
        ax, 0.30, 2.70, 2.65, 1.45,
        "Chuỗi đầu vào nội sinh (Y)",
        r"$\mathbf{r}_{t-L:t-1} \in \mathbb{R}^{L \times K}$" + "\n(L = 20, K = 4 tỉnh · Z-score)",
        style_key="input",
    )
    draw_box(
        ax, 3.65, 2.70, 2.35, 1.45,
        "LSTM 1 tầng",
        "H = 16, Dropout = 0.0\n" + r"$\mathbf{h}_{t-1} \in \mathbb{R}^{16}$",
        style_key="core",
    )
    draw_box(
        ax, 6.70, 2.70, 2.45, 1.45,
        "Lớp tuyến tính (Head)",
        r"$\widehat{\mathbf{r}}_t = W\mathbf{h}_{t-1} + \mathbf{b}$" + "\nLinear(16 → 4)",
        style_key="mean_head",
    )
    draw_box(
        ax, 9.85, 2.70, 3.00, 1.45,
        "Dự báo điểm & Tổng hợp",
        r"$\widehat{P}_{t,k} = P_{t-1,k}(1 + \widehat{r}_{t,k})$" + "\nTrung bình 5 seeds (42..402)",
        style_key="output",
    )

    draw_box(
        ax, 3.85, 0.85, 5.10, 1.05,
        "Hàm mục tiêu huấn luyện: Masked MSE",
        r"$\mathcal{L}_{\mathrm{MSE}} = \frac{1}{\sum m_{t,k}}\sum m_{t,k}(\widehat{r}_{t,k} - r_{t,k})^2$"
        + "  (chỉ tính ô quan sát thật)",
        style_key="loss",
    )

    draw_arrow(ax, (2.97, 3.42), (3.63, 3.42), label="L = 20", label_offset=(0, 0.25))
    draw_arrow(ax, (6.02, 3.42), (6.68, 3.42), label=r"$\mathbf{h}_{t-1}$", label_offset=(0, 0.25))
    draw_arrow(ax, (9.17, 3.42), (9.83, 3.42), label=r"$\widehat{\mathbf{r}}_t$", label_offset=(0, 0.25))

    draw_arrow(ax, (7.75, 2.68), (6.95, 1.92), label="Đánh giá sai số", linestyle="--", label_offset=(0.75, 0.02))
    draw_arrow(ax, (5.55, 1.92), (4.85, 2.68), label="Lan truyền ngược (AdamW)", linestyle="--", label_offset=(-1.05, 0.02))

    add_legend(
        ax,
        [
            ("Đầu vào (Y)", "input"),
            ("Khối hồi quy LSTM", "core"),
            ("Lớp tuyến tính dự báo điểm", "mean_head"),
            ("Hàm mất mát (Train)", "loss"),
            ("Đầu ra dự báo", "output"),
        ],
        y=0.01,
    )
    return save_figure(fig, out_dir, "Hinh_1_Kien_truc_LSTM")


# ==============================================================================
# HÌNH 2: KIẾN TRÚC DEEPVAR
# ==============================================================================
def plot_fig2_deepvar(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 6.6))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(
        6.80, 6.22,
        "Kiến trúc mô hình học sâu xác suất DeepVAR (GaussianVecLSTM · Tách Gradient Faithful)",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111111",
    )

    draw_box(
        ax, 0.30, 3.10, 2.45, 1.45,
        "Đầu vào nội sinh (Y)",
        r"$\mathbf{r}_{t-L:t-1} \in \mathbb{R}^{L \times 4}$" + "\n(4 tỉnh · Z-score Train)",
        style_key="input",
    )
    draw_box(
        ax, 3.30, 3.10, 2.35, 1.45,
        "LSTM + Dropout",
        "H = 32, layers = 1\n" + r"Dropout = 0.1 $\rightarrow \mathbf{h}_{t-1}$",
        style_key="core",
    )

    draw_box(
        ax, 6.35, 4.30, 2.95, 1.30,
        "Nhánh kỳ vọng (mu_head)",
        r"$\boldsymbol{\mu}_{r,t} = W_\mu\mathbf{h}_{t-1} + \mathbf{b}_\mu$" + "\nLinear(32 → 4)",
        style_key="mean_head",
    )
    draw_box(
        ax, 6.35, 2.95, 2.95, 0.95,
        "Loss 1: Masked MSE",
        r"Tối ưu $\boldsymbol{\mu}_{r,t}$ độc lập trên obs_mask",
        style_key="loss",
    )

    draw_box(
        ax, 6.35, 1.05, 3.05, 1.45,
        "Nhánh hiệp phương sai (D, W)",
        r"$\mathbf{d}_t = \mathrm{Softplus}(D_{\mathrm{head}}(\mathbf{h}_{\mathrm{cov}})) + \sigma_{\min}^2$"
        + "\n" + r"$V_t = W_{\mathrm{head}}(\mathbf{h}_{\mathrm{cov}}) \in \mathbb{R}^{4 \times r}\ (r=2)$",
        style_key="cov_head",
    )
    draw_box(
        ax, 2.75, 1.05, 2.90, 1.15,
        "Loss 2: Low-Rank Joint NLL",
        r"$\Sigma_{r,t} = V_t V_t^\top + \mathrm{diag}(\mathbf{d}_t)$" + "\nTối ưu với " + r"$\boldsymbol{\mu}_{\mathrm{det}} = \mathrm{detach}(\boldsymbol{\mu}_{r,t})$",
        style_key="loss",
    )

    draw_box(
        ax, 10.00, 2.40, 3.30, 2.35,
        "Phân phối dự báo đa biến (5-Seed)",
        r"$\mathbf{r}_t \mid \mathbf{r}_{t-L:t-1} \sim \mathcal{N}(\boldsymbol{\mu}_{r,t}, \Sigma_{r,t})$"
        + "\n" + r"$\widehat{P}_{t} = P_{t-1}\odot(1+\boldsymbol{\mu}_{r,t})$"
        + "\n" + r"$\Sigma_{P,t} = D_{t-1}\Sigma_{r,t}D_{t-1}^\top$"
        + "\nRaw Mixture (5 seeds) → PI 90%",
        style_key="output",
    )

    draw_arrow(ax, (2.77, 3.82), (3.28, 3.82))
    draw_arrow(ax, (5.67, 4.15), (6.33, 4.92), label=r"$\mathbf{h}_{t-1}$", label_offset=(-0.15, 0.25))
    draw_arrow(ax, (5.67, 3.45), (6.33, 1.95), label="detach()", linestyle="--", label_offset=(-0.35, -0.05))
    draw_arrow(ax, (7.82, 4.28), (7.82, 3.92), linestyle="--")
    draw_arrow(ax, (6.33, 1.62), (5.67, 1.62), label="NLL", linestyle="--", label_offset=(0, 0.24))
    draw_arrow(ax, (9.32, 4.95), (9.98, 4.05), label=r"$\boldsymbol{\mu}_{r,t}$", label_offset=(0.0, 0.24))
    draw_arrow(ax, (9.42, 1.85), (9.98, 3.05), label=r"$\Sigma_{r,t}$", label_offset=(0.0, -0.24))

    add_legend(
        ax,
        [
            ("Đầu vào (Y)", "input"),
            ("LSTM Core", "core"),
            ("Nhánh kỳ vọng (MSE)", "mean_head"),
            ("Nhánh hiệp phương sai (chấm bi)", "cov_head"),
            ("Hàm mất mát / detach", "loss"),
            ("Hỗn hợp Gaussian", "output"),
        ],
        y=0.01,
    )
    return save_figure(fig, out_dir, "Hinh_2_Kien_truc_DeepVAR")


# ==============================================================================
# HÌNH 3: KIẾN TRÚC DEEPVARX & BIẾN THỂ DEEPVARX_IMPNOISE
# ==============================================================================
def plot_fig3_deepvarx(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(14.0, 7.2))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        7.00, 6.82,
        "Kiến trúc mô hình DeepVARX và biến thể nhận thức nhiễu nội suy DeepVARX_ImpNoise",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111111",
    )

    draw_box(
        ax, 0.30, 4.45, 2.65, 1.35,
        "Chuỗi nội sinh (Y · 4 tỉnh)",
        r"$\mathbf{r}_{t-L:t-1} \in \mathbb{R}^{L \times 4}$" + "\nSimple Return nhân quả",
        style_key="input",
    )
    draw_box(
        ax, 0.30, 2.55, 2.65, 1.55,
        "Chuỗi ngoại sinh (X · 6 biến)",
        r"$\mathbf{x}_{t-L:t-1} \in \mathbb{R}^{L \times 6}$"
        + "\nLondon, Arabica, Brent,\nDXY, USD/VND, sin(DOY)",
        style_key="exog",
    )

    draw_box(
        ax, 3.45, 3.45, 2.45, 1.65,
        "Ghép đặc trưng + LSTM",
        r"$[\mathbf{r};\mathbf{x}] \in \mathbb{R}^{L \times 10}$"
        + "\nLSTM(10 → 32), Drop = 0.1\n" + r"$\rightarrow \mathbf{h}_{t-1} \in \mathbb{R}^{32}$",
        style_key="core",
    )

    draw_box(
        ax, 6.50, 4.65, 2.95, 1.25,
        "Nhánh kỳ vọng (mu_head)",
        r"$\boldsymbol{\mu}_{r,t} \in \mathbb{R}^4$" + "\nLinear(32 → 4)",
        style_key="mean_head",
    )
    draw_box(
        ax, 6.50, 2.90, 2.95, 1.40,
        "Nhánh hiệp phương sai (D, W)",
        r"$\mathbf{d}_t \in \mathbb{R}_+^4,\ V_t \in \mathbb{R}^{4 \times 2}$"
        + "\nNhận " + r"$\mathbf{h}_{\mathrm{cov}} = \mathrm{detach}(\mathbf{h}_{t-1})$",
        style_key="cov_head",
    )

    draw_box(
        ax, 2.90, 0.90, 3.60, 1.50,
        "Biến thể A: DeepVARX (Clean)",
        "Loại ngày nội suy (obs_mask = 1)\n"
        + "Masked MSE + Marginal Low-Rank NLL\n"
        + r"$\Sigma_{r,t} = V_t V_t^\top + \mathrm{diag}(\mathbf{d}_t)$",
        style_key="loss",
    )
    draw_box(
        ax, 6.80, 0.90, 4.55, 1.50,
        "Biến thể B: DeepVARX_ImpNoise",
        r"Giữ ngày nội suy + ước lượng $\sigma_{\mathrm{imp},t}^2$ theo gap" + "\n"
        + r"MSE trọng số nghịch đảo phương sai $w_{\mathrm{mse}} \propto (\sigma_0^2+\sigma_{\mathrm{imp}}^2)^{-1}$" + "\n"
        + r"NLL cộng nhiễu đo: $\Sigma^{\mathrm{noisy}}_{r,t} = V_t V_t^\top + \mathrm{diag}(\mathbf{d}_t + \boldsymbol{\sigma}_{\mathrm{imp},t}^2)$",
        style_key="impnoise",
    )

    draw_box(
        ax, 10.25, 3.30, 3.45, 2.25,
        "Hỗn hợp dự báo xác suất (5-Seed)",
        r"$\widehat{P}_t = P_{t-1}\odot(1+\boldsymbol{\mu}_{r,t})$"
        + "\n" + r"$\Sigma_{P,t} = D_{t-1}\Sigma_{r,t}D_{t-1}^\top$"
        + "\nĐánh giá điểm & xác suất\n(Cov 90%, Joint NLL, Energy Score)",
        style_key="output",
    )

    draw_arrow(ax, (2.97, 5.10), (3.43, 4.50))
    draw_arrow(ax, (2.97, 3.35), (3.43, 3.95))
    draw_arrow(ax, (5.92, 4.55), (6.48, 5.25), label=r"$\mathbf{h}_{t-1}$", label_offset=(-0.15, 0.25))
    draw_arrow(ax, (5.92, 3.95), (6.48, 3.55), label="detach()", linestyle="--", label_offset=(-0.12, -0.28))
    draw_arrow(ax, (9.47, 5.25), (10.23, 4.70), label=r"$\boldsymbol{\mu}_{r,t}$", label_offset=(0.0, 0.22))
    draw_arrow(ax, (9.47, 3.55), (10.23, 4.00), label=r"$(V_t, \mathbf{d}_t)$", label_offset=(0.0, -0.26))
    draw_arrow(ax, (7.10, 2.88), (4.85, 2.42), linestyle="--")
    draw_arrow(ax, (8.35, 2.88), (9.00, 2.42), linestyle="-.")

    add_legend(
        ax,
        [
            ("Nội sinh Y", "input"),
            ("Ngoại sinh X (gạch chéo)", "exog"),
            ("LSTM Core", "core"),
            ("Hiệp phương sai (chấm bi)", "cov_head"),
            ("DeepVARX Clean", "loss"),
            ("DeepVARX_ImpNoise (chéo caro)", "impnoise"),
        ],
        y=0.01,
    )
    return save_figure(fig, out_dir, "Hinh_3_Kien_truc_DeepVARX_ImpNoise")


def main():
    out_dir = Path("data/results/figures")
    p1 = plot_fig1_lstm(out_dir)
    p2 = plot_fig2_deepvar(out_dir)
    p3 = plot_fig3_deepvarx(out_dir)
    for p in (p1, p2, p3):
        print(f"Generated: {p.resolve()}")


if __name__ == "__main__":
    main()
