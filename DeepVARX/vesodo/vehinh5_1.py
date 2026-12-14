"""Hình 5.1. Giá quan sát và giá dự báo tại Đắk Lắk trong KB2 (bản sửa).

Thay đổi so với bản cũ:
1. Ngắt đường theo MỘT quy tắc duy nhất: hai mốc đánh giá hợp lệ liền kề cách nhau
   quá MAX_GAP_DAYS ngày thì không nối. Bản cũ chỉ ngắt ở dòng có is_observed = False,
   còn ngày không có dòng nào trong CSV thì bị nối thẳng, tạo đoạn thẳng "giả".
2. Thêm panel sai số (dự báo - quan sát) vì VARX và DeepVARX gần trùng nhau trên panel giá.
3. Đệm trục x để điểm đầu/cuối không bị cắt.
4. In chẩn đoán độ lệch pha để kiểm tra dự báo có chỉ bám theo giá mốc trước hay không.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARK_PATH = Path("scenario_benchmarks") / "shared_tuned"
PROVINCE = "Đắk Lắk"
START_DATE = pd.Timestamp("2024-04-01")
END_DATE = pd.Timestamp("2024-05-31")
MAX_GAP_DAYS = None  # None: nối liền mọi mốc hợp lệ (không đứt khúc); số nguyên: ngắt khi cách nhau quá số ngày đó
OUTPUT = SCRIPT_DIR / "Hinh_5_1_Gia_du_bao_KB2.png"


def find_benchmark():
    for folder in (SCRIPT_DIR, *SCRIPT_DIR.parents):
        benchmark = folder / BENCHMARK_PATH
        if benchmark.is_dir():
            return benchmark
    raise FileNotFoundError(f"Không tìm thấy thư mục {BENCHMARK_PATH}.")


def load_province(path):
    data = pd.read_csv(path, parse_dates=["date"])
    selected = (
        data.loc[
            data["province"] == PROVINCE,
            ["date", "y_true", "y_pred", "is_observed"],
        ]
        .set_index("date")
        .sort_index()
    )
    if selected.empty:
        raise ValueError(f"Không có dữ liệu của {PROVINCE}: {path}")
    if not selected.index.is_unique:
        raise ValueError(f"Phát hiện mốc ngày trùng trong tệp: {path}")
    selected["is_observed"] = selected["is_observed"].fillna(False).astype(bool)
    return selected


def report_alignment(name, full):
    """So MAE với giá cùng ngày và MAE với giá mốc trước (toàn bộ mẫu hợp lệ)."""
    s = full.loc[full["is_observed"]]
    prev_true = s["y_true"].shift(1)
    mae_same = (s["y_pred"] - s["y_true"]).abs().mean()
    mae_prev = (s["y_pred"] - prev_true).abs().mean()
    print(
        f"[{name}] MAE so với giá cùng mốc = {mae_same:,.0f}; "
        f"so với giá mốc trước = {mae_prev:,.0f}"
    )


def format_price(value, _position):
    return f"{value:,.0f}".replace(",", ".")


def main():
    benchmark = find_benchmark()
    varx_full = load_province(benchmark / "VARX" / "predictions_VARX.csv")
    deep_full = load_province(benchmark / "DeepVARX" / "predictions.csv")

    report_alignment("VARX", varx_full)
    report_alignment("DeepVARX", deep_full)

    varx = varx_full.loc[START_DATE:END_DATE]
    deep = deep_full.loc[START_DATE:END_DATE]

    pd.testing.assert_frame_equal(
        varx[["y_true", "is_observed"]],
        deep[["y_true", "is_observed"]],
    )

    valid = deep["is_observed"]
    obs_idx = deep.index[valid]
    if obs_idx.empty:
        raise ValueError("Không có mốc đánh giá hợp lệ trong khoảng đã chọn.")

    # Quy tắc ngắt đường duy nhất, dùng chung cho cả ba đường và hai đường sai số.
    if MAX_GAP_DAYS is None:
        break_idx = pd.DatetimeIndex([])
    else:
        gap_days = obs_idx.to_series().diff().dt.days
        prev_obs = obs_idx.to_series().shift()
        break_idx = pd.DatetimeIndex(prev_obs[gap_days > MAX_GAP_DAYS] + pd.Timedelta(days=1))

    def with_breaks(values):
        s = values[valid]
        if len(break_idx) == 0:
            return s
        return pd.concat([s, pd.Series(np.nan, index=break_idx)]).sort_index()

    actual = with_breaks(deep["y_true"])
    price_series = (
        (actual, "Giá quan sát", "#222222", "-", "o", 1.5, 3),
        (with_breaks(varx["y_pred"]), "VARX", "#A44F22", "--", "s", 1.1, 2),
        (with_breaks(deep["y_pred"]), "DeepVARX", "#185880", "-", "^", 1.1, 2),
    )
    error_series = (
        (with_breaks(varx["y_pred"] - varx["y_true"]), "VARX", "#A44F22", "s"),
        (with_breaks(deep["y_pred"] - deep["y_true"]), "DeepVARX", "#185880", "^"),
    )

    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "lines.antialiased": True,
        "path.simplify": False,
    }

    with plt.rc_context(style):
        fig, (ax, ax_err) = plt.subplots(
            2,
            1,
            figsize=(6.5, 5.0),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1.3]},
            layout="constrained",
        )

        for values, label, color, linestyle, marker, linewidth, zorder in price_series:
            ax.plot(
                values.index,
                values,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                marker=marker,
                markersize=3.2,
                markeredgewidth=0,
                solid_capstyle="round",
                dash_capstyle="round",
                solid_joinstyle="round",
                dash_joinstyle="round",
                zorder=zorder,
            )

        for values, label, color, marker in error_series:
            ax_err.plot(
                values.index,
                values,
                label=label,
                color=color,
                linewidth=0.9,
                marker=marker,
                markersize=2.8,
                markeredgewidth=0,
            )
        ax_err.axhline(0, color="#222222", linewidth=0.7)

        pad = pd.Timedelta(days=1)
        ax.set_xlim(START_DATE - pad, END_DATE + pad)

        ax.set_ylabel("Giá thu mua (VNĐ/kg)")
        ax_err.set_ylabel("Sai số (VNĐ/kg)")
        ax_err.set_xlabel("Ngày quan sát")

        ax_err.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
        ax_err.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
        ax_err.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))

        for axis in (ax, ax_err):
            axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
            axis.yaxis.set_major_formatter(FuncFormatter(format_price))
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#DEDEDE", linewidth=0.5)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(axis="both", length=3, width=0.7)

        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=False,
            handlelength=2.6,
            columnspacing=1.8,
        )

        fig.savefig(OUTPUT, dpi=300, facecolor="white")
        plt.close(fig)

    print(
        f"Đã lưu {OUTPUT} ({int(valid.sum())} mốc hợp lệ, "
        f"{len(break_idx)} chỗ ngắt đường, ngưỡng = {MAX_GAP_DAYS})."
    )


if __name__ == "__main__":
    main()