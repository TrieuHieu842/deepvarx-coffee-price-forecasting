import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import pandas as pd

from modules.project_paths import BENCHMARKS_DIR, PROJECT_ROOT, REPORT_FIGURES_DIR


DATA = PROJECT_ROOT / "data" / "data_daily_clean_v3.csv"
CONTRACT = BENCHMARKS_DIR / "shared_tuned" / "data_contract.json"
DEFAULT_OUTPUT = REPORT_FIGURES_DIR / "Hinh_3_3_Gia_va_kiem_chung_cuon_chieu.png"

PROVINCES = ["Đắk Lắk", "Lâm Đồng", "Gia Lai", "Đắk Nông"]
COLORS = ["#155679", "#b34c2a", "#41734b", "#6d457e"]
LINESTYLES = ["-", "--", "-.", ":"]
FIT_COLOR = "#477591"
VALIDATION_COLOR = "#cf753b"
TEST_COLOR = "#ddd9d2"


def load_timeline():
    """Đọc mốc quan sát và kiểm tra ranh giới các lượt trước khi vẽ."""
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    prices = pd.read_csv(DATA, parse_dates=["date"]).sort_values("date")
    dates = pd.DatetimeIndex(prices["date"])
    if len(dates) != contract["rows"] or not dates.is_unique:
        raise ValueError("Số mốc hoặc khóa ngày không khớp với hồ sơ benchmark.")

    cutoff = pd.Timestamp(contract["cutoff"])
    train_end = dates.get_loc(cutoff)
    test_start = dates[train_end + 1]
    targets = contract["target_cols"]
    prices = prices.set_index("date")[targets]
    if len(targets) != len(PROVINCES) or prices.isna().any().any():
        raise ValueError("Cần đủ bốn chuỗi giá đã làm sạch.")

    folds = []
    for fold in contract["folds"]:
        fit_end = dates.get_loc(pd.Timestamp(fold["fit_end"]))
        val_start = dates.get_loc(pd.Timestamp(fold["validation_start"]))
        val_end = dates.get_loc(pd.Timestamp(fold["validation_end"]))
        if not (fit_end + 1 == val_start <= val_end <= train_end):
            raise ValueError("Khối kiểm chứng phải nằm ngay sau phần huấn luyện và trong Train.")
        # Đầu khối tiếp theo làm mép phải để các thanh liền nhau trên trục ngày.
        folds.append((dates[val_start], dates[val_end + 1], val_end - val_start + 1))

    return prices, dates, train_end + 1, test_start, folds


def draw_figure(output):
    prices, dates, train_count, test_start, folds = load_timeline()
    test_count = len(dates) - train_count
    left = mdates.date2num(dates[0])
    split = mdates.date2num(test_start)
    right = mdates.date2num(dates[-1] + pd.Timedelta(days=1))

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )
    fig, (price_ax, fold_ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(10.5, 7.0),
        height_ratios=[3, 2],
        layout="constrained",
    )

    for ax in (price_ax, fold_ax):
        ax.axvspan(split, right, color=TEST_COLOR, alpha=0.5, zorder=0)
        ax.axvline(split, color="#525252", ls="--", lw=0.9, zorder=3)
        ax.set_xlim(left, right)

    for column, province, color, linestyle in zip(
        prices.columns, PROVINCES, COLORS, LINESTYLES
    ):
        price_ax.plot(
            dates,
            prices[column],
            label=province,
            color=color,
            linestyle=linestyle,
            linewidth=0.95,
        )
    price_ax.set_title("(a) Diễn biến giá thu mua cà phê Robusta", loc="left", pad=13)
    price_ax.set_ylabel("Giá (VNĐ/kg)")
    price_ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:,.0f}".replace(",", ".")))
    price_ax.grid(axis="y", color="#dddadd", linewidth=0.55)
    price_ax.legend(loc="upper left", ncols=2, frameon=False)

    def count(value):
        return f"{value:,}".replace(",", ".")

    fit_x = left
    for row, (val_start, val_right, val_count) in enumerate(folds, start=1):
        start = mdates.date2num(val_start)
        end = mdates.date2num(val_right)
        fold_ax.barh(row, start - fit_x, left=fit_x, height=0.60, color=FIT_COLOR)
        fold_ax.barh(row, end - start, left=start, height=0.60, color=VALIDATION_COLOR)
        fold_ax.text(
            (start + end) / 2, row, count(val_count), color="white",
            ha="center", va="center", fontsize=8,
        )
    fold_ax.text(
        (left + split) / 2, 0,
        f"Train: {count(train_count)} mốc ({train_count / len(dates):.0%})",
        ha="center", va="center", fontweight="bold",
    )
    fold_ax.text(
        (split + right) / 2, 0,
        f"Test: {count(test_count)} mốc ({test_count / len(dates):.0%})",
        ha="center", va="center", fontweight="bold",
    )
    fold_ax.set_yticks(
        range(1, len(folds) + 1), [f"Lượt {i}" for i in range(1, len(folds) + 1)]
    )
    fold_ax.set_ylim(len(folds) + 0.7, -0.55)
    fold_ax.set_title("(b) Phân chia dữ liệu và kiểm chứng cuốn chiếu", loc="left", pad=10)
    fold_ax.set_xlabel("Thời gian")
    fold_ax.xaxis.set_major_locator(mdates.YearLocator(2))
    fold_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fold_ax.grid(axis="x", color="#e5e1dd", linewidth=0.55)
    fold_ax.legend(
        handles=[
            Patch(color=FIT_COLOR, label="Huấn luyện trong lượt"),
            Patch(color=VALIDATION_COLOR, label="Khối đánh giá (số mốc)"),
            Patch(color=TEST_COLOR, label="Tập kiểm thử lịch sử"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=3, frameon=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Đường dẫn hình PNG.")
    args = parser.parse_args()
    draw_figure(args.output)
    print(f"Saved PNG: {args.output.resolve()}")


if __name__ == "__main__":
    main()
