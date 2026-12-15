import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from modules.project_paths import PROJECT_ROOT, REPORT_FIGURES_DIR

def main():
    df = pd.read_csv(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv", parse_dates=["date"])
    df = df.sort_values("date").set_index("date")
    df = df.loc["2013-01-01":"2021-03-25"]

    # Gom về trung bình tháng để đường vẽ mịn như hình mẫu
    df_monthly = df.resample("ME").mean()
    window = 6  # cửa sổ trượt 6 tháng (có thể đổi thành 12)

    provinces = [
        ("price_dak_lak", "(a) Đắk Lắk"),
        ("price_lam_dồng", "(b) Lâm Đồng"),
        ("price_gia_lai", "(c) Gia Lai"),
        ("price_dak_nong", "(d) Đắk Nông"),
    ]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 6.2), sharex=True, sharey=True, layout="constrained"
    )
    fmt = FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))

    for idx, (ax, (col, title)) in enumerate(zip(axes.flat, provinces)):
        series = df_monthly[col]
        rolling = series.rolling(window=window)

        ax.plot(series.index, series, color="blue", lw=1.1, label="Original")
        ax.plot(series.index, rolling.mean(), color="red", lw=1.1, label="Rolling mean")
        ax.plot(series.index, rolling.std(), color="black", lw=1.1, label="Rolling std")

        ax.set_title(title, pad=6)
        ax.set_ylim(-2000, 56000)  # chừa khoảng trống trên để legend không đè đường
        ax.yaxis.set_major_formatter(fmt)
        ax.legend(loc="upper left", frameon=True, fontsize=8.5)

        if idx % 2 == 0:
            ax.set_ylabel("Giá (VNĐ/kg)")
        if idx >= 2:
            ax.set_xlabel("Năm")
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_FIGURES_DIR / "Gia_4_Tinh_Rolling_Smooth.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
