from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.benchmark_reports import REFERENCE_COLS, load_forecasts, select_report_run
from modules.common_metrics import dm_test_from_losses
from modules.model_specs import ORDER
from modules.ui import setup_page

PRIMARY_PAIRS = (
    ("DeepVARX", "VARX"),
    ("DeepVARX", "DeepVAR"),
    ("DeepVARX_ImpNoise", "DeepVARX"),
)
NAIVE = "Naive"
ALPHA = 0.05
LOSS_LABELS = {
    "MSE": "Sai số bình phương",
    "MAE": "Sai số tuyệt đối",
    "Joint_NLL": "Joint NLL",
    "Energy_Score": "Energy Score",
}


def model_label(model: str) -> str:
    return model.replace("_ImpNoise", "–ImpNoise")


def holm_adjust(p_values: pd.Series) -> pd.Series:
    ordered = p_values.sort_values()
    adjusted = ordered.mul(np.arange(len(ordered), 0, -1)).cummax().clip(upper=1.0)
    return adjusted.reindex(p_values.index)


def display_dm(rows: pd.DataFrame, adjusted: bool = False) -> None:
    columns = {
        "model_a": "Mô hình A", "model_b": "Mô hình B",
        "n_days": "Số mốc", "hac_lag": "Độ trễ HAC",
        "mean_loss_a": "Mất mát trung bình A",
        "mean_loss_b": "Mất mát trung bình B",
        "mean_diff_a_minus_b": "Chênh lệch mất mát A − B",
        "hln_stat": "Thống kê DM–HLN", "p_two_sided": "p-value hai phía",
    }
    if adjusted:
        columns["p_holm"] = "p-value Holm"
        columns["reject_h0_holm"] = "Bác bỏ H₀ ở mức 5%"
    if "seed" in rows.columns:
        columns = {"seed": "Seed", **columns}
    view = rows[list(columns)].copy().rename(columns=columns)
    for col in ("Mô hình A", "Mô hình B"):
        view[col] = view[col].map(model_label)
    st.dataframe(view.style.format({
        "Mất mát trung bình A": "{:,.4f}",
        "Mất mát trung bình B": "{:,.4f}",
        "Chênh lệch mất mát A − B": "{:+,.4f}",
        "Thống kê DM–HLN": "{:+.3f}",
        "p-value hai phía": "{:.4g}",
        **({"p-value Holm": "{:.4g}"} if adjusted else {}),
    }, na_rep="–"), width="stretch", hide_index=True)


def download_rows(label, rows, name, scenario, run_id):
    output = rows.assign(scenario=scenario, run_id=run_id)
    st.download_button(
        label, output.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{name}_{scenario}_{run_id}.csv", mime="text/csv",
    )


def province_comparisons(forecasts, province, loss):
    series = forecasts["VAR"].loc[
        lambda f: (f["province"] == province) & f["is_observed"],
        ["date", "y_true", "y_prev"],
    ].set_index("date")
    errors = pd.DataFrame(index=series.index)
    for model, frame in forecasts.items():
        predicted = frame.loc[frame["province"] == province].set_index("date")["y_pred"]
        errors[model] = series["y_true"] - predicted.reindex(series.index)
    errors[NAIVE] = series["y_true"] - series["y_prev"]
    losses = errors.pow(2) if loss == "MSE" else errors.abs()
    rows = [
        dm_test_from_losses(losses[a].to_numpy(), losses[b].to_numpy(), a, b, loss)
        for a, b in combinations(list(ORDER) + [NAIVE], 2)
    ]
    return errors, pd.DataFrame(rows)


def daily_squared_losses(forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    reference = forecasts["VARX"]
    valid = reference["is_observed"]
    cells = reference.loc[valid, ["date"]].copy()
    for model, frame in forecasts.items():
        cells[model] = (frame.loc[valid, "y_true"] - frame.loc[valid, "y_pred"]).pow(2)
    return cells.groupby("date").mean()


def test_pairs(losses: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        dm_test_from_losses(losses[a].to_numpy(), losses[b].to_numpy(), a, b, "MSE")
        for a, b in PRIMARY_PAIRS
    ])


def with_holm(rows: pd.DataFrame) -> pd.DataFrame:
    adjusted = holm_adjust(rows["p_two_sided"])
    return rows.assign(p_holm=adjusted, reject_h0_holm=adjusted < ALPHA)


def test_deepvarx_seeds(path, reference: pd.DataFrame, varx_loss: pd.Series) -> pd.DataFrame:
    predictions = pd.read_csv(path, parse_dates=["date"])
    rows = []
    for seed, frame in predictions.groupby("seed"):
        frame = frame.sort_values(["date", "province"], ignore_index=True)
        if not frame[REFERENCE_COLS].equals(reference[REFERENCE_COLS]) or not np.isfinite(frame["y_pred"]).all():
            raise ValueError(f"Mẫu dự báo của seed {seed} khác mẫu benchmark.")
        losses = daily_squared_losses({"VARX": reference, "DeepVARX": frame})
        stats = dm_test_from_losses(losses["DeepVARX"].to_numpy(), varx_loss.to_numpy(),
                                    "DeepVARX", "VARX", "MSE")
        rows.append({"seed": seed, **stats})
    if not rows:
        raise ValueError("Chưa có dự báo theo seed.")
    return with_holm(pd.DataFrame(rows))


setup_page("7 · Kiểm định Diebold–Mariano", icon="")
st.title("Trang 7 · Kiểm định Diebold–Mariano")
scenario, directory, manifest = select_report_run("dm")
run_id = manifest["run_id"]

try:
    dm = pd.read_csv(directory / "dm_tests.csv")
    mse_table = dm.loc[dm["loss"] == "MSE"].set_index(["model_a", "model_b"])
    if not mse_table.index.is_unique:
        raise ValueError("Có cặp mô hình bị trùng trong bảng kiểm định sai số bình phương.")
    primary = mse_table.loc[list(PRIMARY_PAIRS)].reset_index()
    if not primary["p_two_sided"].between(0, 1).all():
        raise ValueError("p-value không hợp lệ trong nhóm kiểm định chính.")
    forecasts = load_forecasts(directory)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Không đọc được kết quả kiểm định của lượt benchmark: {exc}")
    st.stop()

primary = with_holm(primary)
reference = forecasts["VARX"]
test_dates = reference["date"].nunique()
valid_by_date = reference.groupby("date")["is_observed"].sum()
full_dates = valid_by_date.index[valid_by_date == reference["province"].nunique()]
daily_losses = daily_squared_losses(forecasts)
st.caption(
    f"Test: {test_dates:,} mốc · {valid_by_date.sum():,} cặp hợp lệ · "
    f"{len(daily_losses):,} mốc có ít nhất một tỉnh hợp lệ · {len(full_dates):,} mốc đủ bốn tỉnh."
)
st.caption(
    "DM hai phía (Newey–West, HLN). A − B < 0 nghĩa là A có mất mát thấp hơn."
)

main_tab, explore_tab = st.tabs(["Kiểm định chính", "Phân tích bổ sung"])

with main_tab:
    st.subheader("So sánh sai số bình phương")
    st.caption(
        "MSE theo mốc, đơn vị (VNĐ/kg)². Holm áp dụng cho ba cặp trong bảng."
    )
    display_dm(primary, adjusted=True)
    download_rows("Tải bảng kiểm định chính", primary, "dm_primary", scenario, run_id)

with explore_tab:
    with st.expander("Kiểm tra độ nhạy trên các mốc có đủ bốn tỉnh"):
        st.caption("Holm được tính riêng cho ba cặp trên mẫu đủ bốn tỉnh.")
        complete = with_holm(test_pairs(daily_losses.loc[full_dates]))
        display_dm(complete, adjusted=True)
        download_rows("Tải kiểm định trên mẫu đủ bốn tỉnh", complete, "dm_full_provinces", scenario, run_id)

    with st.expander("Kiểm tra độ nhạy qua các lần chạy"):
        st.caption("Mỗi lần chạy DeepVARX được so với cùng dự báo VARX. Holm tính riêng cho nhóm này.")
        try:
            seed_tests = test_deepvarx_seeds(
                directory / "DeepVARX" / "predictions_by_seed.csv", reference, daily_losses["VARX"],
            )
        except (OSError, ValueError, KeyError) as exc:
            st.info(f"Chưa đọc được dự báo theo seed: {exc}")
        else:
            display_dm(seed_tests, adjusted=True)
            download_rows("Tải kết quả kiểm định theo seed", seed_tests, "dm_by_seed", scenario, run_id)

    with st.expander("Chênh lệch mất mát tích lũy theo thời gian"):
        candidates = {f"{model_label(a)} / {model_label(b)}": (a, b) for a, b in PRIMARY_PAIRS}
        pair = st.selectbox("Cặp đối chiếu", list(candidates), key="dm_cumulative_pair")
        a, b = candidates[pair]
        delta = daily_losses[a] - daily_losses[b]
        curve = pd.DataFrame({
            "date": delta.index, "loss_diff_a_minus_b": delta.to_numpy(),
            "cumulative_loss_diff": delta.cumsum().to_numpy(),
            "n_provinces": valid_by_date.reindex(delta.index).to_numpy(),
        })
        figure = px.line(
            curve, x="date", y="cumulative_loss_diff",
            labels={"date": "Mốc quan sát", "cumulative_loss_diff": "Chênh lệch tích lũy (VNĐ/kg)²",
                    "n_provinces": "Số tỉnh hợp lệ"},
            hover_data=["n_provinces"],
        )
        figure.add_hline(y=0, line_dash="dash")
        st.plotly_chart(figure, width="stretch")
        download_rows("Tải dữ liệu biểu đồ", curve.assign(model_a=a, model_b=b), "dm_cumulative", scenario, run_id)

    with st.expander("Các kiểm định tổng hợp theo hàm mất mát", expanded=True):
        loss = st.selectbox("Hàm mất mát", list(LOSS_LABELS), format_func=LOSS_LABELS.__getitem__,
                            key="report_dm_loss")
        st.caption("p-value hai phía, chưa hiệu chỉnh.")
        display_dm(dm.loc[dm["loss"] == loss])
        download_rows("Tải toàn bộ kiểm định tổng hợp", dm, "dm_all", scenario, run_id)

    with st.expander("So sánh theo tỉnh"):
        provinces = sorted(forecasts["VAR"]["province"].unique())
        left, right = st.columns(2)
        province = left.selectbox("Tỉnh", provinces)
        province_loss = right.selectbox("Hàm mất mát theo tỉnh", ["MSE", "MAE"],
                                        format_func=LOSS_LABELS.__getitem__)
        errors, tests = province_comparisons(forecasts, province, province_loss)
        scores = pd.DataFrame({
            "RMSE (VNĐ/kg)": np.sqrt(errors.pow(2).mean()),
            "MAE (VNĐ/kg)": errors.abs().mean(),
        }).rename(index=model_label)
        st.dataframe(scores.style.format("{:,.2f}"), width="stretch")
        left, right = st.columns(2)
        models = list(ORDER) + [NAIVE]
        model_a = left.selectbox("Mô hình A", models, index=models.index("DeepVARX"), format_func=model_label)
        models_b = [model for model in models if model != model_a]
        model_b = right.selectbox("Mô hình B", models_b, index=models_b.index("VARX") if "VARX" in models_b else 0,
                                  format_func=model_label)
        losses = errors.pow(2) if province_loss == "MSE" else errors.abs()
        selected = dm_test_from_losses(
            losses[model_a].to_numpy(), losses[model_b].to_numpy(), model_a, model_b, province_loss,
        )
        display_dm(pd.DataFrame([selected]))

        st.markdown("**Theo dõi giá dự báo và sai số theo mốc**")
        st.caption("Sai số = giá thực tế − giá dự báo. Đơn vị: VNĐ/kg.")
        actual = reference.loc[
            reference["province"] == province, ["date", "y_true", "y_prev"]
        ].set_index("date").loc[errors.index]
        tracking = pd.DataFrame({
            "Ngày": errors.index,
            "Giá thực tế": actual["y_true"].to_numpy(),
        })
        for label, model in (("A", model_a), ("B", model_b)):
            if model == NAIVE:
                prediction = actual["y_prev"]
            else:
                frame = forecasts[model]
                prediction = frame.loc[frame["province"] == province].set_index("date")["y_pred"].loc[errors.index]
            tracking[f"Dự báo {label} · {model_label(model)}"] = prediction.to_numpy()
            tracking[f"Sai số {label}"] = errors[model].to_numpy()
        tracking = tracking.sort_values("Ngày", ascending=False).reset_index(drop=True)
        st.dataframe(
            tracking.style.format({column: "{:,.2f}" for column in tracking.columns if column != "Ngày"}),
            column_config={"Ngày": st.column_config.DateColumn(format="DD/MM/YYYY")},
            width="stretch", hide_index=True,
        )
        download_rows(
            "Tải bảng theo dõi dự báo", tracking.assign(province=province, model_a=model_a, model_b=model_b),
            "dm_forecast_tracking", scenario, run_id,
        )

        st.caption("Ma trận p-value theo tỉnh, chưa hiệu chỉnh.")
        matrix = pd.DataFrame(np.nan, index=models, columns=models)
        for row in tests.itertuples():
            matrix.loc[row.model_a, row.model_b] = matrix.loc[row.model_b, row.model_a] = row.p_two_sided
        matrix = matrix.rename(index=model_label, columns=model_label)
        st.dataframe(matrix.style.format("{:.4g}", na_rep="–"), width="stretch")
        download_rows("Tải các phép thử theo tỉnh", tests.assign(province=province), "dm_by_province", scenario, run_id)
