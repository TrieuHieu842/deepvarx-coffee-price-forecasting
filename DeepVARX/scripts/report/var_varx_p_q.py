import pandas as pd

from modules.models.var_model import VAR_CONFIG, select_var_order_rocv
from modules.models.varx_model import VARX_CONFIG, select_varx_order_rocv
from modules.project_paths import REPORT_TABLES_DIR


def fmt_vn(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def build_var_table(var_df: pd.DataFrame, best_p: int) -> pd.DataFrame:
    df = var_df.sort_values("rocv_rmse_mean").reset_index(drop=True)
    best_rmse = df["rocv_rmse_mean"].min()
    return pd.DataFrame({
        "Bậc trễ (p)": [f"p = {int(r.p)}" for r in df.itertuples()],
        "RMSE trung bình (VNĐ/kg)": [fmt_vn(r.rocv_rmse_mean) for r in df.itertuples()],
        "MAE trung bình (VNĐ/kg)": [fmt_vn(r.rocv_mae_mean) for r in df.itertuples()],
        "ΔRMSE so với tối ưu (VNĐ/kg)": [
            fmt_vn(r.rocv_rmse_mean - best_rmse) for r in df.itertuples()
        ],
        "Kết quả lựa chọn": [
            "Chọn" if int(r.p) == best_p else "" for r in df.itertuples()
        ],
    })


def build_varx_table(varx_df: pd.DataFrame, best_p: int, best_q: int) -> pd.DataFrame:
    df = varx_df.sort_values("rocv_rmse_mean").reset_index(drop=True)
    best_rmse = df["rocv_rmse_mean"].min()
    return pd.DataFrame({
        "Bậc trễ (p, q)": [f"p = {int(r.p)}, q = {int(r.q)}" for r in df.itertuples()],
        "RMSE trung bình (VNĐ/kg)": [fmt_vn(r.rocv_rmse_mean) for r in df.itertuples()],
        "MAE trung bình (VNĐ/kg)": [fmt_vn(r.rocv_mae_mean) for r in df.itertuples()],
        "ΔRMSE so với tối ưu (VNĐ/kg)": [
            fmt_vn(r.rocv_rmse_mean - best_rmse) for r in df.itertuples()
        ],
        "Kết quả lựa chọn": [
            "Chọn" if (int(r.p) == best_p and int(r.q) == best_q) else ""
            for r in df.itertuples()
        ],
    })


def main():
    df = pd.read_csv(VAR_CONFIG["dataset_path"])
    train = df[df["date"] <= VAR_CONFIG["train_end"]].reset_index(drop=True)

    # Tính kiểm chứng cuốn chiếu trực tiếp trong hệ thống
    best_p, var_df = select_var_order_rocv(train, VAR_CONFIG)
    best_px, best_qx, varx_df = select_varx_order_rocv(train, VARX_CONFIG)

    tbl_var = build_var_table(var_df, best_p)
    tbl_varx = build_varx_table(varx_df, best_px, best_qx)

    out_dir = REPORT_TABLES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl_var.to_csv(out_dir / "bang_rocv_var.csv", index=False, encoding="utf-8-sig")
    tbl_varx.to_csv(out_dir / "bang_rocv_varx.csv", index=False, encoding="utf-8-sig")

    print("=== Bảng 1: Kết quả kiểm chứng mô hình VAR (p = 1..5) ===")
    print(tbl_var.to_string(index=False))
    print("\n=== Bảng 2: Kết quả kiểm chứng mô hình VARX (16 tổ hợp p, q) ===")
    print(tbl_varx.to_string(index=False))


if __name__ == "__main__":
    main()
