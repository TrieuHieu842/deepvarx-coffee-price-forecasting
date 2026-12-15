# Hướng dẫn chạy DeepVARX

Thực hiện các lệnh từ thư mục `DeepVARX/`, nơi có `Home.py` và `requirements.txt`.

## Chạy ứng dụng

Với môi trường mới, chạy đủ bốn dòng. Nếu `venv/` đã có đủ thư viện, chạy dòng kích hoạt và dòng mở ứng dụng.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run Home.py
```

## Vị trí tệp

| Vị trí | Nội dung |
| --- | --- |
| `Home.py`, `pages/`, `assets/` | Ứng dụng Streamlit, các trang và CSS. |
| `modules/` | Xử lý dữ liệu, mô hình, huấn luyện và tính chỉ số. |
| `data/` | Dữ liệu chuẩn và các gói dữ liệu, kết quả cục bộ của Streamlit. |
| `experiments/benchmarks/` | Kết quả dùng ở Trang 5–7. KB1 ở `shared/`, KB2 ở `shared_tuned/`, KB3 ở `per_model/` và đối chứng v3 ở `default/`. |
| `experiments/benchmarks/archive/` | Các lượt benchmark trước, gồm `benchmark_v3_run2/` và `shared_h32_e10/`. |
| `experiments/tuning/` | Cấu hình đã chốt và kết quả tìm siêu tham số. |
| `scripts/` | Lệnh chạy tuning, benchmark và ablation. |
| `scripts/report/` | Mã tạo hình và bảng dùng trong báo cáo. |
| `docs/`, `docs/figures/` | Bản Word hiện hành, hình báo cáo và các bản trước trong `archive/`. |

Các tệp cấu hình và manifest đã lưu từ lượt chạy trước ghi lại vị trí tại thời điểm chạy. Các đường dẫn đang được chương trình sử dụng được khai báo trong `modules/project_paths.py`.

## Chạy lại thực nghiệm

Mỗi dòng dưới đây là một lệnh riêng. Chọn lệnh tương ứng với kết quả cần tạo lại.

```powershell
python -X utf8 -m scripts.run_dl_scenarios
python -X utf8 -m scripts.run_tuning --scenario shared_tuned --resume
python -X utf8 -m scripts.run_benchmark_v3 --scenario shared_tuned
python -X utf8 -m scripts.run_ablation_impnoise
```

`run_dl_scenarios` dùng lại hồ sơ đã hoàn tất và xuất các bảng tổng hợp vào `experiments/benchmarks/`. Lệnh benchmark riêng ghi mặc định vào `experiments/benchmarks/benchmark_v3_final/`. Lệnh ablation dùng cấu hình từ `archive/benchmark_v3_run2/` và ghi bảng vào `experiments/benchmarks/`. Dùng `--output` với lệnh benchmark hoặc ablation khi cần ghi ra vị trí riêng.

## Tạo lại hình và bảng

```powershell
python -X utf8 -m scripts.report.vehinh3_3
python -X utf8 -m scripts.report.vehinh5_1
python -X utf8 -m scripts.report.trungbinhtruot
python -X utf8 -m scripts.report.var_varx_architecture
python -X utf8 -m scripts.report.dl_architecture
python -X utf8 -m scripts.report.var_varx_p_q
```

Các lệnh vẽ cập nhật PNG trong `docs/figures/`. Lệnh cuối xuất hai bảng chọn bậc trễ VAR và VARX vào `docs/tables/`.
