# Số liệu chuẩn hóa theo `(p, q)` cho báo cáo Word & Streamlit
- Mã lượt chạy (`run_id`): `run_20261217_041705Z_pq`
- Trường hợp chính: `TH2 (shared_tuned)` · Hướng 1 (`Dir1_Linear`: `VAR(2)`, `VARX(4,1)`, `LSTM p=2`, `DeepVAR p=2`, `DeepVARX (4,1)`, `DeepVARX-ImpNoise (4,1)`)
- Hướng đối chứng: `Dir2_Nonlinear` (`VAR(5)`, `VARX(3,1)`, `LSTM p=5`, `DeepVAR p=5`, `DeepVARX (3,1)`, `DeepVARX-ImpNoise (3,1)`)

## 1. Số liệu tóm tắt (Tóm tắt / Abstract / Mục 5.7 / Kết luận — TH2 Dir1_Linear)
- **Naive:** RMSE = `1,738.65`, MAE = `1,012.80`, MAPE = `1.107%`
- **VARX (4,1):** RMSE = `1,690.64`, MAE = `928.05`, Skill vs Naive = `2.76%`, R2_ret = `0.1378`, DA = `81.24%`
- **DeepVAR (p=2):** RMSE = `1,751.11`, Energy Score (4D) = `1,605.34`, Joint NLL (4D) = `31.01`, Marginal NLL = `8.77`, Coverage 90% = `84.62%`
- **DeepVARX (4,1):** RMSE = `1,595.61`, MAE = `884.83`, Skill vs Naive = `8.23%`, Skill vs VARX = `5.62%`, R2_ret = `0.2333`, DA = `81.39%`, Energy Score (4D) = `1,567.19`, Joint NLL (4D) = `32.59`, Marginal NLL = `9.50`, Coverage 90% = `70.42%`
- **DeepVARX-ImpNoise (4,1):** RMSE = `1,556.16`, MAE = `844.07`, Skill vs Naive = `10.50%`, Skill vs VARX = `7.95%`, Energy Score (4D) = `1,488.12`, Joint NLL (4D) = `32.08`, Marginal NLL = `9.17`, Coverage 90% = `73.37%`

## 2. Bảng 5.1 — Dự báo điểm trong TH2 (Dir1_Linear & Dir2_Nonlinear)
| Mô hình | Hướng | (p, q) | RMSE | MAE | R2_ret | Skill RMSE (%) | DA (%) |
|---|---|---|---:|---:|---:|---:|---:|
| Naive | Chung | - | 1,738.65 | 1,012.80 | 0.000 | 0.00 | - |
| VAR | Dir1_Linear | p=2 | 1,749.46 | 1,017.50 | -0.014 | -0.62 | 49.56 |
| LSTM | Dir1_Linear | p=2 | 1,750.90 | 1,019.57 | -0.015 | -0.70 | 48.67 |
| DeepVAR | Dir1_Linear | p=2 | 1,751.11 | 1,019.40 | -0.015 | -0.72 | 49.43 |
| VARX | Dir1_Linear | (4, 1) | 1,690.64 | 928.05 | 0.138 | 2.76 | 81.24 |
| DeepVARX | Dir1_Linear | (4, 1) | 1,595.61 | 884.83 | 0.233 | 8.23 | 81.39 |
| VAR | Dir2_Nonlinear | p=5 | 1,752.62 | 1,023.84 | -0.021 | -0.80 | 49.10 |
| LSTM | Dir2_Nonlinear | p=5 | 1,753.23 | 1,024.73 | -0.019 | -0.84 | 47.36 |
| DeepVAR | Dir2_Nonlinear | p=5 | 1,754.17 | 1,025.00 | -0.020 | -0.89 | 48.12 |
| VARX | Dir2_Nonlinear | (3, 1) | 1,691.00 | 928.08 | 0.137 | 2.74 | 81.39 |
| DeepVARX | Dir2_Nonlinear | (3, 1) | 1,595.26 | 884.00 | 0.233 | 8.25 | 81.58 |

## 3. Bảng 5.2 — Dự báo xác suất đa biến trong TH2 (Energy Score 4D & Joint NLL 4D trên 691 mốc đủ 4 tỉnh)
| Hướng | Mô hình | (p, q) | Energy Score 4D | Marginal NLL | Joint NLL 4D | Độ phủ 90% (%) |
|---|---|---|---:|---:|---:|---:|
| Dir1_Linear | DeepVAR | p=2 | 1,605.34 | 8.77 | 31.01 | 84.62 |
| Dir1_Linear | DeepVARX | (4, 1) | 1,567.19 | 9.50 | 32.59 | 70.42 |
| Dir2_Nonlinear | DeepVAR | p=5 | 1,609.14 | 8.79 | 31.01 | 84.22 |
| Dir2_Nonlinear | DeepVARX | (3, 1) | 1,566.20 | 9.45 | 32.58 | 70.87 |

## 4. Bảng 5.3, 5.4 & 5.6 — Tổng hợp TH1, TH2, TH3
| Trường hợp | Hướng | Mô hình | RMSE | MAE | R2_ret | Skill RMSE (%) | Energy Score 4D | Joint NLL 4D | Độ phủ 90% (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| TH1 | Dir1_Linear | VAR | 1,749.46 | 1,017.50 | -0.014 | -0.62 | – | – | – |
| TH1 | Dir1_Linear | VARX | 1,690.64 | 928.05 | 0.138 | 2.76 | – | – | – |
| TH1 | Dir1_Linear | LSTM | 1,749.20 | 1,018.80 | -0.012 | -0.61 | – | – | – |
| TH1 | Dir1_Linear | DeepVAR | 1,750.41 | 1,019.25 | -0.014 | -0.68 | 1,612.06 | 31.37 | 85.04 |
| TH1 | Dir1_Linear | DeepVARX | 1,585.23 | 874.15 | 0.245 | 8.82 | 1,538.70 | 32.80 | 72.05 |
| TH1 | Dir1_Linear | DeepVARX_ImpNoise | 1,555.88 | 839.50 | 0.271 | 10.51 | 1,476.23 | 32.24 | 74.58 |
| TH1 | Dir2_Nonlinear | VAR | 1,752.62 | 1,023.84 | -0.021 | -0.80 | – | – | – |
| TH1 | Dir2_Nonlinear | VARX | 1,691.00 | 928.08 | 0.137 | 2.74 | – | – | – |
| TH1 | Dir2_Nonlinear | LSTM | 1,750.52 | 1,021.66 | -0.015 | -0.68 | – | – | – |
| TH1 | Dir2_Nonlinear | DeepVAR | 1,751.42 | 1,022.38 | -0.016 | -0.73 | 1,612.77 | 31.27 | 85.07 |
| TH1 | Dir2_Nonlinear | DeepVARX | 1,584.69 | 873.38 | 0.245 | 8.86 | 1,537.72 | 32.85 | 72.22 |
| TH1 | Dir2_Nonlinear | DeepVARX_ImpNoise | 1,554.56 | 838.44 | 0.272 | 10.59 | 1,473.68 | 32.31 | 74.94 |
| TH2 | Dir1_Linear | VAR | 1,749.46 | 1,017.50 | -0.014 | -0.62 | – | – | – |
| TH2 | Dir1_Linear | VARX | 1,690.64 | 928.05 | 0.138 | 2.76 | – | – | – |
| TH2 | Dir1_Linear | LSTM | 1,750.90 | 1,019.57 | -0.015 | -0.70 | – | – | – |
| TH2 | Dir1_Linear | DeepVAR | 1,751.11 | 1,019.40 | -0.015 | -0.72 | 1,605.34 | 31.01 | 84.62 |
| TH2 | Dir1_Linear | DeepVARX | 1,595.61 | 884.83 | 0.233 | 8.23 | 1,567.19 | 32.59 | 70.42 |
| TH2 | Dir1_Linear | DeepVARX_ImpNoise | 1,556.16 | 844.07 | 0.269 | 10.50 | 1,488.12 | 32.08 | 73.37 |
| TH2 | Dir2_Nonlinear | VAR | 1,752.62 | 1,023.84 | -0.021 | -0.80 | – | – | – |
| TH2 | Dir2_Nonlinear | VARX | 1,691.00 | 928.08 | 0.137 | 2.74 | – | – | – |
| TH2 | Dir2_Nonlinear | LSTM | 1,753.23 | 1,024.73 | -0.019 | -0.84 | – | – | – |
| TH2 | Dir2_Nonlinear | DeepVAR | 1,754.17 | 1,025.00 | -0.020 | -0.89 | 1,609.14 | 31.01 | 84.22 |
| TH2 | Dir2_Nonlinear | DeepVARX | 1,595.26 | 884.00 | 0.233 | 8.25 | 1,566.20 | 32.58 | 70.87 |
| TH2 | Dir2_Nonlinear | DeepVARX_ImpNoise | 1,554.66 | 842.83 | 0.270 | 10.58 | 1,486.03 | 32.10 | 73.51 |
| TH3 | Dir1_Linear | VAR | 1,749.46 | 1,017.50 | -0.014 | -0.62 | – | – | – |
| TH3 | Dir1_Linear | VARX | 1,690.64 | 928.05 | 0.138 | 2.76 | – | – | – |
| TH3 | Dir1_Linear | LSTM | 1,739.92 | 1,014.02 | -0.003 | -0.07 | – | – | – |
| TH3 | Dir1_Linear | DeepVAR | 1,741.86 | 1,015.01 | -0.005 | -0.18 | 1,654.18 | 33.54 | 85.18 |
| TH3 | Dir1_Linear | DeepVARX | 1,573.59 | 864.61 | 0.253 | 9.49 | 1,498.87 | 32.38 | 78.77 |
| TH3 | Dir1_Linear | DeepVARX_ImpNoise | 1,556.65 | 844.91 | 0.268 | 10.47 | 1,489.30 | 32.39 | 78.29 |
| TH3 | Dir2_Nonlinear | VAR | 1,752.62 | 1,023.84 | -0.021 | -0.80 | – | – | – |
| TH3 | Dir2_Nonlinear | VARX | 1,691.00 | 928.08 | 0.137 | 2.74 | – | – | – |
| TH3 | Dir2_Nonlinear | LSTM | 1,740.14 | 1,014.48 | -0.004 | -0.09 | – | – | – |
| TH3 | Dir2_Nonlinear | DeepVAR | 1,742.54 | 1,016.05 | -0.007 | -0.22 | 1,654.59 | 33.46 | 85.04 |
| TH3 | Dir2_Nonlinear | DeepVARX | 1,571.23 | 864.90 | 0.254 | 9.63 | 1,498.46 | 32.47 | 80.48 |
| TH3 | Dir2_Nonlinear | DeepVARX_ImpNoise | 1,556.19 | 845.16 | 0.268 | 10.49 | 1,489.46 | 32.38 | 78.29 |

## 5. Bảng 5.5 — Kiểm định Diebold-Mariano (960 mốc, MSE, Newey-West lag=6, HLN, Holm 3 cặp)
| Hướng | Cặp so sánh | DM-HLN | p gốc | p_Holm | Kết luận |
|---|---|---:|---:|---:|---|
| Dir1_Linear | DeepVARX vs VARX | -2.406 | 0.0163252 | 0.0326504 | DeepVARX |
| Dir1_Linear | DeepVARX vs DeepVAR | -1.987 | 0.0471784 | 0.0471784 | DeepVARX |
| Dir1_Linear | DeepVARX_ImpNoise vs DeepVARX | -4.966 | 8.07282e-07 | 2.42184e-06 | DeepVARX_ImpNoise |
| Dir2_Nonlinear | DeepVARX vs VARX | -2.454 | 0.0142896 | 0.0285792 | DeepVARX |
| Dir2_Nonlinear | DeepVARX vs DeepVAR | -2.028 | 0.0428716 | 0.0428716 | DeepVARX |
| Dir2_Nonlinear | DeepVARX_ImpNoise vs DeepVARX | -4.990 | 7.16541e-07 | 2.14962e-06 | DeepVARX_ImpNoise |

## 6. Mục 5.5.2 — Độ nhạy DM, theo seed, MASE & tỷ trọng giai đoạn 2024–2025 (TH2 Dir1_Linear)
- **960 mốc MAE (p_Holm):** DeepVARX vs VARX: DM=-2.992, p_raw=0.00284534, p_Holm=0.00356319; DeepVARX vs DeepVAR: DM=-3.133, p_raw=0.00178159, p_Holm=0.00356319; DeepVARX_ImpNoise vs DeepVARX: DM=-7.653, p_raw=4.76433e-14, p_Holm=1.4293e-13
- **691 mốc đủ 4 tỉnh MSE (p_Holm):** DeepVARX vs VARX: DM=-1.987, p_raw=0.0472646, p_Holm=0.0945292; DeepVARX vs DeepVAR: DM=-0.832, p_raw=0.405477, p_Holm=0.405477; DeepVARX_ImpNoise vs DeepVARX: DM=-4.461, p_raw=9.52469e-06, p_Holm=2.85741e-05
- **691 mốc đủ 4 tỉnh MAE (p_Holm):** DeepVARX vs VARX: DM=-2.604, p_raw=0.00942135, p_Holm=0.0188427; DeepVARX vs DeepVAR: DM=-1.314, p_raw=0.189241, p_Holm=0.189241; DeepVARX_ImpNoise vs DeepVARX: DM=-7.203, p_raw=1.54242e-12, p_Holm=4.62727e-12
- **DM từng seed DeepVARX vs VARX (MSE, 960 mốc):** seed 42: DM=-2.467, p_raw=0.0137893, p_Holm=0.0457692; seed 102: DM=-1.606, p_raw=0.108639, p_Holm=0.108639; seed 202: DM=-2.326, p_raw=0.0202184, p_Holm=0.0457692; seed 302: DM=-2.534, p_raw=0.0114423, p_Holm=0.0457692; seed 402: DM=-2.827, p_raw=0.00479279, p_Holm=0.0239639
- **MASE (chuẩn hóa MAE Naive trên Train):** Naive = `3.217`, VARX = `2.948`, DeepVARX = `2.811`
- **Đóng góp 2024–2025 vào tổng chênh lệch MSE (VARX − DeepVARX):** `92.89%`
- **Tỷ trọng tổng sai số bình phương của Naive:** năm 2024 = `57.61%`, 2024–2025 = `85.14%`

## 7. Bảng 5.7 — Mức giảm RMSE so với Naive theo năm (TH2 Dir1_Linear)
| Năm | Cặp hợp lệ | VARX (%) | DeepVARX (%) | VARX RMSE | DeepVARX RMSE |
|---:|---:|---:|---:|---:|---:|
| 2022 | 319 | 55.74 | 54.02 | 187.95 | 195.27 |
| 2023 | 972 | 28.27 | 28.30 | 612.60 | 612.40 |
| 2024 | 962 | -2.72 | 2.03 | 2,606.20 | 2,485.75 |
| 2025 | 759 | 2.43 | 10.75 | 1,926.58 | 1,762.33 |
| 2026 | 544 | 27.50 | 32.78 | 895.83 | 830.61 |

## 8. Bảng 5.8 — So sánh RMSE theo tỉnh (TH2 Dir1_Linear)
| Tỉnh | Số mốc hợp lệ | VARX (VNĐ/kg) | DeepVARX (VNĐ/kg) | Chênh lệch (VNĐ/kg) |
|---|---:|---:|---:|---:|
| Đắk Lắk | 950 | 1,647.30 | 1,546.45 | 100.85 |
| Lâm Đồng | 955 | 1,687.38 | 1,591.99 | 95.40 |
| Gia Lai | 931 | 1,660.09 | 1,561.58 | 98.50 |
| Đắk Nông | 720 | 1,787.77 | 1,704.12 | 83.66 |

### Độ bao phủ biên 90% chi tiết (DeepVARX TH2 Dir1_Linear)
- Toàn bộ Test (3.556 cặp): `70.42%` (2504/3556)
- Năm 2024 (cả 4 tỉnh): `48.54%` (467/962)
- Đắk Lắk (toàn Test): `70.95%` (674/950)
- Đắk Lắk (năm 2024): `48.95%` (117/239)

## 9. Bảng 5.9 — Kiểm định Ljung-Box đến độ trễ 10 và hệ số tự tương quan phần dư ACF (TH2 Dir1_Linear)
| Tỉnh | Số mốc | Mô hình | ACF(1) | ACF(2) | max \|ACF(1..10)\| | Q(10) | p-value |
|---|---:|---|---:|---:|---:|---:|---:|
| Đắk Lắk | 950 | VAR | +0.2406 | +0.0746 | 0.2406 | 70.12 | 4.2009e-11 |
| Đắk Lắk | 950 | VARX | -0.1540 | -0.0596 | 0.1540 | 51.16 | 1.6349e-07 |
| Đắk Lắk | 950 | DeepVARX | -0.0603 | -0.0346 | 0.0887 | 26.10 | 3.6102e-03 |
| Lâm Đồng | 955 | VAR | +0.2404 | +0.0600 | 0.2404 | 71.43 | 2.3484e-11 |
| Lâm Đồng | 955 | VARX | -0.1666 | -0.0551 | 0.1666 | 53.68 | 5.5770e-08 |
| Lâm Đồng | 955 | DeepVARX | -0.0716 | -0.0298 | 0.0977 | 27.05 | 2.5532e-03 |
| Gia Lai | 931 | VAR | +0.2220 | +0.0006 | 0.2220 | 58.95 | 5.7341e-09 |
| Gia Lai | 931 | VARX | -0.1655 | -0.0897 | 0.1655 | 67.61 | 1.2812e-10 |
| Gia Lai | 931 | DeepVARX | -0.0781 | -0.0737 | 0.1134 | 39.90 | 1.7660e-05 |
| Đắk Nông | 720 | VAR | +0.2909 | +0.0595 | 0.2909 | 70.61 | 3.3794e-11 |
| Đắk Nông | 720 | VARX | -0.1478 | -0.0688 | 0.1478 | 41.31 | 9.9552e-06 |
| Đắk Nông | 720 | DeepVARX | -0.0624 | -0.0387 | 0.0958 | 22.28 | 1.3722e-02 |

## 9b. Kiểm định Diebold-Mariano so với Naive (TH2 Dir1_Linear)
| Mẫu | Hàm mất mát | Mô hình | DM-HLN | p gốc | p_Holm (6 mô hình) | Kết luận |
|---|---|---|---:|---:|---:|---|
| 960 mốc | MSE | VAR vs Naive | +1.240 | 2.1529e-01 | 4.3057e-01 | Naive |
| 960 mốc | MSE | VARX vs Naive | -0.638 | 5.2385e-01 | 5.2385e-01 | VARX |
| 960 mốc | MSE | LSTM vs Naive | +1.719 | 8.6017e-02 | 3.4399e-01 | Naive |
| 960 mốc | MSE | DeepVAR vs Naive | +1.719 | 8.5996e-02 | 3.4399e-01 | Naive |
| 960 mốc | MSE | DeepVARX vs Naive | -1.938 | 5.2868e-02 | 2.6434e-01 | DeepVARX |
| 960 mốc | MSE | DeepVARX_ImpNoise vs Naive | -2.563 | 1.0518e-02 | 6.3109e-02 | DeepVARX_ImpNoise |
| 960 mốc | MAE | VAR vs Naive | +1.126 | 2.6053e-01 | 2.6053e-01 | Naive |
| 960 mốc | MAE | VARX vs Naive | -1.958 | 5.0522e-02 | 1.4076e-01 | VARX |
| 960 mốc | MAE | LSTM vs Naive | +2.109 | 3.5190e-02 | 1.4076e-01 | Naive |
| 960 mốc | MAE | DeepVAR vs Naive | +2.018 | 4.3901e-02 | 1.4076e-01 | Naive |
| 960 mốc | MAE | DeepVARX vs Naive | -3.043 | 2.4091e-03 | 1.2045e-02 | DeepVARX |
| 960 mốc | MAE | DeepVARX_ImpNoise vs Naive | -4.255 | 2.2936e-05 | 1.3762e-04 | DeepVARX_ImpNoise |
| 691 mốc đủ 4 tỉnh | MSE | VAR vs Naive | +0.880 | 3.7896e-01 | 1.0000e+00 | Naive |
| 691 mốc đủ 4 tỉnh | MSE | VARX vs Naive | +0.149 | 8.8122e-01 | 1.0000e+00 | Naive |
| 691 mốc đủ 4 tỉnh | MSE | LSTM vs Naive | +1.518 | 1.2955e-01 | 7.7727e-01 | Naive |
| 691 mốc đủ 4 tỉnh | MSE | DeepVAR vs Naive | +1.441 | 1.4999e-01 | 7.7727e-01 | Naive |
| 691 mốc đủ 4 tỉnh | MSE | DeepVARX vs Naive | -0.759 | 4.4785e-01 | 1.0000e+00 | DeepVARX |
| 691 mốc đủ 4 tỉnh | MSE | DeepVARX_ImpNoise vs Naive | -1.273 | 2.0354e-01 | 8.1418e-01 | DeepVARX_ImpNoise |
| 691 mốc đủ 4 tỉnh | MAE | VAR vs Naive | +0.775 | 4.3858e-01 | 8.7715e-01 | Naive |
| 691 mốc đủ 4 tỉnh | MAE | VARX vs Naive | -0.370 | 7.1172e-01 | 8.7715e-01 | VARX |
| 691 mốc đủ 4 tỉnh | MAE | LSTM vs Naive | +1.985 | 4.7530e-02 | 2.3765e-01 | Naive |
| 691 mốc đủ 4 tỉnh | MAE | DeepVAR vs Naive | +1.900 | 5.7857e-02 | 2.3765e-01 | Naive |
| 691 mốc đủ 4 tỉnh | MAE | DeepVARX vs Naive | -1.224 | 2.2135e-01 | 6.6406e-01 | DeepVARX |
| 691 mốc đủ 4 tỉnh | MAE | DeepVARX_ImpNoise vs Naive | -2.206 | 2.7684e-02 | 1.6611e-01 | DeepVARX_ImpNoise |

## 9c. Chẩn đoán chuyển pha tương quan London – Đắk Lắk (kiểm chứng rò rỉ & chênh Train/Test)
| Giai đoạn | Số mốc quan sát | corr(r_t, london_t) | corr(r_t, london_{t-1}) | corr(r_t, london_{t-2}) | Độ lệch chuẩn r_t |
|---|---:|---:|---:|---:|---:|
| Train (<= 2022-09-06) | 1880 | +0.0298 | +0.8824 | -0.0101 | 0.01122 |
| RO-CV (2018-11-07..2022-09-06) | 958 | +0.0204 | +0.8714 | -0.0377 | 0.01051 |
| Test (> 2022-09-06) | 950 | -0.0267 | +0.5599 | +0.2998 | 0.01675 |
| Test 2022-2023 | 330 | -0.1295 | +0.7307 | -0.0637 | 0.01334 |
| Test 2024 | 239 | +0.0379 | +0.4156 | +0.5699 | 0.02140 |
| Test 2025-2026 | 381 | -0.0460 | +0.6098 | +0.2209 | 0.01601 |

## 10. Phụ lục A — Bảng A.1: RMSE theo tỉnh qua TH1–TH3 (Dir1_Linear)
| Trường hợp | Mô hình | Đắk Lắk | Lâm Đồng | Gia Lai | Đắk Nông |
|---|---|---:|---:|---:|---:|
| TH1-TH3 | Naive | 1,712.15 | 1,735.02 | 1,732.95 | 1,784.90 |
| TH1-TH3 | VAR | 1,725.12 | 1,745.11 | 1,741.12 | 1,797.24 |
| TH1-TH3 | VARX | 1,647.30 | 1,687.38 | 1,660.09 | 1,787.77 |
| TH1 | LSTM | 1,722.10 | 1,744.53 | 1,742.91 | 1,798.31 |
| TH1 | DeepVAR | 1,723.94 | 1,750.21 | 1,742.41 | 1,795.11 |
| TH1 | DeepVARX | 1,535.76 | 1,576.32 | 1,560.20 | 1,689.91 |
| TH1 | DeepVARX_ImpNoise | 1,512.39 | 1,560.09 | 1,524.91 | 1,644.00 |
| TH2 | LSTM | 1,724.65 | 1,747.91 | 1,742.70 | 1,799.12 |
| TH2 | DeepVAR | 1,726.06 | 1,748.18 | 1,742.22 | 1,798.64 |
| TH2 | DeepVARX | 1,546.45 | 1,591.99 | 1,561.58 | 1,704.12 |
| TH2 | DeepVARX_ImpNoise | 1,515.44 | 1,566.08 | 1,518.03 | 1,642.29 |
| TH3 | LSTM | 1,712.85 | 1,736.13 | 1,734.31 | 1,786.97 |
| TH3 | DeepVAR | 1,715.25 | 1,737.84 | 1,736.55 | 1,788.25 |
| TH3 | DeepVARX | 1,522.93 | 1,568.11 | 1,549.73 | 1,674.02 |
| TH3 | DeepVARX_ImpNoise | 1,515.19 | 1,565.68 | 1,518.15 | 1,645.28 |

## 11. Phụ lục A — Bảng A.2: DeepVARX qua 5 seed (TH2 Dir1_Linear)
| Seed | RMSE (VNĐ/kg) | MAE (VNĐ/kg) |
|---:|---:|---:|
| 42 | 1,589.48 | 880.95 |
| 102 | 1,628.46 | 916.76 |
| 202 | 1,590.79 | 873.41 |
| 302 | 1,594.17 | 888.36 |
| 402 | 1,583.68 | 873.30 |
| Trung bình ± độ lệch chuẩn mẫu | 1,597.31 ± 17.82 | 886.56 ± 18.00 |

## 12. Phụ lục B — Bảng B.1: MAPE, R2_ret và DA (TH2 Dir1_Linear)
| Mô hình | MAPE (%) | R2_ret | DA khi giá đổi (%) | DA ba lớp (%) |
|---|---:|---:|---:|---:|
| Naive | 1.107 | -0.0029 | 0.00 | 7.96 |
| VAR | 1.112 | -0.0136 | 49.56 | 45.61 |
| VARX | 0.926 | 0.1378 | 81.24 | 74.78 |
| LSTM | 1.114 | -0.0146 | 48.67 | 44.80 |
| DeepVAR | 1.113 | -0.0149 | 49.43 | 45.50 |
| DeepVARX | 0.889 | 0.2333 | 81.39 | 74.92 |
