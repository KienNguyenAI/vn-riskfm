# Quy trình thực nghiệm · Cổ phiếu thành phần VN30 (`vn30_panel`)

Quy trình được chốt trước khi huấn luyện và chấm điểm mô hình, bám sát Mục 4 của [BAN_GIAO_VN30.md](../../BAN_GIAO_VN30.md). Không sửa đổi bất kỳ kết quả hay tệp dữ liệu Mỹ nào trong `us_panel/`.

## 1. Dữ liệu và giới hạn phạm vi

- **Rổ thử nghiệm cố định (fixed basket as of 15/11/2026):** 30 mã thành phần VN30 tại mốc 15/11/2026 lưu cục bộ trong `data/raw/vn30_stocks_ohlcv.csv` (73.855 dòng gốc). Chưa có đủ lịch sử thay đổi thành phần rổ theo ngày hiệu lực và giá các mã đã rời rổ từ HOSE, nên thử nghiệm này được công bố rõ là **thử nghiệm trên rổ cố định ngày 15/11/2026 (có thiên lệch sống sót — survivorship bias)**.
- **Lịch giao dịch chuẩn:** Lịch phiên của chỉ số VN30 (`data/raw/vn30_index.csv`, 2.960 phiên từ 05/01/2015 đến 13/11/2026). Tự động loại 10 dòng rơi vào 2 ngày không thuộc lịch HOSE.
- **Xử lý chất lượng dữ liệu:** Kiểm toán chi tiết từng mã lưu tại [results/ticker_audit.csv](results/ticker_audit.csv) và [results/data_summary.json](results/data_summary.json). Không có giá điều chỉnh thiếu hoặc không dương; 14 dòng `volume == 0` được gán `NaN` (không điền lùi/tiến giá). 3 ngày có `|log_ret| > 15%` (GVR 2018-10-03, LPB 2020-03-09, MCH 2025-04-08) đều rơi vào giai đoạn giao dịch trên UPCoM (biên độ ±15%) và không vượt 25%.
- **Mục tiêu dự báo (nhãn 5 phiên):** Độ lệch chuẩn mẫu (ddof=1) của 5 lợi suất log liên tiếp từ `t+1` đến `t+5` trên đúng lịch phiên Việt Nam, nhân căn 252. Không tự kéo giãn sang 5 phiên có giao dịch riêng của từng mã; bất kỳ cửa sổ nào có phiên thiếu/khối lượng 0 đều bị loại. Tổng 2.851 dòng bị loại do khởi động đặc trưng/nhãn thiếu → còn **71.038 cặp mã–ngày hợp lệ** trên 2.895 ngày (07/04/2015–06/11/2026).
- **Đồng bộ VIX không rò rỉ:** VIX Mỹ (`data/raw/vix.csv`) được khớp sao cho luôn thỏa mãn nghiêm ngặt `vix_date < vn_date` (chỉ dùng giá đóng cửa Mỹ đã công bố trước giờ giao dịch tại Việt Nam).

## 2. Lịch cuốn chiếu và rào chắn chống rò rỉ

- **Cửa sổ 504/63 phiên:** 504 phiên phát triển (428 phiên huấn luyện + 76 phiên xác thực) và 63 phiên kiểm tra, dịch mỗi bước 63 phiên → **37 cửa sổ đầy đủ** từ 12/04/2017 đến 11/08/2026 (**2.331 ngày kiểm tra**, **61.659 cặp mã–ngày**).
- **Loại nhãn chồng ở mọi ranh giới:**
  - Mô hình tuyến tính dùng toàn bộ cửa sổ phát triển thỏa mãn `label_end < cut`.
  - Mạng nơ-ron và cây dùng `train: label_end < val_start`, `val: label_end < cut`, chuẩn hóa hoàn toàn bằng tập `train`.
  - Bộ cổng (`Gate4`, `Gate3`, `Intercept`, `Gate3_noVIX`, `Intercept3_noVIX`) chỉ học từ các dự báo ngoài mẫu của tối đa 8 cửa sổ trước đó có `label_end < cut`. Cửa sổ 0 dùng trọng số đều.
  - Mô hình EGARCH(1,1,1) ước lượng tham số chỉ dùng chuỗi lợi suất trước `val_start` của cửa sổ 0 (`2016-12-16`); các mã chưa đủ 180 quan sát dùng tham số trung vị của nhóm hội tụ.
- **Điều chỉnh cỡ mẫu cho 30 mã:** Bỏ các ngưỡng lấy mẫu cố định 131.072 và 32.768 của bộ Mỹ; dùng **toàn bộ dòng hợp lệ** của từng cửa sổ cho cả mạng nơ-ron, cây quyết định và bộ cổng.

## 3. Danh mục mô hình và biến thể bỏ VIX

Tất cả mô hình ngẫu nhiên chạy cố định **3 seed `[0, 1, 2]`**, tính điểm từng seed rồi lấy trung bình điểm (không trung bình hóa dự báo trước khi chấm).

1. **Mốc cơ sở & Paper chính (không dùng VIX):** `Persistence`, `HAR`, `Ridge`, `Ridge_state`, `MLP-S`, `RG-ResMoE` (gọi trực tiếp hàm huấn luyện gốc của Ye & Borde với `alpha=1.0`, `hidden=16`, `base_lr=0.03`, `residual_lr=0.01`, `lb_weight=0.5`, 4 chuyên gia).
2. **Mạng & cây có VIX:** `MoE 2/5/22`, `GRU`, `ExtraTrees`, `RF`, `HistGB`, `EWMA`, `EWMA22`, `Implied` (hiệu chỉnh VIX Mỹ theo biến động từng mã trên tối đa 252 phiên gần nhất), và đối chứng bổ sung `EGARCH`, `EGARCH_Informer`.
3. **Nhóm tổ hợp có VIX:** `Equal`, `Intercept`, `Gate4` (4 chuyên gia `EWMA, ExtraTrees, GRU, Implied`, cổng 4 biến trạng thái `fast, down, stress, spread`) và `Gate3` (bỏ chuyên gia `Implied`, giữ `stress` ở cổng).
4. **Biến thể bỏ hoàn toàn VIX khỏi cả chuyên gia lẫn cổng (`_noVIX`):** `MoE_noVIX`, `GRU_noVIX`, `ExtraTrees_noVIX`, `EGARCH_Informer_noVIX`, cùng 3 tổ hợp thuần Việt Nam `Equal3_noVIX`, `Intercept3_noVIX`, `Gate3_noVIX` (3 chuyên gia `EWMA, ExtraTrees_noVIX, GRU_noVIX`, cổng 3 biến `fast, down, spread`, không dùng VIX ở bất kỳ đâu).

## 4. Quy tắc chấm điểm và kiểm định

- **5 chỉ số chính:** `IC` (Spearman theo ngày), `ICIR`, `RMSE`, `R²`, `QLIKE` (sàn `1e-4` cho độ lệch chuẩn trước khi bình phương).
- **Ngưỡng tính IC:** Chỉ tính `IC` và `ICIR` trên những ngày có **ít nhất 20 mã hợp lệ** (2.182/2.331 ngày toàn kỳ; 100% các ngày từ cửa sổ 3 trở đi, tức 08/01/2018–11/08/2026 gồm 2.142 ngày).
- **Các lát cắt báo cáo:** Toàn kỳ (`all`), giai đoạn đủ ≥ 20 mã mỗi ngày (`2018_2026`, cửa sổ 3–36), bỏ năm 2020 (`without2020`), giai đoạn `2018_2023`, và giai đoạn xác nhận gần đây `2024_2026` (không dùng để chọn mô hình).
- **Kiểm định ghép cặp:** So sánh `Gate4` với `RG-ResMoE`, `Equal`, `Intercept`, `Gate3`, `MoE 2/5/22`, `Gate3_noVIX` (và so thêm `Gate3_noVIX` với `RG-ResMoE`, `Equal3_noVIX`, `Intercept3_noVIX`) bằng sai số chuẩn Newey–West trễ 4, kiểm định hai phía, hiệu chỉnh Bonferroni.
