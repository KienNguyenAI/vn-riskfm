# Bàn giao nghiên cứu · 24/12/2026

**Điểm tiếp tục** — Đã hoàn thành thực nghiệm trên 1.027 cổ phiếu Mỹ. Đã kiểm tra sơ bộ dữ liệu 30 mã Việt Nam lưu tại máy. **Chưa huấn luyện Gate4 và RG-ResMoE trên từng cổ phiếu thành phần VN30 theo quy trình mới.** Việc đầu tiên là xác định mã nào thực sự thuộc rổ vào từng ngày.

[Bảng 33 cấu hình](egarch_informer_2025/us_panel/results/screen/comparison.html) · [Điểm trung bình](egarch_informer_2025/us_panel/results/screen/gate_mean.csv) · [Theo năm](egarch_informer_2025/us_panel/results/screen/gate_yearly.csv) · [Kế hoạch VN30](#vn30)

## 1. Câu hỏi nghiên cứu và quá trình đã làm

Mục tiêu là phát triển một mô hình của nhóm, có mô hình đơn giản làm mốc và có bài báo để đối chiếu trên dữ liệu gốc trước khi áp dụng tại Việt Nam. Hiện nhóm dự báo mức biến động và xếp hạng rủi ro cổ phiếu. Các kết quả dưới đây chưa đánh giá lợi nhuận so với mua và giữ.

1. **Giai đoạn chỉ số.** Đã thử HAR, EGARCH, EGARCH–Informer, MoE 2/5/22, các mạng dự báo chuỗi và các cách phối hợp chuyên gia. Bài toán là bình phương lợi suất riêng tại phiên t+1 hoặc t+5. Xem [tổng hợp cũ](TONG_HOP_NGHIEN_CUU.md), [quy trình](egarch_informer_2025/benchmark/PROTOCOL.md), [S&P 500](egarch_informer_2025/benchmark/results/sp500/scores.csv) và [chỉ số VN30](egarch_informer_2025/benchmark/results/vn30/scores.csv). Không ghép RMSE của hai bài toán vào cùng bảng.
2. **Giai đoạn cổ phiếu Mỹ.** Chọn [RG-ResMoE, Bảng 3](https://arxiv.org/pdf/2608.12251#page=5) làm paper chính. Dùng [mã và dữ liệu của tác giả tại commit 5012deb](https://github.com/JunyiYe/rg-resmoe/tree/5012deb5c6c376a85c31f55234df2ede4ac9ff3f). Mỗi ngày t, dự báo cho từng mã độ lệch chuẩn mẫu của 5 lợi suất log từ t+1 đến t+5, nhân căn 252. Đây là biến động năm hóa của cả 5 phiên.
3. **Tái lập và sàng lọc.** Chạy quy trình tiền xử lý gốc, kiểm tra nhãn từ giá điều chỉnh, chạy lại RG-ResMoE và các mốc so sánh. Sau đó khảo sát 33 cấu hình, trong đó 15 mạng có cùng ngân sách cập nhật. [EGARCH–Informer 2025](https://www.mdpi.com/2227-7390/13/19/3108) là đối chứng bổ sung đã đổi đầu ra. Bản này dùng tham số EGARCH riêng cho 623 mã và tham số trung vị cho 404 mã. Xem [quy trình 7 cấu hình đầu](egarch_informer_2025/us_panel/README.md) và [thiết kế sàng lọc](egarch_informer_2025/us_panel/SCREEN.md).

## 2. Kết quả cần giữ làm mốc

1.926.926 cặp cổ phiếu–ngày, 1.890 ngày lập dự báo từ 17/04/2018 đến 21/10/2025. Mỗi cửa sổ dùng 504 phiên phát triển và 63 phiên kiểm tra, tổng cộng 30 cửa sổ. IC và ICIR đo thứ hạng giữa các mã và độ ổn định của thứ hạng. RMSE, R² và QLIKE đo chất lượng dự báo mức biến động. Cùng một mẫu thì RMSE và R² cho cùng thứ tự.

| Mô hình | Lần chạy | IC ↑ | RMSE ↓ | R² ↑ | ICIR ↑ | QLIKE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 1 | 0.5024 | 0.2564 | 0.1236 | 5.188 | 0.7992 |
| HAR | 1 | 0.5316 | 0.2343 | 0.2682 | 5.937 | 0.7505 |
| EGARCH–Informer chuyển đổi | 1 | 0.5329 | 0.2451 | 0.1992 | 5.966 | 0.8933 |
| RG-ResMoE tác giả | 30 | 0.5469 | 0.2304 | 0.2921 | 6.138 | 0.7350 |
| RG-ResMoE chạy lại | 3 | 0.5469 | 0.2313 | 0.2869 | 6.138 | 0.7384 |
| MoE 2/5/22 lịch cũ | 3 | 0.5185 | 0.2358 | 0.2587 | 5.377 | 0.7873 |
| Gate3 | 3 | 0.5364 | 0.2290 | 0.3007 | 5.654 | 0.6813 |
| Equal | 3 | 0.5584 | **0.2210** | **0.3489** | 6.063 | 0.6129 |
| Intercept | 3 | 0.5635 | 0.2216 | 0.3453 | 6.177 | **0.5969** |
| Gate4 | 3 | **0.5637** | 0.2217 | 0.3445 | **6.184** | 0.5978 |

Nguồn gồm [kết quả tác giả](https://github.com/JunyiYe/rg-resmoe/blob/5012deb5c6c376a85c31f55234df2ede4ac9ff3f/results/reference/final_metrics.txt), [Bảng 3 cho QLIKE](https://arxiv.org/pdf/2608.12251#page=5), [bảng một lần chạy](egarch_informer_2025/us_panel/results/screen/comparison.csv) và [bảng từng seed](egarch_informer_2025/us_panel/results/screen/gate_per_seed.csv). Với nhóm Gate, ba lần chạy thay seed GRU, giữ nguyên cây và học lại trọng số. MoE sàng lọc và MoE lịch cũ dùng cùng kiến trúc nhưng khác cách huấn luyện.

## 3. Nên nghiên cứu tiếp điều gì?

**Đề xuất của AI** — Giữ Gate4 làm ứng viên nghiên cứu, Equal và Intercept làm hai đối chứng trực tiếp. Câu hỏi cần kiểm chứng là trọng số thay đổi theo trạng thái thị trường có giúp dự báo tốt hơn cách chia đều hoặc học trọng số cố định trong mỗi cửa sổ hay không.

Gate4 kết hợp phương sai của EWMA, ExtraTrees, GRU và Implied rồi lấy căn. Implied dùng VIX thị trường Mỹ hiệu chỉnh theo biến động lịch sử từng mã. Cổng học trọng số theo mức biến động ngắn so với dài hạn, mức giảm giá, trạng thái VIX và độ phân tán dự báo. Gate3 bỏ chuyên gia Implied nhưng cổng vẫn có biến trạng thái VIX. [Mã gốc của nhóm](egarch_informer_2025/experts/gate.py) · [Bản cho nhiều mã](egarch_informer_2025/us_panel/panel_gate.py).

- Gate4 có điểm trung bình tốt hơn RG-ResMoE chạy lại ở cả 5 chỉ số. [Theo năm](egarch_informer_2025/us_panel/results/screen/gate_yearly.csv), Gate4 thắng IC và QLIKE ở 8/8 năm, RMSE ở 5/8 năm. Hai năm đầu và cuối chỉ có một phần dữ liệu.
- [Kiểm định ghép cặp](egarch_informer_2025/us_panel/results/screen/gate_tests.csv) cho thấy IC và QLIKE tốt hơn RG sau hiệu chỉnh 15 phép thử. Chênh lệch MSE chưa có ý nghĩa thống kê. Chưa chứng minh được Gate4 hơn Intercept trên ba phép đo này.
- [Khi bỏ năm 2020](egarch_informer_2025/us_panel/results/screen/gate_mean.csv), RMSE Gate4 là 0.19791 so với 0.19754 của RG. Lợi thế RMSE toàn kỳ phụ thuộc đáng kể vào giai đoạn này. Giữ nguyên mẫu chính.
- Lịch gốc có nhãn 5 phiên chồng qua ranh giới. Đã [chấm lại sau khi bỏ ngày sát ranh giới](egarch_informer_2025/us_panel/results/screen/comparison_boundary.csv), chưa huấn luyện lại với khoảng cách ở mọi ranh giới. Đây là kết quả thăm dò sau khi xem nhiều cấu hình. Khác biệt đầu vào, nhất là VIX, cũng có thể góp phần vào chênh lệch.

<a id="vn30"></a>
## 4. Tiếp theo · Cổ phiếu thành phần VN30

### Dữ liệu đã có tại máy

Kiểm tra trực tiếp ngày 24/12/2026 trên [danh sách mã](data/raw/vn30_constituents.csv), [giá cổ phiếu](data/raw/vn30_stocks_ohlcv.csv) và [mã thu thập](scrape_data.py).

- Danh sách gồm 30 mã tại **một mốc 15/11/2026**. Tệp giá có đúng 30 mã đó, 73.855 dòng, 2.962 ngày từ 05/01/2015 đến 13/11/2026. Không trùng khóa mã–ngày, không thiếu giá điều chỉnh và không có giá điều chỉnh không dương. Có 14 dòng khối lượng bằng 0.
- Có 2.307 ngày đạt ít nhất 20 mã trước khi lọc dữ liệu và tạo đặc trưng. Một số mã có lịch sử ngắn, ví dụ VPL từ 13/05/2025 và TCX từ 21/10/2025. Không điền giá về trước ngày có dữ liệu.
- [Bảng cổ phiếu ghép khối ngoại](data/processed/vn30_stocks_panel.csv) khác [bảng chỉ số VN30](data/processed/vn30_panel.csv). Dùng bảng cổ phiếu làm dữ liệu chính. Tệp dữ liệu cục bộ nằm ngoài Git, cần giữ bản chụp trước khi chạy lại trình tải.

**Rủi ro ưu tiên** — Tôi không chắc đã có đủ lịch sử thay đổi rổ VN30 theo ngày hiệu lực. Dùng 30 mã tại một mốc để nhìn ngược về 2015 có thể tạo thiên lệch sống sót. Chỉ gọi đó là thử nghiệm trên rổ cố định ngày 15/11/2026.

### Thứ tự triển khai đề xuất của AI

1. [ ] Tạo thư mục riêng `egarch_informer_2025/vn30_panel/` và lưu quy trình trước khi chấm. Giữ nguyên kết quả Mỹ. Lập bảng ngày đầu, ngày cuối, số phiên thiếu, ngày không giao dịch và bất thường giá điều chỉnh theo từng mã.
2. [ ] Thu thập thông báo thay đổi thành phần từ HOSE theo **ngày hiệu lực**, kể cả thay đổi bất thường. Lập bảng mã, ngày vào, ngày ra, nguồn. Bổ sung giá các mã đã rời rổ. Nếu chưa đủ, chạy thử rổ cố định và công bố giới hạn. Không dùng thông tin mã còn ở lại rổ sau t để chọn mẫu tại t.
3. [ ] Dùng lịch phiên Việt Nam và giá `adj_close`. Tạo nhãn 5 phiên như tại Mỹ. Đánh dấu ngày khối lượng 0 hoặc thiếu giá và công bố số dòng bị loại. Không tự kéo giãn chân trời sang 5 ngày có giao dịch riêng của mã. VIX Mỹ chỉ dùng giá đóng cửa đã công bố trước thời điểm dự báo ở Việt Nam. Chạy thêm biến thể bỏ VIX khỏi cả chuyên gia lẫn cổng.
4. [ ] Giữ lịch cuốn 504/63 phiên khi đủ dữ liệu. Loại nhãn chưa biết trước mỗi ranh giới train, validation, test và trước lúc học cổng. Chuẩn hóa bằng tập huấn luyện. Với 30 mã, số mẫu nhỏ hơn nhiều so với Mỹ. Thay các ngưỡng cố định 131.072 và 32.768 trong [mã mạng](egarch_informer_2025/us_panel/screen.py) và [mã cây](egarch_informer_2025/us_panel/panel_trees.py) bằng tối đa số dòng hợp lệ. Kiểm tra cả các hằng số 30 cửa sổ, 1.890 ngày và số dòng trong mã chấm.
5. [ ] Chạy Persistence, HAR, Ridge và RG-ResMoE trước. Tiếp theo chạy MoE 2/5/22, Gate3, Equal, Intercept, Gate4. EGARCH–Informer là đối chứng bổ sung. Chốt seed và quy tắc chọn mô hình trước khi xem kết quả. Dùng cùng cặp mã–ngày để chấm các hệ thống.
6. [ ] Xuất IC, RMSE, R², ICIR, QLIKE toàn kỳ, theo năm và theo cửa sổ. Chỉ tính IC ngày có ít nhất 20 mã hợp lệ, báo số ngày đủ điều kiện. Kiểm định Gate4 với RG, Equal và Intercept. Giữ riêng giai đoạn xác nhận chưa dùng chọn mô hình nếu còn dữ liệu phù hợp. Nếu cổng động chưa có lợi thế, báo đúng kết quả và ưu tiên phương án đơn giản theo chỉ số đã chốt.

## 5. Tìm code và kết quả

| Cần tìm | Đường dẫn |
|---|---|
| Chuẩn bị nhãn, train RG và MoE | [prepare.py](egarch_informer_2025/us_panel/prepare.py) · [run_rg.py](egarch_informer_2025/us_panel/run_rg.py) · [run_moe.py](egarch_informer_2025/us_panel/run_moe.py) |
| Huấn luyện chuyên gia và cổng | [screen.py](egarch_informer_2025/us_panel/screen.py) · [panel_trees.py](egarch_informer_2025/us_panel/panel_trees.py) · [panel_gate.py](egarch_informer_2025/us_panel/panel_gate.py) |
| Chấm, kiểm tra và dựng báo cáo | [screen_score.py](egarch_informer_2025/us_panel/screen_score.py) · [gate_check.py](egarch_informer_2025/us_panel/gate_check.py) · [screen_report.py](egarch_informer_2025/us_panel/screen_report.py) |
| Lệnh chạy lại theo thứ tự | [Bước chuẩn bị](egarch_informer_2025/us_panel/README.md) · [Bước sàng lọc](egarch_informer_2025/us_panel/SCREEN.md) |
| Dữ liệu Mỹ và dự báo lưu tại máy | `data/rg_resmoe/` · `data/panel_runs/` · `data/panel_runs/screen/` |

**Lời nhắn cho phiên làm việc sau** — Đọc mục 4 trước. Bắt đầu bằng kiểm toán dữ liệu cổ phiếu và lịch thành phần VN30. Không cần chạy lại toàn bộ thí nghiệm Mỹ để bắt đầu bước này.
