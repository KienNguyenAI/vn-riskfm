# RG-ResMoE trên chỉ số S&P 500

Đánh giá ngoài mẫu trên 745 ngày đích từ 02/01/2024 đến 18/12/2026, gồm 252 phiên năm 2024 và 493 phiên tiếp theo. Chỉ chạy S&P 500. [Bảng RMSE, MSE, MAE](results/scores.csv) · [So sánh theo cặp](results/paired.csv) · [Mã chạy](sp500.py) · [Kiểm tra](score.py).

**Kết luận thăm dò.** Trên cả 745 ngày, RG-ResMoE tốt hơn MoE 2/5/22 khi dự báo bình phương lợi suất t+1. MoE 2/5/22 tốt hơn khi dự báo riêng phiên t+5 và độ biến động của cả 5 phiên tới. Không chênh lệch nào giữa hai mạng trên toàn giai đoạn đạt p dưới 0,05.

## Phương pháp và phạm vi

Dùng trực tiếp hàm train_global, train_residual_datadriven và predict_residual_datadriven trong [mã tác giả](https://github.com/JunyiYe/rg-resmoe/tree/5012deb5c6c376a85c31f55234df2ede4ac9ff3f) của [Ye và Borde](https://arxiv.org/abs/2608.12251). Thư mục reference chứa phần mã tham khảo đã kiểm tra khớp Git blob của commit này cùng [giấy phép MIT](reference/LICENSE). Tác giả ghi ICAIF 2026 trong [README](reference/README.md).

- Nghiên cứu gốc dùng nhiều cổ phiếu, còn đây là phép chuyển kiến trúc sang một chỉ số. Không có tương quan xếp hạng giữa cổ phiếu theo ngày, nên best_val_ic trong nhật ký là nan. Chọn vòng học theo MSE kiểm định. Không đối chiếu các con số này trực tiếp với bảng công bố.
- [Đầu vào](../benchmark/results/sp500/inputs.csv) từ dữ liệu dự án. Mạng nền và chuyên gia nhận 16 đặc trưng theo bài gồm độ biến động 5/20/60 phiên, tổng lợi suất log 5/20 phiên, RSI 14 và 10 lợi suất log gần nhất. Cổng nhận thêm độ biến động S&P 500 trong 20 phiên và VIX/100 tại ngày lập dự báo. Biến thứ nhất trùng vol_20 khi dùng một chỉ số. VIX là thay thế thực nghiệm cho biến động riêng của cổ phiếu, không tương đương phần dư CAPM. NoState bỏ cả hai đầu vào phụ, vẫn có vol_20.
- Base là MLP nền 16 nút mỗi lớp được huấn luyện rồi đóng băng. RG thêm 4 chuyên gia hiệu chỉnh khởi tạo đầu ra bằng 0, cổng mềm, phạt hiệu chỉnh 1 và cân bằng tải 0,5. Hard chỉ chọn một chuyên gia khi dự báo. Adam 0,03 cho Base và 0,01 cho phần hiệu chỉnh. Ba seed 11, 29, 47 theo dự án thay cho 30 seed của bài. Tính trung bình dự báo trước khi chấm. Không có dự báo trung bình âm cần cắt về 0.
- Phép so sánh giữa hai hệ thống dùng đầu vào, số tham số và lịch tối ưu riêng. Chưa cô lập tác dụng của kiến trúc. Các chỉ số đã được xem ở lượt nghiên cứu trước. Dùng kiểm định hai phía cho trung bình chênh lệch sai số bình phương với Newey–West trễ 10, chưa hiệu chỉnh nhiều phép thử. Mức giảm trong paired.csv lấy mô hình ref làm mẫu số, số dương có lợi cho RG.

## Độ biến động của cả 5 phiên theo mục tiêu bài báo

Độ lệch chuẩn mẫu của 5 lợi suất log kế tiếp nhân căn 252, đơn vị thập phân năm hóa. Ngày chấm là ngày cuối trong nhóm 5 phiên. Cả RG và MoE 2/5/22 được huấn luyện lại mỗi 63 phiên, dùng 504 ngày phát triển gần nhất, chia theo thời gian 85/15 và loại các nhãn vượt mốc lập dự báo. Có 12 khối kể cả khối cuối ngắn hơn. Mỗi mô hình chuẩn hóa trên tập học riêng. MoE giữ nguyên ba đầu vào lợi suất, trị tuyệt đối và VIX. Hai mốc đơn giản dùng độ lệch chuẩn năm hóa của 5 hoặc 20 phiên vừa qua.

| RMSE | 2024 | 2025–2026 | Toàn kỳ |
|---|---:|---:|---:|
| 5 phiên vừa qua | 0,067287 | 0,117769 | 0,103487 |
| 20 phiên vừa qua | 0,061684 | 0,111577 | 0,097598 |
| Base | 0,056065 | 0,092604 | 0,082086 |
| RG-ResMoE | 0,056466 | 0,092304 | 0,081955 |
| MoE 2/5/22 | **0,054009** | **0,089832** | **0,079541** |

MoE giảm RMSE khoảng 2,94% so với RG trên toàn kỳ, p = 0,137. [Dự báo](results/rv5_daily.csv) · [Nhật ký](results/rv5_log.csv).

## Mục tiêu ban đầu của dự án

Dự báo bình phương lợi suất log của riêng phiên t+1 hoặc t+5. RMSE nhân 10.000. Học tới 2021, chọn vòng bằng 2022. RG cần 60 phiên lịch sử nên ngày học đầu muộn hơn MoE dùng 22 phiên. Dùng lại kết quả EGARCH, EGARCH–Informer, MoE và trung bình 22 phiên từ benchmark trên đúng ngày đích. Không trộn thang đo với bảng trên.

| Mô hình | 2024 +1 | 2024 +5 | 2025–26 +1 | 2025–26 +5 |
|---|---:|---:|---:|---:|
| EGARCH | **1,16609** | **1,20999** | 4,37579 | **4,57821** |
| EGARCH–Informer chạy lại | 1,20479 | 1,23740 | 4,51218 | 4,61130 |
| MoE 2/5/22 | 1,19915 | 1,22869 | 4,49925 | 4,62502 |
| Base | 1,19415 | 1,23890 | 4,31865 | 4,61588 |
| NoState | 1,20519 | 1,25285 | 4,30523 | 4,61979 |
| Hard | 1,20447 | 1,27421 | 4,30614 | 4,62628 |
| RG-ResMoE | 1,20181 | 1,26854 | **4,30521** | 4,63051 |

Trên toàn kỳ, RG giảm RMSE 4,15% so với MoE tại t+1 (p = 0,235), tăng 0,23% tại t+5 (p = 0,541). RMSE gộp tính từ sai số từng ngày. [Dự báo +1](results/h1_daily.csv) · [Dự báo +5](results/h5_daily.csv).

## Chạy lại

Trong thư mục này dùng môi trường [benchmark](../benchmark/README.md), Python 3.11, CPU. Lệnh thứ hai chỉ chấm lại dự báo đã lưu.

~~~powershell
python sp500.py h1 h5 rv5
python score.py
~~~
