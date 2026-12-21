# Có nên tiếp tục học trọng số giữa các chuyên gia?

[Mở bảng 20 cấu hình](So_sanh_MoE.html) · [Tải 320 dòng kết quả](results/all_scores.csv) · [Thiết kế ban đầu](PROTOCOL.md) · [Các thử nghiệm trước](../benchmark/Bang_so_sanh.html)

**Tạm dừng hai kiến trúc MoE.** Chưa chứng minh được đóng góp ổn định của việc học trọng số. Nếu tiếp tục đề tài, câu hỏi đáng kiểm tra là độ dài lịch sử có cần thay đổi theo thời gian hay không. Chưa thể gọi một mạng MLP đơn là đóng góp kiến trúc mới.

## Kết quả 2024

MSE nhân 100 triệu, càng thấp càng tốt. Mỗi cột dùng cùng ngày đích cho mọi mô hình. In đậm mức thấp nhất trong 20 cấu hình của đợt này.

| Vai trò | Mô hình | S&P 500 t+1 | S&P 500 t+5 | VN30 t+1 | VN30 t+5 |
|---|---|---:|---:|---:|---:|
| Baseline thống kê | EGARCH | **1,35976** | **1,46407** | 3,88096 | 4,10141 |
| Theo paper | EGARCH–Informer chạy lại | 1,45152 | 1,53116 | 4,43473 | 4,38589 |
| Đề xuất cũ | MoE 2/5/22 phiên | 1,43796 | 1,50968 | 3,83932 | 3,83885 |
| Đề xuất chính đợt này | Bốn chuyên gia học bằng QLIKE | 1,38357 | 1,52953 | 4,16859 | 4,08159 |
| Đối chứng trực tiếp | Chia đều bốn chuyên gia | 1,38550 | 1,49041 | 3,93655 | 4,00162 |
| Tách nhánh | MLP 22 phiên | 1,42774 | 1,50431 | **3,82078** | **3,79931** |

[EGARCH–Informer 2025](https://www.mdpi.com/2227-7390/13/19/3108) là mốc tài liệu. Dùng bản nhóm cài đặt và huấn luyện lại trong [đợt mở rộng](../benchmark/README.md). Điểm này khác [đợt sơ bộ và điểm công bố](../README.md). Chưa có dự báo từng ngày của tác giả để xác nhận tái lập. Chỉ đánh giá dự báo biến động, chưa xét CVaR hay lợi nhuận.

## Bộ phận nào thực sự hữu ích?

Mỗi giai đoạn có 8 cặp thị trường và chân trời. Các số dưới là số lần mô hình bên trái có RMSE thấp hơn đối chứng. So MSE cho cùng thứ tự.

| Mô hình | Đối chứng | 2024 | 2025 đến 18/12/2026 |
|---|---|---:|---:|
| Bốn chuyên gia QLIKE | EGARCH–Informer chạy lại | 8/8 | 5/8 |
| Bốn chuyên gia QLIKE | EGARCH | 3/8 | 1/8 |
| Bốn chuyên gia QLIKE | Chia đều đúng bốn dự báo | 3/8 | 2/8 |
| Bốn chuyên gia MSE | Bốn chuyên gia QLIKE | 2/8 | 3/8 |
| MoE cũ | Cùng ba nhánh, chia đều khi học | 4/8 | 3/8 |
| MLP 22 phiên | MoE cũ | 7/8 | 3/8 |

**Phép thử chính.** Mô hình mới dùng EWMA, Extra Trees, GRU và phương sai hàm ý đã hiệu chỉnh. Mỗi 21 phiên, bộ kết hợp học lại từ tối đa 504 lần dự báo có kết quả đã biết. Trên Nasdaq, RMSE năm 2024 cao hơn chia đều 0,13% và 0,20%. Trên Dow Jones, RMSE thấp hơn 0,25% và 0,42%. Vì vậy mô hình không đạt tiêu chí đã đặt. Tám [kiểm định chênh lệch MSE](results/paired.csv) trên hai thị trường này với hai mốc chia đều và EGARCH–Informer dùng Newey–West hai phía, trễ 10. Sau hiệu chỉnh Holm, p nhỏ nhất bằng 0,321. Các chỉ số Mỹ tương quan với nhau. Số lần thắng chỉ mang tính mô tả.

**Phân tích bổ sung sau khi xem kết quả.** MoE cũ học trọng số cho ba MLP dùng 2, 5, 22 phiên. Mỗi nhánh có 12 nút ẩn GELU và đầu ra Softplus. Đã thử huấn luyện chung chia đều, từng mạng riêng, trung bình ba dự báo riêng và thay QLIKE ở bộ kết hợp mới bằng MSE chia cho bình phương trung bình nhãn trong cửa sổ học. [Kiểm định bổ sung](results/ablation_pairs.csv) chưa hiệu chỉnh nhiều phép thử. Không dùng chúng làm bằng chứng xác nhận.

Trên VN30, MLP 22 phiên đứng đầu năm 2024 ở cả hai chân trời. Sang giai đoạn sau, MLP 2 phiên đứng đầu cả hai. Trên S&P 500, EGARCH đứng đầu cả hai chân trời năm 2024 và t+5 giai đoạn sau. MLP 5 phiên đứng đầu t+1 giai đoạn sau. Việc chọn mạng tốt nhất sau khi biết điểm sẽ làm kết quả lạc quan. Một nghiên cứu tiếp theo cần chốt quy tắc chọn trước, dùng nhãn đã có khi lập dự báo và kiểm tra trên mẫu mới.

## Dữ liệu và kiểm tra

- Mỗi mục tiêu là bình phương lợi suất log của riêng phiên t+1 hoặc t+5. RMSE, MAE nhân 10.000, MSE nhân 100 triệu. Các cột có hậu tố `_decimal` lưu điểm chưa nhân. Chấm 252 và 493 phiên trên từng chỉ số Mỹ, 250 và 487 trên VN30.
- [Dữ liệu S&P 500 và VN30](../benchmark/README.md) kế thừa đợt trước. [Dữ liệu bổ sung](sources/) lấy giá đóng cửa điều chỉnh Yahoo Finance cho Nasdaq Composite, VXN, Dow Jones và VXD. Chỉ số Mỹ dùng chỉ số biến động cùng ngày. VN30 sử dụng VIX ngày Mỹ gần nhất trước ngày lập dự báo.
- Huấn luyện mạng đến 2021, chọn epoch bằng 2022, trung bình dự báo ba seed 11, 29 và 47. Dùng dự báo từ 2023 để khởi tạo bộ kết hợp. Đầu vào và lịch học khác nhau giữa các họ mô hình. Đối chứng chia đều giữ nguyên từng dự báo chuyên gia.
- Đã kiểm tra khớp ngày gốc với ngày đích, tính lại nhãn từ giá đóng cửa, chuẩn hóa trọng số, khớp kết quả lưu và kiểm tra bộ kết hợp khi thay đổi dữ liệu sau 30/06/2025. Kiểm tra này không huấn luyện lại toàn bộ chuyên gia trên dữ liệu đã thay đổi.

## Chạy lại

Từ thư mục này, dùng môi trường của [benchmark](../benchmark/README.md). Để chấm từ dự báo đã lưu, chạy hai lệnh cuối. Muốn huấn luyện lại S&P 500 và VN30 cần chạy benchmark trước.

~~~powershell
python markets.py nasdaq
python markets.py dow
python gate.py
python score.py
python ablate.py sp500 vn30 nasdaq dow
python analyze.py
python report.py
~~~
