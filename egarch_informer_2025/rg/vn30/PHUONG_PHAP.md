# Thử nghiệm VN30 qua các năm

[Bảng tương tác](VN30.html) · [Điểm từng năm](annual.csv) · [Điểm gộp các khoảng](scores.csv) · [Ngày chia mẫu](splits.csv) · [Kiểm định](paired.csv)

## Cách đọc các mốc thời gian

Năm ghi trên bảng là năm của **ngày đích**. Từng dự báo dùng đúng dữ liệu có tại cuối ngày lập dự báo. Với mục tiêu 5 phiên, ngày đích là ngày cuối trong nhóm. Chẳng hạn phiên đích 04/01/2021 của kỳ 5 phiên được dự báo từ 25/12/2020 theo lịch giao dịch trong tệp. Mô hình không được thấy lợi suất của 5 phiên này khi lập dự báo.

| Lịch sử phát triển | Năm dùng để chọn vòng học | Năm kiểm tra |
|---|---|---|
| 2015–2016 | 2016 | 2017 |
| 2015–2017 | 2017 | 2018 |
| 2015–2018 | 2018 | 2019 |
| 2015–2019 | 2019 | 2020 |
| 2015–2020 | 2020 | 2021 |
| 2015–2021 | 2021 | 2022 |
| 2015–2022 | 2022 | 2023 |
| 2015–2023 | 2023 | 2024 |
| 2015–2024 | 2024 | 2025 |
| 2015–2025 | 2025 | 2026 đến 18/12 |

- Với lịch mở rộng, mỗi mạng học bằng dữ liệu từ 2015 đến trước năm kiểm định. Năm liền trước năm kiểm tra dùng để chọn vòng học. Mốc 2015–2020 là giai đoạn phát triển đầu tiên của phần chính. Dữ liệu 2017–2020 được chấm thêm bằng các lượt huấn luyện riêng trong quá khứ với ít dữ liệu hơn.
- Tại mỗi ranh giới chia mẫu, bỏ các nhãn chưa có ở ngày dự báo đầu tiên của tập kế tiếp. Với t+5, bốn nhãn cuối ở ranh giới bị loại. Cần tối thiểu 60 phiên cho đặc trưng. Xem [nhật ký chi tiết](splits.csv). Gộp 2025–2026 nghĩa là dùng các dự báo ngoài mẫu của hai năm, với hai lần huấn luyện riêng.
- Lịch cuốn chiếu bổ sung chỉ dùng cho độ biến động 5 phiên. Dành 504 phiên gần nhất để phát triển, chia theo thời gian 85/15 trước khi loại nhãn chưa có, cập nhật sau mỗi 63 phiên. Bắt đầu năm 2018 vì năm 2017 chưa đủ lịch sử. Các khối chạy liên tục qua ranh giới năm. Kết quả có thể khác một thí nghiệm đặt lại lịch cập nhật từ năm 2024.
- EGARCH và GARCH ở bài toán một phiên dùng [bộ lọc của dự án](../../run.py) cập nhật phương sai theo phiên và ước lượng lại hệ số sau 63 phiên. Các mốc trung bình và độ biến động lịch sử cũng cập nhật mỗi ngày. Hai mô hình hồi quy đa kỳ và Extra Trees chỉ học trên phần huấn luyện, không dùng phần kiểm định.

## Ba biến đích

| Mã | Mục tiêu | Đơn vị |
|---|---|---|
| rv5, rolling | Độ lệch chuẩn mẫu của 5 lợi suất log từ t+1 đến t+5, nhân căn 252 | Độ biến động năm hóa, dạng thập phân |
| h1 | Bình phương lợi suất log riêng ngày t+1 | Lợi suất theo điểm phần trăm trước khi bình phương |
| h5 | Bình phương lợi suất log riêng ngày t+5 | Như h1 |

RMSE, MSE, MAE càng thấp càng tốt. Ở h1 và h5, RMSE và MAE được nhân 10.000, MSE nhân 100 triệu so với lợi suất log dạng thập phân. Không so độ lớn giữa các biến đích. RMSE gộp lấy căn trung bình sai số bình phương trên mọi phiên của khoảng đã chọn. Thống kê paired.csv dùng chênh lệch sai số bình phương MoE trừ RG, hai phía, phương sai Newey–West trễ 10. Mức giảm dương có lợi cho MoE. Đây là phân tích thăm dò có nhiều khoảng chồng lấn, p chưa hiệu chỉnh nhiều phép thử.

## Nguồn và phạm vi

- [Dữ liệu đầu vào VN30](../../benchmark/results/vn30/inputs.csv) từ SSI iBoard, VIX từ Yahoo Finance. VIX có ngày Mỹ sớm hơn ngày lập dự báo VN30. Dữ liệu được chốt ngày 18/12/2026 để nhất quán với các lượt trước.
- [Mã tác giả RG-ResMoE](https://github.com/JunyiYe/rg-resmoe/tree/5012deb5c6c376a85c31f55234df2ede4ac9ff3f) được sử dụng qua [sp500.py](../sp500.py). Chuyển từ tập cổ phiếu sang một chuỗi chỉ số. Cổng đọc thêm biến động VN30 20 phiên và VIX thay cho hai biến trạng thái ban đầu. Biến thứ nhất trùng một đặc trưng có sẵn. Không có tương quan xếp hạng cổ phiếu, nên val_ic trong nhật ký là nan. Chọn vòng bằng MSE.
- MoE 2/5/22 của dự án dùng [Mixture](../../benchmark/learn.py). Base là MLP nền của RG. NoState bỏ hai biến phụ ở cổng, Hard chọn một chuyên gia. Adaptive thay đổi trọng số đầu vào. MLP2, MLP5, MLP22 dùng cửa sổ cố định. EGARCH–Informer là bản triển khai của dự án, được huấn luyện lại cho từng mục tiêu. HAR là hồi quy tuyến tính đa kỳ dùng 5/20/60 phiên cho rv5 hoặc 1/5/22 cho h1 và h5.
- Ba seed 11, 29, 47. Tính trung bình dự báo từng mạng trước khi chấm, chặn giá trị âm ở 0 sau khi gộp. Tệp seeds giữ đầu ra trước khi chặn. Các mô hình có đặc trưng và lịch tối ưu khác nhau. Kết quả chỉ áp dụng cho các bản triển khai này.

## Chạy lại

Trong thư mục egarch_informer_2025/rg, dùng môi trường Python của [benchmark](../../benchmark/README.md). Hai lệnh cuối dùng được riêng khi đã có toàn bộ dự báo.

~~~powershell
python vn_year.py rv5/2017/2026 h1/2017/2026 h5/2017/2026
python vn_roll.py
python vn_score.py
python vn_report.py
~~~
