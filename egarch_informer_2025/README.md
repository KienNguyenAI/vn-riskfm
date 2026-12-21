# Dự báo biến động theo EGARCH–Informer 2025

**Adaptive Lookback** · [Bảng điểm trên S&P 500, VN30 và các thị trường bổ sung](adaptive/Ket_qua.html) · [Kiểm tra hồi cứu và kết luận](adaptive/README.md)

**Thử nghiệm MoE trên bốn thị trường** · [Bảng MSE, RMSE và MAE](experts/So_sanh_MoE.html) · [Kiểm tra đóng góp của từng nhánh và kết luận](experts/README.md)

**Lượt so sánh mở rộng** · [Bảng tương tác 20 cấu hình và 3 tổ hợp](benchmark/Bang_so_sanh.html) · [Kết quả, phương pháp và 24 phiên bổ sung](benchmark/README.md). Các bảng dưới đây giữ nguyên kết quả lần đầu.

**Mốc chính của dự án** là [A Hybrid EGARCH–Informer Model with Consistent Risk Calibration for Volatility and CVaR Forecasting](https://www.mdpi.com/2227-7390/13/19/3108), *Mathematics* 13(19), 3108, 2025. Xem [kế hoạch](PROTOCOL.md) và [bảng điểm đầy đủ](KET_QUA.md).

## Kết luận sau lần chạy đầu

Đã huấn luyện và chấm S&P 500 trước, sau đó ước lượng lại từng mô hình trên VN30 với cùng cấu hình. Kết quả 2024 thuộc đúng giai đoạn kiểm tra của bài báo. Các điểm dưới đây là RMSE nhân 10.000 của **nhóm chạy lại**. Số thấp hơn tốt hơn.

| Thị trường | Dự báo | EGARCH | EGARCH–Informer | EGARCH + HAR 50/50 | EGARCH + HAR thích nghi | Thấp nhất trong 12 mô hình |
|---|---|---:|---:|---:|---:|---|
| S&P 500 | t+1 | 1,16609 | 1,19458 | 1,29457 | 1,17107 | GRU 1,16592 |
| S&P 500 | t+5 | 1,20999 | 1,20936 | 1,23721 | 1,23036 | EGARCH–Informer 1,20936 |
| VN30 | t+1 | 1,97001 | 2,02841 | 1,97270 | 1,98653 | LSTM 1,95626 |
| VN30 | t+5 | 2,02519 | 2,11351 | 1,99611 | 2,00539 | GRU 1,98558 |

**Chưa chọn trọng số thích nghi làm kết quả cuối.** Trên S&P 500, đề xuất giảm RMSE 1,97% ở t+1, tăng 1,74% ở t+5 so với EGARCH–Informer. Trên VN30, mức giảm tương ứng là 2,06% và 5,12%. Cả bốn kiểm định chênh lệch MSE đều có p > 0,05. Bản 50/50 còn nhỉnh hơn bản thích nghi ở cả hai chân trời VN30. Đây là lý do giữ phép thử bỏ cơ chế học trọng số.

Trong giai đoạn bổ sung 2025 đến 13/11/2026, đề xuất có RMSE thấp hơn cả EGARCH lẫn EGARCH–Informer tại t+1 trên cả hai thị trường, nhưng chưa có bằng chứng thống kê rõ ràng. Tại t+5 của VN30, đề xuất có RMSE cao hơn hai mốc. Không dùng giai đoạn này để chọn lại tham số.

## Đối chiếu trực tiếp với số công bố

[Mục 4.2.1 của bài báo](https://www.mdpi.com/2227-7390/13/19/3108#sec4dot2dot1-mathematics-13-03108) ghi các con số làm tròn cho S&P 500. Bảng sau dùng **lợi suất thập phân** và **không nhân 10.000**.

| Nguồn EGARCH–Informer | MAE t+1 | RMSE t+1 | MAE t+5 | RMSE t+5 |
|---|---:|---:|---:|---:|
| Tác giả báo cáo | ≈ 0,0002 | ≈ 0,0002 | 0,0026 | 0,0026 |
| Nhóm cài đặt lại | 0,00006783 | 0,00011946 | 0,00007612 | 0,00012094 |

**Chưa tái lập được mức sai số gốc**, đặc biệt ở t+5. Mục 4.1 định nghĩa sai số trên bình phương lợi suất của từng ngày, trong khi các phần mô tả chỉ báo biến động đề cập cả bình phương và trị tuyệt đối. Nhóm chốt công thức trong mục 4.1 và chấm đúng phiên thứ h. Không đủ dữ liệu để quy sai khác cho một nguyên nhân cụ thể. Tác giả cho biết nguồn là Yahoo Finance. Nhóm dùng bản lưu dự án, chưa có dự báo từng ngày, mã và toàn bộ siêu tham số của tác giả. So sánh thống kê chỉ dùng các mô hình cùng chạy trên dữ liệu nhóm.

## Mô hình và thiết kế

- Dữ liệu trong `data/raw` gồm `sp500.csv`, `vix.csv` và `vn30_index.csv`. Chốt giá và VIX cuối phiên Mỹ. Khi dự báo VN30, dùng giá đóng cửa VN30 và VIX Mỹ gần nhất có ngày **trước** ngày lập dự báo. Đây là chỉ báo bên ngoài, chưa có VIX nội địa tương đương. Xem [dấu kiểm tệp đầu vào](results/inputs.sha256).
- Dự báo riêng bình phương lợi suất log tại t+1 và t+5. Ví dụ, để chấm S&P 500 ngày 02/01/2024, dự báo t+1 lập ngày 29/12/2023 và t+5 lập ngày 22/12/2023. Nhãn của cả hai là bình phương log tỷ lệ giá 02/01/2024 so với 29/12/2023. Tệp h1.csv và h5.csv lưu lợi suất nhân 100 trước khi bình phương. Bảng scores.csv đưa về thang thập phân theo bài báo.
- Phân chia theo ngày của nhãn. Dữ liệu huấn luyện 2015–2021, chọn epoch 2022–2023, kiểm tra 2024, đánh giá thêm từ đầu 2025. Tại t+5, bốn nhãn cuối chưa có khi bắt đầu dự báo giai đoạn tiếp theo được loại khỏi khâu huấn luyện và chọn epoch. Có 252 phiên Mỹ và 250 phiên Việt Nam năm 2024.
- Các mạng khởi tạo lại cho từng thị trường và chân trời. Dùng lại lớp mạng của thử nghiệm sơ bộ làm điểm xuất phát cho mã độc lập, huấn luyện lại từ đầu. Đầu vào 22 phiên gồm lợi suất, phương sai EGARCH dự báo một bước đã có vào cuối mỗi phiên và VIX. Chuẩn hóa bằng mẫu huấn luyện. EGARCH–Informer theo Algorithm 1 dùng một bộ mã hóa chọn 8 truy vấn bằng chênh lệch điểm chú ý cao nhất và trung bình, hai đầu chú ý và một lớp giải mã cho mỗi chân trời. Độ rộng 16, Adam 0,004, lô 256, tối đa 80 epoch, dừng sớm sau 20 epoch. Lấy trung bình dự báo của ba lần chạy trước khi chấm. Các tham số triển khai này do nhóm chọn. GRU và LSTM dùng cùng ba đầu vào.
- GARCH và EGARCH dùng trung bình bằng 0, nhiễu chuẩn, ước lượng sau mỗi 63 phiên từ tối đa 1.008 lợi suất đã biết, khởi tạo cố định trong 126 phiên đầu. EGARCH có một thành phần bất đối xứng. Với t+5, GARCH dùng kỳ vọng phương sai đệ quy. EGARCH dùng kỳ vọng hàm mũ của bốn cú sốc Gaussian tương lai, không thay trực tiếp bằng phương sai một bước. Đây là thay đổi so với phép thử sơ bộ dùng EGARCH t lệch. Hệ số EGARCH ước lượng đầu kỳ VN30 làm phương sai gần 0. Khi phương sai vượt ngoài khoảng [10⁻⁶, 10⁶] trên thang điểm phần trăm bình phương, đặt lại bằng trung bình bình phương lợi suất 22 ngày gần nhất. Quy tắc phát sinh khi xử lý VN30, áp dụng ngày 28/07, 24/08 và 16/09/2015. Đã chạy lại bộ lọc Mỹ và xác nhận không đổi dự báo.
- HAR cơ bản hồi quy lên trung bình bình phương lợi suất của 1, 5 và 22 phiên. HAR mở rộng thêm bình phương phần âm của lợi suất ở 1 và 5 phiên, VIX²/252 và thay đổi của biến này. Ước lượng Ridge với hệ số phạt 0,006 trên biến chuẩn hóa, giữ hệ số cố định sau huấn luyện. Sàn phương sai của hồi quy là 10⁻⁶ trên thang nội bộ. Nhóm phối hợp hai dự báo phương sai theo trọng số EGARCH tìm trên dữ liệu quá khứ như [kế hoạch](PROTOCOL.md). Ở t+5, chỉ đưa kết quả của những dự báo đã qua đủ 5 phiên vào phép chọn trọng số. Đây là ứng viên thực nghiệm của nhóm, tính mới trong văn liệu chưa được xác minh.
- Tệp risk.csv bổ sung VaR và ES ở mức 95% và 99%, với giả định lợi suất chuẩn trung bình 0. Ngưỡng vượt được tính trên khoản lỗ bằng âm lợi suất, tỷ lệ kỳ vọng là 5% và 1%. Đây là kiểm tra riêng vì phần mô tả độ phủ ở mục 4.1 và cách quy đổi ở mục 3.3 của bài có khác biệt về đơn vị. Không so trực tiếp các p-value đó với tác giả.
- Kiểm định Newey–West hai phía trễ 10, chưa hiệu chỉnh nhiều phép thử. Tất cả kết quả mang tính thăm dò. Ngày kiểm tra từng được sử dụng ở các vòng trước. Phần so sánh giữa thị trường là kiểm tra chuyển giao cùng thiết kế bằng huấn luyện lại tại chỗ.

## Tái chạy

Từ thư mục gốc dự án, dùng Python 3.11.9, numpy 2.2.4, pandas 2.2.3, scipy 1.16.2, arch 8.0.0 và torch 2.7.1. Chạy trên CPU.

~~~powershell
python egarch_informer_2025/run.py sp500
python egarch_informer_2025/run.py vn30
python egarch_informer_2025/verify.py
python egarch_informer_2025/report.py
~~~

Để chấm lại dự báo đã lưu, thay hai lệnh huấn luyện bằng `python egarch_informer_2025/evaluate.py sp500` và `python egarch_informer_2025/evaluate.py vn30`. Tệp kiểm tra thử thay đổi lợi suất và VIX kể từ tháng 7/2024, kiểm tra các đầu vào mạng và dự báo đã lập trước mốc đó không đổi, rồi tính lại toàn bộ 96 dòng sai số.
