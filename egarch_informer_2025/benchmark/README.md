# Benchmark mở rộng trên S&P 500 và VN30

[Mở bảng so sánh tương tác](Bang_so_sanh.html) · [Quy tắc đã chốt](PROTOCOL.md) · [Danh sách đã khóa](results/shortlist.json)

**Chưa chọn cách phối hợp theo trạng thái làm mô hình cuối.** Trên S&P 500 năm 2024, bản này vượt bản EGARCH–Informer chạy lại ở cả hai chân trời, nhưng thua EGARCH và chia đều. Trên VN30 năm 2024, nó chỉ giảm RMSE 0,08% ở t+1 và 0,015% ở t+5 so với chia đều. Trong 24 phiên mới, cả bốn so sánh với chia đều đều có RMSE cao hơn. Không có lý do thực nghiệm đủ mạnh để dùng cơ chế trọng số phức tạp này.

## Chọn mô hình trước khi xem điểm kiểm tra

Giữ [EGARCH–Informer 2025](https://www.mdpi.com/2227-7390/13/19/3108) làm đối chứng chính. Huấn luyện 2015–2021, chọn epoch bằng 2022, xếp hạng bằng 2023. Xếp hạng dựa trên S&P 500, gồm 250 nhãn t+1 và 246 nhãn t+5 đã có tại ngày lập dự báo đầu tiên của mẫu 2024. Cả hai danh sách được khóa trước khi chấm kết quả 2024 trở đi. VN30 huấn luyện riêng với cùng quy trình, giữ lựa chọn từ Mỹ.

| Hạng trên mẫu chọn | t+1 | RMSE | t+5 | RMSE |
|---|---|---:|---|---:|
| 1 | EWMA | 0,91278 | Extra Trees | 0,91014 |
| 2 | Trung bình 22 phiên | 0,91614 | GRU độc lập | 0,91178 |
| 3 | EGARCH–Informer | 0,91824 | EGARCH–Informer | 0,91632 |
| 4 | Extra Trees | 0,91845 | EWMA | 0,91696 |

EWMA và trung bình 22 phiên là hai mốc đơn giản. Extra Trees lọt vào cả hai danh sách mà không cần biến dự báo EGARCH. GRU độc lập đứng thứ hai tại t+5. Đó là hai hướng nên kiểm tra tiếp nếu muốn nghiên cứu mô hình độc lập với HAR và EGARCH. Thứ hạng 2023 chưa đảm bảo hiệu quả những năm sau.

## Kết quả kiểm tra

Mỗi số là RMSE nhân 10.000. Biến đích là bình phương lợi suất log của chính phiên được dự báo. Cột cuối mô tả mô hình thấp nhất trong 23 cấu hình sau khi xem kết quả. Không dùng cột này để chọn lại thành viên tổ hợp.

| Mẫu | H | EGARCH | Bài báo chạy lại | Chia đều | Theo trạng thái | Thấp nhất sau khi chấm |
|---|---|---:|---:|---:|---:|---|
| Mỹ 2024 | 1 | 1,16609 | 1,20479 | 1,18812 | 1,18973 | GRU có EGARCH 1,16592 |
| Mỹ 2024 | 5 | 1,20999 | 1,23740 | 1,22008 | 1,22049 | EGARCH 1,20999 |
| VN30 2024 | 1 | 1,97001 | 2,10588 | 1,99439 | 1,99280 | MoE 1,95942 |
| VN30 2024 | 5 | 2,02519 | 2,09425 | 2,00531 | 2,00501 | Histogram Gradient Boosting 1,95905 |
| Mỹ 16/11–18/12/2026 | 1 | 4,97542 | 5,34604 | 5,22753 | 5,24779 | Histogram Gradient Boosting 4,5991 |
| Mỹ 16/11–18/12/2026 | 5 | 5,42842 | 5,55739 | 5,60162 | 5,62206 | Transformer theo biến 5,4135 |
| VN30 16/11–18/12/2026 | 1 | 1,77905 | 1,90318 | 1,68974 | 1,69025 | HAR 1,6725 |
| VN30 16/11–18/12/2026 | 5 | 1,81400 | 2,00185 | 1,79241 | 1,79328 | Trung bình 22 phiên 1,6512 |

Giai đoạn bổ sung 2025–13/11/2026 cho kết quả không đồng nhất. Trên cả hai thị trường, tổ hợp theo trạng thái tốt hơn bản EGARCH–Informer ở t+1, kém hơn ở t+5. Xem chi tiết trong bảng tương tác. Độ lớn sai số khác nhau theo ngày, nên chỉ đối chiếu trong từng dòng. Các p-value chỉ có tính thăm dò do thử nhiều cấu hình. Không kiểm định trên 24 ngày mới.

**Lưu ý khi so với nghiên cứu trước.** Đây là các mô hình cài đặt lại, không phải số tác giả báo cáo. Để có dữ liệu riêng cho xếp hạng, lượt này chọn epoch bằng năm 2022, giới hạn 50 epoch, dừng sớm sau 12 epoch không cải thiện và dùng cửa sổ 22 phiên. [Bảng cũ](../KET_QUA.md) dùng cả 2022–2023 để chọn epoch và lịch huấn luyện khác. Với mốc cũ trên S&P 500 t+5 (1,20936), tổ hợp mới (1,22049) còn kém hơn. Không thể khẳng định đã vượt nghiên cứu gốc.

## Cách đọc thí nghiệm

- Có 20 cấu hình ban đầu. Nhóm truyền thống gồm giá trị hôm trước, trung bình 22 phiên, EWMA, GARCH, EGARCH và HAR. Nhóm hồi quy và cây gồm Ridge, Random Forest, Extra Trees và Histogram Gradient Boosting với đặc trưng quá khứ của lợi suất và VIX.
- Ba mạng dùng lợi suất, EGARCH và VIX gồm bản cài đặt EGARCH–Informer theo bài, GRU và LSTM có EGARCH. Bảy mạng dùng lợi suất, trị tuyệt đối lợi suất và VIX gồm GRU độc lập, TCN, TCN đa thang ghép GRU, biến đổi Haar ghép TCN, Transformer theo đoạn, Transformer theo biến và MoE. Hai Transformer là mô hình nhỏ tự cài đặt, không tuyên bố tái lập nguyên gốc PatchTST hay iTransformer. Mỗi mạng gộp dự báo từ ba lần khởi tạo trước khi chấm. Các nhóm có đầu vào và lịch cập nhật khác nhau nên không quy toàn bộ chênh lệch cho kiến trúc.
- Ba cấu hình bổ sung cùng dùng bốn dự báo đã khóa. Equal4 chia đều, Recent4 ưu tiên mô hình có sai số thấp gần đây, State4 ưu tiên thêm những ngày có mức biến động tương tự. [Công thức và lịch cập nhật](PROTOCOL.md). Quy tắc thăm dò này không phải tuyên bố mới về lý thuyết.
- Số liệu mới được nối riêng từ Yahoo Finance (S&P 500, VIX) và SSI iBoard (VN30). Đã khớp 15 ngày giá gần nhất của phần trùng. Dùng VIX sẵn có cuối phiên Mỹ và VIX ngày Mỹ trước đó cho VN30. [Lịch VSDC](https://vsdc.vn/vi/ad/198399) giải thích ngày nghỉ 24/11/2026. Hai thị trường có cùng 24 ngày đích mới theo số lượng, nhưng lịch giao dịch khác nhau. Các ngày mới được chấm tuần tự trên dữ liệu lịch sử, không phải kết quả giao dịch thời gian thực.
- Dữ liệu đến 13/11/2026 đã được xem trong các thí nghiệm trước. Các ngày mới được tách trước khi xếp hạng, không dùng để huấn luyện, chọn epoch hay thay đổi danh sách. Khi dự báo từng ngày, bộ lọc và cơ chế phối hợp chỉ cập nhật theo thông tin đã có. Không dùng kết quả 24 phiên để tối ưu lại rồi gọi đó là kiểm định độc lập.
- Bảng tương tác hiển thị RMSE, MAE nhân 10.000 và MSE nhân 100 triệu. Các cột có hậu tố decimal trong CSV dùng thang thập phân gốc. Thử nghiệm này chỉ đánh giá độ chính xác dự báo biến động.

## Dữ liệu và tái chạy

| Thị trường | Chọn ứng viên | Điểm kiểm tra | Kiểm định | Dự báo |
|---|---|---|---|---|
| S&P 500 | [2023](results/sp500/validation.csv) | [Điểm](results/sp500/scores.csv) | [So từng cặp](results/sp500/tests.csv) | [t+1](results/sp500/h1_daily.csv) · [t+5](results/sp500/h5_daily.csv) |
| VN30 | [2023, chỉ mô tả](results/vn30/validation.csv) | [Điểm](results/vn30/scores.csv) | [So từng cặp](results/vn30/tests.csv) | [t+1](results/vn30/h1_daily.csv) · [t+5](results/vn30/h5_daily.csv) |

Môi trường giống [thử nghiệm chính](../README.md), thêm scikit-learn 1.7.2 và requests. Chạy từ thư mục `egarch_informer_2025/benchmark`. Dữ liệu nối đã có trong data_cache. refresh.py chỉ dùng khi cần tải lại tệp thiếu, phụ thuộc thời điểm tải.

~~~powershell
python learn.py sp500 1
python learn.py sp500 5
python compare.py select sp500
python compare.py score sp500
python learn.py vn30 1
python learn.py vn30 5
python compare.py select vn30
python compare.py score vn30
python check.py
python dashboard.py
~~~

check.py kiểm tra vị trí ngày đích và ngày lập dự báo, mốc khóa nhãn, kết quả của ba seed, trọng số và điểm từng cấu hình. Phép thử thay đổi dữ liệu sau 13/11/2026 kiểm tra tính bất biến của đầu vào mạng, các dự báo truyền thống và dự báo tổ hợp đã lập qua ngày đó. Cây được kiểm tra bằng đúng biểu diễn CSV đã dùng khi huấn luyện vì làm tròn số có thể ảnh hưởng điểm tách.
