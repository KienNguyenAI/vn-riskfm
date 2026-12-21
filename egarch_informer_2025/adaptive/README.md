# Adaptive Lookback · Kết luận thử nghiệm

[Phân tích nguyên nhân, thử cố định trọng số, kéo dài huấn luyện và cập nhật hằng năm](CHAN_DOAN.md)

[Mở bảng so sánh](Ket_qua.html) · [Quy tắc ban đầu](PROTOCOL.md) · [Điểm CSV](results/scores.csv) · [Kiểm định DM](results/dm.csv) · [Trọng số theo nhóm phiên](results/masks.csv)

**Dừng hướng này theo tiêu chí đã đặt.** Lợi ích của việc thay đổi trọng số đầu vào theo ngày chưa đủ ổn định. Không có cơ sở khẳng định vượt kết quả công bố của [EGARCH–Informer 2025](https://www.mdpi.com/2227-7390/13/19/3108). Tất cả điểm trong bảng đều do nhóm tính trên dự báo cùng ngày đích. Đối chứng theo paper kế thừa [bản cài đặt của đợt mở rộng](../benchmark/README.md).

## Phần được kiểm tra

Mô hình dùng 22 phiên lợi suất, trị tuyệt đối của lợi suất và chỉ số biến động. Một mạng nhỏ nhận trạng thái phiên cuối và trung bình 5, 22 phiên, rồi phân bổ trọng số cho các nhóm gồm 2 phiên mới nhất, 3 phiên tiếp và 17 phiên còn lại. Mạng MLP 12 nút đọc các đầu vào đã nhân trọng số. Cả 22 phiên luôn có mặt. Cơ chế này điều chỉnh ảnh hưởng đầu vào theo nhóm, không cắt bỏ ngày hay chọn chính xác số phiên. Hai chân trời được huấn luyện riêng bằng MSE với ba seed 11, 29 và 47. Điểm tính từ trung bình ba dự báo.

Bản tĩnh giữ nguyên mạng và truyền trạng thái bằng 0 để học trọng số chung cho mọi ngày. MLP 22 bỏ hẳn mặt nạ. So sánh hai bản này giúp tách đóng góp của cơ chế thích nghi khỏi lợi ích của chính MLP.

## Đánh giá

- **Kiểm tra hồi cứu** trên 755 phiên S&P 500 từ 03/01/2006 đến 31/12/2008. Huấn luyện mạng từ 1997 đến 2003, chọn epoch bằng 2004, không chấm 2005. EGARCH cập nhật theo lịch sử đã có mỗi 63 phiên. Mỗi giai đoạn được huấn luyện riêng. Không chuyển trọng số đã học ở hiện tại về quá khứ.
- **Kết quả hồi cứu** theo RMSE nhân 10.000. Mô hình đạt 8,21458 và 8,78367. EGARCH đạt 8,35045 và 8,78239. Mức giảm tương ứng 1,63% và −0,015%, dưới ngưỡng 2% ở cả hai kỳ. Mức giảm so với EGARCH–Informer chạy lại là 13,01% và 6,45%. So với mặt nạ tĩnh là 1,62% và 1,88%. Giá trị p nhỏ nhất sau Holm là 0,286 trong tám kiểm định DM hai phía trên chênh lệch sai số bình phương, với Newey–West trễ 10.
- **Phân tích thăm dò** trên bốn chỉ số đã dùng để hình thành giả thuyết. Huấn luyện mạng bằng 2015–2021, chọn epoch bằng 2022. Tính riêng 2024 và 2025 đến 18/12/2026. Trong 16 so sánh, RMSE thấp hơn EGARCH 5 lần, thấp hơn bản chạy lại của paper 9 lần, thấp hơn bản tĩnh 8 lần. Duy nhất VN30 năm 2024 t+5 đạt ngưỡng giảm 2% so với EGARCH. MLP 22 vẫn tốt hơn Adaptive ở trường hợp này. Sang giai đoạn sau, mức giảm so với EGARCH tại VN30 t+5 chỉ còn 0,58%.
- **Mức thích nghi** khá nhỏ trên S&P 500 năm 2024 ở t+1. Phân vị 5% và 95% của tổng trọng số hai phiên mới nhất là 8,86% và 9,60%, gần tỷ lệ chia đều 2/22 = 9,09%. Đây là hệ số đầu vào, chưa đo đóng góp cuối cùng của từng phiên.

## Dữ liệu và giới hạn

Dữ liệu gần đây và dự báo đối chứng được lấy từ [benchmark](../benchmark/README.md) và [experts](../experts/README.md). VN30 dùng VIX Mỹ gần nhất trước ngày lập dự báo. Các chỉ số Mỹ dùng VIX, VXN hoặc VXD cùng ngày. Lịch sử bổ sung lưu tại [S&P 500](results/sp500_history/GSPC.csv) và [VIX](results/sp500_history/VIX.csv) từ Yahoo Finance. Bỏ các dòng VIX trống của ngày nghỉ, kiểm tra có VIX đúng ngày cho mọi phiên S&P 500.

**Điều chỉnh số học sau khi chốt thiết kế.** Hai lần ước lượng EGARCH lịch sử có hệ số cực lớn gây tràn số. Khi bộ ước lượng không hội tụ, có hệ số không hữu hạn hoặc độ lớn trên 10, chạy lại từ ba điểm khởi tạo trên đúng lịch sử trước ngày dự báo, lấy nghiệm ổn định có log-likelihood cao nhất. [Nhật ký](results/sp500_history/retries.csv) ghi hai ngày 02/10/1997 và 10/01/2007. Không bỏ ngày đích nào. Cơ chế thử lại chỉ bật cho dữ liệu bổ sung. Đây là kiểm tra lịch sử, chưa có mẫu tương lai sau khi khóa mô hình.

## Chạy lại

Dùng môi trường Python của benchmark. Trong thư mục này chạy lần lượt các lệnh dưới đây. Khi đã có tệp dự báo có thể bắt đầu từ lệnh thứ hai.

~~~powershell
python train.py
python evaluate_al.py
python check.py
python report.py
~~~

Đã kiểm tra 194 dòng điểm, nạp lại 60 mạng có mặt nạ từ tệp trọng số, khớp nhãn với giá và ngày gốc, thay đổi dữ liệu sau một ngày cắt cho từng thị trường và chân trời rồi xác nhận đầu vào mạng lập trước đó giữ nguyên. MSE nhân 100 triệu, RMSE và MAE nhân 10.000. Các cột có hậu tố `_decimal` lưu giá trị gốc.
