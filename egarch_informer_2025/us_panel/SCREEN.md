# Khảo sát mô hình của dự án trên bộ cổ phiếu Mỹ

[Mở bảng 33 cấu hình](results/screen/comparison.html) · [CSV](results/screen/comparison.csv) · [Đối chiếu nhiều lần khởi tạo](results/screen/gate_mean.csv) · [Theo năm](results/screen/gate_yearly.csv)

## Dữ liệu và mục tiêu

Nguồn là [kho của Ye và Borde](https://github.com/JunyiYe/rg-resmoe/tree/5012deb5c6c376a85c31f55234df2ede4ac9ff3f), [paper RG-ResMoE](https://arxiv.org/abs/2608.12251), [VIX trong dự án](../../data/raw/vix.csv) và [quy trình tạo nhãn đã kiểm tra](README.md). 1.027 cổ phiếu Mỹ. Mỗi ngày dự báo độ lệch chuẩn mẫu của lợi suất log 5 phiên tiếp theo nhân căn 252. Mục tiêu khác bình phương lợi suất riêng phiên t+5 ở [thí nghiệm chỉ số trước](../benchmark/PROTOCOL.md).

Lịch kiểm tra từ 17/04/2018 đến 21/10/2025. Mỗi cửa sổ có 504 ngày phát triển và 63 ngày kiểm tra. Cùng 1.926.926 cặp cổ phiếu–ngày trên 30 cửa sổ. Kết quả thăm dò vì đã xem nhiều mô hình trên cùng mẫu. Tuyệt đối không suy ra hiệu quả giao dịch hay hiệu quả trên VN30 từ bảng này.

## 33 cấu hình

- 7 cấu hình dùng lại dự báo của [thí nghiệm trước](README.md) gồm Persistence, HAR, Ridge, Ridge (+z), MLP-S, RG-ResMoE, MoE_original. Với mạng nơ-ron, lấy seed 0 để so sánh một lần chạy. MoE_original là MoE 2/5/22 dùng toàn bộ tập huấn luyện theo lịch cũ.
- 15 cấu hình từ [benchmark](../benchmark/learn.py), [mạng EGARCH–Informer của dự án](../networks.py) và [các biến thể độ dài lịch sử](../adaptive/train.py). [Mã sàng lọc](screen.py) dùng 428 ngày huấn luyện, 76 ngày xác thực. Seed 0. Mỗi mạng lấy đúng cùng 131.072 dòng ngẫu nhiên không hoàn lại trong phần huấn luyện của từng cửa sổ. Adam 0,004, 128 bước với batch 1.024, chọn theo MSE trên toàn phần xác thực ở bước 32, 64, 96 và 128. Các đầu vào được chuẩn hóa từ tập huấn luyện. MoE là bản 2/5/22 sàng lọc. MLP2, MLP5, MLP22 tách từng nhánh. Adaptive và Static thay đổi trọng số các dải thời gian. Chỉ 15 mạng này có cùng ngân sách cập nhật. Phiên bản EGARCH–Informer đã chuyển mục tiêu, lịch chạy và xử lý EGARCH nên không đại diện kết quả công bố trong [bài 2025](https://www.mdpi.com/2227-7390/13/19/3108).
- [EGARCH](panel_eg.py) và EWMA22. EGARCH(1,1,1) trung bình 0 ước lượng riêng bằng arch từ giá trước 26/12/2017. Chấp nhận 623 mã đủ lịch sử, hội tụ và đạt ngưỡng tham số trong code. 404 mã dùng trung vị từng tham số. Giữ tham số cố định, cập nhật trạng thái theo từng phiên. Chặn log phương sai lợi suất phần trăm trong [-5,6]. Dự báo 5 phiên dùng xấp xỉ theo đường log phương sai kỳ vọng. EGARCH–Informer, GRU_EG, LSTM_EG dùng lợi suất, phương sai dự báo một phiên và VIX. Các mạng khác dùng trị tuyệt đối lợi suất thay cho phương sai. EWMA22 dùng trọng số 0,94 trong 22 phiên.
- [5 dự báo thành phần và cây](panel_trees.py) gồm RF, ExtraTrees, HistGB, EWMA và Implied. Dùng đặc trưng của [benchmark cũ](../benchmark/compare.py). Mỗi cửa sổ chọn 32.768 dòng ngẫu nhiên từ 428 ngày huấn luyện cho cây, 32 cây với RF và ExtraTrees, 60 bước HistGB. EWMA dùng phương sai theo lợi suất với hệ số 0,94. Implied lấy VIX hiện tại nhân căn tỷ số giữa trung bình lợi suất bình phương năm hóa và trung bình VIX bình phương dạng thập phân của từng mã trên tối đa 252 quan sát vừa qua. Đây là ước lượng từ VIX thị trường, không phải biến động hàm ý lấy từ quyền chọn từng mã. EWMA và Implied có thể rất nhỏ ở đầu lịch sử một mã.
- [4 cách kết hợp](panel_gate.py) dùng [hàm tối ưu của dự án](../experts/gate.py). Equal lấy trung bình 4 **phương sai** rồi lấy căn. Intercept học trọng số không phụ thuộc trạng thái trong từng cửa sổ. Gate4 học trọng số theo tỷ lệ phương sai ngắn/dài, mức giảm giá chuẩn hóa, mức VIX so với lịch sử và độ phân tán của dự báo. 4 thành phần là EWMA, ExtraTrees, GRU, Implied. Gate3 bỏ Implied và tính lại độ phân tán. Mỗi cửa sổ học lại cổng bằng QLIKE từ tối đa 32.768 dự báo đã có nhãn trước ngày bắt đầu kiểm tra, lấy trong 8 cửa sổ vừa qua. Cửa sổ đầu dùng trọng số đều. Đây là phiên bản chuyển từ bài toán chỉ số sang dữ liệu nhiều cổ phiếu.

## Kiểm tra

[Chấm điểm](screen_score.py) kiểm tra mã, ngày, nhãn, đối chiếu Spearman với SciPy ở ba ngày mẫu và so lại 7 mốc cũ. [Tổng hợp](screen_report.py) xếp theo RMSE, tính IC, ICIR, RMSE, R² và QLIKE cùng quy ước [lượt trước](README.md). RMSE và R² xếp hạng tương đương khi cùng mẫu. QLIKE dùng tỷ số phương sai thực tế trên dự báo với sàn 0,0001 cho độ lệch chuẩn trước khi bình phương. [Bảng chấm lại](results/screen/comparison_boundary.csv) bỏ ít nhất 5 ngày đầu mỗi cửa sổ do nhãn cuối tập phát triển có thể chồng lên tập kiểm tra. Cách này chưa xử lý chồng nhãn nội bộ giữa huấn luyện và xác thực.

[Kiểm tra bổ sung](gate_check.py) chạy lại GRU với seed 1, 2 ngoài seed 0, giữ nguyên mẫu huấn luyện, cây và các thành phần xác định. Học lại cổng theo từng seed. Đối chiếu RG và MoE lịch cũ trên cùng ba seed. EGARCH–Informer chỉ có một seed. Lấy trung bình các chỉ số qua seed. Kiểm tra lại RMSE và QLIKE từ dự báo từng dòng, ngày nhãn cuối và tổng trọng số. Phạm vi without2020 chỉ chấm lại khi bỏ năm 2020, không thay đổi huấn luyện. [Kiểm định](results/screen/gate_tests.csv) so Gate4 trừ từng đối thủ theo ngày, trung bình qua seed, Newey–West trễ 4, hai phía, hiệu chỉnh Bonferroni cho 15 phép thử bổ sung. [Bảng sàng lọc](results/screen/paired.csv) dùng 192 phép thử riêng. Đây là phân tích sau khi xem kết quả. Không coi việc chọn mô hình tốt nhất trên cùng mẫu là xác nhận độc lập.

## Chạy lại

Sau [bước chuẩn bị dữ liệu và chạy 7 cấu hình cũ](README.md), chạy từ thư mục này. Dùng Python có arch và các thư viện của dự án. Cần giữ đúng thứ tự vì một số chương trình đợi tệp dự báo. Các dự báo trong `data/panel_runs/screen` được dùng lại nếu có. Khi đổi cấu hình, lưu bộ nhớ đệm cũ sang nơi khác trước khi chạy lại.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python panel_eg.py
python screen.py
python panel_trees.py
python screen_score.py
python repeat_gru.py
foreach ($k in 0,1,2) { python panel_gate.py $k }
python gate_check.py
python screen_report.py
```
