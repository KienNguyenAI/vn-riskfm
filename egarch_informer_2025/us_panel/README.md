# Dự báo biến động 5 phiên trên cổ phiếu Mỹ

[Mở báo cáo](results/comparison.html) · [Điểm trung bình](results/scores.csv) · [Từng seed](results/per_seed.csv) · [Theo năm](results/yearly.csv)

## Nguồn

- [Bài báo, mục 4.3 và Bảng 3](https://arxiv.org/pdf/2608.12251#page=5). Đối chiếu RG-ResMoE với 30 lần khởi tạo công bố. IC, RMSE và R² là chỉ số chính. QLI được hiểu là QLIKE theo bài.
- [Dữ liệu và mã nguồn của tác giả](https://github.com/JunyiYe/rg-resmoe/tree/5012deb5c6c376a85c31f55234df2ede4ac9ff3f) trong `data/rg_resmoe`. [Bảng kết quả chi tiết](../../data/rg_resmoe/results/reference/final_metrics.txt) ghi R² và ICIR chính xác hơn bài báo, QLIKE được làm tròn hơn nên lấy QLIKE từ bài.
- [Mixture của dự án](../benchmark/learn.py) và [VIX của dự án](../../data/raw/vix.csv) (SHA256 3763634F30920240A87D3E8BB9D93FF3B6D0AACF41A501A4F662ECB7DE710EED). VIX được điền từ quan sát gần nhất trong quá khứ nếu thiếu. Đây là dữ liệu bổ sung của MoE.
- [Chuẩn bị đầu vào](prepare.py) kiểm tra lợi suất ngày hiện tại và độ lệch chuẩn mẫu của 5 lợi suất log tiếp theo nhân căn 252 từ giá điều chỉnh. Sau hai bước xử lý gốc, số dòng lần lượt là 2.467.476 và 2.433.585. Tập cuối gồm 1.027 mã trên 2.416 ngày, không phải chuỗi chỉ số S&P 500.

## Thiết kế

- [RG-ResMoE](run_rg.py) gọi trực tiếp [hàm huấn luyện gốc](../../data/rg_resmoe/src/train_rg_resmoe.py) từng cửa sổ, đồng thời ghi dự báo mạng nền MLP-S trước hiệu chỉnh. 4 chuyên gia, 16 nút ẩn, alpha 1, learning rate của mạng nền 0,03 và của chuyên gia 0,01.
- [MoE 2/5/22](run_moe.py) huấn luyện chung cho các mã, dùng lợi suất log, trị tuyệt đối lợi suất và VIX. Mỗi chuyên gia nhìn lại 2, 5 hoặc 22 phiên. Mục tiêu đều là 5 phiên tới. Chuẩn hóa bằng tập huấn luyện. Adam 0,004, MSE trên nhãn chia trung bình huấn luyện, tối đa 2.000 epoch, kiểm tra mỗi 5 epoch, dừng sau 50 epoch không cải thiện. Đây là so sánh hệ thống vì đầu vào và tối ưu khác nhau.
- [Đối chứng](linear.py) gồm Persistence dùng biến động 20 phiên, HAR dùng biến động 5/20/60 phiên, Ridge dùng 16 đặc trưng và Ridge (+z) thêm 2 biến trạng thái. Cả ba hồi quy dùng Ridge với alpha 1. Mô hình tuyến tính dùng cả 504 phiên, mạng nơ-ron chia 428 phiên huấn luyện và 76 phiên xác thực theo thời gian.
- Mỗi lần dịch 63 phiên, chấm 30 cửa sổ đủ 63 phiên. Bỏ đoạn lẻ cuối cho mọi mô hình, nên điểm đối chứng có thể lệch bảng tác giả. [Mã chấm](score.py) kiểm tra ngày, mã, nhãn giống nhau ở từng dự báo. Trung bình điểm qua các seed, không lấy trung bình dự báo rồi chấm. [Kiểm chứng](verify.py) đối chiếu IC ba cửa sổ với hàm tác giả và tính lại các chỉ số tổng hợp.
- `paper` dùng lịch gốc. Nhãn tại cuối tập phát triển có thể sử dụng giá thuộc đầu tập kiểm tra. `boundary_check` chỉ chấm sau khi bỏ 5 phiên đầu mỗi cửa sổ và qua ngày cuối của mọi nhãn phát triển. Đây là kiểm tra độ nhạy, chưa huấn luyện lại với khoảng cách giữa các tập. [Nhật ký cửa sổ](results/audit_0.csv) ghi mốc thời gian, số nhãn chồng lấn và trọng số cổng trung bình.
- [So sánh ghép cặp](results/paired.csv) lấy MoE trừ RG theo ngày, trung bình qua seed rồi dùng sai số chuẩn Newey–West trễ 4, kiểm định hai phía xấp xỉ chuẩn, chưa điều chỉnh đa kiểm định. Chênh lệch RMSE ở đây là trung bình chênh lệch RMSE ngày, khác với chênh lệch RMSE gộp. Không suy diễn hiệu quả giao dịch từ các chỉ số dự báo.

## Chạy lại

Từ thư mục gốc dự án với kho tác giả và VIX đã có, dùng PowerShell và môi trường Python có PyTorch, pandas, numpy, scipy, scikit-learn, pyarrow cùng các phụ thuộc kho tác giả. Máy thử nghiệm dùng RTX 3060 6 GB và PyTorch 2.7.1+cu118.

```powershell
Push-Location data/rg_resmoe
python src/build_panel.py
python src/add_regime_states.py
Pop-Location
Push-Location egarch_informer_2025/us_panel
python prepare.py
python linear.py
python run_rg.py 0 1 2
python run_moe.py 0 1 2
python score.py 0 1 2
python verify.py 0 1 2
python diagnose.py
python report.py
Pop-Location
```

Các tệp dự báo trong `data/panel_runs` và `results/daily_*.csv` được dùng lại nếu đã có. Khi thay đổi dữ liệu, cấu hình hoặc mã, lưu các thư mục đó và `results` sang nơi khác trước khi chạy lại từ đầu.
