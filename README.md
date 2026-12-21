# VN-RiskFM

**[Đọc tổng hợp nghiên cứu và kết luận](TONG_HOP_NGHIEN_CUU.md)** · [590 dòng kết quả](egarch_informer_2025/Tong_hop.csv) · [Bảng tương tác tải về để mở trên trình duyệt](egarch_informer_2025/Tong_hop.html)

Đã đánh giá các mô hình dự báo biến động trên S&P 500, VN30, Nasdaq Composite và Dow Jones. Adaptive Lookback cập nhật hằng năm giảm RMSE so với EGARCH trong 8/16 trường hợp. Chưa có đủ bằng chứng để chọn kiến trúc này làm mô hình cuối.

**Hướng nghiên cứu chính** · [EGARCH–Informer 2025 trên S&P 500 rồi VN30](egarch_informer_2025/README.md) · [Kết quả RMSE, MAE, MSE](egarch_informer_2025/KET_QUA.md) · [Kế hoạch so sánh](egarch_informer_2025/PROTOCOL.md)

Các thử nghiệm GKYZ trượt 10 phiên và HAR trước đây được giữ làm tài liệu tham khảo. Hướng hiện tại dự báo bình phương lợi suất riêng của phiên t+1 và t+5.

Nghiên cứu và phát triển mô hình dự báo biến động và VaR của VN30 (xem đề cương `.docx`).

## Dữ liệu

```bash
pip install pandas requests
python scrape_data.py
```

Script tải dữ liệu từ 2015 đến hôm nay vào `data/` (không đưa lên git):

| File | Nội dung |
|---|---|
| `data/processed/vn30_panel.csv` | OHLCV và khối ngoại của VN30, ghép với S&P 500, Nasdaq, VIX, USD/VND trễ 1 phiên |
| `data/processed/vn30_stocks_panel.csv` | OHLCV (giá gốc và giá điều chỉnh) và khối ngoại của 30 mã thành phần |
| `data/raw/*.csv` | Dữ liệu gốc theo từng nguồn |

Nguồn: SSI (chỉ số VN30), VNDirect (cổ phiếu, khối ngoại), Yahoo Finance (dữ liệu Mỹ, USD/VND).

Hạn chế: khối ngoại chỉ có từ 08/2018; danh sách mã là rổ VN30 hiện tại (survivorship bias).
