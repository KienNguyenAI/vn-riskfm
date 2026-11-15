# VN-RiskFM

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
