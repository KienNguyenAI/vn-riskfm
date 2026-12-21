# VN-RiskFM · Tổng hợp nghiên cứu dự báo biến động

**Kết luận đến 18/12/2026.** Adaptive Lookback cập nhật hằng năm cho RMSE thấp hơn EGARCH–Informer chạy lại ở 13/16 trường hợp, thấp hơn EGARCH ở 8/16 và giảm ít nhất 2% so với EGARCH ở 1/16. Dự án chưa chứng minh được lợi ích ổn định của phần kiến trúc mới. Giữ EGARCH làm mốc đối chứng chính và tạm dừng việc chọn mô hình cuối.

[Bảng điểm CSV](egarch_informer_2025/Tong_hop.csv) · [Bảng tương tác HTML](egarch_informer_2025/Tong_hop.html) · [Phân tích nguyên nhân](egarch_informer_2025/adaptive/CHAN_DOAN.md)

## 1. Câu hỏi nghiên cứu

Liệu việc tự điều chỉnh mức ảnh hưởng của các phiên gần và xa có giúp dự báo biến động tốt hơn EGARCH và mô hình lai trong bài [A Hybrid EGARCH–Informer Model with Consistent Risk Calibration for Volatility and CVaR Forecasting](https://www.mdpi.com/2227-7390/13/19/3108), *Mathematics* 13(19), 3108 (2025)?

Tại cuối phiên t, mô hình dự báo bình phương lợi suất log của riêng phiên t+1 hoặc t+5. Chẳng hạn, dự báo t+5 nhắm tới mức biến động trong ngày giao dịch thứ năm. Kết quả này không đo lợi nhuận mua bán, chiều tăng giảm hay hiệu quả CVaR.

- **Baseline** gồm trung bình 22 phiên, EWMA và EGARCH. EGARCH là mốc chính để đánh giá giá trị gia tăng.
- **Paper** trong các bảng là EGARCH–Informer do dự án cài đặt lại. Chưa tái lập chính xác điểm tác giả công bố. Xem [đối chiếu và khác biệt triển khai](egarch_informer_2025/README.md).
- **Dữ liệu** gồm S&P 500 và VIX, VN30 và VIX Mỹ gần nhất trước ngày dự báo, Nasdaq Composite và VXN, Dow Jones và VXD. Mạng được huấn luyện riêng theo thị trường và kỳ dự báo.
- **Mốc thời gian** của đợt mở rộng gồm huấn luyện 2015–2021, chọn vòng học bằng 2022, dùng 2023 cho bước chọn hoặc phối hợp mô hình, chấm riêng 2024 và 2025 đến 18/12/2026. Bản cập nhật hằng năm thay đổi lịch học. Các kết quả gần đây đã được xem khi hình thành giả thuyết tiếp theo.

## 2. Các bước đã thực hiện

| Giai đoạn | Công việc | Điều rút ra |
|---|---|---|
| [Đợt đầu](egarch_informer_2025/KET_QUA.md) | Chạy lại EGARCH–Informer trên S&P 500, sau đó VN30. Thử EGARCH + HAR chia đều và thích nghi. | Trọng số thích nghi chưa vượt ổn định phương án chia đều. |
| [Mở rộng](egarch_informer_2025/benchmark/README.md) | So 20 cấu hình và 3 tổ hợp, gồm mô hình thống kê, cây, GRU, LSTM, TCN và Transformer. | Mô hình dẫn đầu thay đổi theo kỳ dự báo và thị trường. |
| [Mixture of Experts](egarch_informer_2025/experts/README.md) | Kết hợp mạng dùng 2, 5, 22 phiên. Thử tiếp EWMA, Extra Trees, GRU và phương sai hàm ý. So với chia đều, tách nhánh và đổi hàm mất mát. | Bản bốn chuyên gia chỉ vượt chia đều ở 5/16 trường hợp. |
| [Adaptive Lookback](egarch_informer_2025/adaptive/README.md) | Học trọng số cho 2 phiên gần nhất, 3 phiên tiếp và 17 phiên còn lại trước khi đưa vào MLP. So với mặt nạ tĩnh và mạng đơn. | Cả 22 phiên vẫn được sử dụng. Chưa thấy lợi ích ổn định khi thay đổi trọng số mỗi ngày. |
| [Chẩn đoán](egarch_informer_2025/adaptive/CHAN_DOAN.md) | Cố định trọng số của mạng đã học, kéo dài 24 lượt huấn luyện và thực hiện 72 lượt huấn luyện lại theo năm. | Cập nhật cải thiện 9/16 trường hợp so với bản gốc, nhưng làm kém đi cả 4 trường hợp trên VN30. |

## 3. Kết quả chính

Mỗi trường hợp là một tổ hợp thị trường, kỳ dự báo và giai đoạn. Bốn thị trường × hai kỳ × hai giai đoạn tạo thành 16 trường hợp. Các trường hợp có liên hệ với nhau. Số lần thắng không phải tỷ lệ dự báo đúng.

| Đề xuất | RMSE thấp hơn paper chạy lại | Thấp hơn EGARCH | Giảm ít nhất 2% so với EGARCH |
|---|---:|---:|---:|
| MoE 2/5/22 | 11/16 | 6/16 | 1/16 |
| MoE 4 chuyên gia | 13/16 | 4/16 | 0/16 |
| Adaptive Lookback | 9/16 | 5/16 | 1/16 |
| Adaptive cập nhật hằng năm | 13/16 | 8/16 | 1/16 |

### S&P 500 và VN30

RMSE nhân 10.000, càng thấp càng tốt. In đậm mức thấp nhất trong bốn cột so sánh của từng dòng. Bản paper dưới đây dùng lịch học của đợt mở rộng.

| Thị trường | Giai đoạn | Kỳ | EGARCH | Paper chạy lại | Adaptive | Adaptive cập nhật |
|---|---|---|---:|---:|---:|---:|
| S&P 500 | 2024 | +1 | 1,16609 | 1,20479 | 1,19490 | **1,16597** |
| S&P 500 | 2024 | +5 | **1,20999** | 1,23740 | 1,22631 | 1,23244 |
| S&P 500 | 2025–2026 | +1 | 4,37579 | 4,51218 | 4,53550 | **4,35964** |
| S&P 500 | 2025–2026 | +5 | **4,57821** | 4,61130 | 4,62799 | 4,61550 |
| VN30 | 2024 | +1 | 1,97001 | 2,10588 | **1,95248** | 1,95373 |
| VN30 | 2024 | +5 | 2,02519 | 2,09425 | **1,95026** | 1,96759 |
| VN30 | 2025–2026 | +1 | **4,74092** | 4,85222 | 4,78253 | 4,79889 |
| VN30 | 2025–2026 | +5 | 5,00876 | **4,97904** | 4,97976 | 4,98895 |

Trên VN30 năm 2024 tại t+5, Adaptive giảm RMSE 3,70% so với EGARCH. Tuy nhiên MLP 22 phiên đạt 1,94918, tốt hơn Adaptive 1,95026. Chưa thể quy mức cải thiện cho cơ chế thích nghi. Trên S&P 500 năm 2024 tại t+1, bản cập nhật chỉ giảm khoảng 0,01% so với EGARCH.

### Kiểm tra hồi cứu riêng

Mạng học từ 1997 đến 2003, chọn vòng học bằng 2004 và kiểm tra 755 phiên S&P 500 giai đoạn 2006–2008. Adaptive gốc giảm RMSE 1,63% tại t+1 và tăng 0,015% tại t+5 so với EGARCH. Không đạt [ngưỡng 2% ở cả hai kỳ](egarch_informer_2025/adaptive/PROTOCOL.md). Trong [tám kiểm định Diebold–Mariano chính](egarch_informer_2025/adaptive/results/dm.csv), p nhỏ nhất sau hiệu chỉnh Holm là 0,286. Hai lần ước lượng EGARCH bất ổn số học đã được [chạy lại trên cùng lịch sử quá khứ](egarch_informer_2025/adaptive/results/sp500_history/retries.csv).

## 4. Vì sao kết quả thiếu ổn định?

1. **Trọng số thay đổi ít.** Khi giữ nguyên phần dự báo và thay trọng số mỗi ngày bằng trung bình tập học của chính mạng đó, bản thích nghi thắng bản cố định 6/8 lần ở t+1 và 0/8 ở t+5.
2. **Dấu hiệu quá khớp.** Ở vòng 10 so với vòng đã chọn, trung vị MSE tập học giảm 17,01%, MSE kiểm định tăng 5,51% và RMSE kiểm tra tăng 1,28%.
3. **Sai số tập trung vào ít phiên.** VN30 t+1 giai đoạn 2025–2026 có 296/487 phiên Adaptive sát thực tế hơn EGARCH. MAE thấp hơn 5,52% nhưng RMSE cao hơn 0,88%. Năm phiên biến động lớn nhất chiếm 74,07% tổng sai số bình phương của Adaptive. Điểm chính giữ đủ mọi phiên.
4. **Lịch cập nhật khác nhau.** EGARCH ước lượng lại sau mỗi 63 phiên. Mạng gốc giữ tham số cố định. Cập nhật mạng hằng năm thay đổi cả dữ liệu học lẫn năm chọn vòng, nên chưa tách được tác dụng riêng của kiến trúc.

## 5. Tra cứu và tái tạo

- [Tong_hop.csv](egarch_informer_2025/Tong_hop.csv) có 590 dòng và 46 nhãn cấu hình, bao gồm các lịch huấn luyện khác nhau. Số cấu hình có sẵn tùy thị trường và thời kỳ. Đợt đầu kết thúc sớm hơn nên chỉ gộp năm 2024. MSE nhân 100 triệu, RMSE và MAE nhân 10.000. Cột có hậu tố `_decimal` lưu điểm gốc.
- Tải [Tong_hop.html](egarch_informer_2025/Tong_hop.html) rồi mở bằng trình duyệt để lọc theo thị trường, giai đoạn, kỳ và chỉ số.
- Để tổng hợp lại từ các dự báo đã lưu, chạy `python egarch_informer_2025/summary.py` tại thư mục gốc với Python, NumPy và pandas. Để huấn luyện từ đầu, xem [hướng dẫn dữ liệu](README.md) và README của từng giai đoạn. Thư mục dữ liệu thô `data/` không nằm trong Git.

**Hướng tiếp theo đang cân nhắc** là dự báo tổng bình phương lợi suất trong 5 hoặc 10 phiên tới. Đây là mục tiêu khác, cần chọn bài báo đối chứng và bộ đánh giá riêng trước khi thử nghiệm.
