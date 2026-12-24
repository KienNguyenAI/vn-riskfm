# MoE 2/5/22 trên VN30 có gì mới?

Khảo sát có mục tiêu ngày 21/12/2026. Phạm vi gồm dự báo biến động, mô hình nhiều cửa sổ lịch sử, mạng chuyên gia có cổng học trọng số và ứng dụng VN30. Đây là khảo sát chọn lọc, chưa đủ để xác lập quyền ưu tiên học thuật.

## Thiết kế dự án

[Mixture trong learn.py](../benchmark/learn.py#L106-L115) dùng ba MLP độc lập đọc 2, 5, 22 phiên gần nhất. Mỗi nhánh đọc lợi suất, trị tuyệt đối lợi suất và VIX, có 12 nút GELU và đầu ra Softplus. Cổng đọc ba đặc trưng phiên cuối cùng với ba trung bình 22 phiên. Softmax sinh ba trọng số. Các nhánh và cổng cùng học bằng MSE. Với VN30, dùng VIX Mỹ đã có trước ngày dự báo. Hai kỳ t+1, t+5 có mạng riêng, đích là bình phương lợi suất log của đúng một phiên.

## Nghiên cứu liên quan

| Nguồn | Phần đã có tiền lệ | Khác biệt với dự án |
|---|---|---|
| [Corsi, HAR-RV, Journal of Financial Econometrics, 2009](https://academic.oup.com/jfec/article-abstract/7/2/174/856522) | Mô hình hóa biến động trên nhiều thang thời gian | Dùng thành phần biến động tổng hợp. Dự án đưa chuỗi từng phiên vào MLP. |
| [Guo và cộng sự, 2018, mục mô hình hỗn hợp](https://arxiv.org/pdf/1802.04065) | Dùng cổng biến thiên theo thời gian để phối hợp hai nguồn dự báo biến động | Nghiên cứu Bitcoin, dùng lịch sử biến động và sổ lệnh. Dự án phân nhánh theo độ dài lịch sử. |
| [GoG-LSTM, Financial Innovation, 2025, Hình 15 và Thuật toán 2](https://link.springer.com/article/10.1186/s40854-025-00875-9) | Dùng MoE có chuyên gia MLP để xử lý phụ thuộc thời gian thay đổi | Điều chỉnh các cổng bên trong LSTM. Dự án trộn ba dự báo đầu ra. |
| [He và cộng sự, RAVEN, arXiv 2026](https://arxiv.org/abs/2606.24062) | Phân chuyên gia theo các cửa sổ lịch sử lồng nhau | Độ dài thay đổi theo dữ liệu. Phần cổ phiếu dự báo lợi suất log tích lũy. |
| [Ye và Borde, RG-ResMoE, arXiv 2026](https://arxiv.org/abs/2608.12251) | Dùng trạng thái để phân trọng số cho chuyên gia dự báo biến động | Chuyên gia điều chỉnh phần dư cho dự báo nền, kiểm tra biến động thực hiện năm ngày trên nhiều cổ phiếu. |

Hai nguồn arXiv 2026 được sử dụng ở mức bản thảo. Chưa xác nhận tình trạng phản biện. Không so trực tiếp RMSE giữa những bài có biến đích khác nhau. Giữ [EGARCH–Informer 2025](https://www.mdpi.com/2227-7390/13/19/3108) làm đối chứng theo bài toán, với giới hạn của bản cài đặt lại.

## Kết quả đã kiểm tra

Mức giảm RMSE bằng 100 × (1 − RMSE MoE / RMSE đối chứng). Số âm nghĩa là MoE kém hơn. [Bảng đối chiếu theo cặp](results/ablation_pairs.csv) dùng các dòng market=vn30 và model=MoE. [Mã đối chứng](ablate.py) phân biệt NeuralEqual, ba nhánh học chung với trọng số đều, và SeparateEqual, ba mạng học riêng rồi lấy trung bình.

| Giai đoạn | Kỳ | EGARCH | EGARCH–Informer chạy lại | NeuralEqual | SeparateEqual |
|---|---|---:|---:|---:|---:|
| 2024 | +1 | 0,538% | 6,955% | −0,218% | 0,732% |
| 2024 | +5 | 3,254% | 6,444% | 0,054% | 0,560% |
| 2025–18/12/2026 | +1 | 0,011% | 2,305% | 0,190% | −1,124% |
| 2025–18/12/2026 | +5 | 0,916% | 0,325% | 0,039% | −0,186% |

Tám chênh lệch với EGARCH và EGARCH–Informer đều thuận lợi về RMSE. Chỉ một trong bốn mức giảm so với EGARCH đạt 2%. Giá trị p hai phía nhỏ nhất là 0,04822. Khi coi tám so sánh này là một nhóm và hiệu chỉnh Holm, p nhỏ nhất là 8 × 0,04822 ≈ 0,386. Phân tích bổ sung này chưa hiệu chỉnh cho toàn bộ quá trình thử và lựa chọn mô hình. Không phép so sánh thuận lợi nào với NeuralEqual có p chưa hiệu chỉnh dưới 0,05.

## Đánh giá của người tổng hợp

Chưa tìm thấy trong các tài liệu đã kiểm tra một bài trùng toàn bộ cấu hình trên VN30. Điểm có thể bảo vệ hiện nay là thiết kế và đánh giá một biến thể MoE đa cửa sổ, kèm thí nghiệm tách vai trò của cổng. Chưa đủ bằng chứng cho tuyên bố kiến trúc hoàn toàn mới hoặc cổng làm giảm sai số ổn định.

Câu hỏi tiếp theo là liệu cổng học trọng số có giúp hơn chia đều khi cùng số tham số và lịch cập nhật. Nên chốt trước phép so sánh với NeuralEqual, một MLP đơn có số tham số tương đương và biến thể 1/5/22 để cô lập vai trò của cửa sổ hai phiên. Kiểm tra trên mẫu chưa dùng để lựa chọn thiết kế.
