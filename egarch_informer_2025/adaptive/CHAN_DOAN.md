# Vì sao Adaptive Lookback chưa vượt EGARCH ổn định?

**Kết luận** — Mạng thay đổi trọng số khá ít khi được chọn bằng dữ liệu kiểm định. Ép mạng học lâu hơn làm mức thay đổi lớn hơn, đồng thời tăng sai số kiểm định. Mặt khác, so sánh với EGARCH nhạy với một số phiên cực đoan và lịch cập nhật mô hình.

Đây là phân tích sau khi đã xem [kết quả gốc](Ket_qua.html). Có 16 trường hợp gần đây, gồm bốn thị trường × hai chân trời × hai giai đoạn (2024 và 2025 đến 18/12/2026). Các trường hợp có liên hệ với nhau. Số lần thắng là mô tả, không thay thế kiểm định. Hồi cứu S&P 500 2006–2008 được tách riêng. Sai số tính trên bình phương lợi suất log của đúng một phiên t+1 hoặc t+5.

## 1. Phần học trọng số thực sự đóng góp bao nhiêu?

Giữ nguyên toàn bộ mạng Adaptive đã huấn luyện, sau đó thay trọng số từng ngày bằng trọng số trung bình của chính mạng đó trên các đầu vào tập học. Mỗi lần khởi tạo có trọng số trung bình riêng. Đây là phép can thiệp trực tiếp lúc dự báo. Trong bảng trước, bản Static được huấn luyện lại từ đầu nên cả các hệ số MLP cũng có thể thay đổi.

| So với chính mạng đã cố định trọng số | t+1 | t+5 |
|---|---:|---:|
| Số trường hợp gần đây giảm RMSE | 6/8 | 0/8 |
| Trung vị mức giảm RMSE | +0,080% | −0,059% |
| S&P 500 giai đoạn 2006–2008 | +3,721% | +0,686% |

Trong 11/16 trường hợp, độ lớn thay đổi RMSE dưới 0,1%. Mức thay đổi dự báo tuyệt đối trung bình chia cho dự báo trung bình của bản cố định có trung vị chỉ 0,78%. Có 4/16 trường hợp mà chiều thay đổi RMSE khác nhau giữa ba seed. Không thể kết luận cơ chế thích nghi luôn vô ích. Hồi cứu 2006–2008 cho thấy tác dụng lớn hơn, nhất là ở t+1.

Thiết kế hiện tại luôn giữ cả 22 phiên. Mạng học ba hệ số nhân cho các nhóm 2, 3 và 17 phiên. Khi khởi tạo, tổng tỷ trọng lần lượt là 2/22, 3/22 và 17/22 nên mỗi phiên đều có hệ số bằng 1. Nếu các hệ số gần cố định, lớp tuyến tính đầu tiên của MLP có thể hấp thụ chúng vào trọng số từng cột. Do đó mạng dễ cho dự báo gần với MLP 22. Tỷ trọng đầu vào chưa phải thước đo trực tiếp ảnh hưởng của từng ngày tới dự báo.

**Kiểm tra giả thuyết ban đầu.** Xác định trạng thái biến động cao tại thời điểm lập dự báo bằng trung bình bình phương lợi suất 5 phiên vượt phân vị 90% của chính chỉ số này trên tập học. Trong trạng thái đó, MLP 2 phiên chỉ tốt hơn MLP 22 ở 5/16 trường hợp. Số quan sát mỗi nhóm biến động cao chỉ từ 6 đến 63. Điều này làm yếu giả thuyết cứ biến động mạnh thì dùng lịch sử ngắn, chưa bác bỏ mọi cách điều chỉnh độ dài.

[Điểm sau khi cố định trọng số](results/diagnosis/summary.csv) · [Từng seed](results/diagnosis/by_seed.csv) · [Theo trạng thái đã biết tại ngày dự báo](results/diagnosis/by_state.csv)

## 2. Mô hình có dừng quá sớm?

Tái chạy đúng 24 cấu hình (4 thị trường × 2 kỳ × 3 lần khởi tạo). Xác nhận dự báo tại vòng đã chọn khớp tệp lưu. Giữ lịch giảm tốc độ học và tiếp tục đến vòng 30, không dùng điểm kiểm tra để chọn lại mô hình. Vòng đã chọn nằm từ 1 đến 4, trung vị là 2.

| Mốc | Thay đổi MSE tập học | Thay đổi MSE kiểm định | Thay đổi RMSE kiểm tra |
|---|---:|---:|---:|
| Vòng 5 | −11,48% | +4,25% | +0,13% |
| Vòng 10 | −17,01% | +5,51% | +1,28% |
| Vòng 20 | −20,63% | +7,16% | +1,40% |
| Vòng 30 | −21,29% | +7,45% | +1,52% |

Tất cả số là trung vị của thay đổi tương đối so với vòng đã chọn. Hai cột MSE tính theo 24 lượt huấn luyện, cột RMSE theo 16 bộ dự báo đã gộp seed. Tại vòng 10, cả 24 lượt đều giảm lỗi học và tăng lỗi kiểm định. Sai số kiểm định tại vòng chọn vốn được tối thiểu hóa, nên bằng chứng bổ sung quan trọng là RMSE trên kiểm tra cũng tăng ở 11/16 trường hợp. Phù hợp với hiện tượng quá khớp. Hiệu ứng điều chỉnh lên dự báo tăng từ 0,78% lên 6,43% lúc này, nhưng ở t+5 vẫn thua bản cố định 8/8.

[Đường học của từng lần chạy](results/diagnosis/curves.csv) · [So sánh ở mỗi mốc](results/diagnosis/epochs.csv)

## 3. Vì sao thắng nhiều ngày vẫn thua RMSE?

VN30 t+1 giai đoạn 2025–2026 có 487 phiên. Adaptive sát thực tế hơn EGARCH ở 296 phiên, MAE thấp hơn 5,52% nhưng RMSE cao hơn 0,88%. Năm ngày có độ lớn lợi suất cao nhất chiếm 74,07% tổng sai số bình phương của Adaptive.

| Phiên đích | Thực tế | Adaptive | EGARCH | Chênh lệch sai số bình phương của Adaptive trừ EGARCH |
|---|---:|---:|---:|---:|
| 08/04/2025 | 44,919 | 2,798 | 4,202 | +116,34 |
| 10/04/2025 | 44,490 | 6,394 | 7,964 | +117,14 |

Bình phương lợi suất log được nhân 10.000, sai số bình phương nhân 100 triệu. Hai phiên này đóng góp tổng chênh lệch +233,47 (tính trước khi làm tròn). Tổng chênh lệch cả 487 phiên là +192,98. Gộp 485 phiên còn lại, Adaptive tốt hơn. Nguyên nhân trực tiếp ở hai phiên là cả hai mô hình dự báo quá thấp, Adaptive thấp hơn nữa. Với mục tiêu bình phương lợi suất, các ngày biến động rất lớn có thể chi phối MSE vì sai số bình phương chứa thành phần lợi suất lũy thừa bốn. Khi lấy hiệu hai sai số bình phương, thành phần chung đó triệt tiêu, nên cần xem cả chênh lệch dự báo như trong bảng.

Trên S&P 500 t+1 giai đoạn 2025–2026, năm phiên cực đoan chiếm 88,33% tổng sai số bình phương của Adaptive. Ngay cả khi tính thử trên phần còn lại, RMSE vẫn cao hơn EGARCH 2,62%. Như vậy các phiên cực đoan không giải thích hết kết quả. Mọi điểm chính vẫn giữ đầy đủ các phiên, việc phân nhóm theo kết quả thực tế chỉ để chẩn đoán sau dự báo.

[Dữ liệu từng ngày](results/diagnosis/days.csv) · Cột delta_sq dương khi EGARCH tốt hơn. Cột share_sq là tỷ trọng từ 0 đến 1.

## 4. Lịch cập nhật có ảnh hưởng không?

Mạng gốc dùng mẫu học đến 2021 và chọn vòng bằng 2022. EGARCH cập nhật phương sai mỗi phiên và ước lượng lại tham số sau mỗi 63 phiên. Thử huấn luyện lại mạng đầu mỗi năm 2024–2026, dùng năm trước để chọn vòng, lịch sử cũ hơn để học. Chuẩn hóa bằng mẫu học, loại nhãn chưa có tại thời điểm dự báo đầu tiên, giữ nguyên ba seed. Có 72 lần huấn luyện mới. Đây là kiểm tra độ nhạy, đồng thời thay đổi độ dài mẫu và năm chọn vòng. Lịch cập nhật hai họ mô hình vẫn khác nhau.

| S&P 500 t+1 | Mạng gốc | Học lại hằng năm | EGARCH |
|---|---:|---:|---:|
| 2024 | 1,19490 | 1,16597 | 1,16609 |
| 2025–2026 | 4,53550 | 4,35964 | 4,37579 |

Đơn vị là RMSE nhân 10.000. Bản cập nhật thắng bản gốc 9/16, thắng EGARCH 8/16 và thắng EGARCH–Informer cài đặt lại 13/16. Trên VN30, cập nhật làm kém đi cả 4 trường hợp. Chưa thể quy toàn bộ cải thiện cho kiến trúc. Giữ nguyên đánh giá chính và ngưỡng 2% của dự án. Chưa có lý do để chọn Adaptive Lookback làm mô hình cuối.

[Điểm sau cập nhật](results/diagnosis/refit.csv) · [Mốc khóa nhãn](results/diagnosis/refit_log.csv) · [Dự báo](results/diagnosis/refit_days.csv)

## Chạy lại

Từ thư mục adaptive với môi trường benchmark, giữ các tệp trọng số và kết quả gốc. Ba lệnh bên dưới chỉ ghi bảng chẩn đoán vào results/diagnosis.

~~~powershell
python diagnose.py
python epoch_probe.py
python refit_probe.py
~~~
