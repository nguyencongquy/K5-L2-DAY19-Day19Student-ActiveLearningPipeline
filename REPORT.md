# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** là `yolo26n.pt` pretrained trên COCO. Mỗi vòng khởi tạo lại từ cùng weight và dùng toàn bộ nhãn tích lũy. Cấu hình giữ ở 50 epoch, kích thước 640, batch 8 và `freeze=23`. Các vòng chạy bằng Ultralytics 8.4.215 và PyTorch 2.15.0 trên Apple M4 Pro (MPS).
- **Bộ test** gồm 30 ảnh, có 82 box `car`, 9 box `truck` và 12 box `pedestrian`. Nhãn test và SHA-256 được commit trước khi chạy baseline. Cả bốn phép đo dùng cùng bộ test.
- **Chọn vòng 0.** Dùng seed 42 để lấy luân phiên 20 ảnh từ bảy đoạn ghi. Sáu đoạn có ba ảnh và một đoạn có hai ảnh. Các ảnh cùng đoạn cách nhau ít nhất ba giây. Cách lấy này giúp bộ train ban đầu phủ nhiều bối cảnh và bớt lấy các frame liền kề.
- **Quy ước gán nhãn.** Giữ các quy tắc của lab. Ví dụ, pickup thùng thấp ở `d19_037.jpg` là `car`, chỉ ôm phần thân xe nhìn thấy. Bỏ rơ-moóc ở `d19_220.jpg` và người đang đạp xe ở `d19_253.jpg`. Sau hai vòng active learning, tập train có 50 ảnh với 148 box `car`, 14 box `truck` và 14 box `pedestrian`.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện theo lớp ở ngưỡng IoU 0,50. **mAP50** là trung bình AP50 của ba lớp có nhãn test. Precision, recall và F1 trong bảng dùng ngưỡng tin cậy 0,25.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.668 | 0.833 | 0.777 | 0.804 | 0.886 | 0.362 | 0.756 |
| round0 | 20 | 0.687 | 0.819 | 0.835 | 0.827 | 0.940 | 0.468 | 0.652 |
| round1 | 35 | 0.699 | 0.857 | 0.816 | 0.836 | 0.940 | 0.503 | 0.654 |
| round2 | 50 | 0.738 | 0.860 | 0.835 | 0.847 | 0.923 | 0.558 | 0.734 |

## 3. Từng vòng active learning

Số ảnh lấy từ `selections/roundN.txt`. Số chỉnh sửa lấy từ `labels/roundN.edits.json`. Cả hai vòng đều duyệt hết danh sách model chọn.

| Vòng | Ảnh đã duyệt / được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | Ảnh bất định tiêu biểu |
|---|---:|---|---|
| round1 | 15/15 | 49 / 13 / 1 / 12 / 12 | `d19_237.jpg`, điểm 0,8967. Xe ở bên phải chồng lên nhau sau bụi cây, ánh sáng thấp và một xe bị cắt ở mép ảnh. |
| round2 | 15/15 | 34 / 0 / 3 / 17 / 7 | `d19_141.jpg`, điểm 0,7900. Nhiều xe đỗ có phần thân dưới bị bụi cây che, khiến biên giữa các xe khó thấy. |

## 4. Phân tích

- **So với baseline COCO.** mAP50 tăng từ 0,668 lên 0,738 (+7,0 điểm phần trăm) sau vòng 2. AP50 của `car` tăng từ 0,886 lên 0,923, `truck` từ 0,362 lên 0,558, còn `pedestrian` giảm từ 0,756 xuống 0,734. AP50 của `car` ở vòng 2 thấp hơn 0,940 của vòng 1, dù mAP50 chung tăng.
- **Lớp cải thiện nhiều nhất và lớp yếu nhất.** `truck` tăng nhiều nhất (+19,6 điểm phần trăm) nhưng vẫn có AP50 thấp nhất ở vòng cuối. Số box truck ít và quy tắc phân biệt pickup thùng thấp với xe chuyên dụng có thể giải thích một phần. `Pedestrian` phục hồi từ 0,654 lên 0,734 sau vòng 2. Lớp này vẫn thấp hơn baseline, với 6/12 box test được tìm đúng ở ngưỡng tin cậy 0,25.
- **Bỏ sót ở `d19_024.jpg`.** Vòng 2 không có dự đoán `pedestrian` đạt ngưỡng 0,25 cho người bên mép trái. Box nhãn chỉ rộng khoảng 10 px, cao 22 px và nằm trong vùng tối.
- **Nhận nhầm ở `d19_037.jpg`.** Vòng 2 dự đoán pickup trắng là `truck` với độ tin cậy 0,963. Box chồng tốt lên nhãn `car` (IoU khoảng 0,95). Thùng hở dài và silhouette lớn có thể khiến model nhầm, trong khi quy tắc của lab xếp pickup thùng thấp vào `car`.

- **Khác biệt trong cách chọn ảnh.** Vòng 0 phủ cả bảy đoạn ghi bằng cách luân phiên. Mỗi lượt active learning chỉ chọn từ năm đoạn ghi và đưa vào các ca khó như xe chồng nhau, đuôi rơ-moóc và xe bị cắt ở mép. Tiêu chí bất định giúp tìm ca cần sửa nhưng không cân bằng lớp. Sau hai lượt, số box `car` tăng từ 35 lên 148, số box `pedestrian` tăng từ 7 lên 14.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi. Các ảnh trong cùng đoạn có thể chia sẻ góc nhìn và bối cảnh, còn lớp `truck` và `pedestrian` chỉ có 9 và 12 box. Vài lần nhận nhầm hoặc bỏ sót có thể làm AP50 của hai lớp biến động đáng kể. Kết quả phản ánh bộ test này và cần kiểm tra thêm trên các đoạn ghi mới trước khi suy rộng.
- Dừng ở vòng 2 vì đã hoàn thành hai lượt active learning của lab. Nếu có thêm hai giờ, ưu tiên rà các trường hợp người nhỏ hoặc che khuất, chạy vòng 3, rồi kiểm tra khả năng tổng quát hóa trên một bộ đánh giá từ đoạn ghi khác. Bộ test hiện tại sẽ giữ nguyên.
- MPS báo một phép toán trong quá trình huấn luyện chưa tất định. Chênh lệch nhỏ giữa các lần chạy lại có thể đến từ môi trường tính toán.
