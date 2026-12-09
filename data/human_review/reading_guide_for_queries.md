# Tài liệu Đọc Tình huống Pháp lý để Tác giả Đặt Câu hỏi Thật (Human-in-the-Loop)

## Hướng dẫn nhanh (chỉ mất ~25–35 phút cho 30–60 câu)
1. Mở song song file này để đọc nhanh ý chính và mở file `my_real_queries_template.csv` (bằng Excel hoặc VS Code) để gõ câu hỏi vào cột **`your_question_1`**.
2. **Tại sao không hiển thị `raw_text` gốc ở đây?** Để bạn **không bị ảnh hưởng bởi câu chữ hàn lâm của luật**, giúp câu hỏi bạn gõ có ngôn ngữ tự nhiên ngoài đời thực (*low lexical overlap*).
3. **Cách đặt câu hỏi tốt nhất:**
   - Viết ngắn gọn **5–18 từ** theo đúng cách người dân hay hỏi (có thể lược chủ ngữ, dùng từ đời thường như *bằng lái, sổ đỏ, tông xe, quỵt tiền, đi tù, phạt bao nhiêu...*).
   - **Không nêu số Điều/Khoản** trong câu hỏi.
   - Với phần **Phần II (Đa điều luật — `MH_xx`)**: hãy đặt 1 câu hỏi tình huống chạm tới **cả 2 ý** (ví dụ vừa hỏi có được phép/vi phạm không theo Luật, vừa hỏi bị phạt bao nhiêu tiền hoặc có đi tù không theo Nghị định/BLHS).
   - Bạn không bắt buộc phải điền đủ cả 60 dòng: ưu tiên điền tối thiểu **20 dòng `test_benchmark`** và **15–20 dòng `train_seed`** (có cả `SH_` và `MH_`) là đủ chất liệu vàng cho Chặng 2!

---

## Phần I: 40 Chủ đề Đơn Điều luật (`Single-Hop`)

### `SH_01` | Giao thông đường bộ — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 18, Khoản 2 — Nghị định 168/2024/NĐ-CP
- **Ý chính tình huống:** Phạt tiền từ 200.000 đồng đến 300.000 đồng đối với người điều khiển xe mô tô, xe gắn máy không có hoặc không mang theo bảo hiểm bắt buộc, không mang theo đăng ký xe hoặc giấy phép lái xe khi kinh doanh vận tải.
- **Chế tài / Hệ quả:** Phạt tiền: 200.000 đồng đến 300.000 đồng
- **Gợi ý chủ đề:** _không mang bảo hiểm xe máy, không có bảo hiểm trách nhiệm dân sự, không mang đăng ký xe, không mang giấy phép lái xe, phạt tiền xe máy_

### `SH_02` | Giao thông đường bộ — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 13 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)
- **Ý chính tình huống:** Quy định về việc đi đúng làn đường, chuyển làn đường an toàn và phân chia làn đường cho các loại phương tiện khác nhau.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _làn đường, chuyển làn, đi đúng làn, xe thô sơ, xe cơ giới_

### `SH_03` | Giao thông đường bộ — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 56, Khoản 10 — Luật Đường bộ 2024 (35/2024/QH15)
- **Ý chính tình huống:** Quy định về loại hình kinh doanh vận tải hành khách theo hợp đồng bằng xe ô tô.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _vận tải theo hợp đồng, thuê xe, hợp đồng vận tải, xe chở khách, kinh doanh vận tải_

### `SH_04` | Giao thông đường bộ — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 5, Khoản 2 — Nghị định 168/2024/NĐ-CP
- **Ý chính tình huống:** Quy định thủ tục tước chứng chỉ hành nghề và nguyên tắc áp dụng khi bị xử phạt nhiều lỗi cùng lúc: nếu có lỗi bị tước bằng lái và lỗi bị trừ điểm thì chỉ áp dụng tước quyền sử dụng giấy phép lái xe.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _tước giấy phép lái xe, tước bằng lái, trừ điểm bằng lái, vừa tước bằng vừa trừ điểm, phạt nhiều lỗi cùng lúc_

### `SH_05` | Giao thông đường bộ — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 11, Khoản 3 — Nghị định 168/2024/NĐ-CP
- **Ý chính tình huống:** Người điều khiển, dẫn dắt vật nuôi hoặc điều khiển xe vật nuôi kéo đi vào đường cao tốc sẽ bị xử phạt hành chính.
- **Chế tài / Hệ quả:** Phạt tiền: 1.000.000 đồng đến 2.000.000 đồng
- **Gợi ý chủ đề:** _dắt vật nuôi vào cao tốc, chăn thả gia súc trên cao tốc, xe vật nuôi kéo vào cao tốc, phạt tiền chăn thả gia súc, vi phạm giao thông đường cao tốc_

### `SH_06` | Hình sự & Dân sự — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 222, Khoản 4 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Ý chính tình huống:** Quy định hình phạt bổ sung cho người phạm tội vi phạm quy định về đấu thầu gây hậu quả nghiêm trọng.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Cấm đảm nhiệm chức vụ hoặc làm công việc nhất định từ 01 năm đến 05 năm hoặc tịch thu một phần hoặc toàn bộ tài sản
- **Gợi ý chủ đề:** _vi phạm đấu thầu, hình phạt bổ sung, cấm làm việc, tịch thu tài sản_

### `SH_07` | Hình sự & Dân sự — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 329 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)
- **Ý chính tình huống:** Hội đồng xét xử ra quyết định tạm giam hoặc bắt tạm giam bị cáo sau khi tuyên án để bảo đảm thi hành án.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _bắt tạm giam, sau khi tuyên án, thi hành án, bị cáo, thời hạn tạm giam_

### `SH_08` | Hình sự & Dân sự — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 237, Khoản 2 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Ý chính tình huống:** Phạm tội vi phạm quy định về phòng ngừa, ứng phó, khắc phục sự cố môi trường làm chết người hoặc gây thiệt hại tài sản rất lớn.
- **Chế tài / Hệ quả:** Phạt tiền: 500.000.000 đồng đến 2.000.000.000 đồng | Phạt tù: 02 năm đến 07 năm
- **Gợi ý chủ đề:** _làm chết người, sự cố môi trường, thiệt hại lớn, phạt tiền, phạt tù_

### `SH_09` | Hình sự & Dân sự — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 191, Khoản 3 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)
- **Ý chính tình huống:** Điều tra viên phải giải thích trách nhiệm pháp lý về việc từ chối, trốn tránh khai báo hoặc khai báo gian dối cho người làm chứng và bị hại trước khi nhận biết giọng nói.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _giải thích trách nhiệm, khai báo gian dối, nhận biết giọng nói, điều tra viên, người làm chứng_

### `SH_10` | Hình sự & Dân sự — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 359, Khoản 4 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Ý chính tình huống:** Phạm tội giả mạo trong công tác với số lượng từ 11 giấy tờ giả trở lên hoặc để thực hiện tội phạm rất nghiêm trọng/đặc biệt nghiêm trọng.
- **Chế tài / Hệ quả:** Phạt tù: 12 năm đến 20 năm
- **Gợi ý chủ đề:** _giả mạo trong công tác, nhiều giấy tờ giả, tội phạm đặc biệt nghiêm trọng, phạt tù dài hạn_

### `SH_11` | Kinh tế – Doanh nghiệp – Đầu tư — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 57, Khoản 8 — Luật Doanh nghiệp 2020 (59/2020/QH14)
- **Ý chính tình huống:** Chủ tịch Hội đồng thành viên phải chịu trách nhiệm cá nhân về thiệt hại nếu không triệu tập họp theo đúng quy định.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Chịu trách nhiệm cá nhân về thiệt hại xảy ra đối với công ty và thành viên công ty
- **Gợi ý chủ đề:** _trách nhiệm cá nhân, thiệt hại, chủ tịch hội đồng thành viên, không triệu tập họp, bồi thường thiệt hại_

### `SH_12` | Kinh tế – Doanh nghiệp – Đầu tư — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 99, Khoản 2 — Luật Doanh nghiệp 2020 (59/2020/QH14)
- **Ý chính tình huống:** Quy định về quyền và nghĩa vụ của Chủ tịch công ty nhà nước trong việc đại diện chủ sở hữu.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _Chủ tịch công ty, doanh nghiệp nhà nước, quyền đại diện chủ sở hữu, Luật Doanh nghiệp, quản lý vốn nhà nước_

### `SH_13` | Kinh tế – Doanh nghiệp – Đầu tư — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 181, Khoản 2 — Luật Doanh nghiệp 2020 (59/2020/QH14)
- **Ý chính tình huống:** Quy định về nghĩa vụ của thành viên hợp danh, bao gồm trách nhiệm quản lý trung thực, bồi thường thiệt hại nếu vi phạm và trách nhiệm liên đới đối với các khoản nợ của công ty.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Bồi thường thiệt hại gây ra cho công ty
- **Gợi ý chủ đề:** _nghĩa vụ thành viên hợp danh, trách nhiệm liên đới, bồi thường thiệt hại, quản lý kinh doanh, trách nhiệm tài chính_

### `SH_14` | Kinh tế – Doanh nghiệp – Đầu tư — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 30, Khoản 3 — Luật Doanh nghiệp 2020 (59/2020/QH14)
- **Ý chính tình huống:** Cơ quan đăng ký kinh doanh giải quyết hồ sơ và cấp Giấy chứng nhận đăng ký doanh nghiệp mới trong thời hạn 03 ngày làm việc kể từ ngày nhận hồ sơ.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _thời hạn cấp giấy phép, 03 ngày làm việc, cơ quan đăng ký kinh doanh, xem xét hồ sơ_

### `SH_15` | Kinh tế – Doanh nghiệp – Đầu tư — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 168 — Luật Doanh nghiệp 2020 (59/2020/QH14)
- **Ý chính tình huống:** Quy định về số lượng, nhiệm kỳ, tiêu chuẩn bằng cấp và cơ cấu tổ chức của Ban kiểm soát trong công ty cổ phần.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _ban kiểm soát, kiểm soát viên, nhiệm kỳ kiểm soát viên, trưởng ban kiểm soát, cơ cấu công ty_

### `SH_16` | Y tế – Khám chữa bệnh — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 21, Khoản 3 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Quy định bắt buộc phải có phiên dịch và dịch hồ sơ bệnh án sang tiếng Việt khi người hành nghề nước ngoài sử dụng ngôn ngữ khác trong khám chữa bệnh.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _phiên dịch, hồ sơ bệnh án, dịch thuật y tế, ngôn ngữ khám bệnh, bác sĩ nước ngoài_

### `SH_17` | Y tế – Khám chữa bệnh — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 39 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Quy định các quyền cơ bản của người hành nghề y như được khám chữa bệnh theo phạm vi chuyên môn, quyết định phương pháp điều trị và tham gia tổ chức nghề nghiệp.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _quyền bác sĩ, phạm vi hành nghề, khám chữa bệnh, quyền người hành nghề_

### `SH_18` | Y tế – Khám chữa bệnh — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 57, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Quy định về các loại tiêu chuẩn chất lượng dùng để đánh giá dịch vụ kỹ thuật, chuyên khoa hoặc toàn bộ cơ sở khám bệnh, chữa bệnh.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _tiêu chuẩn chất lượng, cơ sở khám bệnh, chữa bệnh, Bộ Y tế, dịch vụ kỹ thuật_

### `SH_19` | Y tế – Khám chữa bệnh — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 86 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Quy định về đào tạo nhân lực, bồi dưỡng kiến thức cho lương y và cấp giấy chứng nhận hành nghề y học cổ truyền.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _lương y, đào tạo y học cổ truyền, giấy chứng nhận, bài thuốc gia truyền, nhân lực y tế_

### `SH_20` | Y tế – Khám chữa bệnh — *Đề thi Benchmark thật (`test_real_queries`)*
- **Tham chiếu:** Điều 3, Khoản 9 — Luật Phòng bệnh 2025 (114/2025/QH15)
- **Ý chính tình huống:** Nhà nước khuyến khích, hỗ trợ xây dựng các mô hình cộng đồng, trường học và nơi làm việc an toàn, khỏe mạnh.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _mô hình cộng đồng, trường học an toàn, nơi làm việc khỏe mạnh, hỗ trợ phòng bệnh_

### `SH_21` | Giao thông đường bộ — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 12, Khoản 5 — Nghị định 168/2024/NĐ-CP
- **Ý chính tình huống:** Người ngồi sau xe mô tô, xe gắn máy thực hiện các hành vi như bám kéo xe khác, mang vác vật cồng kềnh, đứng trên yên xe hoặc không đội mũ bảo hiểm đúng quy cách sẽ bị xử phạt.
- **Chế tài / Hệ quả:** Phạt tiền: 400.000 đồng đến 600.000 đồng
- **Gợi ý chủ đề:** _người ngồi sau xe máy, không đội mũ bảo hiểm, chở vật cồng kềnh, đứng trên yên xe, bám kéo xe khác_

### `SH_22` | Giao thông đường bộ — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 74 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)
- **Ý chính tình huống:** Giải thích các khái niệm về chỉ huy và điều khiển giao thông đường bộ thông qua các phương tiện, thiết bị và người có thẩm quyền.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _chỉ huy giao thông, điều khiển giao thông, phân luồng, đèn tín hiệu, quản lý giao thông_

### `SH_23` | Giao thông đường bộ — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 6, Khoản 2 — Nghị định 168/2024/NĐ-CP
- **Ý chính tình huống:** Phạt tiền từ 600.000 đồng đến 800.000 đồng đối với người điều khiển xe ô tô thực hiện hành vi chuyển làn không tín hiệu, chở quá người trên buồng lái, không nhường đường tại nơi giao nhau hoặc dừng, đỗ xe không đúng quy định.
- **Chế tài / Hệ quả:** Phạt tiền: 600.000 đồng đến 800.000 đồng
- **Gợi ý chủ đề:** _chuyển làn không xi nhan, dừng đỗ xe sai quy định, dừng xe nơi cấm dừng, không nhường đường, chở quá người buồng lái_

### `SH_24` | Giao thông đường bộ — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 9, Khoản 25 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)
- **Ý chính tình huống:** Nghiêm cấm hành vi khai báo gian dối hoặc cung cấp thông tin sai sự thật để trốn tránh trách nhiệm khi vi phạm giao thông.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _khai báo gian dối, trốn tránh trách nhiệm, cung cấp thông tin sai, vi phạm giao thông, trốn phạt_

### `SH_25` | Giao thông đường bộ — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 38, Khoản 1 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)
- **Ý chính tình huống:** Quy định các quyền của người trúng đấu giá biển số xe và xử lý kết quả trong trường hợp người trúng đấu giá qua đời.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _quyền người trúng đấu giá, đăng ký biển số, thừa kế biển số, hủy kết quả đấu giá, biển số xe_

### `SH_26` | Hình sự & Dân sự — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 270, Khoản 5 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Ý chính tình huống:** Người phạm tội điều động người không đủ điều kiện điều khiển phương tiện giao thông đường sắt có thể bị áp dụng hình phạt bổ sung cấm đảm nhiệm chức vụ hoặc hành nghề.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Cấm đảm nhiệm chức vụ, cấm hành nghề hoặc làm công việc nhất định từ 01 năm đến 05 năm
- **Gợi ý chủ đề:** _cấm hành nghề, cấm đảm nhiệm chức vụ, hình phạt bổ sung đường sắt, tai nạn đường sắt, phạm tội giao phương tiện_

### `SH_27` | Hình sự & Dân sự — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 263 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)
- **Ý chính tình huống:** Quy định nghĩa vụ của người phiên dịch trong việc dịch thuật cho người không biết tiếng Việt, người câm, người điếc tại phiên tòa.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _phiên dịch, người câm điếc, không biết tiếng Việt, phiên tòa hình sự_

### `SH_28` | Hình sự & Dân sự — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 324, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Ý chính tình huống:** Người thực hiện hành vi rửa tiền nhằm che giấu nguồn gốc bất hợp pháp của tiền, tài sản do phạm tội mà có sẽ bị phạt tù từ 01 năm đến 05 năm.
- **Chế tài / Hệ quả:** Phạt tù: 01 năm đến 05 năm
- **Gợi ý chủ đề:** _rửa tiền, che giấu tài sản, tiền do phạm tội, giao dịch tài chính bất hợp pháp, tội rửa tiền_

### `SH_29` | Hình sự & Dân sự — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 119, Khoản 4 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)
- **Ý chính tình huống:** Quy định không tạm giam phụ nữ có thai, nuôi con dưới 36 tháng tuổi, người già yếu hoặc bệnh nặng có lý lịch rõ ràng, trừ các trường hợp phạm tội đặc biệt hoặc có hành vi bỏ trốn, cản trở điều tra, xâm phạm an ninh quốc gia.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _không tạm giam, phụ nữ có thai, nuôi con dưới 36 tháng tuổi, người già yếu, bệnh nặng_

### `SH_30` | Hình sự & Dân sự — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 229, Khoản 3 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Ý chính tình huống:** Phạm tội vi phạm quy định về quản lý đất đai với diện tích đặc biệt lớn hoặc giá trị quyền sử dụng đất rất cao.
- **Chế tài / Hệ quả:** Phạt tù: 05 năm đến 12 năm
- **Gợi ý chủ đề:** _vi phạm đất đai, diện tích lớn, giá trị cao, phạt tù nặng, quản lý đất đai_

### `SH_31` | Kinh tế – Doanh nghiệp – Đầu tư — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 272 — Luật Thương mại 2005 (36/2005/QH11)
- **Ý chính tình huống:** Bên thuê không được tự ý sửa chữa hoặc thay đổi tình trạng hàng hóa nếu không có sự đồng ý của bên cho thuê; nếu vi phạm có thể phải khôi phục hoặc bồi thường.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Yêu cầu khôi phục tình trạng ban đầu hoặc bồi thường thiệt hại
- **Gợi ý chủ đề:** _sửa chữa hàng hóa, thay đổi tình trạng, bồi thường thiệt hại, khôi phục nguyên trạng, tự ý sửa chữa_

### `SH_32` | Kinh tế – Doanh nghiệp – Đầu tư — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 31, Khoản 5 — Luật Đầu tư 2025 (143/2025/QH15)
- **Ý chính tình huống:** Nhà đầu tư có thể được xem xét gia hạn thời hạn hoạt động của dự án khi hết hạn, trừ các dự án sử dụng công nghệ lạc hậu, gây ô nhiễm hoặc phải chuyển giao tài sản không bồi hoàn.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _gia hạn dự án, hết thời hạn hoạt động, gia hạn thời hạn đầu tư, dự án đầu tư_

### `SH_33` | Kinh tế – Doanh nghiệp – Đầu tư — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 266 — Luật Thương mại 2005 (36/2005/QH11)
- **Ý chính tình huống:** Quy định mức phạt và trách nhiệm bồi thường của thương nhân giám định khi cấp chứng thư sai do lỗi vô ý hoặc cố ý.
- **Chế tài / Hệ quả:** Phạt tiền: Không vượt quá mười lần thù lao dịch vụ giám định | Bổ sung/Khắc phục: Bồi thường thiệt hại phát sinh
- **Gợi ý chủ đề:** _kết quả giám định sai, phạt vi phạm, bồi thường thiệt hại, lỗi giám định, chứng thư giám định sai_

### `SH_34` | Kinh tế – Doanh nghiệp – Đầu tư — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 36, Khoản 2 — Luật Đầu tư 2025 (143/2025/QH15)
- **Ý chính tình huống:** Cơ quan đăng ký đầu tư có thẩm quyền chấm dứt hoặc chấm dứt một phần hoạt động của dự án đầu tư trong các trường hợp vi phạm hoặc theo quy định pháp luật.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _cơ quan đăng ký đầu tư, chấm dứt dự án, thu hồi đất, chậm tiến độ, giải thể doanh nghiệp_

### `SH_35` | Kinh tế – Doanh nghiệp – Đầu tư — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 295 — Luật Thương mại 2005 (36/2005/QH11)
- **Ý chính tình huống:** Bên vi phạm phải thông báo bằng văn bản về trường hợp miễn trách nhiệm và hậu quả; nếu không thông báo kịp thời thì phải bồi thường thiệt hại.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Bồi thường thiệt hại
- **Gợi ý chủ đề:** _thông báo vi phạm, miễn trách nhiệm, bồi thường thiệt hại, nghĩa vụ thông báo, hợp đồng thương mại_

### `SH_36` | Y tế – Khám chữa bệnh — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 19 — Luật Phòng bệnh 2025 (114/2025/QH15)
- **Ý chính tình huống:** Quy định về đối tượng phải cách ly y tế và hình thức cách ly; trường hợp không chấp hành sẽ bị cưỡng chế cách ly.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Cưỡng chế cách ly y tế
- **Gợi ý chủ đề:** _cách ly y tế, cưỡng chế cách ly, bệnh truyền nhiễm, cách ly tại nhà, quy định cách ly_

### `SH_37` | Y tế – Khám chữa bệnh — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 61, Khoản 3 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Khi cần hỗ trợ chuyên môn trong cấp cứu, cơ sở y tế phải thực hiện hội chẩn, đề nghị hỗ trợ, khám chữa bệnh từ xa hoặc chuyển viện phù hợp.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _hỗ trợ cấp cứu, hội chẩn, chuyển viện, khám chữa bệnh từ xa_

### `SH_38` | Y tế – Khám chữa bệnh — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 55 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Quy định các trường hợp cơ sở khám bệnh, chữa bệnh bị đình chỉ hoạt động từ 01 đến 24 tháng và điều kiện để được hoạt động trở lại.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Đình chỉ hoạt động từ 01 tháng đến 24 tháng
- **Gợi ý chủ đề:** _đình chỉ hoạt động, sự cố y khoa, cơ sở khám bệnh, thời hạn đình chỉ, khắc phục hậu quả_

### `SH_39` | Y tế – Khám chữa bệnh — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 121, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Chứng chỉ hành nghề cấp trước 01/01/2024 phải chuyển đổi sang giấy phép hành nghề theo lộ trình và gia hạn định kỳ 05 năm một lần.
- **Chế tài / Hệ quả:** Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
- **Gợi ý chủ đề:** _chứng chỉ hành nghề, giấy phép hành nghề, chuyển đổi chứng chỉ, gia hạn hành nghề, khám chữa bệnh_

### `SH_40` | Y tế – Khám chữa bệnh — *Mẫu dạy phong cách (`few-shot train_seed`)*
- **Tham chiếu:** Điều 56, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)
- **Ý chính tình huống:** Liệt kê các trường hợp cơ sở khám bệnh, chữa bệnh bị thu hồi giấy phép hoạt động do vi phạm quy định hoặc không duy trì điều kiện hoạt động.
- **Chế tài / Hệ quả:** Bổ sung/Khắc phục: Thu hồi giấy phép hoạt động
- **Gợi ý chủ đề:** _thu hồi giấy phép, vi phạm quy định, giả mạo hồ sơ, chấm dứt hoạt động, cơ sở y tế_

---

## Phần II: 20 Cặp Chủ đề Đa Điều luật (`Multi-Hop Cross-Article`)

### `MH_41` | Giao thông đường bộ (Cosine=0.81) — *Đề thi Multi-Hop thật (`test_benchmark`)*
- **2 Điều luật liên kết:** (1) Điều 62, Khoản 5 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 18, Khoản 11 — Nghị định 168/2024/NĐ-CP
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định các trường hợp giấy phép lái xe bị thu hồi như không đủ sức khỏe, cấp sai quy định hoặc không đến nhận bằng sau khi bị tạm giữ.  <-->  [Văn bản 2] Người điều khiển phương tiện thực hiện các hành vi vi phạm về điều kiện lái xe bị áp dụng hình thức xử phạt bổ sung là thu hồi giấy phép lái xe không do cơ quan có thẩm quyền cấp hoặc giấy phép lái xe không hợp lệ.
- **Chế tài / Hệ quả 2 vế:** [1] Bổ sung/Khắc phục: Thu hồi giấy phép lái xe  ||  [2] Bổ sung/Khắc phục: Thu hồi giấy phép lái xe không do cơ quan có thẩm quyền cấp, giấy phép lái xe không hợp lệ

### `MH_42` | Giao thông đường bộ (Cosine=0.7907) — *Đề thi Multi-Hop thật (`test_benchmark`)*
- **2 Điều luật liên kết:** (1) Điều 47, Khoản 1 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 36 — Nghị định 168/2024/NĐ-CP
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định các yêu cầu an toàn khi vận chuyển hành khách, hàng hóa bằng xe mô tô, xe gắn máy, xe thô sơ như kiểm tra xe, sắp xếp hàng hóa, không chở quá tải và có báo hiệu khi hàng vượt quá khổ.  <-->  [Văn bản 2] Xử phạt người điều khiển xe mô tô, xe gắn máy, xe thô sơ chở hàng hóa không đảm bảo an toàn, rơi vãi, cản trở tầm nhìn hoặc vượt quá khối lượng, kích thước cho phép.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Phạt tiền: 300.000 đồng đến 600.000 đồng

### `MH_43` | Giao thông đường bộ (Cosine=0.7855) — *Đề thi Multi-Hop thật (`test_benchmark`)*
- **2 Điều luật liên kết:** (1) Điều 57, Khoản 7 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 5, Khoản 1 — Nghị định 168/2024/NĐ-CP
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định các trường hợp giấy phép lái xe bị coi là không còn hiệu lực sử dụng.  <-->  [Văn bản 2] Quy định danh mục các loại giấy phép, chứng chỉ hành nghề bị tước quyền sử dụng có thời hạn trong lĩnh vực giao thông đường bộ.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_44` | Giao thông đường bộ (Cosine=0.9014) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 58, Khoản 2 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 51, Khoản 2 — Nghị định 168/2024/NĐ-CP
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định về việc phục hồi đủ 12 điểm cho giấy phép lái xe nếu trong 12 tháng không bị trừ thêm điểm.  <-->  [Văn bản 2] Quy định về việc tự động phục hồi điểm giấy phép lái xe sau 12 tháng kể từ ngày bị trừ điểm gần nhất nếu không có vi phạm mới.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_45` | Giao thông đường bộ (Cosine=0.8727) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 58, Khoản 1 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 12, Khoản 17 — Nghị định 168/2024/NĐ-CP
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định về hệ thống quản lý điểm giấy phép lái xe với tổng số 12 điểm và việc trừ điểm khi vi phạm giao thông.  <-->  [Văn bản 2] Người điều khiển phương tiện thực hiện các hành vi vi phạm quy định tại điểm a, điểm b khoản 11 Điều 12 sẽ bị trừ 02 điểm giấy phép lái xe.
- **Chế tài / Hệ quả 2 vế:** [1] Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe  ||  [2] Bổ sung/Khắc phục: Trừ 02 điểm giấy phép lái xe

### `MH_46` | Giao thông đường bộ (Cosine=0.8575) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 9, Khoản 25 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 12, Khoản 13 — Nghị định 168/2024/NĐ-CP
- **Tóm tắt 2 vế:** [Văn bản 1] Nghiêm cấm hành vi khai báo gian dối hoặc cung cấp thông tin sai sự thật để trốn tránh trách nhiệm khi vi phạm giao thông.  <-->  [Văn bản 2] Cá nhân hoặc tổ chức có hành vi không khai báo, khai báo gian dối hoặc cung cấp thông tin sai sự thật nhằm trốn tránh trách nhiệm khi bị phát hiện vi phạm giao thông sẽ bị xử phạt hành chính.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Phạt tiền: 30.000.000 đồng đến 32.000.000 đồng đối với cá nhân, 60.000.000 đồng đến 64.000.000 đồng đối với tổ chức

### `MH_47` | Giao thông đường bộ (Cosine=0.8517) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 46, Khoản 2 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 27, Khoản 3 — Nghị định 168/2024/NĐ-CP
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định xe ô tô kinh doanh vận tải kết hợp đưa đón học sinh phải có thiết bị ghi hình và cảnh báo chống bỏ quên trẻ em.  <-->  [Văn bản 2] Người điều khiển xe ô tô kinh doanh vận tải đưa đón học sinh, trẻ mầm non sẽ bị phạt tiền nếu xe thiếu thiết bị giám sát hành trình, thiếu thiết bị cảnh báo chống bỏ quên trẻ em, thiếu thiết bị ghi hình hoặc không có màu sơn, biển báo nhận diện theo quy định.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Phạt tiền: 3.000.000 đồng đến 5.000.000 đồng | Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe

### `MH_48` | Giao thông đường bộ (Cosine=0.7437) — *Đề thi Multi-Hop thật (`test_benchmark`)*
- **2 Điều luật liên kết:** (1) Điều 18, Khoản 8 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 263, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Tóm tắt 2 vế:** [Văn bản 1] Phạt tiền người điều khiển xe ô tô và các loại xe tương tự có giấy phép lái xe hết hạn dưới 1 năm, không mang giấy phép lái xe quốc gia phù hợp, hoặc sử dụng giấy phép lái xe không hợp lệ.  <-->  [Văn bản 2] Người có thẩm quyền điều động người không đủ điều kiện (không có bằng lái, say rượu, ma túy...) lái xe gây hậu quả chết người, thương tích nặng hoặc thiệt hại tài sản lớn.
- **Chế tài / Hệ quả 2 vế:** [1] Phạt tiền: 8.000.000 đồng đến 10.000.000 đồng | Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe  ||  [2] Phạt tiền: 20.000.000 đồng đến 100.000.000 đồng | Phạt tù: 01 năm đến 03 năm

### `MH_49` | Giao thông đường bộ (Cosine=0.8531) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 32, Khoản 15 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 264, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Tóm tắt 2 vế:** [Văn bản 1] Chủ xe ô tô, xe máy chuyên dùng giao xe cho người khác hoặc trực tiếp điều khiển xe vi phạm quy định về nồng độ cồn (theo khoản 7 Điều 21) sẽ bị xử phạt hành chính nặng.  <-->  [Văn bản 2] Chủ xe giao phương tiện cho người không có giấy phép lái xe, say rượu bia hoặc sử dụng ma túy gây hậu quả nghiêm trọng về người hoặc tài sản.
- **Chế tài / Hệ quả 2 vế:** [1] Phạt tiền: 30.000.000 đồng đến 40.000.000 đồng đối với cá nhân; 60.000.000 đồng đến 80.000.000 đồng đối với tổ chức | Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe  ||  [2] Phạt tiền: 10.000.000 đồng đến 50.000.000 đồng | Bổ sung/Khắc phục: Phạt cải tạo không giam giữ đến 03 năm

### `MH_50` | Giao thông đường bộ (Cosine=0.813) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 35 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 265, Khoản 2 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Tóm tắt 2 vế:** [Văn bản 1] Xử phạt vi phạm quy định về đua xe trái phép, tổ chức đua xe, cổ vũ đua xe trái phép, kèm theo hình thức tịch thu phương tiện và tước quyền sử dụng giấy phép lái xe.  <-->  [Văn bản 2] Tổ chức đua xe trái phép thuộc trường hợp tăng nặng (có từ 10 xe, cá cược, chống người thi hành công vụ, gây thương tích, thiệt hại tài sản...) bị phạt tiền hoặc phạt tù.
- **Chế tài / Hệ quả 2 vế:** [1] Phạt tiền: 1.000.000 đồng đến 100.000.000 đồng | Bổ sung/Khắc phục: Tịch thu phương tiện, tước quyền sử dụng giấy phép lái xe từ 22 tháng đến 24 tháng  ||  [2] Phạt tiền: 100.000.000 đến 500.000.000 đồng | Phạt tù: 03 năm đến 07 năm

### `MH_51` | Giao thông đường bộ (Cosine=0.7778) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 10 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 260, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định mức xử phạt đối với người đi bộ vi phạm các quy tắc giao thông đường bộ như đi sai phần đường, không chấp hành tín hiệu giao thông hoặc đi vào đường cao tốc.  <-->  [Văn bản 2] Người tham gia giao thông đường bộ vi phạm quy định an toàn giao thông gây chết người, thương tích nặng hoặc thiệt hại tài sản lớn.
- **Chế tài / Hệ quả 2 vế:** [1] Phạt tiền: 150.000 đồng đến 600.000 đồng  ||  [2] Phạt tiền: 30.000.000 đồng đến 100.000.000 đồng | Phạt tù: 01 năm đến 05 năm | Bổ sung/Khắc phục: Phạt cải tạo không giam giữ đến 03 năm

### `MH_52` | Kinh tế – Doanh nghiệp – Đầu tư (Cosine=0.837) — *Đề thi Multi-Hop thật (`test_benchmark`)*
- **2 Điều luật liên kết:** (1) Điều 546 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 182 — Luật Thương mại 2005 (36/2005/QH11)
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định các nghĩa vụ của bên nhận gia công như bảo quản nguyên vật liệu, giao sản phẩm đúng hạn và giữ bí mật thông tin.  <-->  [Văn bản 2] Liệt kê các quyền và nghĩa vụ của bên nhận gia công như cung ứng nguyên liệu, nhận thù lao và trách nhiệm pháp lý đối với hàng hóa gia công.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_53` | Kinh tế – Doanh nghiệp – Đầu tư (Cosine=0.7243) — *Đề thi Multi-Hop thật (`test_benchmark`)*
- **2 Điều luật liên kết:** (1) Điều 141 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 141 — Luật Thương mại 2005 (36/2005/QH11)
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định về phạm vi đại diện, quyền của người đại diện theo pháp luật và hạn chế đối với việc tự đại diện trong giao dịch dân sự.  <-->  [Văn bản 2] Giải thích khái niệm đại diện cho thương nhân là việc nhận ủy nhiệm để thực hiện hoạt động thương mại và hưởng thù lao.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_54` | Kinh tế – Doanh nghiệp – Đầu tư (Cosine=0.8727) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 446 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 49 — Luật Thương mại 2005 (36/2005/QH11)
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định về nghĩa vụ bảo hành của bên bán đối với vật mua bán trong thời hạn đã thỏa thuận hoặc theo quy định pháp luật.  <-->  [Văn bản 2] Bên bán có nghĩa vụ bảo hành hàng hóa theo thỏa thuận, thực hiện trong thời gian ngắn nhất và chịu chi phí bảo hành trừ khi có thỏa thuận khác.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_55` | Kinh tế – Doanh nghiệp – Đầu tư (Cosine=0.8625) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 444 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 45 — Luật Thương mại 2005 (36/2005/QH11)
- **Tóm tắt 2 vế:** [Văn bản 1] Bên bán phải đảm bảo quyền sở hữu tài sản không bị tranh chấp; nếu có tranh chấp, bên mua có quyền hủy hợp đồng và yêu cầu bồi thường.  <-->  [Văn bản 2] Bên bán có nghĩa vụ đảm bảo quyền sở hữu hợp pháp đối với hàng hóa đã bán và không bị tranh chấp bởi bên thứ ba.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_56` | Kinh tế – Doanh nghiệp – Đầu tư (Cosine=0.8574) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 517 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 78 — Luật Thương mại 2005 (36/2005/QH11)
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định nghĩa vụ của bên cung ứng dịch vụ về chất lượng công việc, bảo mật thông tin và trách nhiệm bồi thường thiệt hại.  <-->  [Văn bản 2] Quy định các nghĩa vụ cơ bản của bên cung ứng dịch vụ như thực hiện đúng thỏa thuận, bảo quản tài sản khách hàng và giữ bí mật thông tin.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_57` | Y tế – Khám chữa bệnh (Cosine=0.8691) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 105, Khoản 4 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 40, Khoản 3 — Luật Phòng bệnh 2025 (114/2025/QH15)
- **Tóm tắt 2 vế:** [Văn bản 1] Nhà nước khuyến khích các tổ chức và cá nhân cấp học bổng hoặc hỗ trợ tài chính cho người học nghề y.  <-->  [Văn bản 2] Nhà nước khuyến khích các tổ chức, cá nhân cấp học bổng hoặc trợ cấp cho người học các ngành y học dự phòng, y tế công cộng, dinh dưỡng.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_58` | Y tế – Khám chữa bệnh (Cosine=0.8546) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 5, Khoản 2 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 5, Khoản 4 — Luật Phòng bệnh 2025 (114/2025/QH15)
- **Tóm tắt 2 vế:** [Văn bản 1] Quy định về trách nhiệm quản lý nhà nước đối với hoạt động khám bệnh, chữa bệnh của Chính phủ, Bộ Y tế, Bộ Quốc phòng, Bộ Công an, các Bộ ngành và Ủy ban nhân dân các cấp.  <-->  [Văn bản 2] Các Bộ, cơ quan ngang Bộ và cơ quan thuộc Chính phủ có trách nhiệm thực hiện quản lý nhà nước về phòng bệnh theo chức năng, nhiệm vụ được giao.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_59` | Y tế – Khám chữa bệnh (Cosine=0.7963) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 9 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 17, Khoản 1 — Luật Phòng bệnh 2025 (114/2025/QH15)
- **Tóm tắt 2 vế:** [Văn bản 1] Người bệnh có quyền được thông tin về sức khỏe, phương pháp điều trị và được khám chữa bệnh an toàn.  <-->  [Văn bản 2] Quy định các quyền cơ bản của cá nhân trong phòng, chống bệnh truyền nhiễm như quyền được thông tin, khám chữa bệnh và bảo mật thông tin cá nhân.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)

### `MH_60` | Y tế – Khám chữa bệnh (Cosine=0.7878) — *Mẫu dạy Multi-Hop (`few-shot train_seed`)*
- **2 Điều luật liên kết:** (1) Điều 60, Khoản 5 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 17, Khoản 3 — Luật Phòng bệnh 2025 (114/2025/QH15)
- **Tóm tắt 2 vế:** [Văn bản 1] Cơ sở khám bệnh, chữa bệnh có trách nhiệm bảo đảm thực hiện đầy đủ quyền và nghĩa vụ của người bệnh và người hành nghề.  <-->  [Văn bản 2] Quy định quyền và trách nhiệm của cơ sở y tế, nhân viên y tế trong việc thực hiện các biện pháp phòng chống dịch, cách ly và báo cáo dịch bệnh.
- **Chế tài / Hệ quả 2 vế:** [1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)
