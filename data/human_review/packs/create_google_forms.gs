/**
 * Tự động tạo 7 Google Forms thu thập câu hỏi pháp lý đời thường cho dự án Vietnam Legal AI.
 *
 * HƯỚNG DẪN CHẠY (chỉ mất ~1 phút):
 * 1. Mở https://script.new -> Xóa toàn bộ code mặc định và dán toàn bộ nội dung file này vào.
 * 2. Nhấn Ctrl+S để lưu dự án (đặt tên bất kỳ, vd: Vietnam_Legal_AI_Forms).
 * 3. Ở thanh trên cùng, chọn hàm `createAllLegalForms` -> bấm nút Run (Chạy).
 * 4. Cấp quyền Google Drive / Google Forms / Google Sheets khi Google hỏi (Advanced -> Go to ...).
 * 5. TẠO 1 LINK DUY NHẤT CHIA ĐỀ XOAY VÒNG CHO MỌI NGƯỜI:
 *    - Bấm nút màu xanh "Deploy" (Triển khai) góc trên phải -> "New deployment" (Tùy chọn triển khai mới).
 *    - Chọn loại: "Web app" (Ứng dụng web).
 *    - Execute as (Thực thi dưới tên): "Me" (Tôi).
 *    - Who has access (Người có quyền truy cập): "Anyone" (Bất kỳ ai).
 *    - Bấm "Deploy" -> Copy đúng 1 đường link Web app URL gửi cho cả nhóm!
 *    (Người 1 bấm -> tự mở Gói 01, Người 2 -> Gói 02, ..., Người 7 -> Gói 07, Người 8 -> quay lại Gói 01).
 *
 * SAU KHI MỌI NGƯỜI ĐIỀN XONG:
 * - Chọn hàm `exportAllResponsesToCsv` -> bấm Run để tự động xuất 1 file `google_forms_responses.csv`
 *   nằm trong thư mục `Vietnam_Legal_AI_Forms` trên Google Drive, tải về thả vào `data/human_review/` trên máy cá nhân.
 */

const PACKS_DATA = [
  {
    "pack_index": 1,
    "pack_name": "pack_01_mixed",
    "title": "Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói 01)",
    "items": [
      {
        "topic_id": "GT_SH_01",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 18, Khoản 2 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "Phạt tiền từ 200.000 đồng đến 300.000 đồng đối với người điều khiển xe mô tô, xe gắn máy không có hoặc không mang theo bảo hiểm bắt buộc, không mang theo đăng ký xe hoặc giấy phép lái xe khi kinh doanh vận tải.",
        "penalty_info": "Phạt tiền: 200.000 đồng đến 300.000 đồng"
      },
      {
        "topic_id": "GT_SH_08",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 25, Khoản 2 — Luật Đường bộ 2024 (35/2024/QH15)",
        "situation_summary": "Quy định chi tiết các nội dung tổ chức giao thông như phân làn, tốc độ, dừng đỗ, tải trọng và hệ thống báo hiệu.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_SH_12",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 9, Khoản 25 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
        "situation_summary": "Nghiêm cấm hành vi khai báo gian dối hoặc cung cấp thông tin sai sự thật để trốn tránh trách nhiệm khi vi phạm giao thông.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_07",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 160 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Người có hành vi lừa gạt, mua chuộc, cưỡng ép hoặc cản trở công dân thực hiện quyền bầu cử, ứng cử hoặc trưng cầu ý dân bị xử lý hình sự.",
        "penalty_info": "Phạt tù: 03 tháng đến 02 năm | Bổ sung/Khắc phục: Cấm đảm nhiệm chức vụ nhất định từ 01 năm đến 05 năm"
      },
      {
        "topic_id": "HS_SH_11",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 324, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Người thực hiện hành vi rửa tiền nhằm che giấu nguồn gốc bất hợp pháp của tiền, tài sản do phạm tội mà có sẽ bị phạt tù từ 01 năm đến 05 năm.",
        "penalty_info": "Phạt tù: 01 năm đến 05 năm"
      },
      {
        "topic_id": "KT_SH_06",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 105 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "Quy định về các thành phần cấu tạo nên một sản phẩm quảng cáo thương mại như hình ảnh, âm thanh, chữ viết.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_10",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 31, Khoản 5 — Luật Đầu tư 2025 (143/2025/QH15)",
        "situation_summary": "Nhà đầu tư có thể được xem xét gia hạn thời hạn hoạt động của dự án khi hết hạn, trừ các dự án sử dụng công nghệ lạc hậu, gây ô nhiễm hoặc phải chuyển giao tài sản không bồi hoàn.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_05",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 3, Khoản 9 — Luật Phòng bệnh 2025 (114/2025/QH15)",
        "situation_summary": "Nhà nước khuyến khích, hỗ trợ xây dựng các mô hình cộng đồng, trường học và nơi làm việc an toàn, khỏe mạnh.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_09",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 19 — Luật Phòng bệnh 2025 (114/2025/QH15)",
        "situation_summary": "Quy định về đối tượng phải cách ly y tế và hình thức cách ly; trường hợp không chấp hành sẽ bị cưỡng chế cách ly.",
        "penalty_info": "Bổ sung/Khắc phục: Cưỡng chế cách ly y tế"
      },
      {
        "topic_id": "YT_SH_16",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 88, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Khẳng định quyền của các tổ chức, cá nhân trong và ngoài nước được đề nghị thực hiện khám chữa bệnh nhân đạo hoặc không vì mục đích lợi nhuận tại Việt Nam.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_MH_04",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 58, Khoản 2 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 51, Khoản 2 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "[Văn bản 1] Quy định về việc phục hồi đủ 12 điểm cho giấy phép lái xe nếu trong 12 tháng không bị trừ thêm điểm.  <-->  [Văn bản 2] Quy định về việc tự động phục hồi điểm giấy phép lái xe sau 12 tháng kể từ ngày bị trừ điểm gần nhất nếu không có vi phạm mới.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_MH_03",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "(1) Điều 446 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 49 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "[Văn bản 1] Quy định về nghĩa vụ bảo hành của bên bán đối với vật mua bán trong thời hạn đã thỏa thuận hoặc theo quy định pháp luật.  <-->  [Văn bản 2] Bên bán có nghĩa vụ bảo hành hàng hóa theo thỏa thuận, thực hiện trong thời gian ngắn nhất và chịu chi phí bảo hành trừ khi có thỏa thuận khác.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      }
    ]
  },
  {
    "pack_index": 2,
    "pack_name": "pack_02_mixed",
    "title": "Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói 02)",
    "items": [
      {
        "topic_id": "GT_SH_02",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 13 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
        "situation_summary": "Quy định về việc đi đúng làn đường, chuyển làn đường an toàn và phân chia làn đường cho các loại phương tiện khác nhau.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_SH_13",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 38, Khoản 1 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
        "situation_summary": "Quy định các quyền của người trúng đấu giá biển số xe và xử lý kết quả trong trường hợp người trúng đấu giá qua đời.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_01",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 222, Khoản 4 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Quy định hình phạt bổ sung cho người phạm tội vi phạm quy định về đấu thầu gây hậu quả nghiêm trọng.",
        "penalty_info": "Bổ sung/Khắc phục: Cấm đảm nhiệm chức vụ hoặc làm công việc nhất định từ 01 năm đến 05 năm hoặc tịch thu một phần hoặc toàn bộ tài sản"
      },
      {
        "topic_id": "HS_SH_08",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 90, Khoản 1 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)",
        "situation_summary": "Quy định chi tiết các nguyên tắc và phương thức bảo quản nguyên vẹn vật chứng, tiền, tài sản, đồ vật trong quá trình tố tụng hình sự.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_12",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 119, Khoản 4 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)",
        "situation_summary": "Quy định không tạm giam phụ nữ có thai, nuôi con dưới 36 tháng tuổi, người già yếu hoặc bệnh nặng có lý lịch rõ ràng, trừ các trường hợp phạm tội đặc biệt hoặc có hành vi bỏ trốn, cản trở điều tra, xâm phạm an ninh quốc gia.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_07",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 46 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "Bên bán không được bán hàng vi phạm sở hữu trí tuệ; bên mua chịu trách nhiệm nếu vi phạm phát sinh từ yêu cầu kỹ thuật do bên mua cung cấp.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_11",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 266 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "Quy định mức phạt và trách nhiệm bồi thường của thương nhân giám định khi cấp chứng thư sai do lỗi vô ý hoặc cố ý.",
        "penalty_info": "Phạt tiền: Không vượt quá mười lần thù lao dịch vụ giám định | Bổ sung/Khắc phục: Bồi thường thiệt hại phát sinh"
      },
      {
        "topic_id": "YT_SH_06",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 47 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Quy định nghĩa vụ của người hành nghề y đối với xã hội như tham gia cấp cứu, giáo dục sức khỏe và chấp hành điều động trong tình trạng khẩn cấp, thiên tai, dịch bệnh.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_10",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 61, Khoản 3 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Khi cần hỗ trợ chuyên môn trong cấp cứu, cơ sở y tế phải thực hiện hội chẩn, đề nghị hỗ trợ, khám chữa bệnh từ xa hoặc chuyển viện phù hợp.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_MH_11",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 10 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 260, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "[Văn bản 1] Quy định mức xử phạt đối với người đi bộ vi phạm các quy tắc giao thông đường bộ như đi sai phần đường, không chấp hành tín hiệu giao thông hoặc đi vào đường cao tốc.  <-->  [Văn bản 2] Người tham gia giao thông đường bộ vi phạm quy định an toàn giao thông gây chết người, thương tích nặng hoặc thiệt hại tài sản lớn.",
        "penalty_info": "[1] Phạt tiền: 150.000 đồng đến 600.000 đồng  ||  [2] Phạt tiền: 30.000.000 đồng đến 100.000.000 đồng | Phạt tù: 01 năm đến 05 năm | Bổ sung/Khắc phục: Phạt cải tạo không giam giữ đến 03 năm"
      },
      {
        "topic_id": "KT_MH_02",
        "split_origin": "test_benchmark",
        "hop_type": "multi_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "(1) Điều 141 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 141 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "[Văn bản 1] Quy định về phạm vi đại diện, quyền của người đại diện theo pháp luật và hạn chế đối với việc tự đại diện trong giao dịch dân sự.  <-->  [Văn bản 2] Giải thích khái niệm đại diện cho thương nhân là việc nhận ủy nhiệm để thực hiện hoạt động thương mại và hưởng thù lao.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_MH_04",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "(1) Điều 60, Khoản 5 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 17, Khoản 3 — Luật Phòng bệnh 2025 (114/2025/QH15)",
        "situation_summary": "[Văn bản 1] Cơ sở khám bệnh, chữa bệnh có trách nhiệm bảo đảm thực hiện đầy đủ quyền và nghĩa vụ của người bệnh và người hành nghề.  <-->  [Văn bản 2] Quy định quyền và trách nhiệm của cơ sở y tế, nhân viên y tế trong việc thực hiện các biện pháp phòng chống dịch, cách ly và báo cáo dịch bệnh.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      }
    ]
  },
  {
    "pack_index": 3,
    "pack_name": "pack_03_mixed",
    "title": "Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói 03)",
    "items": [
      {
        "topic_id": "GT_SH_03",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 56, Khoản 10 — Luật Đường bộ 2024 (35/2024/QH15)",
        "situation_summary": "Quy định về loại hình kinh doanh vận tải hành khách theo hợp đồng bằng xe ô tô.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_SH_14",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 34, Khoản 1 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "Người điều khiển xe quá khổ, quá tải hoặc xe bánh xích không thực hiện đúng các quy định ghi trong giấy phép lưu hành sẽ bị xử phạt hành chính.",
        "penalty_info": "Phạt tiền: 3.000.000 đồng đến 5.000.000 đồng"
      },
      {
        "topic_id": "HS_SH_02",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 329 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)",
        "situation_summary": "Hội đồng xét xử ra quyết định tạm giam hoặc bắt tạm giam bị cáo sau khi tuyên án để bảo đảm thi hành án.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_13",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 229, Khoản 3 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Phạm tội vi phạm quy định về quản lý đất đai với diện tích đặc biệt lớn hoặc giá trị quyền sử dụng đất rất cao.",
        "penalty_info": "Phạt tù: 05 năm đến 12 năm"
      },
      {
        "topic_id": "KT_SH_01",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 57, Khoản 8 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Chủ tịch Hội đồng thành viên phải chịu trách nhiệm cá nhân về thiệt hại nếu không triệu tập họp theo đúng quy định.",
        "penalty_info": "Bổ sung/Khắc phục: Chịu trách nhiệm cá nhân về thiệt hại xảy ra đối với công ty và thành viên công ty"
      },
      {
        "topic_id": "KT_SH_08",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 108 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Quy định các trường hợp Trưởng Ban kiểm soát và Kiểm soát viên bị miễn nhiệm hoặc cách chức do không đủ điều kiện hoặc không hoàn thành nhiệm vụ.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_12",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 36, Khoản 2 — Luật Đầu tư 2025 (143/2025/QH15)",
        "situation_summary": "Cơ quan đăng ký đầu tư có thẩm quyền chấm dứt hoặc chấm dứt một phần hoạt động của dự án đầu tư trong các trường hợp vi phạm hoặc theo quy định pháp luật.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_07",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 22 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Người hành nghề y tế có trách nhiệm cập nhật kiến thức y khoa liên tục và cơ sở khám chữa bệnh phải tạo điều kiện cho việc này.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_11",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 55 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Quy định các trường hợp cơ sở khám bệnh, chữa bệnh bị đình chỉ hoạt động từ 01 đến 24 tháng và điều kiện để được hoạt động trở lại.",
        "penalty_info": "Bổ sung/Khắc phục: Đình chỉ hoạt động từ 01 tháng đến 24 tháng"
      },
      {
        "topic_id": "GT_MH_10",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 35 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 265, Khoản 2 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "[Văn bản 1] Xử phạt vi phạm quy định về đua xe trái phép, tổ chức đua xe, cổ vũ đua xe trái phép, kèm theo hình thức tịch thu phương tiện và tước quyền sử dụng giấy phép lái xe.  <-->  [Văn bản 2] Tổ chức đua xe trái phép thuộc trường hợp tăng nặng (có từ 10 xe, cá cược, chống người thi hành công vụ, gây thương tích, thiệt hại tài sản...) bị phạt tiền hoặc phạt tù.",
        "penalty_info": "[1] Phạt tiền: 1.000.000 đồng đến 100.000.000 đồng | Bổ sung/Khắc phục: Tịch thu phương tiện, tước quyền sử dụng giấy phép lái xe từ 22 tháng đến 24 tháng  ||  [2] Phạt tiền: 100.000.000 đến 500.000.000 đồng | Phạt tù: 03 năm đến 07 năm"
      },
      {
        "topic_id": "KT_MH_01",
        "split_origin": "test_benchmark",
        "hop_type": "multi_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "(1) Điều 546 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 182 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "[Văn bản 1] Quy định các nghĩa vụ của bên nhận gia công như bảo quản nguyên vật liệu, giao sản phẩm đúng hạn và giữ bí mật thông tin.  <-->  [Văn bản 2] Liệt kê các quyền và nghĩa vụ của bên nhận gia công như cung ứng nguyên liệu, nhận thù lao và trách nhiệm pháp lý đối với hàng hóa gia công.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_MH_03",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "(1) Điều 9 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 17, Khoản 1 — Luật Phòng bệnh 2025 (114/2025/QH15)",
        "situation_summary": "[Văn bản 1] Người bệnh có quyền được thông tin về sức khỏe, phương pháp điều trị và được khám chữa bệnh an toàn.  <-->  [Văn bản 2] Quy định các quyền cơ bản của cá nhân trong phòng, chống bệnh truyền nhiễm như quyền được thông tin, khám chữa bệnh và bảo mật thông tin cá nhân.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      }
    ]
  },
  {
    "pack_index": 4,
    "pack_name": "pack_04_mixed",
    "title": "Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói 04)",
    "items": [
      {
        "topic_id": "GT_SH_04",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 5, Khoản 2 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "Quy định thủ tục tước chứng chỉ hành nghề và nguyên tắc áp dụng khi bị xử phạt nhiều lỗi cùng lúc: nếu có lỗi bị tước bằng lái và lỗi bị trừ điểm thì chỉ áp dụng tước quyền sử dụng giấy phép lái xe.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_SH_15",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 89, Khoản 4 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
        "situation_summary": "Người đang học hoặc đã đào tạo lái xe trước khi Luật có hiệu lực sẽ được sát hạch và cấp giấy phép lái xe theo hạng mới.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_03",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 237, Khoản 2 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Phạm tội vi phạm quy định về phòng ngừa, ứng phó, khắc phục sự cố môi trường làm chết người hoặc gây thiệt hại tài sản rất lớn.",
        "penalty_info": "Phạt tiền: 500.000.000 đồng đến 2.000.000.000 đồng | Phạt tù: 02 năm đến 07 năm"
      },
      {
        "topic_id": "HS_SH_14",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 169, Khoản 2 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)",
        "situation_summary": "Việc chuyển vụ án ra ngoài phạm vi tỉnh, thành phố trực thuộc trung ương hoặc ngoài phạm vi quân khu do Viện kiểm sát cấp tỉnh hoặc cấp quân khu quyết định.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_02",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 99, Khoản 2 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Quy định về quyền và nghĩa vụ của Chủ tịch công ty nhà nước trong việc đại diện chủ sở hữu.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_13",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 295 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "Bên vi phạm phải thông báo bằng văn bản về trường hợp miễn trách nhiệm và hậu quả; nếu không thông báo kịp thời thì phải bồi thường thiệt hại.",
        "penalty_info": "Bổ sung/Khắc phục: Bồi thường thiệt hại"
      },
      {
        "topic_id": "YT_SH_01",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 21, Khoản 3 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Quy định bắt buộc phải có phiên dịch và dịch hồ sơ bệnh án sang tiếng Việt khi người hành nghề nước ngoài sử dụng ngôn ngữ khác trong khám chữa bệnh.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_08",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 40, Khoản 4 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Người hành nghề được từ chối khám bệnh nếu bệnh nhân yêu cầu phương pháp điều trị không phù hợp với quy định chuyên môn kỹ thuật.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_12",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 121, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Chứng chỉ hành nghề cấp trước 01/01/2024 phải chuyển đổi sang giấy phép hành nghề theo lộ trình và gia hạn định kỳ 05 năm một lần.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_MH_08",
        "split_origin": "test_benchmark",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 18, Khoản 8 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 263, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "[Văn bản 1] Phạt tiền người điều khiển xe ô tô và các loại xe tương tự có giấy phép lái xe hết hạn dưới 1 năm, không mang giấy phép lái xe quốc gia phù hợp, hoặc sử dụng giấy phép lái xe không hợp lệ.  <-->  [Văn bản 2] Người có thẩm quyền điều động người không đủ điều kiện (không có bằng lái, say rượu, ma túy...) lái xe gây hậu quả chết người, thương tích nặng hoặc thiệt hại tài sản lớn.",
        "penalty_info": "[1] Phạt tiền: 8.000.000 đồng đến 10.000.000 đồng | Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe  ||  [2] Phạt tiền: 20.000.000 đồng đến 100.000.000 đồng | Phạt tù: 01 năm đến 03 năm"
      },
      {
        "topic_id": "GT_MH_09",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 32, Khoản 15 — Nghị định 168/2024/NĐ-CP  +  (2) Điều 264, Khoản 1 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "[Văn bản 1] Chủ xe ô tô, xe máy chuyên dùng giao xe cho người khác hoặc trực tiếp điều khiển xe vi phạm quy định về nồng độ cồn (theo khoản 7 Điều 21) sẽ bị xử phạt hành chính nặng.  <-->  [Văn bản 2] Chủ xe giao phương tiện cho người không có giấy phép lái xe, say rượu bia hoặc sử dụng ma túy gây hậu quả nghiêm trọng về người hoặc tài sản.",
        "penalty_info": "[1] Phạt tiền: 30.000.000 đồng đến 40.000.000 đồng đối với cá nhân; 60.000.000 đồng đến 80.000.000 đồng đối với tổ chức | Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe  ||  [2] Phạt tiền: 10.000.000 đồng đến 50.000.000 đồng | Bổ sung/Khắc phục: Phạt cải tạo không giam giữ đến 03 năm"
      },
      {
        "topic_id": "YT_MH_02",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "(1) Điều 5, Khoản 2 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 5, Khoản 4 — Luật Phòng bệnh 2025 (114/2025/QH15)",
        "situation_summary": "[Văn bản 1] Quy định về trách nhiệm quản lý nhà nước đối với hoạt động khám bệnh, chữa bệnh của Chính phủ, Bộ Y tế, Bộ Quốc phòng, Bộ Công an, các Bộ ngành và Ủy ban nhân dân các cấp.  <-->  [Văn bản 2] Các Bộ, cơ quan ngang Bộ và cơ quan thuộc Chính phủ có trách nhiệm thực hiện quản lý nhà nước về phòng bệnh theo chức năng, nhiệm vụ được giao.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      }
    ]
  },
  {
    "pack_index": 5,
    "pack_name": "pack_05_mixed",
    "title": "Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói 05)",
    "items": [
      {
        "topic_id": "GT_SH_05",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 11, Khoản 3 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "Người điều khiển, dẫn dắt vật nuôi hoặc điều khiển xe vật nuôi kéo đi vào đường cao tốc sẽ bị xử phạt hành chính.",
        "penalty_info": "Phạt tiền: 1.000.000 đồng đến 2.000.000 đồng"
      },
      {
        "topic_id": "GT_SH_09",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 12, Khoản 5 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "Người ngồi sau xe mô tô, xe gắn máy thực hiện các hành vi như bám kéo xe khác, mang vác vật cồng kềnh, đứng trên yên xe hoặc không đội mũ bảo hiểm đúng quy cách sẽ bị xử phạt.",
        "penalty_info": "Phạt tiền: 400.000 đồng đến 600.000 đồng"
      },
      {
        "topic_id": "GT_SH_16",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 32, Khoản 3 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "Chủ xe mô tô, xe gắn máy bị xử phạt nếu không làm thủ tục sang tên, đổi biển số xe theo quy định hoặc lắp đặt thiết bị âm thanh, ánh sáng gây mất an toàn giao thông.",
        "penalty_info": "Phạt tiền: 800.000 đồng đến 1.000.000 đồng đối với cá nhân, 1.600.000 đồng đến 2.000.000 đồng đối với tổ chức"
      },
      {
        "topic_id": "HS_SH_04",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 191, Khoản 3 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)",
        "situation_summary": "Điều tra viên phải giải thích trách nhiệm pháp lý về việc từ chối, trốn tránh khai báo hoặc khai báo gian dối cho người làm chứng và bị hại trước khi nhận biết giọng nói.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_15",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 201 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Xử phạt hành vi cho vay lãi nặng trong giao dịch dân sự với mức lãi suất gấp nhiều lần quy định hoặc thu lợi bất chính lớn.",
        "penalty_info": "Phạt tiền: 50.000.000 đồng đến 1.000.000.000 đồng | Phạt tù: 06 tháng đến 03 năm | Bổ sung/Khắc phục: Phạt cải tạo không giam giữ đến 03 năm; phạt tiền bổ sung từ 30.000.000 đồng đến 100.000.000 đồng, cấm đảm nhiệm chức vụ hoặc hành nghề từ 01 năm đến 05 năm"
      },
      {
        "topic_id": "KT_SH_03",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 181, Khoản 2 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Quy định về nghĩa vụ của thành viên hợp danh, bao gồm trách nhiệm quản lý trung thực, bồi thường thiệt hại nếu vi phạm và trách nhiệm liên đới đối với các khoản nợ của công ty.",
        "penalty_info": "Bổ sung/Khắc phục: Bồi thường thiệt hại gây ra cho công ty"
      },
      {
        "topic_id": "KT_SH_14",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 46 — Luật Đầu tư 2025 (143/2025/QH15)",
        "situation_summary": "Quy định về Hệ thống thông tin quốc gia về đầu tư bao gồm các hệ thống thành phần, trách nhiệm xây dựng, vận hành và cập nhật thông tin của cơ quan nhà nước và nhà đầu tư.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_02",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 39 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Quy định các quyền cơ bản của người hành nghề y như được khám chữa bệnh theo phạm vi chuyên môn, quyết định phương pháp điều trị và tham gia tổ chức nghề nghiệp.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_13",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 56, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Liệt kê các trường hợp cơ sở khám bệnh, chữa bệnh bị thu hồi giấy phép hoạt động do vi phạm quy định hoặc không duy trì điều kiện hoạt động.",
        "penalty_info": "Bổ sung/Khắc phục: Thu hồi giấy phép hoạt động"
      },
      {
        "topic_id": "GT_MH_03",
        "split_origin": "test_benchmark",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 57, Khoản 7 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 5, Khoản 1 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "[Văn bản 1] Quy định các trường hợp giấy phép lái xe bị coi là không còn hiệu lực sử dụng.  <-->  [Văn bản 2] Quy định danh mục các loại giấy phép, chứng chỉ hành nghề bị tước quyền sử dụng có thời hạn trong lĩnh vực giao thông đường bộ.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_MH_07",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 46, Khoản 2 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 27, Khoản 3 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "[Văn bản 1] Quy định xe ô tô kinh doanh vận tải kết hợp đưa đón học sinh phải có thiết bị ghi hình và cảnh báo chống bỏ quên trẻ em.  <-->  [Văn bản 2] Người điều khiển xe ô tô kinh doanh vận tải đưa đón học sinh, trẻ mầm non sẽ bị phạt tiền nếu xe thiếu thiết bị giám sát hành trình, thiếu thiết bị cảnh báo chống bỏ quên trẻ em, thiếu thiết bị ghi hình hoặc không có màu sơn, biển báo nhận diện theo quy định.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Phạt tiền: 3.000.000 đồng đến 5.000.000 đồng | Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe"
      },
      {
        "topic_id": "YT_MH_01",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "(1) Điều 105, Khoản 4 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)  +  (2) Điều 40, Khoản 3 — Luật Phòng bệnh 2025 (114/2025/QH15)",
        "situation_summary": "[Văn bản 1] Nhà nước khuyến khích các tổ chức và cá nhân cấp học bổng hoặc hỗ trợ tài chính cho người học nghề y.  <-->  [Văn bản 2] Nhà nước khuyến khích các tổ chức, cá nhân cấp học bổng hoặc trợ cấp cho người học các ngành y học dự phòng, y tế công cộng, dinh dưỡng.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      }
    ]
  },
  {
    "pack_index": 6,
    "pack_name": "pack_06_mixed",
    "title": "Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói 06)",
    "items": [
      {
        "topic_id": "GT_SH_06",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 55, Khoản 1 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
        "situation_summary": "Xe ô tô tay lái bên phải của người nước ngoài hoặc xe cơ giới nước ngoài vào Việt Nam du lịch phải được cơ quan có thẩm quyền cấp phép.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_SH_10",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 74 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
        "situation_summary": "Giải thích các khái niệm về chỉ huy và điều khiển giao thông đường bộ thông qua các phương tiện, thiết bị và người có thẩm quyền.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_05",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 359, Khoản 4 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Phạm tội giả mạo trong công tác với số lượng từ 11 giấy tờ giả trở lên hoặc để thực hiện tội phạm rất nghiêm trọng/đặc biệt nghiêm trọng.",
        "penalty_info": "Phạt tù: 12 năm đến 20 năm"
      },
      {
        "topic_id": "HS_SH_09",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 270, Khoản 5 — Bộ luật Hình sự 2015 (100/2015/QH13)",
        "situation_summary": "Người phạm tội điều động người không đủ điều kiện điều khiển phương tiện giao thông đường sắt có thể bị áp dụng hình phạt bổ sung cấm đảm nhiệm chức vụ hoặc hành nghề.",
        "penalty_info": "Bổ sung/Khắc phục: Cấm đảm nhiệm chức vụ, cấm hành nghề hoặc làm công việc nhất định từ 01 năm đến 05 năm"
      },
      {
        "topic_id": "HS_SH_16",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 630, Khoản 3 — Bộ luật Dân sự 2015 (91/2015/QH13)",
        "situation_summary": "Người bị hạn chế thể chất hoặc không biết chữ khi lập di chúc phải có người làm chứng và thực hiện công chứng hoặc chứng thực.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_04",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 30, Khoản 3 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Cơ quan đăng ký kinh doanh giải quyết hồ sơ và cấp Giấy chứng nhận đăng ký doanh nghiệp mới trong thời hạn 03 ngày làm việc kể từ ngày nhận hồ sơ.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_15",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 165 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Người quản lý công ty phải thực hiện nhiệm vụ trung thực, cẩn trọng và trung thành; nếu vi phạm phải bồi thường thiệt hại và trả lại lợi ích đã nhận.",
        "penalty_info": "Bổ sung/Khắc phục: Bồi thường thiệt hại, trả lại lợi ích đã nhận"
      },
      {
        "topic_id": "YT_SH_03",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 57, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Quy định về các loại tiêu chuẩn chất lượng dùng để đánh giá dịch vụ kỹ thuật, chuyên khoa hoặc toàn bộ cơ sở khám bệnh, chữa bệnh.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_14",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 52, Khoản 2 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Quy định các điều kiện bắt buộc về pháp lý, cơ sở vật chất, thiết bị và nhân sự để được cấp mới giấy phép hoạt động khám chữa bệnh.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_MH_02",
        "split_origin": "test_benchmark",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 47, Khoản 1 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 36 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "[Văn bản 1] Quy định các yêu cầu an toàn khi vận chuyển hành khách, hàng hóa bằng xe mô tô, xe gắn máy, xe thô sơ như kiểm tra xe, sắp xếp hàng hóa, không chở quá tải và có báo hiệu khi hàng vượt quá khổ.  <-->  [Văn bản 2] Xử phạt người điều khiển xe mô tô, xe gắn máy, xe thô sơ chở hàng hóa không đảm bảo an toàn, rơi vãi, cản trở tầm nhìn hoặc vượt quá khối lượng, kích thước cho phép.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Phạt tiền: 300.000 đồng đến 600.000 đồng"
      },
      {
        "topic_id": "GT_MH_06",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 9, Khoản 25 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 12, Khoản 13 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "[Văn bản 1] Nghiêm cấm hành vi khai báo gian dối hoặc cung cấp thông tin sai sự thật để trốn tránh trách nhiệm khi vi phạm giao thông.  <-->  [Văn bản 2] Cá nhân hoặc tổ chức có hành vi không khai báo, khai báo gian dối hoặc cung cấp thông tin sai sự thật nhằm trốn tránh trách nhiệm khi bị phát hiện vi phạm giao thông sẽ bị xử phạt hành chính.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Phạt tiền: 30.000.000 đồng đến 32.000.000 đồng đối với cá nhân, 60.000.000 đồng đến 64.000.000 đồng đối với tổ chức"
      },
      {
        "topic_id": "KT_MH_05",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "(1) Điều 517 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 78 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "[Văn bản 1] Quy định nghĩa vụ của bên cung ứng dịch vụ về chất lượng công việc, bảo mật thông tin và trách nhiệm bồi thường thiệt hại.  <-->  [Văn bản 2] Quy định các nghĩa vụ cơ bản của bên cung ứng dịch vụ như thực hiện đúng thỏa thuận, bảo quản tài sản khách hàng và giữ bí mật thông tin.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      }
    ]
  },
  {
    "pack_index": 7,
    "pack_name": "pack_07_mixed",
    "title": "Vietnam Legal AI — Khảo sát Câu hỏi Pháp lý Thực tế (Gói 07)",
    "items": [
      {
        "topic_id": "GT_SH_07",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 12, Khoản 4 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)",
        "situation_summary": "Bộ trưởng Bộ Giao thông vận tải có trách nhiệm quy định chi tiết về tốc độ và khoảng cách an toàn cho xe cơ giới và xe máy chuyên dùng.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "GT_SH_11",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "Điều 6, Khoản 2 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "Phạt tiền từ 600.000 đồng đến 800.000 đồng đối với người điều khiển xe ô tô thực hiện hành vi chuyển làn không tín hiệu, chở quá người trên buồng lái, không nhường đường tại nơi giao nhau hoặc dừng, đỗ xe không đúng quy định.",
        "penalty_info": "Phạt tiền: 600.000 đồng đến 800.000 đồng"
      },
      {
        "topic_id": "HS_SH_06",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 86 — Bộ luật Dân sự 2015 (91/2015/QH13)",
        "situation_summary": "Quy định về thời điểm phát sinh, chấm dứt và phạm vi năng lực pháp luật dân sự của pháp nhân.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "HS_SH_10",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "hinh_su_dan_su",
        "domain_label": "Hình sự & Dân sự",
        "law_and_articles": "Điều 263 — Bộ luật Tố tụng hình sự 2015 (101/2015/QH13)",
        "situation_summary": "Quy định nghĩa vụ của người phiên dịch trong việc dịch thuật cho người không biết tiếng Việt, người câm, người điếc tại phiên tòa.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_05",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 168 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Quy định về số lượng, nhiệm kỳ, tiêu chuẩn bằng cấp và cơ cấu tổ chức của Ban kiểm soát trong công ty cổ phần.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "KT_SH_09",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 272 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "Bên thuê không được tự ý sửa chữa hoặc thay đổi tình trạng hàng hóa nếu không có sự đồng ý của bên cho thuê; nếu vi phạm có thể phải khôi phục hoặc bồi thường.",
        "penalty_info": "Bổ sung/Khắc phục: Yêu cầu khôi phục tình trạng ban đầu hoặc bồi thường thiệt hại"
      },
      {
        "topic_id": "KT_SH_16",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "Điều 196, Khoản 2 — Luật Doanh nghiệp 2020 (59/2020/QH14)",
        "situation_summary": "Các giao dịch giữa công ty mẹ và công ty con phải được thực hiện độc lập, bình đẳng như các chủ thể pháp lý riêng biệt.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_04",
        "split_origin": "test_benchmark",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 86 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Quy định về đào tạo nhân lực, bồi dưỡng kiến thức cho lương y và cấp giấy chứng nhận hành nghề y học cổ truyền.",
        "penalty_info": "Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      },
      {
        "topic_id": "YT_SH_15",
        "split_origin": "train_seed",
        "hop_type": "single_hop",
        "linh_vuc": "y_te",
        "domain_label": "Y tế – Khám chữa bệnh",
        "law_and_articles": "Điều 35, Khoản 1 — Luật Khám bệnh, chữa bệnh 2023 (15/2023/QH15)",
        "situation_summary": "Liệt kê các trường hợp giấy phép hành nghề bị thu hồi như giả mạo hồ sơ, không hành nghề liên tục 24 tháng hoặc vi phạm đạo đức.",
        "penalty_info": "Bổ sung/Khắc phục: Thu hồi giấy phép hành nghề."
      },
      {
        "topic_id": "GT_MH_01",
        "split_origin": "test_benchmark",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 62, Khoản 5 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 18, Khoản 11 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "[Văn bản 1] Quy định các trường hợp giấy phép lái xe bị thu hồi như không đủ sức khỏe, cấp sai quy định hoặc không đến nhận bằng sau khi bị tạm giữ.  <-->  [Văn bản 2] Người điều khiển phương tiện thực hiện các hành vi vi phạm về điều kiện lái xe bị áp dụng hình thức xử phạt bổ sung là thu hồi giấy phép lái xe không do cơ quan có thẩm quyền cấp hoặc giấy phép lái xe không hợp lệ.",
        "penalty_info": "[1] Bổ sung/Khắc phục: Thu hồi giấy phép lái xe  ||  [2] Bổ sung/Khắc phục: Thu hồi giấy phép lái xe không do cơ quan có thẩm quyền cấp, giấy phép lái xe không hợp lệ"
      },
      {
        "topic_id": "GT_MH_05",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "giao_thong",
        "domain_label": "Giao thông đường bộ",
        "law_and_articles": "(1) Điều 58, Khoản 1 — Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)  +  (2) Điều 12, Khoản 17 — Nghị định 168/2024/NĐ-CP",
        "situation_summary": "[Văn bản 1] Quy định về hệ thống quản lý điểm giấy phép lái xe với tổng số 12 điểm và việc trừ điểm khi vi phạm giao thông.  <-->  [Văn bản 2] Người điều khiển phương tiện thực hiện các hành vi vi phạm quy định tại điểm a, điểm b khoản 11 Điều 12 sẽ bị trừ 02 điểm giấy phép lái xe.",
        "penalty_info": "[1] Bổ sung/Khắc phục: Trừ điểm giấy phép lái xe  ||  [2] Bổ sung/Khắc phục: Trừ 02 điểm giấy phép lái xe"
      },
      {
        "topic_id": "KT_MH_04",
        "split_origin": "train_seed",
        "hop_type": "multi_hop",
        "linh_vuc": "kinh_te",
        "domain_label": "Kinh tế – Doanh nghiệp – Đầu tư",
        "law_and_articles": "(1) Điều 444 — Bộ luật Dân sự 2015 (91/2015/QH13)  +  (2) Điều 45 — Luật Thương mại 2005 (36/2005/QH11)",
        "situation_summary": "[Văn bản 1] Bên bán phải đảm bảo quyền sở hữu tài sản không bị tranh chấp; nếu có tranh chấp, bên mua có quyền hủy hợp đồng và yêu cầu bồi thường.  <-->  [Văn bản 2] Bên bán có nghĩa vụ đảm bảo quyền sở hữu hợp pháp đối với hàng hóa đã bán và không bị tranh chấp bởi bên thứ ba.",
        "penalty_info": "[1] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)  ||  [2] Quy định quyền / nghĩa vụ / điều kiện (không có khung phạt trực tiếp)"
      }
    ]
  }
];

const FORM_DESCRIPTION = [
  "Cảm ơn bạn đã hỗ trợ dự án nghiên cứu Vietnam Legal AI!",
  "",
  "HƯỚNG DẪN NHANH (chỉ mất 5-10 phút):",
  "1. KHÔNG bắt buộc trả lời hết tất cả các câu! Trong 12 tình huống dưới đây, bạn chỉ cần chọn 5-10 tình huống thấy gần gũi nhất và gõ câu hỏi (câu nào không thích cứ bỏ trống).",
  "2. Hãy đặt câu hỏi ngắn gọn (5-18 từ) đúng như cách bạn hay gõ hỏi Google/ChatGPT hoặc hỏi người quen (ví dụ: 'Quên mang bảo hiểm xe máy bị phạt bao nhiêu?', 'Bị trừ hết điểm bằng lái thì bao lâu được thi lại?').",
  "3. Không cần ghi số Điều/Khoản hay dùng từ ngữ quá hàn lâm.",
  "4. Ở Phần B (Đa điều luật), hãy thử đặt 1 câu hỏi chạm tới cả 2 ý được gợi ý."
].join("\n");

function createAllLegalForms() {
  const timestamp = Utilities.formatDate(new Date(), Session.getScriptTimeZone(), "yyyyMMdd_HHmm");
  const folderName = "Vietnam_Legal_AI_Forms_" + timestamp;
  const folder = DriveApp.createFolder(folderName);

  // Tạo 1 Google Sheet duy nhất gom câu trả lời của cả 7 Form (mỗi Form là 1 tab)
  const ss = SpreadsheetApp.create("Vietnam_Legal_AI_Responses_" + timestamp);
  const ssFile = DriveApp.getFileById(ss.getId());
  ssFile.moveTo(folder);

  // Lưu ID Spreadsheet vào Script Properties để hàm exportAllResponsesToCsv() tự tìm được
  PropertiesService.getScriptProperties().setProperty("RESPONSE_SHEET_ID", ss.getId());
  PropertiesService.getScriptProperties().setProperty("FORMS_FOLDER_ID", folder.getId());

  const formUrls = [];
  const linkLines = [
    "=== DANH SÁCH LINK GOOGLE FORMS — VIETNAM LEGAL AI ===",
    "Thư mục Drive: " + folderName,
    "Google Sheet tổng hợp câu trả lời: " + ss.getUrl(),
    ""
  ];

  PACKS_DATA.forEach(function(pack) {
    const form = FormApp.create(pack.title);
    form.setDescription(FORM_DESCRIPTION);
    form.setCollectEmail(false);
    form.setAllowResponseEdits(true);
    form.setConfirmationMessage("Cảm ơn bạn đã đóng góp câu hỏi cho dự án Vietnam Legal AI!");

    // Di chuyển Form vào thư mục chung và gắn về Google Sheet tổng hợp
    DriveApp.getFileById(form.getId()).moveTo(folder);
    form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

    // Câu 1: Tên hoặc biệt danh (không bắt buộc)
    form.addTextItem()
      .setTitle("Tên hoặc biệt danh của bạn (không bắt buộc — dùng để thống kê số người tham gia)")
      .setRequired(false);

    const singleItems = pack.items.filter(function(it) { return it.hop_type === "single_hop"; });
    const multiItems = pack.items.filter(function(it) { return it.hop_type === "multi_hop"; });

    if (singleItems.length > 0) {
      form.addSectionHeaderItem()
        .setTitle("PHẦN A: Tình huống Đơn Điều luật (" + singleItems.length + " tình huống — chọn tùy ý)")
        .setHelpText("Đọc nhanh ý chính rồi gõ 1 câu hỏi đời thường như cách bạn hay hỏi ngoài đời. Bỏ trống nếu không muốn trả lời.");

      singleItems.forEach(function(it) {
        const helpText = [
          "• Văn bản: " + it.law_and_articles,
          "• Ý chính: " + it.situation_summary,
          "• Chế tài / Hệ quả: " + it.penalty_info
        ].join("\n");

        form.addParagraphTextItem()
          .setTitle("[" + it.topic_id + "] " + it.domain_label)
          .setHelpText(helpText)
          .setRequired(false);
      });
    }

    if (multiItems.length > 0) {
      form.addSectionHeaderItem()
        .setTitle("PHẦN B: Tình huống Đa Điều luật (" + multiItems.length + " tình huống — hỏi kết hợp cả 2 ý)")
        .setHelpText("Hãy đặt 1 câu hỏi tình huống chạm tới cả 2 văn bản/ý dưới đây (ví dụ vừa hỏi có vi phạm không vừa hỏi phạt tiền hay đi tù). Bỏ trống nếu muốn bỏ qua.");

      multiItems.forEach(function(it) {
        const helpText = [
          "• 2 Văn bản liên kết: " + it.law_and_articles,
          "• Tóm tắt 2 vế: " + it.situation_summary,
          "• Chế tài / Hệ quả: " + it.penalty_info
        ].join("\n");

        form.addParagraphTextItem()
          .setTitle("[" + it.topic_id + "] " + it.domain_label + " (Đa điều luật)")
          .setHelpText(helpText)
          .setRequired(false);
      });
    }

    const pubUrl = form.getPublishedUrl();
    const editUrl = form.getEditUrl();
    formUrls.push(pubUrl);
    linkLines.push("Gói " + String(pack.pack_index).padStart(2, "0") + " (" + pack.pack_name + "):");
    linkLines.push("  - Link gửi bạn bè : " + pubUrl);
    linkLines.push("  - Link chỉnh sửa  : " + editUrl);
    linkLines.push("");
    Logger.log("[OK] %s -> %s", pack.pack_name, pubUrl);
  });

  // Lưu danh sách 7 link Form và khởi tạo bộ đếm xoay vòng cho Web App Router `doGet()`
  const props = PropertiesService.getScriptProperties();
  props.setProperty("FORM_URLS_JSON", JSON.stringify(formUrls));
  props.setProperty("FORM_COUNTER", "0");

  // Lưu file form_links.txt ngay trong thư mục Drive
  folder.createFile("form_links.txt", linkLines.join("\n"), MimeType.PLAIN_TEXT);
  Logger.log("=== HOÀN TẤT! Đã tạo %s Google Forms trong thư mục Drive: %s ===", PACKS_DATA.length, folderName);
  Logger.log("Xem bảng tổng hợp câu trả lời tại: %s", ss.getUrl());
  Logger.log("Bước tiếp theo: Bấm Deploy -> New deployment -> Web app (Anyone) để lấy 1 LINK DUY NHẤT tự chia xoay vòng 7 gói!");
}

/**
 * Web App Router (1 link duy nhất cho tất cả cộng tác viên):
 * Tự động chia đề xoay vòng Round-Robin (Người 1 -> Gói 01, Người 2 -> Gói 02, ..., Người 7 -> Gói 07).
 * Dùng LockService đảm bảo 2 người bấm cùng 1 giây vẫn nhận 2 gói khác nhau.
 */
function doGet() {
  const props = PropertiesService.getScriptProperties();
  const urlsJson = props.getProperty("FORM_URLS_JSON");
  if (!urlsJson) {
    return HtmlService.createHtmlOutput(
      "<h3>Chưa khởi tạo Form</h3><p>Quản trị viên cần chạy hàm <code>createAllLegalForms()</code> trước.</p>"
    );
  }

  const urls = JSON.parse(urlsJson);
  if (!urls || urls.length === 0) {
    return HtmlService.createHtmlOutput("<h3>Danh sách Form đang trống.</h3>");
  }

  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  let assignedIdx = 0;
  try {
    const current = parseInt(props.getProperty("FORM_COUNTER") || "0", 10);
    assignedIdx = current % urls.length;
    props.setProperty("FORM_COUNTER", String(current + 1));
  } finally {
    lock.releaseLock();
  }

  const targetUrl = urls[assignedIdx];
  const packNum = String(assignedIdx + 1).padStart(2, "0");
  const safeUrl = targetUrl.replace(/"/g, "&quot;");

  // Tự động nhảy ra khỏi iframe Apps Script (window.top) + kèm nút bấm dự phòng cho trình duyệt in-app (Zalo/Messenger)
  const html = [
    "<!DOCTYPE html><html><head><meta charset='utf-8'>",
    "<meta name='viewport' content='width=device-width, initial-scale=1'>",
    "<title>Đang mở Gói khảo sát " + packNum + "...</title>",
    "<style>body{font-family:sans-serif;text-align:center;padding:48px 16px;color:#222}a.btn{display:inline-block;margin-top:16px;padding:12px 24px;background:#1a73e8;color:#fff;text-decoration:none;border-radius:8px;font-weight:600}</style>",
    "<script>try{window.top.location.replace(" + JSON.stringify(targetUrl) + ");}catch(e){window.location.replace(" + JSON.stringify(targetUrl) + ");}</script>",
    "</head><body>",
    "<h2>Đang mở Gói câu hỏi số " + packNum + "...</h2>",
    "<p>Nếu trình duyệt không tự chuyển sau 2 giây, vui lòng bấm nút dưới đây:</p>",
    "<a class='btn' target='_top' href='" + safeUrl + "'>Mở Google Form (Gói " + packNum + ")</a>",
    "</body></html>"
  ].join("");

  return HtmlService.createHtmlOutput(html)
    .setTitle("Vietnam Legal AI — Gói " + packNum)
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL);
}

/**
 * Chạy hàm này SAU KHI mọi người đã điền Form xong để gom toàn bộ câu trả lời từ tất cả các tab
 * thành đúng 1 file `google_forms_responses.csv` chuẩn UTF-8 đặt trong thư mục Drive.
 */
function exportAllResponsesToCsv() {
  const props = PropertiesService.getScriptProperties();
  const ssId = props.getProperty("RESPONSE_SHEET_ID");
  const folderId = props.getProperty("FORMS_FOLDER_ID");
  if (!ssId) {
    throw new Error("Chưa tìm thấy RESPONSE_SHEET_ID. Hãy chạy createAllLegalForms() trước.");
  }

  const ss = SpreadsheetApp.openById(ssId);
  const folder = folderId ? DriveApp.getFolderById(folderId) : DriveApp.getRootFolder();
  const sheets = ss.getSheets();

  const outRows = [["topic_id", "your_question_1", "annotator_id", "timestamp", "source_sheet"]];
  const topicRegex = /^\[([A-Z]{2}_(?:SH|MH)_\d{2})\]/;

  sheets.forEach(function(sh) {
    const values = sh.getDataRange().getValues();
    if (values.length < 2) return;

    const headers = values[0];
    let annotatorCol = -1;
    const topicCols = [];

    for (let c = 0; c < headers.length; c++) {
      const h = String(headers[c] || "").trim();
      if (h.indexOf("Tên hoặc biệt danh") !== -1) {
        annotatorCol = c;
      } else {
        const m = h.match(topicRegex);
        if (m) {
          topicCols.push({ col: c, topicId: m[1] });
        }
      }
    }

    for (let r = 1; r < values.length; r++) {
      const row = values[r];
      const ts = row[0] ? String(row[0]) : "";
      const annotator = (annotatorCol >= 0 && row[annotatorCol]) ? String(row[annotatorCol]).trim() : ("anon_" + sh.getName() + "_" + r);

      topicCols.forEach(function(tc) {
        const ans = String(row[tc.col] || "").replace(/\s+/g, " ").trim();
        if (ans.length > 0) {
          outRows.push([tc.topicId, ans, annotator, ts, sh.getName()]);
        }
      });
    }
  });

  const csvContent = "\uFEFF" + outRows.map(function(row) {
    return row.map(function(cell) {
      const s = String(cell).replace(/"/g, '""');
      return '"' + s + '"';
    }).join(",");
  }).join("\n");

  const outName = "google_forms_responses.csv";
  const existing = folder.getFilesByName(outName);
  while (existing.hasNext()) {
    existing.next().setTrashed(true);
  }
  const file = folder.createFile(outName, csvContent, MimeType.CSV);
  Logger.log("=== ĐÃ XUẤT %s CÂU HỎI THẬT -> %s ===", outRows.length - 1, file.getUrl());
}
